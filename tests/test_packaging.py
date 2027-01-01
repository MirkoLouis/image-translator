"""The scripts that gather license texts and inspect a finished package."""

import subprocess
from importlib.metadata import Distribution, PathDistribution, version
from pathlib import Path

import collect_licenses
import inspect_package
import pytest

OLD_ENOUGH = "0x0 0x00 05 GLIBC_2.35\n0x0 0x00 06 GLIBC_2.2.5\n0x0 0x00 07 GLIBCXX_3.4.30\n"
# The second instruction is so long that objdump continues its bytes on a line of their own.
NO_AVX512 = """\
   0:\tc5 fc 10 00          \tvmovups (%rax),%ymm0
  17:\t48 b8 62 62 62 62 62 \tmovabs $0x6262626262626262,%rax
  1e:\t62 62 62\x20
"""


def _install(site: Path, name: str, license_text: str | None) -> Distribution:
    """A minimal installed package, with a license file if a text is given."""
    info = site / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n")
    files = [f"{info.name}/METADATA"]
    if license_text is not None:
        (info / "licenses").mkdir()
        (info / "licenses" / "LICENSE").write_text(license_text)
        files.append(f"{info.name}/licenses/LICENSE")
    (info / "RECORD").write_text("".join(f"{file},,\n" for file in files))
    return PathDistribution(info)


def test_license_of_a_package_is_copied(tmp_path: Path) -> None:
    """The text lands in a folder named after the package."""
    package = _install(tmp_path / "site", "Some_Package", "the terms")

    missing = collect_licenses.copy_package_licenses([package], set(), tmp_path / "out")

    assert missing == []
    texts = [file.read_text() for file in (tmp_path / "out" / "some-package").iterdir()]
    assert texts == ["the terms"]


def test_package_without_license_is_named(tmp_path: Path) -> None:
    """Shipping it would leave out terms that its authors require."""
    package = _install(tmp_path / "site", "bare", None)

    missing = collect_licenses.copy_package_licenses([package], set(), tmp_path / "out")

    assert missing == ["bare"]


def test_hand_supplied_text_satisfies_a_package(tmp_path: Path) -> None:
    """Some wheels name their license without including it."""
    package = _install(tmp_path / "site", "Bare_Name", None)
    supplied = tmp_path / "supplied"
    (supplied / "bare-name").mkdir(parents=True)
    (supplied / "bare-name" / "LICENSE").write_text("by hand")

    names = collect_licenses.copy_supplied_licenses(supplied, tmp_path / "out")
    missing = collect_licenses.copy_package_licenses([package], names, tmp_path / "out")

    assert missing == []
    assert (tmp_path / "out" / "bare-name" / "LICENSE").read_text() == "by hand"


def test_empty_hand_supplied_text_does_not_count(tmp_path: Path) -> None:
    """A failed download must not pass for a license."""
    supplied = tmp_path / "supplied"
    (supplied / "bare").mkdir(parents=True)
    (supplied / "bare" / "LICENSE").write_text("")

    with pytest.raises(SystemExit, match="bare"):
        collect_licenses.copy_supplied_licenses(supplied, tmp_path / "out")


def test_system_library_gets_its_debian_copyright(tmp_path: Path) -> None:
    """Debian names the files under /lib even where the linker finds them under /usr/lib."""
    documents = tmp_path / "doc"
    (documents / "libfoo1").mkdir(parents=True)
    (documents / "libfoo1" / "copyright").write_text("foo terms")
    owners = {"/lib/x86_64-linux-gnu/libfoo.so.1": "libfoo1"}

    packages, missing = collect_licenses.copy_system_licenses(
        [Path("/usr/lib/x86_64-linux-gnu/libfoo.so.1"), Path("/opt/libbar.so")],
        tmp_path / "out",
        find_owner=lambda path: owners.get(str(path)),
        documents=documents,
    )

    assert packages == {"libfoo1"}
    assert missing == ["/opt/libbar.so"]
    assert (tmp_path / "out" / "libfoo1" / "copyright").read_text() == "foo terms"


def test_empty_list_of_system_libraries_is_an_error(tmp_path: Path) -> None:
    """Every build bundles some, so an empty list means the build did not record them."""
    listed = tmp_path / "system-libraries.txt"
    listed.write_text("\n")

    with pytest.raises(SystemExit, match="system-libraries.txt"):
        collect_licenses.read_system_libraries(listed)


@pytest.mark.parametrize("notices", [None, "", "Code from other projects inside Qt 6.11.0\n"])
def test_notices_of_another_qt_version_are_refused(tmp_path: Path, notices: str | None) -> None:
    """A new Qt can contain new code, whose terms the old texts would leave out."""
    if notices is not None:
        (tmp_path / collect_licenses.QT_NOTICES).write_text(notices)

    with pytest.raises(SystemExit, match="update_qt_notices"):
        collect_licenses.check_qt_notices(tmp_path, "6.12.1")


def test_notices_in_the_repository_fit_the_installed_qt() -> None:
    """This fails when PySide6 is updated without the notices."""
    folder = collect_licenses.SUPPLIED / "pyside6-essentials"

    collect_licenses.check_qt_notices(folder, version("pyside6-essentials"))


def _package(folder: Path, *extra: str) -> Path:
    """A folder like the finished program, with fake libraries."""
    for name in ("llama_cpp/lib/libggml-cpu.so", "libfoo.so.1", *extra):
        file = folder / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"\x7fELF")
    return folder


def _objdump(headers: str = OLD_ENOUGH, code: str = NO_AVX512) -> inspect_package.Objdump:
    """An objdump that gives every library the same headers and code."""
    return lambda option, _file: headers if option == "-p" else code


def test_good_package_has_no_problems(tmp_path: Path) -> None:
    """Nothing is reported for a CPU-only package that fits older systems."""
    assert inspect_package.find_problems(_package(tmp_path), _objdump()) == []


@pytest.mark.parametrize(
    "name",
    [
        "libcudart.so.12",
        "nvidia/readme.txt",
        "libcudnn.so.9",
        "libcublas.so.12",
        "libonnxruntime_providers_cuda.so",
    ],
)
def test_nvidia_files_are_reported(tmp_path: Path, name: str) -> None:
    """NVIDIA's terms do not allow them in a GPL program."""
    problems = inspect_package.find_problems(_package(tmp_path, name), _objdump())

    assert [name in problem for problem in problems] == [True]


@pytest.mark.parametrize("name", ["libstdc++.so.6", "libgbm.so.1", "lib/libX11.so.6"])
def test_library_that_belongs_to_the_system_is_reported(tmp_path: Path, name: str) -> None:
    """An older copy in the package would break the system's graphics drivers."""
    problems = inspect_package.find_problems(_package(tmp_path, name), _objdump())

    assert [name in problem for problem in problems] == [True]


def test_needed_library_that_is_nowhere_is_reported(tmp_path: Path) -> None:
    """The build computer lacked it, so the program would fail on other computers too."""
    headers = OLD_ENOUGH + "  NEEDED               libxcb-cursor.so.0\n"

    problems = inspect_package.find_problems(_package(tmp_path), _objdump(headers=headers))

    assert len(problems) == 1
    assert "libxcb-cursor.so.0" in problems[0]


@pytest.mark.parametrize("name", ["libfoo.so.1", "libc.so.6", "libGL.so.1", "libX11.so.6"])
def test_needed_library_from_the_package_or_system_is_fine(tmp_path: Path, name: str) -> None:
    """It is there when the program starts."""
    headers = OLD_ENOUGH + f"  NEEDED               {name}\n"

    assert inspect_package.find_problems(_package(tmp_path), _objdump(headers=headers)) == []


@pytest.mark.parametrize("marker", [b"mkl_blas_avx2", b"ippicvCopy_8u", b"__cudaRegisterFatBinary"])
def test_proprietary_code_inside_a_library_is_reported(tmp_path: Path, marker: bytes) -> None:
    """Some wheels have Intel's and NVIDIA's code compiled in, where no file name shows it."""
    folder = _package(tmp_path)
    (folder / "libfoo.so.1").write_bytes(b"\x7fELF...." + marker + b"\0")

    problems = inspect_package.find_problems(folder, _objdump())

    assert len(problems) == 1
    assert "libfoo.so.1" in problems[0]


def test_missing_engine_is_reported(tmp_path: Path) -> None:
    """Without the library, its instructions were never checked."""
    folder = _package(tmp_path)
    (folder / "llama_cpp/lib/libggml-cpu.so").unlink()

    problems = inspect_package.find_problems(folder, _objdump())

    assert ["libggml-cpu.so" in problem for problem in problems] == [True]


@pytest.mark.parametrize(
    "instruction",
    [
        "   4:\t62 f1 7c 48 10 00    \tvmovups (%rax),%zmm0\n",
        "   a:\t62 f2 ed 28 40 c1    \tvpmullq %ymm1,%ymm2,%ymm0\n",
        "  10:\t64 62 f1 74 48 58 10 \tvaddps %fs:(%rax),%zmm1,%zmm2\n",
    ],
)
def test_avx512_is_reported(tmp_path: Path, instruction: str) -> None:
    """Many processors lack it, also where it works on the registers of AVX2."""
    problems = inspect_package.find_problems(
        _package(tmp_path), _objdump(code=NO_AVX512 + instruction)
    )

    assert ["AVX-512" in problem for problem in problems] == [True]


def test_empty_disassembly_is_reported(tmp_path: Path) -> None:
    """No instructions means that nothing was checked, not that nothing is wrong."""
    problems = inspect_package.find_problems(_package(tmp_path), _objdump(code=""))

    assert ["libggml-cpu.so" in problem for problem in problems] == [True]


@pytest.mark.parametrize("needed", ["GLIBC_2.36", "GLIBC_2.43", "GLIBC_3.0", "GLIBC_ABI_DT_RELR"])
def test_newer_glibc_is_reported(tmp_path: Path, needed: str) -> None:
    """The program would not start on the oldest supported system."""
    problems = inspect_package.find_problems(
        _package(tmp_path), _objdump(headers=f"0x0 0x00 05 {needed}\n")
    )

    assert len(problems) == 2
    assert all("glibc" in problem for problem in problems)


def test_missing_objdump_stops_the_inspection(monkeypatch: pytest.MonkeyPatch) -> None:
    """An inspection that could not look must not pass."""
    monkeypatch.setenv("PATH", "/nonexistent")

    with pytest.raises(SystemExit, match="objdump"):
        inspect_package.run_objdump("-p", Path("/bin/true"))


def test_failing_objdump_stops_the_inspection(tmp_path: Path) -> None:
    """Its message is passed on."""
    broken = tmp_path / "broken.so"
    broken.write_bytes(b"\x7fELF")

    with pytest.raises(SystemExit, match="broken.so"):
        inspect_package.run_objdump("-p", broken)


def test_build_refuses_a_bad_version() -> None:
    """The version becomes part of a file name."""
    script = Path(__file__).parents[1] / "packaging" / "build_appimage.sh"

    result = subprocess.run(
        ["bash", str(script), "../1"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 2
    assert "VERSION" in result.stderr
