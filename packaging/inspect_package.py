"""Check a finished package for files and instructions that it must not contain."""

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

# Called with an option and a file; returns what objdump prints.
type Objdump = Callable[[str, Path], str]

NEWEST_GLIBC = (2, 35)
NVIDIA_NAMES = ("nvidia", "libcuda", "libcudnn", "libcublas", "providers_cuda")
# Names of functions in Intel's and NVIDIA's libraries, which the GPL does not allow here.
PROPRIETARY_CODE = {
    b"mkl_blas_": "Intel MKL",
    b"ippicv": "Intel IPP",
    b"__cudaRegister": "the CUDA runtime",
}
# Every desktop has these, in versions that fit its graphics drivers and fonts. Taken from AppImage's
# list: https://github.com/AppImage/pkg2appimage/blob/master/excludelist
SYSTEM_LIBRARIES = {
    "libEGL.so.1",
    "libGL.so.1",
    "libX11-xcb.so.1",
    "libX11.so.6",
    "libcom_err.so.2",
    "libdrm.so.2",
    "libexpat.so.1",
    "libfontconfig.so.1",
    "libfreetype.so.6",
    "libfribidi.so.0",
    "libgbm.so.1",
    "libgcc_s.so.1",
    "libharfbuzz.so.0",
    "libstdc++.so.6",
    "libwayland-client.so.0",
    "libxcb.so.1",
    "libz.so.1",
}
GLIBC_LIBRARIES = {
    "ld-linux-x86-64.so.2",
    "libc.so.6",
    "libdl.so.2",
    "libm.so.6",
    "libpthread.so.0",
    "libresolv.so.2",
    "librt.so.1",
    "libutil.so.1",
}
ENGINE = "libggml-cpu.so"
NEEDED_LIBRARY = re.compile(r"^\s*NEEDED\s+(\S+)", re.MULTILINE)
# In 64-bit code, the byte 62 starts exactly the instructions of AVX-512 and its successors, after
# optional prefixes. Lines without an instruction only continue the bytes of the one before.
AVX512_INSTRUCTION = re.compile(
    r"^\s*[0-9a-f]+:\t(?:(?:26|2e|36|3e|64|65|67) )*62 [^\t\n]*\t(?!\(bad\))", re.MULTILINE
)
GLIBC_VERSION = re.compile(r"\bGLIBC_(\d+)\.(\d+)")
# This name has no number; glibc has it since 2.36.
GLIBC_2_36_FEATURE = "GLIBC_ABI_DT_RELR"


def main() -> None:
    """Inspect the given folder and exit with 1 if anything is wrong."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    problems = find_problems(parser.parse_args().folder, run_objdump)
    if problems:
        sys.exit("The package is not fit for release:\n  " + "\n  ".join(problems))
    print("The package contains nothing it must not.")


def find_problems(folder: Path, objdump: Objdump) -> list[str]:
    """Describe everything that is wrong with the package."""
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    problems = [
        f"{file.relative_to(folder)} is from NVIDIA"
        for file in files
        if any(name in str(file.relative_to(folder)).lower() for name in NVIDIA_NAMES)
    ]
    problems += [
        f"{file.relative_to(folder)} must come from the user's system"
        for file in files
        if file.name in SYSTEM_LIBRARIES
    ]
    needed_by: dict[str, Path] = {}
    for file in files:
        content = file.read_bytes()
        if not content.startswith(b"\x7fELF"):
            continue
        name = file.relative_to(folder)
        problems += [
            f"{name} contains {owner}"
            for marker, owner in PROPRIETARY_CODE.items()
            if marker in content
        ]
        headers = objdump("-p", file)
        for library in NEEDED_LIBRARY.findall(headers):
            needed_by.setdefault(library, name)
        needed = _needed_glibc(headers)
        if needed > NEWEST_GLIBC:
            problems.append(f"{name} needs glibc {needed[0]}.{needed[1]}")
    available = {file.name for file in files} | SYSTEM_LIBRARIES | GLIBC_LIBRARIES
    problems += [
        f"{library} is missing, but {needed_by[library]} needs it"
        for library in sorted(needed_by.keys() - available)
    ]
    return problems + _engine_problems(files, objdump)


def _engine_problems(files: list[Path], objdump: Objdump) -> list[str]:
    """Check that LFM2's engine runs on processors without AVX-512."""
    engines = [file for file in files if file.name == ENGINE]
    if not engines:
        return [f"{ENGINE} is missing"]
    problems = []
    for engine in engines:
        code = objdump("-d", engine)
        if not re.search(r"%[xyz]mm", code):
            problems.append(f"{ENGINE} shows no vector instructions, so it was not checked")
        elif AVX512_INSTRUCTION.search(code):
            problems.append(f"{ENGINE} uses AVX-512, which many processors lack")
    return problems


def _needed_glibc(headers: str) -> tuple[int, int]:
    """The newest glibc version that a library names."""
    versions = [(int(major), int(minor)) for major, minor in GLIBC_VERSION.findall(headers)]
    if GLIBC_2_36_FEATURE in headers:
        versions.append((2, 36))
    return max(versions, default=(0, 0))


def run_objdump(option: str, file: Path) -> str:
    """Run objdump; stop everything if it is missing or fails."""
    try:
        result = subprocess.run(
            ["objdump", option, str(file)], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        sys.exit("objdump is missing; install binutils")
    if result.returncode != 0:
        sys.exit(f"objdump could not read {file}: {result.stderr.strip()}")
    return result.stdout


if __name__ == "__main__":
    main()
