"""Gather the license texts of everything a package contains; fail if one is missing."""

import argparse
import re
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterable
from importlib.metadata import Distribution, distributions, version
from pathlib import Path

PROJECT = Path(__file__).parents[1]
# Texts for what does not bring its own, one folder for each component.
SUPPLIED = Path(__file__).with_name("licenses")
LICENSE_NAME = re.compile(r"licen[cs]e|copying|notice|third.?party|authors", re.IGNORECASE)
QT_NOTICES = "THIRD-PARTY-NOTICES.qt.txt"
CODE_SUFFIXES = {".py", ".pyc", ".pyi"}

SOURCES = """Where to get the source code

Image Translator {app}
  https://github.com/MirkoLouis/image-translator

Qt {qt} and Qt for Python (PySide6, shiboken6) {qt}, under the LGPL 3.0
  https://download.qt.io/official_releases/qt/
  https://download.qt.io/official_releases/QtForPython/pyside6/
  Qt's libraries are separate files in this package, so you can replace them with your own build.

The start of the AppImage file, which contains libfuse 3.15.0 under the LGPL 2.1
  https://github.com/AppImage/type2-runtime/tree/20251108 (with the build scripts and the patch)
  https://github.com/libfuse/libfuse/releases/tag/fuse-3.15.0

Libraries from Ubuntu
"""


def main() -> None:
    """Write all texts below the given folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--system-libraries", type=Path, default=PROJECT / "build" / "system-libraries.txt"
    )
    arguments = parser.parse_args()
    libraries = read_system_libraries(arguments.system_libraries)

    check_qt_notices(SUPPLIED / "pyside6-essentials", version("pyside6-essentials"))
    supplied = copy_supplied_licenses(SUPPLIED, arguments.output)
    # Build tools are included too: PyInstaller's start program is part of the package.
    missing = copy_package_licenses(distributions(), supplied, arguments.output)
    missing += _copy_python_license(arguments.output)
    packages, without_owner = copy_system_licenses(libraries, arguments.output)
    missing += without_owner
    if missing:
        sys.exit("No license text for:\n  " + "\n  ".join(missing))

    sources = SOURCES.format(app=version("image-translator"), qt=version("pyside6-essentials"))
    # Several packages can come from one source.
    links = "".join(f"  {link}\n" for link in sorted({_source_link(name) for name in packages}))
    (arguments.output / "SOURCES.txt").write_text(sources + links)


def read_system_libraries(listed: Path) -> list[Path]:
    """The libraries that the build took from the system."""
    libraries = [Path(line) for line in listed.read_text().splitlines() if line.strip()]
    if not libraries:
        sys.exit(f"{listed} names no library, so the build did not record them")
    return libraries


def check_qt_notices(folder: Path, qt: str) -> None:
    """Stop if the texts for the code inside Qt belong to another version of Qt."""
    notices = folder / QT_NOTICES
    title = notices.read_text().partition("\n")[0] if notices.is_file() else ""
    if title != qt_notices_title(qt):
        sys.exit(f"{notices} is not for Qt {qt}; run packaging/update_qt_notices.py")


def qt_notices_title(qt: str) -> str:
    """The first line of the notices, which names their version."""
    return f"Code from other projects inside Qt {qt}"


def copy_supplied_licenses(supplied: Path, output: Path) -> set[str]:
    """Copy the texts added by hand and return the names of their components."""
    names = set()
    for folder in sorted(path for path in supplied.iterdir() if path.is_dir()):
        texts = list(folder.iterdir())
        if not texts or not all(text.stat().st_size for text in texts):
            sys.exit(f"{folder} has no license text, or an empty one")
        shutil.copytree(folder, output / folder.name, dirs_exist_ok=True)
        names.add(folder.name)
    return names


def copy_package_licenses(
    packages: Iterable[Distribution], supplied: set[str], output: Path
) -> list[str]:
    """Copy the license files of Python packages and return the names of those without any."""
    missing = []
    for package in packages:
        name = re.sub(r"[-_.]+", "-", package.name).lower()
        files = [file for file in package.files or [] if _is_license(Path(file))]
        for file in files:
            # The whole path is in the name, as one package can have many files called LICENSE.
            _copy(Path(str(file.locate())), output / name / "__".join(file.parts))
        if not files and name not in supplied:
            missing.append(name)
    return missing


def copy_system_licenses(
    libraries: Iterable[Path],
    output: Path,
    find_owner: Callable[[Path], str | None] | None = None,
    documents: Path = Path("/usr/share/doc"),
) -> tuple[set[str], list[str]]:
    """Copy the copyright files of Debian packages; also return the libraries without one."""
    find_owner = find_owner or _debian_package
    packages = set()
    missing = []
    for library in libraries:
        owners = (find_owner(path) for path in _names_of(library))
        package = next((owner for owner in owners if owner), None)
        text = documents / (package or "") / "copyright"
        if package is None or not text.is_file():
            missing.append(str(library))
            continue
        _copy(text, output / package / "copyright")
        packages.add(package)
    return packages, missing


def _copy_python_license(output: Path) -> list[str]:
    """Copy Python's own license, or name Python as missing."""
    text = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
    if not text.is_file():
        return ["python"]
    _copy(text, output / "python" / "LICENSE.txt")
    return []


def _is_license(file: Path) -> bool:
    """Whether a package's file is a license text, going by its name."""
    return (
        LICENSE_NAME.search(file.name) is not None
        and file.suffix not in CODE_SUFFIXES
        and ".." not in file.parts
    )


def _copy(source: Path, target: Path) -> None:
    """Copy a file, creating the folder it goes to."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _names_of(library: Path) -> list[Path]:
    """The paths under which Debian may know a file, as /lib is a link to /usr/lib."""
    names = []
    for path in (library, library.resolve()):
        names.append(path)
        if path.is_relative_to("/usr/lib"):
            names.append(Path("/") / path.relative_to("/usr"))
        elif path.is_relative_to("/lib"):
            names.append(Path("/usr") / path.relative_to("/"))
    return names


def _debian_package(path: Path) -> str | None:
    """The Debian package that installed a file."""
    result = subprocess.run(
        ["dpkg-query", "--search", str(path)], capture_output=True, text=True, check=False
    )
    return result.stdout.split(":", 1)[0] if result.returncode == 0 else None


def _source_link(package: str) -> str:
    """The page with the source code of a Debian package's installed version."""
    result = subprocess.run(
        ["dpkg-query", "--show", "--showformat=${source:Package}/${source:Version}\n", package],
        capture_output=True,
        text=True,
        check=True,
    )
    return f"https://launchpad.net/ubuntu/+source/{result.stdout.splitlines()[0]}"


if __name__ == "__main__":
    main()
