"""Write the notices for code from other projects inside Qt; run after every update of PySide6."""

import json
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

from collect_licenses import QT_NOTICES, SUPPLIED, qt_notices_title

# The Qt repositories whose libraries or plugins are in the package.
MODULES = ("qtbase", "qtsvg", "qtwayland", "qtimageformats")
# Only these files are downloaded.
WANTED = (
    "qt_attribution.json",
    "*LICEN[CS]E*",
    "*license*",
    "*COPY*",
    "Copyright.txt",
    "MIT.txt",
    "LGPL*",
)
# Qt's own tests and database support are not in the package.
LEFT_OUT = ("qttest", "qtsql")


def main() -> None:
    """Download Qt's descriptions of the code and join them into one file."""
    qt = version("pyside6-essentials")
    sections = []
    with tempfile.TemporaryDirectory() as folder:
        for module in MODULES:
            source = Path(folder) / module
            _download(module, qt, source)
            for description in sorted(source.rglob("qt_attribution.json")):
                sections += describe(description, source / "LICENSES")
    text = "\n".join([qt_notices_title(qt) + "\n", *sections])
    (SUPPLIED / "pyside6-essentials" / QT_NOTICES).write_text(text)
    print(f"Wrote {len(sections)} notices for Qt {qt}.")


def _download(module: str, qt: str, target: Path) -> None:
    """Get the wanted files of one Qt repository."""
    url = f"https://github.com/qt/{module}.git"
    clone = ["git", "-c", "advice.detachedHead=false", "clone", "--quiet", "--depth=1"]
    clone += ["--filter=blob:none", "--sparse", f"--branch=v{qt}", url, str(target)]
    subprocess.run(clone, check=True)
    choose = ["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", "/LICENSES/"]
    subprocess.run([*choose, *WANTED], check=True)


def describe(description: Path, common: Path) -> list[str]:
    """One section for each project in Qt's description file, with its license texts."""
    content = json.loads(description.read_text(), strict=False)
    sections = []
    for entry in content if isinstance(content, list) else [content]:
        if not entry.get("QDocModule", LEFT_OUT[0]).startswith(LEFT_OUT):
            sections.append(_section(entry, description.parent, common))
    return sections


def _section(entry: dict, folder: Path, common: Path) -> str:
    """Name, copyright and license texts of one project."""
    names = entry.get("LicenseFiles") or [entry.get("LicenseFile", "")]
    files = [folder / name for name in names if name]
    if not files:
        words = entry["LicenseId"].replace("(", " ").replace(")", " ").split()
        files = [common / f"{word}.txt" for word in words if word not in ("AND", "OR", "WITH")]
    copyright_lines = entry.get("Copyright", "")
    if isinstance(copyright_lines, list):
        copyright_lines = "\n".join(copyright_lines)
    heading = f"{'=' * 80}\n{entry['Name']} ({entry['LicenseId']})\n{copyright_lines}\n"
    texts = [file.read_text(errors="replace").strip() + "\n" for file in files]
    return "\n".join([heading, *texts])


if __name__ == "__main__":
    main()
