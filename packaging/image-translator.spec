"""PyInstaller build of the app as one folder; run by build_appimage.sh."""

import sys
import sysconfig
from pathlib import Path

from PyInstaller.depend.bindepend import resolve_library_path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

sys.path.insert(0, SPECPATH)
from inspect_package import SYSTEM_LIBRARIES  # noqa: E402

PROJECT = Path(SPECPATH).parent
ENGINES = ("llama_cpp", "rapidocr", "ctranslate2")
# PyInstaller leaves these out, but not every desktop has them, and Qt needs them for Wayland. If
# the build computer lacks them, inspect_package.py reports it.
WAYLAND_LIBRARIES = [
    (path, ".")
    for path in map(resolve_library_path, ("libwayland-cursor.so.0", "libwayland-egl.so.1"))
    if path
]

analysis = Analysis(
    [str(PROJECT / "packaging" / "start.py")],
    datas=[
        *copy_metadata("image-translator"),
        *(file for name in ("image_translator", *ENGINES) for file in collect_data_files(name)),
    ],
    binaries=[
        *WAYLAND_LIBRARIES,
        *(file for name in ENGINES for file in collect_dynamic_libs(name)),
    ],
    # Imported only when the OPUS-MT model is converted on first use.
    hiddenimports=["ctranslate2.converters"],
    excludes=["tkinter"],
)


def _is_from_system(source: str) -> bool:
    """Whether a library came from the operating system, not from Python or a package."""
    own = [sysconfig.get_path("purelib"), sysconfig.get_path("platlib"), sys.prefix]
    if sys.base_prefix != "/usr":
        own.append(sys.base_prefix)
    resolved = Path(source).resolve()
    return not any(
        path.is_relative_to(folder) or path.is_relative_to(Path(folder).resolve())
        for path in (Path(source), resolved)
        for folder in own
    )


analysis.binaries = [
    entry for entry in analysis.binaries if Path(entry[0]).name not in SYSTEM_LIBRARIES
]

# collect_licenses.py reads this list.
system_libraries = sorted({entry[1] for entry in analysis.binaries if _is_from_system(entry[1])})
(PROJECT / "build" / "system-libraries.txt").write_text("\n".join(system_libraries) + "\n")

COLLECT(
    EXE(
        PYZ(analysis.pure),
        analysis.scripts,
        exclude_binaries=True,
        name="image-translator",
        # A terminal shows the log and the result of --check.
        console=True,
    ),
    analysis.binaries,
    analysis.datas,
    name="image-translator",
)
