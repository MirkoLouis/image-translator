#!/usr/bin/env bash
# Build the AppImage: one file with the app, Python and all libraries, for the CPU only.
#
# Needs uv, git, a C++ compiler, curl and binutils, on a Debian or Ubuntu system. The package runs
# on systems with the same or a newer glibc, so releases are built on Ubuntu 22.04.
#
# Usage: build_appimage.sh VERSION
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+[0-9A-Za-z.-]*$ ]]; then
    echo "Usage: build_appimage.sh VERSION (for example 0.1.0)" >&2
    exit 2
fi
version=$1
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
source packaging/download.sh
mkdir -p build dist

APPIMAGETOOL_SHA256=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
RUNTIME_SHA256=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d
PYTHON_VERSION=3.14.7

# An environment of its own, so that .venv keeps its GPU libraries.
export UV_PROJECT_ENVIRONMENT=$project/build/package-env UV_PYTHON_PREFERENCE=only-managed
# Without these, llama.cpp is compiled for the processor of this computer alone.
export CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
-DGGML_BMI2=ON -DGGML_AVX512=OFF"
# uv's shared cache may hold an engine that was compiled with other settings.
uv sync --frozen --no-cache --no-editable --python "$PYTHON_VERSION" \
    --reinstall-package image-translator --no-default-groups --group cpu --group package
python=$UV_PROJECT_ENVIRONMENT/bin/python

(unset CMAKE_ARGS && packaging/build_wheels.sh "$python" build/wheels)
uv pip install --python "$python" --no-deps --reinstall build/wheels/*.whl
if "$python" -c "from importlib.metadata import version; version('onnxruntime-gpu')" 2>/dev/null; then
    echo "The environment has onnxruntime-gpu, whose NVIDIA libraries must not be shipped." >&2
    exit 1
fi

# Qt's GTK plugin would bring in all of GTK if the build computer has it. File dialogs look native
# without it too, through the desktop portal.
pyside=$("$python" -c 'import PySide6; print(PySide6.__path__[0])')
rm -f "$pyside/Qt/plugins/platformthemes/libqgtk3.so"

folder=build/AppDir
rm -rf "$folder"
"$python" -m PyInstaller --noconfirm --log-level WARN \
    --workpath build/pyinstaller --distpath build/program packaging/image-translator.spec
mkdir -p "$folder/usr"
mv build/program/image-translator "$folder/usr/bin"
"$python" packaging/collect_licenses.py "$folder/usr/share/licenses"
"$python" packaging/inspect_package.py "$folder"

cp packaging/image-translator.desktop packaging/image-translator.svg "$folder"
ln -s image-translator.svg "$folder/.DirIcon"
ln -s usr/bin/image-translator "$folder/AppRun"

download https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage \
    "$APPIMAGETOOL_SHA256" build/appimagetool
download https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 \
    "$RUNTIME_SHA256" build/appimage-runtime
chmod +x build/appimagetool
ARCH=x86_64 VERSION=$version build/appimagetool --appimage-extract-and-run \
    --runtime-file build/appimage-runtime "$folder" "dist/Image-Translator-$version-x86_64.AppImage"
