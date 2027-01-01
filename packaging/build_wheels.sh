#!/usr/bin/env bash
# Compile CTranslate2 and OpenCV without Intel's and NVIDIA's proprietary code.
#
# The wheels on PyPI contain Intel MKL, Intel IPP and the CUDA runtime, whose terms do not fit a
# program under the GPL. oneDNN, which replaces MKL here, is under the Apache License.
#
# Usage: build_wheels.sh PYTHON OUTPUT_DIR
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: build_wheels.sh PYTHON OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/download.sh"
python=$1
mkdir -p "$2"
output=$(cd "$2" && pwd)
work=$(dirname "$output")/wheel-sources
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}
# CTranslate2 still names a CMake version that CMake 4 no longer accepts.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

ONEDNN=3.5.3
ONEDNN_SHA256=ddbc26c75978c5e864050f699dbefbf5bff9c0b8d2af827845708e1376471f17
CTRANSLATE2=4.9.5
CTRANSLATE2_COMMIT=9682411cc1fe1251617838ea02e70fa91112159b
OPENCV=5.1.0.95
OPENCV_SHA256=9002add14b121b9a0d64dcaff48e5cac69a7987efcf2847f7db075c2d3b9633b

build_ctranslate2() {
    local prefix=$work/prefix source=$work/ctranslate2 tools=$work/tools

    uv venv --quiet --clear --python "$python" "$tools"
    uv pip install --quiet --python "$tools/bin/python" \
        cmake==4.5.2 ninja==1.13.2 pybind11==2.13.6 setuptools==84.2.1 wheel==0.48.0
    local PATH=$tools/bin:$PATH

    download "https://github.com/uxlfoundation/oneDNN/archive/refs/tags/v$ONEDNN.tar.gz" \
        "$ONEDNN_SHA256" "$work/onednn.tar.gz"
    rm -rf "$work/onednn"
    mkdir "$work/onednn"
    tar -xzf "$work/onednn.tar.gz" -C "$work/onednn" --strip-components=1
    cmake -G Ninja -S "$work/onednn" -B "$work/onednn-build" \
        -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release \
        -DONEDNN_LIBRARY_TYPE=STATIC -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_TESTS=OFF \
        -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_ENABLE_WORKLOAD=INFERENCE \
        "-DONEDNN_ENABLE_PRIMITIVE=CONVOLUTION;REORDER"
    cmake --build "$work/onednn-build" --target install

    # The commit identifies the code of CTranslate2 and of all its submodules.
    rm -rf "$source"
    git init --quiet "$source"
    git -C "$source" fetch --quiet --depth 1 \
        https://github.com/OpenNMT/CTranslate2.git "$CTRANSLATE2_COMMIT"
    git -C "$source" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
    git -C "$source" submodule update --quiet --init --depth 1 \
        third_party/cpu_features third_party/spdlog
    cmake -G Ninja -S "$source" -B "$work/ctranslate2-build" \
        -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_PREFIX_PATH="$prefix" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-msse4.1 -DBUILD_CLI=OFF \
        -DWITH_MKL=OFF -DWITH_DNNL=ON -DOPENMP_RUNTIME=COMP
    cmake --build "$work/ctranslate2-build" --target install

    # The library goes next to the Python module, which looks for it in its own folder.
    (
        cd "$source/python"
        CPATH=$prefix/include LIBRARY_PATH=$prefix/lib LDFLAGS='-Wl,-rpath,$ORIGIN' \
            python setup.py --quiet bdist_wheel --dist-dir "$work/plain"
    )
    rm -rf "$work/unpacked"
    python -m wheel unpack --dest "$work/unpacked" "$work/plain/ctranslate2-$CTRANSLATE2-"*.whl
    cp "$prefix/lib/libctranslate2.so.4" "$work/unpacked/ctranslate2-$CTRANSLATE2/ctranslate2/"
    python -m wheel pack --dest-dir "$output" "$work/unpacked/ctranslate2-$CTRANSLATE2"
}

build_opencv() {
    local name=opencv_python_headless-$OPENCV.tar.gz
    download "https://files.pythonhosted.org/packages/6b/51/33b8c7255f3bdd920d6238aa478faf1e2136d5a51f17d826c13902ca7195/$name" \
        "$OPENCV_SHA256" "$work/$name"
    # Only what RapidOCR uses, and "features", without which the build cannot write its type hints.
    CMAKE_ARGS="-DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_FFMPEG=OFF -DWITH_LAPACK=OFF \
-DWITH_OPENCL=OFF -DBUILD_LIST=core,imgproc,imgcodecs,features,python3" \
        uv build --wheel --no-cache --python "$python" --out-dir "$output" "$work/$name"
}

mkdir -p "$work"
[[ -n $(compgen -G "$output/ctranslate2-$CTRANSLATE2-*.whl") ]] || build_ctranslate2
[[ -n $(compgen -G "$output/opencv_python_headless-$OPENCV-*.whl") ]] || build_opencv
