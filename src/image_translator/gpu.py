"""Get CUDA ready for the readers, and tell whether they really run on it."""

import contextlib
import ctypes
import io
from collections.abc import Iterator

from image_translator.installation import is_packaged
from image_translator.log import describe_error, get_logger

CUDA_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
DRIVER_LIBRARY = "libcuda.so.1"
# Where NixOS keeps the driver, seen from a distrobox and from the host.
DRIVER_DIRECTORIES = ("/run/host/run/opengl-driver/lib", "/run/opengl-driver/lib")
# ONNX Runtime severity levels: fatal only, and its own default.
_LOG_FATAL_ONLY = 4
_LOG_DEFAULT = 2

_logger = get_logger(__name__)
_ready = False


def prepare_gpu() -> str | None:
    """Return None when CUDA is ready, else why not; cheap once it has succeeded."""
    global _ready
    if _ready:
        return None
    # Imported on first use, as it is slow and the CPU path does not need it here.
    import onnxruntime

    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        if is_packaged():
            return "this download supports only the CPU; run the app from source to use the GPU"
        return "the GPU version of ONNX Runtime is not installed"
    if not _load_driver():
        return "the NVIDIA driver was not found"
    try:
        with quiet_onnxruntime():
            onnxruntime.preload_dlls()
    except Exception as error:  # noqa: BLE001
        _logger.warning("Loading the CUDA libraries failed: %s", describe_error(error))
        return "the CUDA libraries could not be loaded"
    _ready = True
    return None


@contextlib.contextmanager
def quiet_onnxruntime() -> Iterator[None]:
    """Hide what ONNX Runtime prints when CUDA fails; the app gives its own reason."""
    import onnxruntime

    onnxruntime.set_default_logger_severity(_LOG_FATAL_ONLY)
    try:
        # Its Python wrapper reports falling back to the CPU with print().
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        onnxruntime.set_default_logger_severity(_LOG_DEFAULT)


def runs_on_gpu(session_providers: list[list[str]]) -> bool:
    """Whether every session lists CUDA; ONNX Runtime falls back to the CPU silently."""
    return all("CUDAExecutionProvider" in providers for providers in session_providers)


def _load_driver() -> bool:
    """Load the driver from the library path, else from the known folders."""
    locations = (DRIVER_LIBRARY, *(f"{folder}/{DRIVER_LIBRARY}" for folder in DRIVER_DIRECTORIES))
    for location in locations:
        try:
            ctypes.CDLL(location, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
        _logger.debug("Loaded the NVIDIA driver from %s.", location)
        return True
    return False
