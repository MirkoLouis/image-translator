"""Tell a packaged copy from the source, and whether its compiled code can run here."""

import sys
from pathlib import Path

# What the packaged llama.cpp is compiled with; it crashes on a processor without them.
REQUIRED_CPU_FEATURES = ("avx", "avx2", "fma", "f16c", "bmi2")


def is_packaged() -> bool:
    """Whether this is a PyInstaller copy."""
    return bool(getattr(sys, "frozen", False))


def missing_cpu_features(cpuinfo: Path = Path("/proc/cpuinfo")) -> tuple[str, ...]:
    """Return the features the packaged engine needs and this processor lacks.

    Nothing is reported when the processor cannot be identified.
    """
    try:
        with cpuinfo.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                name, _, value = line.partition(":")
                if name.strip() == "flags":
                    present = value.split()
                    return tuple(name for name in REQUIRED_CPU_FEATURES if name not in present)
    except OSError:
        pass
    return ()
