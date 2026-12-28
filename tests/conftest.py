"""Shared test setup."""

import os

# Qt reads this when the application is created, so it is set before any test imports Qt.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_collection_modifyitems(config, items):
    """Leave out the real GPU tests unless the -m expression names them."""
    # Not done in addopts, because a command line -m replaces the one set there.
    if "gpu" in config.option.markexpr:
        return
    needs_gpu = [item for item in items if item.get_closest_marker("gpu")]
    if not needs_gpu:
        return
    config.hook.pytest_deselected(items=needs_gpu)
    items[:] = [item for item in items if item not in needs_gpu]
