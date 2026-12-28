"""Shared test setup."""

import os

# Qt reads this when the application is created, so it is set before any test imports Qt.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
