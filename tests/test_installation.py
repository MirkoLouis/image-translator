"""Tests for telling a packaged copy from the source, and for the processor check."""

import sys

import pytest

from image_translator.installation import is_packaged, missing_cpu_features

COMPLETE = "processor\t: 0\nflags\t\t: fpu avx f16c fma bmi2 avx2 sse4_2\n"


@pytest.fixture
def cpuinfo(tmp_path):
    """A function that writes a processor description and returns its path."""

    def write(text):
        """Write the text."""
        path = tmp_path / "cpuinfo"
        path.write_text(text, encoding="utf-8")
        return path

    return write


def test_source_copy_is_not_packaged():
    """Tests run from the source."""
    assert not is_packaged()


def test_frozen_copy_is_packaged(monkeypatch):
    """PyInstaller sets sys.frozen."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert is_packaged()


def test_complete_processor_misses_nothing(cpuinfo):
    """Every feature the packaged engine uses is listed."""
    assert missing_cpu_features(cpuinfo(COMPLETE)) == ()


def test_missing_feature_is_named(cpuinfo):
    """A name that only starts with the same letters does not count."""
    text = COMPLETE.replace(" avx2", " avx2_other")
    assert missing_cpu_features(cpuinfo(text)) == ("avx2",)


def test_only_the_first_processor_is_read(cpuinfo):
    """All cores have the same features, so later entries are ignored."""
    assert missing_cpu_features(cpuinfo(COMPLETE + "processor\t: 1\nflags\t\t: fpu\n")) == ()


@pytest.mark.parametrize("text", ["", "processor\t: 0\nvmx flags\t: avx\n"])
def test_unknown_processor_is_not_blamed(cpuinfo, text):
    """Without a flags line nothing is known, so nothing is reported."""
    assert missing_cpu_features(cpuinfo(text)) == ()


def test_unreadable_description_is_not_blamed(tmp_path):
    """A missing file says nothing about the processor."""
    assert missing_cpu_features(tmp_path / "absent") == ()
