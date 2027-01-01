"""Tests for the LFM2 translator."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from image_translator.model_store import ModelError, ModelStore
from image_translator.translators import lfm2
from image_translator.translators.lfm2 import Lfm2Translator


class _FakeStore:
    """Serves a made-up model path."""

    def ensure(self, file):
        """Return the made-up path."""
        return Path("/models") / file.name


class _FakeLlama:
    """Stands in for llama_cpp.Llama and records loading, resets and requests."""

    def __init__(self, **options):
        """Keep the load options."""
        self.options = options
        self.requests = []
        self.events = []
        self.replies = {}

    def close(self):
        """Note that the memory was freed."""
        self.events.append("close")

    def reset(self):
        """Note that the state was cleared."""
        self.events.append("reset")

    def create_chat_completion(self, **request):
        """Return the scripted reply for the user text, or echo it."""
        self.events.append("complete")
        self.requests.append(request)
        text = request["messages"][-1]["content"]
        reply = self.replies.get(text, (f" <{text}> ", "stop"))
        if isinstance(reply, Exception):
            raise reply
        content, finish_reason = reply
        return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def _translator(monkeypatch):
    """An Lfm2Translator over a fake llama_cpp module, with its model."""
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=_FakeLlama))
    translator = Lfm2Translator(_FakeStore())
    return translator, translator._model


def test_loads_quietly_on_six_threads(monkeypatch):
    """llama.cpp prints nothing and uses six threads."""
    _, model = _translator(monkeypatch)
    assert model.options["verbose"] is False
    assert model.options["n_threads"] == model.options["n_threads_batch"] == 6
    assert model.options["model_path"].endswith(".gguf")


class _UntouchedStore:
    """Fails the test when a model is asked for."""

    def ensure(self, file):
        """Refuse."""
        raise AssertionError("the model must not be downloaded")


def test_packaged_copy_refuses_an_older_processor(monkeypatch):
    """The engine would crash the app, so neither it nor its model is loaded."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(lfm2, "missing_cpu_features", lambda: ("avx2",))
    monkeypatch.delitem(sys.modules, "llama_cpp", raising=False)
    with pytest.raises(ModelError) as raised:
        Lfm2Translator(_UntouchedStore())
    assert str(raised.value) == (
        "LFM2 cannot run on this processor (missing: avx2). Choose OPUS-MT instead."
    )
    assert "llama_cpp" not in sys.modules


def test_packaged_copy_runs_on_a_complete_processor(monkeypatch):
    """Nothing missing means the model loads as usual."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(lfm2, "missing_cpu_features", lambda: ())
    assert _translator(monkeypatch)


def test_source_copy_skips_the_processor_check(monkeypatch):
    """From source the engine was compiled for this processor."""
    monkeypatch.setattr(lfm2, "missing_cpu_features", lambda: ("avx2",))
    assert _translator(monkeypatch)


def test_each_text_is_one_fresh_request(monkeypatch):
    """One call per text, state cleared before each, with the pinned settings."""
    translator, model = _translator(monkeypatch)
    assert translator.translate(["一。二。", "三"]) == ["<一。二。>", "<三>"]
    assert model.events == ["reset", "complete", "reset", "complete"]
    assert model.requests[0] == {
        "messages": [
            {"role": "system", "content": "Translate to English."},
            {"role": "user", "content": "一。二。"},
        ],
        "temperature": 0.5,
        "min_p": 0.1,
        "top_p": 1.0,
        "repeat_penalty": 1.05,
        "seed": 0,
        "max_tokens": 256,
    }


@pytest.mark.parametrize("texts", [[], ["", " \n　"]])
def test_nothing_to_translate_skips_the_model(monkeypatch, texts):
    """Blank texts give None without a model call."""
    translator, model = _translator(monkeypatch)
    assert translator.translate(texts) == [None] * len(texts)
    assert model.requests == []


@pytest.mark.parametrize(
    "reply",
    [
        ("  ", "stop"),
        (None, "stop"),
        ("cut off in the", "length"),
        ValueError("Requested tokens (3000) exceed context window of 2048"),
    ],
)
def test_unusable_reply_becomes_none(monkeypatch, reply):
    """Empty, cut-off or oversized texts fail alone."""
    translator, model = _translator(monkeypatch)
    model.replies["二"] = reply
    assert translator.translate(["一", "二", "三"]) == ["<一>", None, "<三>"]


def test_missing_package_is_explained(monkeypatch):
    """A failed import of llama-cpp-python is a ModelError that says how to repair it."""
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    with pytest.raises(ModelError, match="llama-cpp-python could not be loaded.*uv sync"):
        Lfm2Translator(_FakeStore())


def test_close_frees_the_model(monkeypatch):
    """The native memory is released on request."""
    translator, model = _translator(monkeypatch)
    translator.close()
    assert model.events == ["close"]


@pytest.mark.models
def test_lfm2_translates():
    """The real model translates a simple sentence."""
    translator = Lfm2Translator(ModelStore(allow_download=False))
    result = translator.translate(["今日はいい天気ですね。"])[0].lower()
    assert "weather" in result or "nice" in result


@pytest.mark.models
def test_lfm2_earlier_text_does_not_change_a_translation():
    """A text reads the same alone and after another text."""
    translator = Lfm2Translator(ModelStore(allow_download=False))
    line = "お前、本当にそれでいいのか？"
    (alone,) = translator.translate([line])
    assert translator.translate(["セーブデータが見つかりません。", line])[1] == alone


def test_messages_printed_while_loading_are_discarded(monkeypatch, capsys):
    """Some llama.cpp load messages ignore verbose=False."""

    class _NoisyLlama(_FakeLlama):
        """Prints during loading, as llama.cpp's log callback does."""

        def __init__(self, **options):
            """Write to stderr before loading."""
            print("llama_kv_cache: padding V cache", file=sys.stderr)
            super().__init__(**options)

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=_NoisyLlama))
    Lfm2Translator(_FakeStore())
    assert capsys.readouterr().err == ""
