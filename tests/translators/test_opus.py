"""Tests for sentence splitting and the OPUS-MT translator."""

from types import SimpleNamespace

import pytest

from image_translator.model_store import ModelError, ModelStore
from image_translator.translators import opus
from image_translator.translators.base import split_sentences
from image_translator.translators.opus import OpusTranslator


class _FakeStore:
    """Hands out a made-up converted model directory."""

    def __init__(self, directory):
        """Remember the directory."""
        self.directory = directory

    def ensure_opus(self):
        """Return the made-up directory."""
        return self.directory


class _FakeProcessor:
    """Treats every character as one piece."""

    def __init__(self, model_file):
        """Accept the tokenizer path."""
        self.model_file = model_file

    def encode(self, text, out_type):
        """Split into characters."""
        return list(text)

    def decode(self, pieces):
        """Join the pieces."""
        return "".join(pieces)


class _FakeEngine:
    """Stands in for ctranslate2.Translator and records every batch."""

    def __init__(self, replies):
        """Start with no calls; replies maps a source sentence to its output."""
        self.replies = replies
        self.calls = []

    def translate_batch(self, batch, **options):
        """Return one result per source sentence, in order."""
        sentences = ["".join(pieces) for pieces in batch]
        self.calls.append((sentences, options))
        return [
            SimpleNamespace(hypotheses=[list(self.replies.get(sentence, f"<{sentence}>"))])
            for sentence in sentences
        ]


def _translator(monkeypatch, tmp_path, replies=None, device="cpu"):
    """An OpusTranslator over a fake engine, with the engine and its settings."""
    engine = _FakeEngine(replies or {})
    settings = {}

    def build(path, **options):
        """Record how the engine was created."""
        settings.update(options, path=path)
        return engine

    monkeypatch.setattr(opus.ctranslate2, "Translator", build)
    monkeypatch.setattr(opus.sentencepiece, "SentencePieceProcessor", _FakeProcessor)
    return OpusTranslator(_FakeStore(tmp_path), device), engine, settings


def test_split_keeps_punctuation():
    """Each sentence keeps its end mark."""
    assert split_sentences("もう遅い！逃げろ。早く") == ["もう遅い！", "逃げろ。", "早く"]


def test_split_keeps_repeated_marks_together():
    """A run of end marks ends one sentence."""
    assert split_sentences("何！？本当？") == ["何！？", "本当？"]
    assert split_sentences("え……そう!?") == ["え……", "そう!?"]


def test_split_keeps_closing_brackets_with_their_sentence():
    """A closing bracket or quote after an end mark is not a sentence of its own."""
    text = "「逃げろ！」『本当？』（そう。）(え!)次"
    assert split_sentences(text) == ["「逃げろ！」", "『本当？』", "（そう。）", "(え!)", "次"]


def test_split_on_newlines_and_drops_whitespace():
    """Lines are separate sentences and blank text has none."""
    assert split_sentences(" 設定 \r\n\n　終了。　 ") == ["設定", "終了。"]
    assert split_sentences(" \n　\t") == []


def test_output_matches_input_order_and_length(monkeypatch, tmp_path):
    """All sentences go in one batch and come back joined per block."""
    translator, engine, settings = _translator(monkeypatch, tmp_path)
    result = translator.translate(["一。", "二。三！四", " \n"])
    assert result == ["<一。>", "<二。> <三！> <四>", None]
    ((sentences, options),) = engine.calls
    assert sentences == ["一。", "二。", "三！", "四"]
    assert options == {"beam_size": 2, "max_decoding_length": 256}
    assert settings == {
        "path": str(tmp_path),
        "device": "cpu",
        "compute_type": "int8",
        "intra_threads": 6,
    }


@pytest.mark.parametrize("reply", ["", "  "])
def test_empty_engine_output_becomes_none(monkeypatch, tmp_path, reply):
    """One empty sentence fails its whole block and leaves the others alone."""
    translator, _, _ = _translator(monkeypatch, tmp_path, {"二。": reply})
    assert translator.translate(["一。二。", "三。"]) == [None, "<三。>"]


@pytest.mark.parametrize(("length", "cut_off"), [(255, False), (256, True)])
def test_output_reaching_the_length_limit_becomes_none(monkeypatch, tmp_path, length, cut_off):
    """A cut-off sentence fails its whole block and leaves the others alone."""
    translator, _, _ = _translator(monkeypatch, tmp_path, {"二。": "a" * length})
    first, second = translator.translate(["一。二。", "三。"])
    assert first == (None if cut_off else f"<一。> {'a' * length}")
    assert second == "<三。>"


@pytest.mark.parametrize("texts", [[], ["", " \n "]])
def test_nothing_to_translate_skips_the_engine(monkeypatch, tmp_path, texts):
    """No sentences means no engine call."""
    translator, engine, _ = _translator(monkeypatch, tmp_path)
    assert translator.translate(texts) == [None] * len(texts)
    assert engine.calls == []


def test_unusable_gpu_is_reported_at_load(monkeypatch, tmp_path):
    """A CUDA load failure surfaces as a clear error."""

    def refuse(path, **options):
        """Fail like a machine without CUDA."""
        raise ValueError("no CUDA-capable device")

    monkeypatch.setattr(opus.ctranslate2, "Translator", refuse)
    with pytest.raises(ModelError, match=r"GPU \(ValueError\)") as raised:
        OpusTranslator(_FakeStore(tmp_path), "cuda")
    assert "no CUDA-capable device" not in str(raised.value)
    assert "no CUDA-capable device" in str(raised.value.__cause__)


def test_unusable_gpu_is_reported_on_first_use(monkeypatch, tmp_path):
    """CUDA libraries load lazily, so a failing batch is reported the same way."""
    translator, engine, settings = _translator(monkeypatch, tmp_path, device="cuda")

    def refuse(batch, **options):
        """Fail like a missing CUDA library."""
        raise RuntimeError("Library libcublas.so.12 is not found")

    monkeypatch.setattr(engine, "translate_batch", refuse)
    with pytest.raises(ModelError, match=r"GPU \(RuntimeError\)") as raised:
        translator.translate(["一。"])
    # The message is shown and logged, so it may not repeat what the engine said.
    assert "libcublas" not in str(raised.value)
    assert "libcublas" in str(raised.value.__cause__)
    assert settings["device"] == "cuda"


@pytest.mark.models
def test_opus_translates():
    """The real model translates a simple sentence."""
    translator = OpusTranslator(ModelStore(allow_download=False))
    assert "nice day" in translator.translate(["今日はいい天気ですね。"])[0].lower()


@pytest.mark.models
def test_opus_output_at_the_limit_has_exactly_that_many_pieces(monkeypatch):
    """The real engine reports a cut-off reply by filling the length limit."""
    translator = OpusTranslator(ModelStore(allow_download=False))
    monkeypatch.setattr(opus, "MAX_DECODING_LENGTH", 3)
    assert translator.translate(["今日はいい天気ですね。"]) == [None]
