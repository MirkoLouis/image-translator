"""Pinned sources of every model file the app uses."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    """One downloadable model file and the hash it must have."""

    name: str
    url: str
    sha256: str
    size: int | None = None


def _rapidocr(path: str, sha256: str, size: int | None = None) -> ModelFile:
    """An entry from the RapidOCR v3.10.0 ONNX models."""
    base = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"
    return ModelFile(path.rsplit("/", 1)[-1], f"{base}/{path}", sha256, size)


def _hugging_face(
    repository: str, revision: str, name: str, sha256: str, size: int | None = None
) -> ModelFile:
    """An entry from a Hugging Face repository at a fixed revision."""
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}"
    return ModelFile(name, url, sha256, size)


_BUBBLE = ("ogkalu/comic-text-and-bubble-detector", "16e8a622f91fabc6b5b65c96d32d1183f8843546")
_MANGA = ("mayocream/manga-ocr-onnx", "24b12778d85800835e2ca409236de281b8ab7b9f")
_LFM2 = ("LiquidAI/LFM2-350M-ENJP-MT-GGUF", "889c88c3d3681b4f342ae210a1d2a1369aba0e10")

OCR_DET_V6 = _rapidocr(
    "PP-OCRv6/det/PP-OCRv6_det_small.onnx",
    "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    9929594,
)
OCR_REC_V6 = _rapidocr(
    "PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
    "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    21234383,
)
OCR_REC_V5 = _rapidocr(
    "PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
    "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    16631306,
)
OCR_REC_V4 = _rapidocr(
    "PP-OCRv4/rec/japan_PP-OCRv4_rec_mobile.onnx",
    "e1075a67dba758ecfc7ebc78a10ae61c95ac8fb66a9c86fab5541e33f085cb7a",
    9753335,
)
BUBBLE_LARGE = _hugging_face(
    *_BUBBLE,
    "detector_int8.onnx",
    "b5022ad46416b6fe4f88b0cc082cfd2ff5b1cfc624088c2f19879485493f5913",
    43838857,
)
BUBBLE_SMALL = _hugging_face(
    *_BUBBLE,
    "detector-v4-s_int8.onnx",
    "5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79",
    11120765,
)
MANGA_ENCODER = _hugging_face(
    *_MANGA,
    "encoder_model.onnx",
    "15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f",
    343454249,
)
MANGA_DECODER = _hugging_face(
    *_MANGA,
    "decoder_model.onnx",
    "ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8",
    117480262,
)
MANGA_VOCAB = _hugging_face(
    *_MANGA,
    "vocab.txt",
    "5cb5c5586d98a2f331d9f8828e4586479b0611bfba5d8c3b6dadffc84d6a36a3",
    30216,
)
OPUS_ZIP = ModelFile(
    "opus-2019-12-18.zip",
    "https://object.pouta.csc.fi/OPUS-MT-models/ja-en/opus-2019-12-18.zip",
    "64cba8697989961ff02bda5834b978345f72635b172f03b55eb4b9464004ced9",
    280569863,
)
LFM2_GGUF = _hugging_face(
    *_LFM2,
    "LFM2-350M-ENJP-MT-Q4_K_M.gguf",
    "574ef7980dd20d69b494bce82565db5f25124d404be02052bbca62277d33077b",
    229310240,
)

ALL_FILES = (
    OCR_DET_V6,
    OCR_REC_V6,
    OCR_REC_V5,
    OCR_REC_V4,
    BUBBLE_LARGE,
    BUBBLE_SMALL,
    MANGA_ENCODER,
    MANGA_DECODER,
    MANGA_VOCAB,
    OPUS_ZIP,
    LFM2_GGUF,
)
