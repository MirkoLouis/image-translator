"""Pinned sources of every model file the app uses."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    """One downloadable model file and the hash it must have."""

    name: str
    url: str
    sha256: str
    size: int | None = None


@dataclass(frozen=True)
class ArchiveMember:
    """One file the app takes from an archive, and the hash and size it must have."""

    name: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelArchive:
    """A downloadable zip whose needed members are pinned, but not the archive itself."""

    name: str
    url: str
    members: tuple[ArchiveMember, ...]
    # Unknown, as the publisher may change the other files in it.
    size: None = None

    @property
    def sha256(self) -> str:
        """A hash of the pinned members, which identifies the model in any version of the zip."""
        listing = "".join(f"{member.sha256}  {member.name}\n" for member in self.members)
        return hashlib.sha256(listing.encode()).hexdigest()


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
# The university replaced this archive in 2026 to change its readme and license, so only the files
# that the converter reads are pinned.
OPUS_ARCHIVE = ModelArchive(
    "opus-2019-12-18.zip",
    "https://object.pouta.csc.fi/OPUS-MT-models/ja-en/opus-2019-12-18.zip",
    (
        ArchiveMember(
            "decoder.yml",
            "29ddfbbf6e9e97f160da3dfb0854d32069af9cddca00cf45eaffd2c44c6a619d",
            265,
        ),
        ArchiveMember(
            "source.spm",
            "d0b5c3b10b5959f056ff2c86e2f2356129242ff1fc72d3a4a34d6a8c0eee4e57",
            781853,
        ),
        ArchiveMember(
            "target.spm",
            "35d89c704e270d441fade716a3931d49c43179400682edcca7f180694982a2f6",
            801883,
        ),
        ArchiveMember(
            "opus.spm32k-spm32k.vocab.yml",
            "c14f2c3771c497c3721adac387e3fe8c4e6c36fcce4ad886e2a7035e04531533",
            995463,
        ),
        ArchiveMember(
            "opus.spm32k-spm32k.transformer-align.model1.npz.best-perplexity.npz",
            "f414b7607db0e57034809016a1a4fd3c22f880c893e30bf9eff708471c48a372",
            301194505,
        ),
    ),
)
LFM2_GGUF = _hugging_face(
    *_LFM2,
    "LFM2-350M-ENJP-MT-Q4_K_M.gguf",
    "574ef7980dd20d69b494bce82565db5f25124d404be02052bbca62277d33077b",
    229310240,
)

# Everything that is stored as downloaded, so without OPUS_ARCHIVE.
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
    LFM2_GGUF,
)
