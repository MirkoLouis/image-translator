"""Download, verify, convert and locate model files; the app's only network access."""

import argparse
import errno
import fcntl
import hashlib
import io
import json
import logging
import os
import shutil
import ssl
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import cache
from http.client import HTTPException
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

import certifi

from image_translator.model_catalog import (
    ALL_FILES,
    OPUS_ARCHIVE,
    ArchiveMember,
    ModelArchive,
    ModelFile,
)

MAX_DOWNLOAD_BYTES = 512 * 1024**2
TIMEOUT_SECONDS = 60
CHUNK_BYTES = 1024 * 1024
MEGABYTE = 1024 * 1024
PARALLEL_DOWNLOADS = 3
DOWNLOAD_COMMAND = "python -m image_translator.model_store --all"
MANIFEST = "manifest.json"
BOUNDED_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
TOKENIZERS = ("source.spm", "target.spm")

ProgressCallback = Callable[[str, int, int], None]

# Not log.get_logger: log.py imports ModelError from here. The name is already
# under the package logger.
_logger = logging.getLogger(__name__)


class ModelError(Exception):
    """A model is unavailable; the message is safe to show to the user."""


class ModelStore:
    """Model files on disk, each checked against its hash before use."""

    def __init__(
        self,
        root: Path | None = None,
        allow_download: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        """Use the given directory, or the user's model directory."""
        self.root = Path(root if root is not None else _default_root()).resolve()
        self.allow_download = allow_download
        # Reports the downloads of callers that pass no callback of their own.
        self.on_progress = on_progress
        self._reported_present: set[str] = set()

    def ensure(self, file: ModelFile, on_progress: ProgressCallback | None = None) -> Path:
        """Return the path of a verified file, downloading it if allowed."""
        path = self.root / _stored_name(file)
        what = f"Model file {file.name}"
        with _disk_errors(path):
            if _matches(path, file.sha256):
                self._log_present(what)
                return path
            self._require_download(file.name, what, path)
            with self._lock(path.name):
                # Another process may have finished it while this one waited.
                if _matches(path, file.sha256):
                    self._log_present(what)
                    return path
                _warn_if_damaged(what, path)
                _download(file, path, on_progress or self.on_progress)
        return path

    def ensure_opus(self, on_progress: ProgressCallback | None = None) -> Path:
        """Return the directory of the verified CTranslate2 OPUS-MT model."""
        directory = self.root / f"opus-ja-en-{OPUS_ARCHIVE.sha256[:16]}"
        what = "Converted translation model"
        with _disk_errors(directory):
            if _is_converted(directory):
                self._log_present(what)
                return directory
            self._require_download("The translation model", what, directory)
            with self._lock(directory.name):
                if _is_converted(directory):
                    self._log_present(what)
                    return directory
                _warn_if_damaged(what, directory)
                _build_opus(directory, on_progress or self.on_progress)
        return directory

    def _require_download(self, name: str, what: str, path: Path) -> None:
        """Refuse to go on when this store may not fetch anything."""
        if self.allow_download:
            return
        _warn_if_damaged(what, path)
        raise ModelError(f"{name} is missing or damaged. Run: {DOWNLOAD_COMMAND}")

    def _log_present(self, what: str) -> None:
        """Note a usable model the first time only, so that switching models stays quiet."""
        if what in self._reported_present:
            return
        self._reported_present.add(what)
        _logger.debug("%s is already present.", what)

    @contextmanager
    def _lock(self, name: str) -> Iterator[None]:
        """Hold an exclusive lock on one model across processes and threads."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / f"{name}.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def _default_root() -> Path:
    """The model directory chosen by the environment."""
    override = os.environ.get("IMAGE_TRANSLATOR_MODEL_DIR")
    if override:
        return Path(override)
    data_home = Path(os.environ.get("XDG_DATA_HOME", ""))
    # The XDG specification says to ignore relative values.
    if not data_home.is_absolute():
        data_home = Path.home() / ".local" / "share"
    return data_home / "image-translator" / "models"


@contextmanager
def _disk_errors(path: Path) -> Iterator[None]:
    """Report filesystem failures as ModelError."""
    try:
        yield
    except OSError as error:
        raise ModelError(
            f"Could not read or write {path} ({error.strerror or error}). "
            "Check the folder's permissions and the free disk space."
        ) from error


def _warn_if_damaged(what: str, path: Path) -> None:
    """Warn about a model that is on disk but did not match its hashes."""
    if path.exists():
        _logger.warning("%s failed verification.", what)


def _log_reason(error: Exception) -> str:
    """Why something failed, without messages from outside the app, which may hold paths."""
    cause = error.__cause__ if isinstance(error, ModelError) else error
    if cause is None:
        return str(error)
    status = getattr(cause, "code", None)
    return f"{type(cause).__name__} {status}" if status else type(cause).__name__


def _stored_name(file: ModelFile) -> str:
    """A file name unique to these contents that keeps the extension."""
    if file.name in ("", ".", "..") or Path(file.name).name != file.name:
        raise ModelError(f"Invalid model file name: {file.name!r}. Reinstall the app.")
    return f"{file.sha256[:16]}-{file.name}"


def _file_sha256(path: Path) -> str:
    """SHA-256 of a file's current contents."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@cache
def _cached_sha256(path: Path, size: int, modified_ns: int) -> str:
    """SHA-256 of a file, computed again only when its size or time changes."""
    return _file_sha256(path)


def _matches(path: Path, sha256: str) -> bool:
    """Whether a regular file exists with the expected contents."""
    if not path.is_file():
        return False
    status = path.stat()
    return _cached_sha256(path, status.st_size, status.st_mtime_ns) == sha256


def _is_allowed_url(url: str) -> bool:
    """Accept https, and plain http only to the loopback address used by tests."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and parts.hostname == "127.0.0.1"


def _is_allowed_redirect(source: str, target: str) -> bool:
    """Apply the URL rule to a redirect and never downgrade from https."""
    if urlsplit(source).scheme == "https" and urlsplit(target).scheme != "https":
        return False
    return _is_allowed_url(target)


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """Follow only redirects that pass the URL rule."""

    def redirect_request(self, request, response, code, message, headers, new_url):
        """Refuse an unsafe target before it is contacted."""
        if not _is_allowed_redirect(request.full_url, new_url):
            raise ModelError("The download server redirected to an address that is not https.")
        return super().redirect_request(request, response, code, message, headers, new_url)


def _tls_context() -> ssl.SSLContext:
    """Verify servers against the system's certificates and the bundled ones."""
    # A packaged Python may look for the system's in a place this distribution does not use.
    # They are kept because company proxies add their own there.
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    return context


def _open(url: str):
    """Open a checked URL with a socket timeout."""
    if not _is_allowed_url(url):
        # A query string can carry a token, and this message reaches the log.
        shown = url.partition("?")[0]
        raise ModelError(f"Refusing to download from {shown}: only https addresses are allowed.")
    handlers = [_CheckedRedirects(), urllib.request.HTTPSHandler(context=_tls_context())]
    # A proxy from the environment must not receive loopback requests.
    if urlsplit(url).scheme == "http":
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(url, timeout=TIMEOUT_SECONDS)


def _receive(file: ModelFile | ModelArchive) -> Iterator[tuple[bytes, int]]:
    """Yield the response in chunks, each with the total size or 0 if unknown."""
    limit = file.size or MAX_DOWNLOAD_BYTES
    too_large = f"{file.name} is larger than expected. Try again later or update the app."
    try:
        with _open(file.url) as response:
            announced = int(response.headers.get("Content-Length") or 0)
            if announced > limit:
                raise ModelError(too_large)
            received = 0
            while chunk := response.read(CHUNK_BYTES):
                received += len(chunk)
                if received > limit:
                    raise ModelError(too_large)
                yield chunk, file.size or announced
    except (OSError, HTTPException, ValueError) as error:
        raise ModelError(
            f"Could not download {file.name} ({error}). "
            "Check your internet connection and try again."
        ) from error
    if received < (file.size or announced):
        raise ModelError(f"The download of {file.name} was interrupted. Try again.")


def _download(
    file: ModelFile | ModelArchive, path: Path, on_progress: ProgressCallback | None
) -> None:
    """Fetch and verify a model file or archive and log how it went."""
    size = f" ({file.size / MEGABYTE:.1f} MB)" if file.size else ""
    _logger.info("Downloading %s%s.", file.name, size)
    start = time.monotonic()
    try:
        if isinstance(file, ModelArchive):
            _fetch_archive(file, path, on_progress)
        else:
            _fetch(file, path, on_progress)
    except (ModelError, OSError) as error:
        _logger.warning("Download of %s failed: %s", file.name, _log_reason(error))
        raise
    _logger.info(
        "Downloaded %s: %.1f MB in %.1f s.",
        file.name,
        path.stat().st_size / MEGABYTE,
        time.monotonic() - start,
    )


def _fetch(file: ModelFile, path: Path, on_progress: ProgressCallback | None) -> None:
    """Fetch into a temporary file and move it into place only if the hash matches."""
    # Partial files of killed processes; the caller's lock means none is in use.
    for stale in path.parent.glob(f"{path.name}.*.part"):
        stale.unlink(missing_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".part"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as output:
            sha256 = _save(file, output, on_progress)
        if sha256 != file.sha256:
            raise _failed_verification(file)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _fetch_archive(archive: ModelArchive, path: Path, on_progress: ProgressCallback | None) -> None:
    """Fetch an archive and unpack its verified members next to it, into "source"."""
    with path.open("wb") as output:
        _save(archive, output, on_progress)
    try:
        _extract_members(archive, path, path.with_name("source"))
    except OSError as error:
        # A damaged offset makes zipfile seek to a negative position.
        if error.errno != errno.EINVAL:
            raise
        raise _failed_verification(archive) from error
    # A damaged zip can raise many other types, which zipfile does not document.
    except Exception as error:
        raise _failed_verification(archive) from error


def _save(
    file: ModelFile | ModelArchive, output: IO[bytes], on_progress: ProgressCallback | None
) -> str:
    """Write the response to disk and return its SHA-256."""
    digest = hashlib.sha256()
    done = 0
    for chunk, total in _receive(file):
        output.write(chunk)
        digest.update(chunk)
        done += len(chunk)
        if on_progress:
            on_progress(file.name, done, total)
    output.flush()
    os.fsync(output.fileno())
    return digest.hexdigest()


def _failed_verification(file: ModelFile | ModelArchive) -> ModelError:
    """The error for a download that is not what the catalog expects."""
    return ModelError(
        f"{file.name} failed verification and was discarded. "
        "Try again; if it keeps failing, update the app."
    )


def _is_converted(directory: Path) -> bool:
    """Whether the directory holds exactly the files its manifest vouches for."""
    try:
        manifest = json.loads((directory / MANIFEST).read_bytes())
        files = manifest["files"]
        if manifest["source_sha256"] != OPUS_ARCHIVE.sha256:
            return False
        if not {"model.bin", "config.json", *TOKENIZERS} <= files.keys():
            return False
        if {entry.name for entry in directory.iterdir()} != {MANIFEST, *files}:
            return False
        return all(_matches(directory / name, sha256) for name, sha256 in files.items())
    # Missing, half-written or wrongly shaped manifests all mean "rebuild".
    except OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError:
        return False


class _BoundedReader(io.BufferedReader):
    """A file that refuses large reads, as zipfile loads a zip's whole directory in one."""

    def read(self, size: int | None = -1, /) -> bytes:
        """Read like a normal file, but never more than CHUNK_BYTES."""
        if size is None or not 0 <= size <= CHUNK_BYTES:
            raise zipfile.BadZipFile("The zip needs too large a read")
        return super().read(size)


def _extract_members(archive: ModelArchive, path: Path, destination: Path) -> None:
    """Write only the expected members, under names chosen here, and verify each."""
    destination.mkdir()
    with _BoundedReader(path.open("rb", buffering=0)) as file, zipfile.ZipFile(file) as opened:
        for member in archive.members:
            # zipfile limits how much it unpacks at once only for these.
            if opened.getinfo(member.name).compress_type not in BOUNDED_COMPRESSION:
                raise zipfile.BadZipFile(f"{member.name} has an unexpected compression")
            target = destination / member.name
            with opened.open(member.name) as source, target.open("wb") as output:
                _copy_verified(source, member, output)


def _copy_verified(source: IO[bytes], member: ArchiveMember, output: IO[bytes]) -> None:
    """Copy a member, stopping before it can grow beyond its expected size."""
    digest = hashlib.sha256()
    remaining = member.size
    while chunk := source.read(CHUNK_BYTES):
        remaining -= len(chunk)
        if remaining < 0:
            break
        output.write(chunk)
        digest.update(chunk)
    if remaining or digest.hexdigest() != member.sha256:
        raise zipfile.BadZipFile(f"{member.name} is not the expected file")


def _convert(source: Path, output: Path) -> None:
    """Convert the OPUS-MT model to an int8 CTranslate2 model."""
    # Imported here because only the first run needs the converter.
    from ctranslate2.converters import OpusMTConverter

    OpusMTConverter(str(source)).convert(str(output), quantization="int8")


def _write_manifest(model: Path) -> None:
    """Record the hash of every converted file."""
    files = {path.name: _file_sha256(path) for path in sorted(model.iterdir())}
    manifest = {"source_sha256": OPUS_ARCHIVE.sha256, "files": files}
    (model / MANIFEST).write_text(json.dumps(manifest, indent=4), encoding="utf-8")


def _build_opus(directory: Path, on_progress: ProgressCallback | None) -> None:
    """Download and convert in a temporary directory, then rename the result into place."""
    pattern = f"{directory.name}.*.tmp"
    for stale in directory.parent.glob(pattern):
        shutil.rmtree(stale, ignore_errors=True)
    with tempfile.TemporaryDirectory(
        dir=directory.parent, prefix=f"{directory.name}.", suffix=".tmp"
    ) as work_name:
        work = Path(work_name)
        archive, source, model = work / "archive.zip", work / "source", work / "model"
        _download(OPUS_ARCHIVE, archive, on_progress)
        # Frees its space for the conversion; the converted model needs no archive.
        archive.unlink()
        _logger.info("Converting the translation model.")
        start = time.monotonic()
        try:
            _convert(source, model)
            for name in TOKENIZERS:
                shutil.copyfile(source / name, model / name)
            _write_manifest(model)
        # The converter raises many unrelated types.
        except Exception as error:
            _logger.warning(
                "Converting the translation model failed after %.1f s: %s",
                time.monotonic() - start,
                type(error).__name__,
            )
            raise ModelError(
                f"Could not convert the translation model ({type(error).__name__}). "
                "Check the free disk space and try again."
            ) from error
        if directory.exists():
            os.replace(directory, work / "replaced")
        os.replace(model, directory)
    _logger.info("Converted the translation model in %.1f s.", time.monotonic() - start)


def _print_progress() -> ProgressCallback:
    """A callback that prints one line for every tenth of a download."""
    reported = -1

    def report(name: str, done: int, total: int) -> None:
        """Print when another tenth has arrived."""
        nonlocal reported
        tenth = done * 10 // total if total else done // (100 * CHUNK_BYTES)
        if tenth == reported:
            return
        reported = tenth
        print(f"{name}: {done:,} of {total:,} bytes", flush=True)

    return report


def _download_all(store: ModelStore) -> int:
    """Fetch and verify every catalog entry, then convert; return the failure count."""
    failures = 0
    with ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as pool:
        pending = {pool.submit(store.ensure, file, _print_progress()): file for file in ALL_FILES}
        for future in as_completed(pending):
            file = pending[future]
            try:
                path = future.result()
            except ModelError as error:
                failures += 1
                print(f"FAILED {file.name} from {file.url}: {error}", file=sys.stderr, flush=True)
                continue
            print(f"verified {file.name}: {path.stat().st_size} bytes at {path}", flush=True)
    try:
        print(f"converted model ready at {store.ensure_opus(_print_progress())}", flush=True)
    except ModelError as error:
        failures += 1
        print(f"FAILED converted translation model: {error}", file=sys.stderr, flush=True)
    return failures


def main(arguments: list[str] | None = None) -> int:
    """Command line entry point; return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m image_translator.model_store",
        description="Download and verify the app's models.",
    )
    parser.add_argument("--all", action="store_true", required=True, help="fetch every model")
    parser.parse_args(arguments)
    return 1 if _download_all(ModelStore()) else 0


if __name__ == "__main__":
    sys.exit(main())
