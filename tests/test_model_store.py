"""Tests for the verified model store, against a local HTTP server."""

import hashlib
import json
import logging
import multiprocessing
import os
import re
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import pytest

from image_translator import model_catalog, model_store
from image_translator.model_catalog import ArchiveMember, ModelArchive, ModelFile
from image_translator.model_store import ModelError, ModelStore

PAYLOAD = bytes(range(256)) * 4096
COMMAND = "python -m image_translator.model_store --all"


class FakeServer(ThreadingHTTPServer):
    """A loopback server with scripted responses that counts requests."""

    daemon_threads = True

    def __init__(self) -> None:
        """Listen on a free loopback port."""
        super().__init__(("127.0.0.1", 0), FakeHandler)
        self.hits = 0
        self.delay = 0.0
        self.routes: dict[str, dict] = {}

    def serve(self, path: str, body: bytes = PAYLOAD, **options) -> str:
        """Register a response and return its URL."""
        self.routes[path] = {"body": body, **options}
        return f"http://127.0.0.1:{self.server_address[1]}{path}"

    def handle_error(self, request, client_address) -> None:
        """Ignore clients that hang up early, as refused downloads do."""


class FakeHandler(BaseHTTPRequestHandler):
    """Answer a GET with the scripted response."""

    def do_GET(self) -> None:
        """Send the registered body, possibly truncated, unsized or redirected."""
        self.server.hits += 1
        route = self.server.routes[self.path]
        time.sleep(self.server.delay)
        if "redirect" in route:
            self.send_response(302)
            self.send_header("Location", route["redirect"])
            self.end_headers()
            return
        body = route["body"]
        self.send_response(200)
        if route.get("sized", True):
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if route.get("truncate") else body)

    def log_message(self, *arguments) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def server() -> Iterator[FakeServer]:
    """A running fake server."""
    fake = FakeServer()
    thread = threading.Thread(target=fake.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield fake
    fake.shutdown()
    fake.server_close()


@pytest.fixture
def store(tmp_path: Path) -> ModelStore:
    """A store rooted in the test directory."""
    return ModelStore(tmp_path / "models")


def digest(data: bytes) -> str:
    """The SHA-256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


def model(url: str, data: bytes = PAYLOAD, name: str = "model.onnx", **options) -> ModelFile:
    """A catalog entry expecting the given bytes."""
    return ModelFile(name=name, url=url, sha256=digest(data), **options)


def leftovers(store: ModelStore) -> list[Path]:
    """Everything in the store except lock files."""
    return [path for path in store.root.iterdir() if path.suffix != ".lock"]


def test_download_is_verified_and_reused(store: ModelStore, server: FakeServer) -> None:
    """A second ensure() returns the same verified file without a request."""
    file = model(server.serve("/model.onnx"), size=len(PAYLOAD))
    first = store.ensure(file)
    assert first.read_bytes() == PAYLOAD and server.hits == 1
    assert store.ensure(file) == first and server.hits == 1
    assert first.suffix == ".onnx" and first.parent == store.root
    assert leftovers(store) == [first]


def test_same_name_with_different_hashes_do_not_collide(
    store: ModelStore, server: FakeServer
) -> None:
    """Two revisions of one file name are stored separately."""
    old = store.ensure(model(server.serve("/old", b"old"), b"old"))
    new = store.ensure(model(server.serve("/new", b"new"), b"new"))
    assert old != new
    assert (old.read_bytes(), new.read_bytes()) == (b"old", b"new")


def test_progress_reports_name_done_and_total(store: ModelStore, server: FakeServer) -> None:
    """The callback ends at the full size."""
    calls = []
    store.ensure(model(server.serve("/model.onnx")), lambda *call: calls.append(call))
    assert calls[-1] == ("model.onnx", len(PAYLOAD), len(PAYLOAD))
    assert [done for _, done, _ in calls] == sorted(done for _, done, _ in calls)


def test_wrong_hash_is_never_kept(store: ModelStore, server: FakeServer) -> None:
    """A file that does not match its hash raises and leaves nothing behind."""
    with pytest.raises(ModelError, match="model.onnx"):
        store.ensure(model(server.serve("/model.onnx"), b"something else"))
    assert leftovers(store) == []


@pytest.mark.parametrize("size", [None, len(PAYLOAD)])
def test_interrupted_download_is_never_kept(
    store: ModelStore, server: FakeServer, size: int | None
) -> None:
    """A connection closed halfway raises and leaves nothing behind."""
    file = model(server.serve("/model.onnx", truncate=True), size=size)
    with pytest.raises(ModelError, match="interrupted"):
        store.ensure(file)
    assert leftovers(store) == []


def test_damaged_cached_file_is_downloaded_again(store: ModelStore, server: FakeServer) -> None:
    """Changed cached content is replaced."""
    file = model(server.serve("/model.onnx"))
    path = store.ensure(file)
    path.write_bytes(b"damaged")
    assert store.ensure(file).read_bytes() == PAYLOAD and server.hits == 2


def test_same_size_damage_is_noticed_after_hashing(store: ModelStore, server: FakeServer) -> None:
    """A cached hash is dropped when the file's modification time changes."""
    file = model(server.serve("/model.onnx"))
    path = store.ensure(file)
    store.ensure(file)
    before = path.stat().st_mtime_ns
    path.write_bytes(bytes(len(PAYLOAD)))
    os.utime(path, ns=(before + 1_000_000_000, before + 1_000_000_000))
    assert store.ensure(file).read_bytes() == PAYLOAD and server.hits == 2


def test_unchanged_file_is_hashed_once(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated ensure() calls do not read the file again."""
    file = model(server.serve("/model.onnx"))
    store.ensure(file)
    store.ensure(file)
    monkeypatch.setattr(hashlib, "file_digest", lambda *arguments: pytest.fail("hashed again"))
    store.ensure(file)


def test_stale_partial_download_is_removed(store: ModelStore, server: FakeServer) -> None:
    """A partial file left by a killed process is cleaned up."""
    file = model(server.serve("/model.onnx"))
    store.root.mkdir()
    (store.root / f"{file.sha256[:16]}-model.onnx.dead.part").write_bytes(b"half")
    path = store.ensure(file)
    assert leftovers(store) == [path]


@pytest.mark.parametrize("sized", [True, False])
@pytest.mark.parametrize("limit", ["known size", "default cap"])
def test_oversized_download_is_refused(
    store: ModelStore,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    sized: bool,
    limit: str,
) -> None:
    """A response larger than allowed is aborted and discarded."""
    monkeypatch.setattr(model_store, "MAX_DOWNLOAD_BYTES", 100)
    size = 100 if limit == "known size" else None
    file = model(server.serve("/model.onnx", sized=sized), size=size)
    with pytest.raises(ModelError, match="larger"):
        store.ensure(file)
    assert leftovers(store) == []


def test_stalled_server_times_out(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A silent server raises ModelError instead of hanging."""
    monkeypatch.setattr(model_store, "TIMEOUT_SECONDS", 0.2)
    server.delay = 1.0
    with pytest.raises(ModelError):
        store.ensure(model(server.serve("/model.onnx")))


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/model.onnx",
        "http://localhost/model.onnx",
        "http://127.0.0.1@example.com/model.onnx",
        "ftp://127.0.0.1/model.onnx",
        "file:///etc/hostname",
    ],
)
def test_unsafe_url_is_refused(store: ModelStore, url: str) -> None:
    """Only https, and http to 127.0.0.1, are fetched."""
    with pytest.raises(ModelError, match="https"):
        store.ensure(model(url))
    assert leftovers(store) == []


def test_downloads_trust_the_bundled_certificates(monkeypatch: pytest.MonkeyPatch) -> None:
    """A packaged Python may look for the system's certificates in the wrong place."""
    monkeypatch.setenv("SSL_CERT_FILE", "/absent/cert.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/absent/certs")
    handlers = []

    def refuse(*given):
        """Keep the handlers and stop before the network."""
        handlers.extend(given)
        raise OSError

    monkeypatch.setattr(urllib.request, "build_opener", refuse)
    with pytest.raises(OSError):
        model_store._open("https://example.com/model.onnx")
    (https,) = [item for item in handlers if isinstance(item, urllib.request.HTTPSHandler)]
    assert https._context.cert_store_stats()["x509_ca"] > 100
    assert https._context.check_hostname and https._context.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize("target", ["file:///etc/hostname", "http://example.com/model.onnx"])
def test_unsafe_redirect_is_refused(store: ModelStore, server: FakeServer, target: str) -> None:
    """A redirect is held to the same URL rule."""
    with pytest.raises(ModelError):
        store.ensure(model(server.serve("/model.onnx", redirect=target)))
    assert leftovers(store) == []


def test_https_is_never_redirected_to_http() -> None:
    """An https download cannot be downgraded, even to loopback."""
    assert not model_store._is_allowed_redirect("https://host/a", "http://127.0.0.1/a")
    assert model_store._is_allowed_redirect("https://host/a", "https://cdn/a")


@pytest.mark.parametrize("name", ["../escape.onnx", "a/b.onnx", "..", ""])
def test_file_name_cannot_leave_the_store(store: ModelStore, name: str) -> None:
    """A name with path parts is rejected."""
    with pytest.raises(ModelError):
        store.ensure(model("https://host/x", name=name))


def ensure_in_child(root: Path, file: ModelFile, barrier, results) -> None:
    """Ensure one file from a child process and report what it read."""
    barrier.wait(timeout=30)
    results.put(ModelStore(root).ensure(file).read_bytes())


def test_two_processes_ensure_the_same_file(store: ModelStore, server: FakeServer) -> None:
    """Both processes succeed and the file is downloaded once."""
    server.delay = 0.5
    file = model(server.serve("/model.onnx"))
    context = multiprocessing.get_context("spawn")
    barrier, results = context.Barrier(2), context.Queue()
    children = [
        context.Process(target=ensure_in_child, args=(store.root, file, barrier, results))
        for _ in range(2)
    ]
    try:
        for child in children:
            child.start()
        received = [results.get(timeout=60) for _ in children]
        for child in children:
            child.join(timeout=30)
        assert [child.exitcode for child in children] == [0, 0]
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
    assert received == [PAYLOAD, PAYLOAD] and server.hits == 1
    assert len(leftovers(store)) == 1


def test_unwritable_directory_raises_model_error(tmp_path: Path, server: FakeServer) -> None:
    """A read-only store reports a ModelError."""
    root = tmp_path / "read-only"
    root.mkdir(mode=0o500)
    try:
        with pytest.raises(ModelError, match="read-only"):
            ModelStore(root).ensure(model(server.serve("/model.onnx")))
    finally:
        root.chmod(0o700)


def test_root_that_is_a_file_raises_model_error(tmp_path: Path, server: FakeServer) -> None:
    """A store path that cannot become a directory reports a ModelError."""
    (tmp_path / "file").write_bytes(b"")
    with pytest.raises(ModelError):
        ModelStore(tmp_path / "file").ensure(model(server.serve("/model.onnx")))


def test_offline_store_never_downloads(tmp_path: Path, server: FakeServer) -> None:
    """A missing file names the download command and causes no request."""
    offline = ModelStore(tmp_path / "models", allow_download=False)
    with pytest.raises(ModelError, match=COMMAND):
        offline.ensure(model(server.serve("/model.onnx")))
    assert server.hits == 0 and not offline.root.exists()


def test_offline_store_uses_valid_files_only(store: ModelStore, server: FakeServer) -> None:
    """A valid file is returned; a damaged one raises without a request."""
    file = model(server.serve("/model.onnx"))
    path = store.ensure(file)
    offline = ModelStore(store.root, allow_download=False)
    assert offline.ensure(file) == path
    path.write_bytes(b"damaged")
    with pytest.raises(ModelError, match=COMMAND):
        offline.ensure(file)
    assert server.hits == 1


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"IMAGE_TRANSLATOR_MODEL_DIR": "override", "XDG_DATA_HOME": "xdg"}, "override"),
        ({"XDG_DATA_HOME": "xdg"}, "xdg/image-translator/models"),
        ({}, "home/.local/share/image-translator/models"),
    ],
)
def test_default_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: dict, expected: str
) -> None:
    """The environment decides where models live."""
    monkeypatch.delenv("IMAGE_TRANSLATOR_MODEL_DIR", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name, value in environment.items():
        monkeypatch.setenv(name, str(tmp_path / value))
    assert ModelStore().root == tmp_path / expected


OPUS_NAMES = tuple(member.name for member in model_catalog.OPUS_ARCHIVE.members)


def opus_zip(compression: int = zipfile.ZIP_DEFLATED, **changes: bytes | None) -> bytes:
    """A zip holding the expected OPUS members; changes replace, add or (None) leave out."""
    contents = {name: name.encode() for name in OPUS_NAMES} | changes
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, content in contents.items():
            if content is not None:
                archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def conversions(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the CTranslate2 converter; record the files each conversion saw."""
    seen: list[list[str]] = []

    def convert(source: Path, output: Path) -> None:
        """Write a stand-in converted model."""
        seen.append(sorted(path.name for path in source.iterdir()))
        output.mkdir()
        for name in ("model.bin", "config.json", "shared_vocabulary.json"):
            (output / name).write_text(f"converted {name}")

    monkeypatch.setattr(model_store, "_convert", convert)
    return seen


def serve_opus(server: FakeServer, monkeypatch: pytest.MonkeyPatch, data: bytes) -> None:
    """Point the store's OPUS entry at the fake server; its members hold their own names."""
    members = tuple(
        ArchiveMember(name, hashlib.sha256(name.encode()).hexdigest(), len(name))
        for name in OPUS_NAMES
    )
    archive = ModelArchive("opus.zip", server.serve("/opus.zip", data), members)
    monkeypatch.setattr(model_store, "OPUS_ARCHIVE", archive)


def test_zip_extraction_ignores_unexpected_members(
    tmp_path: Path,
    store: ModelStore,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    conversions: list,
) -> None:
    """Only the named members are extracted; "../evil" is never written."""
    serve_opus(
        server, monkeypatch, opus_zip(**{"../evil": b"x", "../../evil": b"x", "extra": b"x"})
    )
    directory = store.ensure_opus()
    assert conversions == [sorted(OPUS_NAMES)]
    assert list(tmp_path.rglob("evil")) == [] and list(tmp_path.rglob("extra")) == []
    assert {path.name for path in directory.iterdir()} == {
        "model.bin",
        "config.json",
        "shared_vocabulary.json",
        "source.spm",
        "target.spm",
        "manifest.json",
    }
    assert (directory / "source.spm").read_text() == "source.spm"
    assert len([path for path in leftovers(store) if path.is_dir()]) == 1


def test_converted_model_is_reused_without_the_zip(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """The zip is not kept, and an offline store loads the converted model without it."""
    serve_opus(server, monkeypatch, opus_zip())
    directory = store.ensure_opus()
    assert store.ensure_opus() == directory and len(conversions) == 1
    assert list(store.root.rglob("*.zip")) == []
    assert ModelStore(store.root, allow_download=False).ensure_opus() == directory
    assert server.hits == 1


def rewrite_manifest(directory: Path, change) -> None:
    """Apply a change to the parsed manifest and save it."""
    manifest = json.loads((directory / "manifest.json").read_text())
    change(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest))


DAMAGE = {
    "changed model": lambda d: (d / "model.bin").write_text("damaged"),
    "missing model": lambda d: (d / "model.bin").unlink(),
    "unexpected file": lambda d: (d / "vmap.txt").write_text("x"),
    "missing manifest": lambda d: (d / "manifest.json").unlink(),
    "empty manifest": lambda d: (d / "manifest.json").write_text(""),
    "half-written manifest": lambda d: (d / "manifest.json").write_text('{"files": {"model'),
    "binary manifest": lambda d: (d / "manifest.json").write_bytes(b"\xff\xfe\x00"),
    "manifest is a list": lambda d: (d / "manifest.json").write_text("[]"),
    "files is a list": lambda d: rewrite_manifest(d, lambda m: m.update(files=[])),
    "no files listed": lambda d: rewrite_manifest(d, lambda m: m.update(files={})),
    "other source": lambda d: rewrite_manifest(d, lambda m: m.update(source_sha256="0")),
    "path in manifest": lambda d: rewrite_manifest(d, lambda m: m["files"].update({"../x": "0"})),
}


@pytest.mark.parametrize("damage", DAMAGE.values(), ids=DAMAGE.keys())
def test_damaged_converted_model_is_rebuilt(
    store: ModelStore,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    conversions: list,
    damage,
) -> None:
    """Any damage is refused offline and rebuilt otherwise."""
    serve_opus(server, monkeypatch, opus_zip())
    directory = store.ensure_opus()
    damage(directory)
    with pytest.raises(ModelError, match=COMMAND):
        ModelStore(store.root, allow_download=False).ensure_opus()
    assert store.ensure_opus() == directory and len(conversions) == 2
    assert (directory / "model.bin").read_text() == "converted model.bin"
    assert ModelStore(store.root, allow_download=False).ensure_opus() == directory


def test_failed_conversion_leaves_no_model(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A converter error becomes a ModelError and nothing is left to load."""

    def fail(source: Path, output: Path) -> None:
        """Stop partway through a conversion."""
        output.mkdir()
        raise RuntimeError("converter broke")

    monkeypatch.setattr(model_store, "_convert", fail)
    serve_opus(server, monkeypatch, opus_zip())
    with pytest.raises(ModelError, match=r"convert.*\(RuntimeError\)") as raised:
        store.ensure_opus()
    assert "converter broke" not in str(raised.value)
    assert "converter broke" in str(raised.value.__cause__)
    assert [path for path in leftovers(store) if path.is_dir()] == []


def test_republished_archive_with_the_same_model_is_accepted(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """A new readme in the archive neither blocks the download nor replaces the model."""
    serve_opus(server, monkeypatch, opus_zip(**{"README.md": b"old"}))
    directory = store.ensure_opus()
    serve_opus(server, monkeypatch, opus_zip(**{"README.md": b"new", "LICENSE": b"new"}))
    assert store.ensure_opus() == directory and server.hits == 1
    other = ModelStore(store.root.parent / "other")
    assert other.ensure_opus().name == directory.name and len(conversions) == 2


BAD_ARCHIVES = {
    "changed member": opus_zip(**{"source.spm": b"SOURCE.spm"}),
    "shorter member": opus_zip(**{"source.spm": b"source"}),
    "missing member": opus_zip(**{"source.spm": None}),
    "web page": b"<html>Please log in</html>",
    "empty": b"",
    "half a zip": opus_zip()[:200],
    "damaged directory": opus_zip().replace(b"PK\x01\x02", b"PK\x01\x03"),
    "LZMA": opus_zip(zipfile.ZIP_LZMA),
    "bzip2": opus_zip(zipfile.ZIP_BZIP2),
}


@pytest.mark.parametrize("data", BAD_ARCHIVES.values(), ids=BAD_ARCHIVES.keys())
def test_archive_without_the_expected_model_is_discarded(
    store: ModelStore,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    conversions: list,
    logged,
    data: bytes,
) -> None:
    """Nothing unverified reaches the converter or stays on disk, and a retry works."""
    serve_opus(server, monkeypatch, data)
    with pytest.raises(ModelError, match=r"opus\.zip failed verification"):
        store.ensure_opus()
    assert conversions == [] and leftovers(store) == []
    assert records(logged)[-1][1].startswith("Download of opus.zip failed: ")
    assert_private(logged, store)
    serve_opus(server, monkeypatch, opus_zip())
    assert store.ensure_opus().is_dir()


def test_huge_zip_directory_is_refused_before_it_is_loaded(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """Countless tiny entries cannot fill the memory, although the needed files are valid."""
    entries = {f"{number:05}{'x' * 200}": b"" for number in range(5000)}
    data = opus_zip(**entries)
    parsed = []
    original = zipfile.ZipInfo.__init__

    def count(self, *arguments, **options) -> None:
        """Count the entries that are turned into objects."""
        parsed.append(1)
        original(self, *arguments, **options)

    monkeypatch.setattr(zipfile.ZipInfo, "__init__", count)
    serve_opus(server, monkeypatch, data)
    with pytest.raises(ModelError, match="failed verification"):
        store.ensure_opus()
    assert parsed == [] and conversions == [] and leftovers(store) == []


def test_archive_download_has_a_limit(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """An archive of unknown size cannot fill the disk."""
    monkeypatch.setattr(model_store, "MAX_DOWNLOAD_BYTES", 100)
    serve_opus(server, monkeypatch, opus_zip())
    with pytest.raises(ModelError, match="larger than expected"):
        store.ensure_opus()
    assert conversions == [] and leftovers(store) == []


def test_impossible_offset_counts_as_a_bad_download(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """A damaged offset is not reported as a problem with the user's disk."""

    def fail(*arguments: object) -> None:
        """Fail as a seek to a negative position does."""
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(model_store, "_copy_verified", fail)
    serve_opus(server, monkeypatch, opus_zip())
    with pytest.raises(ModelError, match="failed verification"):
        store.ensure_opus()
    assert conversions == [] and leftovers(store) == []


def test_unexpected_zip_error_counts_as_a_bad_download(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """Whatever the zip reader raises on a damaged file, the app gets a ModelError."""

    def fail(*arguments: object) -> None:
        """Fail in a way that zipfile does not document."""
        raise struct.error("unpack requires a buffer of 4 bytes")

    monkeypatch.setattr(model_store, "_copy_verified", fail)
    serve_opus(server, monkeypatch, opus_zip())
    with pytest.raises(ModelError, match="failed verification"):
        store.ensure_opus()
    assert conversions == [] and leftovers(store) == []


def test_oversized_member_is_not_unpacked(
    store: ModelStore,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    conversions: list,
) -> None:
    """A member that unpacks to far more than expected is stopped, not written to disk."""
    written = []
    original = model_store._copy_verified

    def copy(source, member, output) -> None:
        """Record how much reaches the disk, also when the copy is refused."""
        try:
            original(source, member, output)
        finally:
            written.append(output.tell())

    monkeypatch.setattr(model_store, "_copy_verified", copy)
    serve_opus(server, monkeypatch, opus_zip(**{"decoder.yml": bytes(50 * 1024 * 1024)}))
    with pytest.raises(ModelError, match="failed verification"):
        store.ensure_opus()
    assert written == [0] and conversions == []


def test_two_stores_build_the_converted_model_once(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """The second of two apps waits for the first and uses its model."""
    serve_opus(server, monkeypatch, opus_zip())
    server.delay = 0.3
    stores = [store, ModelStore(store.root)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        directories = list(pool.map(ModelStore.ensure_opus, stores))
    assert directories[0] == directories[1]
    assert server.hits == 1 and len(conversions) == 1


def test_full_disk_while_unpacking_is_reported_as_such(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    """A disk error is not mistaken for a bad download, and leaves nothing behind."""

    def fail(*arguments: object) -> None:
        """Fail as a full disk would."""
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(model_store, "_copy_verified", fail)
    serve_opus(server, monkeypatch, opus_zip())
    with pytest.raises(ModelError, match="No space left on device.*free disk space"):
        store.ensure_opus()
    assert conversions == [] and leftovers(store) == []


def records(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """The level and message of everything the store logged."""
    return [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == model_store.__name__
    ]


@pytest.fixture
def logged(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Capture the package's records from DEBUG up."""
    with caplog.at_level(logging.DEBUG, logger="image_translator"):
        yield caplog


def assert_private(logged: pytest.LogCaptureFixture, store: ModelStore) -> None:
    """No record names a folder of the user or a URL query."""
    assert str(store.root) not in logged.text
    assert "token=secret" not in logged.text


@pytest.mark.parametrize(("size", "start"), [(len(PAYLOAD), " (1.0 MB)"), (None, "")])
def test_download_is_logged_at_start_and_end_only(
    store: ModelStore, server: FakeServer, logged, size: int | None, start: str
) -> None:
    """Name and known size at the start; size and time at the end; no progress steps."""
    store.ensure(model(server.serve("/model.onnx?token=secret"), size=size), lambda *_: None)
    (first, second) = records(logged)
    assert first == (logging.INFO, f"Downloading model.onnx{start}.")
    assert second[0] == logging.INFO
    assert re.fullmatch(r"Downloaded model\.onnx: 1\.0 MB in \d+\.\d s\.", second[1])
    assert_private(logged, store)


def test_present_file_is_logged_once_per_store(
    store: ModelStore, server: FakeServer, logged
) -> None:
    """Repeated use adds one DEBUG record, and a new store adds its own."""
    file = model(server.serve("/model.onnx"))
    store.ensure(file)
    logged.clear()
    for _ in range(3):
        store.ensure(file)
    present = (logging.DEBUG, "Model file model.onnx is already present.")
    assert records(logged) == [present]
    ModelStore(store.root).ensure(file)
    assert records(logged) == [present, present]


def test_failed_verification_is_logged(store: ModelStore, server: FakeServer, logged) -> None:
    """A wrong hash is a warning with the app's own message."""
    with pytest.raises(ModelError) as raised:
        store.ensure(model(server.serve("/model.onnx?token=secret"), b"something else"))
    assert records(logged)[-1] == (
        logging.WARNING,
        f"Download of model.onnx failed: {raised.value}",
    )
    assert_private(logged, store)


def test_network_failure_is_logged_without_its_message(
    store: ModelStore, logged, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the kind of the underlying error is named, as its text is not the app's."""

    def fail(url: str):
        """Fail with a message that holds a URL."""
        raise OSError(f"cannot reach {url}")

    monkeypatch.setattr(model_store, "_open", fail)
    with pytest.raises(ModelError):
        store.ensure(model("https://host/model.onnx?token=secret"))
    assert records(logged)[-1] == (logging.WARNING, "Download of model.onnx failed: OSError")
    assert_private(logged, store)


def test_refused_url_is_named_without_its_query(store: ModelStore, logged) -> None:
    """Neither the message nor the record repeats a query string."""
    with pytest.raises(ModelError, match="https") as raised:
        store.ensure(model("http://example.com/model.onnx?token=secret"))
    assert "token=secret" not in str(raised.value)
    assert_private(logged, store)


def test_write_failure_is_logged_without_the_path(
    store: ModelStore, server: FakeServer, logged, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk error names its kind only, as its text holds the folder."""

    def fail(*arguments: object) -> None:
        """Fail as a full disk would."""
        raise OSError(28, "No space left on device", str(store.root))

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(ModelError):
        store.ensure(model(server.serve("/model.onnx")))
    assert records(logged)[-1] == (logging.WARNING, "Download of model.onnx failed: OSError")
    assert_private(logged, store)


@pytest.mark.parametrize("allow_download", [True, False])
def test_damaged_cached_file_is_a_warning(
    store: ModelStore, server: FakeServer, logged, allow_download: bool
) -> None:
    """A file that no longer matches is reported before it is fetched again or refused."""
    file = model(server.serve("/model.onnx"))
    store.ensure(file).write_bytes(b"damaged")
    logged.clear()
    again = ModelStore(store.root, allow_download=allow_download)
    if allow_download:
        again.ensure(file)
    else:
        with pytest.raises(ModelError):
            again.ensure(file)
    assert records(logged)[0] == (logging.WARNING, "Model file model.onnx failed verification.")
    assert_private(logged, store)


def test_conversion_is_logged_with_its_time(
    store: ModelStore,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    conversions: list,
    logged,
) -> None:
    """Start and end of the conversion, then one record for later uses."""
    serve_opus(server, monkeypatch, opus_zip())
    directory = store.ensure_opus()
    start, end = [entry for entry in records(logged) if "onvert" in entry[1]]
    assert start == (logging.INFO, "Converting the translation model.")
    assert end[0] == logging.INFO
    assert re.fullmatch(r"Converted the translation model in \d+\.\d s\.", end[1])
    logged.clear()
    store.ensure_opus()
    store.ensure_opus()
    assert records(logged) == [(logging.DEBUG, "Converted translation model is already present.")]
    (directory / "model.bin").write_text("damaged")
    logged.clear()
    store.ensure_opus()
    assert (logging.WARNING, "Converted translation model failed verification.") in records(logged)
    assert_private(logged, store)


def test_failed_conversion_is_logged(
    store: ModelStore, server: FakeServer, monkeypatch: pytest.MonkeyPatch, logged
) -> None:
    """The converter's error is named by type, never by its message."""

    def fail(source: Path, output: Path) -> None:
        """Stop with a message that must not be logged."""
        raise RuntimeError(f"broke in {source}")

    monkeypatch.setattr(model_store, "_convert", fail)
    serve_opus(server, monkeypatch, opus_zip())
    with pytest.raises(ModelError):
        store.ensure_opus()
    level, message = records(logged)[-1]
    assert level == logging.WARNING
    assert re.fullmatch(
        r"Converting the translation model failed after \d+\.\d s: RuntimeError", message
    )
    assert_private(logged, store)


def test_catalog_entries_are_pinned() -> None:
    """Every entry is https with a full hash, a size and a distinct stored name."""
    files = model_catalog.ALL_FILES
    members = model_catalog.OPUS_ARCHIVE.members
    assert len(files) == 10 and len(members) == 5
    assert len({file.sha256 for file in (*files, *members)}) == 15
    for file in (*files, model_catalog.OPUS_ARCHIVE):
        assert file.url.startswith("https://") and file.url.endswith(file.name)
    for file in (*files, *members):
        assert len(file.sha256) == 64 and int(file.sha256, 16) >= 0
        assert file.size and file.size > 0


def test_command_line_requires_all() -> None:
    """Without --all nothing is downloaded."""
    result = subprocess.run(
        [sys.executable, "-m", "image_translator.model_store"],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2 and "--all" in result.stderr


def test_command_line_reports_each_failure(
    tmp_path: Path,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    conversions: list,
) -> None:
    """One bad source is named; the others are still downloaded; exit status is 1."""
    good = model(server.serve("/good.onnx"), name="good.onnx")
    bad = model(server.serve("/bad.onnx"), b"other", name="bad.onnx")
    monkeypatch.setattr(model_store, "ALL_FILES", (bad, good))
    serve_opus(server, monkeypatch, opus_zip())
    monkeypatch.setenv("IMAGE_TRANSLATOR_MODEL_DIR", str(tmp_path / "models"))
    assert model_store.main(["--all"]) == 1
    output = capsys.readouterr()
    assert "bad.onnx" in output.err and "good.onnx" in output.out
    assert len(conversions) == 1


def test_default_progress_callback_is_used(tmp_path: Path, server: FakeServer) -> None:
    """A store given a callback reports downloads that do not pass their own."""
    calls = []
    store = ModelStore(tmp_path / "models", on_progress=lambda *call: calls.append(call))
    store.ensure(model(server.serve("/model.onnx")))
    assert calls[-1] == ("model.onnx", len(PAYLOAD), len(PAYLOAD))
