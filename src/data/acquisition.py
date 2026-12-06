"""Acquire the original CropAndWeed release and record the bytes used."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import Message
import hashlib
from http.client import HTTPException, HTTPResponse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ARCHIVE_URL = "https://vitro-testing.com/wp-content/uploads/2022/12/"
UPSTREAM_COMMIT = "e471c47971af431f4fb8d7463f6b4c9e2b3b35fa"
GITHUB_IMAGES = (
    "https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/"
    f"{UPSTREAM_COMMIT}/images/"
)
MANIFEST_NAME = ".cropandweed-release.json"
GIB = 1024**3
_BUFFER = 1024**2
_DISK_MARGIN = 64 * _BUFFER
_TIMEOUT = 30


class AcquisitionError(RuntimeError):
    """The release could not be safely downloaded or installed."""


@dataclass(frozen=True)
class Source:
    """An official archive or upstream image replacement."""

    name: str
    url: str
    replacement: bool = False
    pinned_sha256: str | None = None
    observed_bytes: int | None = None


# Byte counts come from official-host HTTP HEAD responses. The annotations digest
# was measured from the downloaded snapshot. The publisher supplies no TAR digests.
_ARCHIVES = {
    "cropandweed_annotations.tar": (110_620_672, "52444898ff142e95051c40073121fd509f2dee9e7766eadd8608b52785584041"),
    "cropandweed_images1of4.tar": (2_980_931_072, None),
    "cropandweed_images2of4.tar": (2_998_541_312, None),
    "cropandweed_images3of4.tar": (2_579_559_424, None),
    "cropandweed_images4of4.tar": (2_800_501_760, None),
}
# These digests were measured from the three images at the recorded Git commit.
_REPLACEMENTS = {
    "ave-0357-0008.jpg": (1_522_295, "bb0c1116a19b46aee511cd0369edadc2481884c3c5ae5db74e078911f77dbac5"),
    "ave-0506-0007.jpg": (1_477_273, "63601b5847ea45c4fb573af43832740b004a4c2f12949e9009965d502d2dad34"),
    "ave-0527-0009.jpg": (1_706_667, "9884502376c73c1f289a97bdd2e5f6f17ed0e76bab09fd53cdd56dc7a37aa1a7"),
}
SOURCES = (
    *(
        Source(name, f"{ARCHIVE_URL}{name}", observed_bytes=size, pinned_sha256=digest)
        for name, (size, digest) in _ARCHIVES.items()
    ),
    *(
        Source(name, f"{GITHUB_IMAGES}{name}", replacement=True, observed_bytes=size, pinned_sha256=digest)
        for name, (size, digest) in _REPLACEMENTS.items()
    ),
)


@dataclass(frozen=True)
class SourcePlan:
    """The available local and remote byte counts for one release file."""

    source: Source
    bytes: int | None
    cached: bool
    byte_basis: str
    partial_bytes: int = 0


def _request(url: str, *, method: str = "GET", headers: dict[str, str] | None = None) -> Request:
    return Request(
        url, method=method,
        headers={"User-Agent": "CropAndWeed-Research/1", "Accept-Encoding": "identity", **(headers or {})},
    )


def _length(headers: Message) -> int | None:
    value = headers.get("Content-Length")
    return int(value) if value and value.isdecimal() else None


def _probe(source: Source) -> int | None:
    try:
        with urlopen(_request(source.url, method="HEAD"), timeout=_TIMEOUT) as response:
            if response.headers.get("Content-Encoding", "identity").lower() == "identity":
                return _length(response.headers)
    except (OSError, HTTPException):
        return None
    return None


def plan_sources(archive_dir: Path, *, probe: bool = False, annotations_only: bool = False) -> list[SourcePlan]:
    """Report cache sizes and optional HTTP HEAD sizes without downloading bodies."""
    plan = []
    for source in _release_sources(annotations_only):
        cached = archive_dir / source.name
        if cached.is_file():
            plan.append(SourcePlan(source, cached.stat().st_size, True, "local cache"))
            continue
        live_size = _probe(source) if probe else None
        size = live_size if live_size is not None else source.observed_bytes
        if live_size is not None:
            basis = "HTTP HEAD"
        else:
            basis = "prior HTTP observation" if size is not None else "unknown"
        partial = cached.with_suffix(cached.suffix + ".part")
        partial_bytes = partial.stat().st_size if partial.is_file() else 0
        plan.append(SourcePlan(source, size, False, basis, partial_bytes))
    return plan


def storage_requirements(
    plan: list[SourcePlan], archive_dir: Path, dataset_root: Path, reserve_bytes: int | None = None,
) -> list[tuple[Path, int | None, int]]:
    """Return required and available bytes on each volume used by acquisition."""
    archive_location = _existing_ancestor(archive_dir)
    raw_location = _existing_ancestor(dataset_root)
    missing_sizes = [
        max(0, entry.bytes - entry.partial_bytes) if entry.bytes is not None else None
        for entry in plan if not entry.cached
    ]
    archive_bytes = None if None in missing_sizes else sum(missing_sizes)
    all_sizes = [entry.bytes for entry in plan]
    raw_bytes = None if None in all_sizes else sum(all_sizes)
    # The published archives are uncompressed TARs. Their lengths bound file payloads.
    if archive_location.stat().st_dev == raw_location.stat().st_dev:
        required = None if archive_bytes is None or raw_bytes is None else archive_bytes + raw_bytes + _DISK_MARGIN
        return [_volume(raw_location, required, reserve_bytes)]
    raw_required = raw_bytes + _DISK_MARGIN if raw_bytes is not None else None
    return [_volume(archive_location, archive_bytes, reserve_bytes), _volume(raw_location, raw_required, reserve_bytes)]


def _existing_ancestor(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def _volume(path: Path, required: int | None, reserve: int | None) -> tuple[Path, int | None, int]:
    if reserve is not None:
        required = max(required or 0, reserve)
    return path, required, shutil.disk_usage(path).free


def load_checksums(path: Path | None) -> dict[str, str]:
    """Read a filename-to-SHA-256 JSON mapping or a prior acquisition manifest."""
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("sources"), list):
        try:
            data = {entry["name"]: entry["sha256"] for entry in data["sources"]}
        except (KeyError, TypeError) as error:
            raise AcquisitionError(f"Malformed source entries in {path}") from error
    if not isinstance(data, dict) or any(
        not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value) for value in data.values()
    ):
        raise AcquisitionError(f"Expected a JSON filename-to-SHA-256 mapping in {path}")
    if unknown := data.keys() - {source.name for source in SOURCES}:
        raise AcquisitionError(f"Checksum manifest contains unknown filenames: {', '.join(sorted(unknown))}")
    checksums = {name: value.lower() for name, value in data.items()}
    for source in SOURCES:
        if source.pinned_sha256 and checksums.get(source.name, source.pinned_sha256) != source.pinned_sha256:
            raise AcquisitionError(f"Expected checksum conflicts with pinned release source {source.name}")
    return checksums


@contextmanager
def cache_lock(archive_dir: Path) -> Iterator[None]:
    """Serialize changes to shared cached files and release the lock on process exit."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    with (archive_dir / ".acquisition.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise AcquisitionError(f"Acquisition cache is in use: {archive_dir}") from error
        else:
            import fcntl

            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise AcquisitionError(f"Acquisition cache is in use: {archive_dir}") from error
        yield


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _partial_identity(path: Path, source: Source) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("url") != source.url:
        return {}
    if data.get("validator") not in {"ETag", "Last-Modified"} or not isinstance(data.get("value"), str):
        return {}
    if data.get("bytes") is not None and (not isinstance(data["bytes"], int) or data["bytes"] <= 0):
        return {}
    return data


def _identity(headers: Message, source: Source, total: int | None) -> dict:
    etag = headers.get("ETag", "")
    if re.fullmatch(r'"[^\r\n]*"', etag):
        return {"url": source.url, "validator": "ETag", "value": etag, "bytes": total}
    modified = headers.get("Last-Modified")
    if modified:
        return {"url": source.url, "validator": "Last-Modified", "value": modified, "bytes": total}
    return {}


def _range_total(response: HTTPResponse, identity: dict, offset: int) -> tuple[int, int]:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if match is None or not identity:
        raise AcquisitionError("Server returned an unsolicited or malformed partial response")
    first, last, total = map(int, match.groups())
    segment_length = last - first + 1
    length = _length(response.headers)
    if first != offset or not first <= last < total or (length is not None and length != segment_length):
        raise AcquisitionError("Server returned an inconsistent byte range")
    if identity.get("bytes") not in (None, total):
        raise AcquisitionError("Resource length changed during resume")
    validator = response.headers.get(identity["validator"])
    if validator != identity["value"]:
        raise AcquisitionError("Resource validator is missing or changed during resume")
    return total, segment_length


def _transfer(source: Source, partial: Path, sidecar: Path, *, resume: bool = True) -> None:
    identity = _partial_identity(sidecar, source) if resume and partial.is_file() else {}
    offset = partial.stat().st_size if identity else 0
    if offset and (identity.get("bytes") is None or offset < identity["bytes"]):
        headers = {"Range": f"bytes={offset}-", "If-Range": identity["value"]}
    else:
        headers = {}
    try:
        response = urlopen(_request(source.url, headers=headers), timeout=_TIMEOUT)
    except HTTPError as error:
        if error.code == 416 and headers:
            error.close()
            _transfer(source, partial, sidecar, resume=False)
            return
        raise
    with response:
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise AcquisitionError(f"Unexpected transfer encoding for {source.name}")
        if response.status == 206 and headers:
            try:
                total, segment_length = _range_total(response, identity, offset)
            except AcquisitionError:
                response.close()
                _transfer(source, partial, sidecar, resume=False)
                return
            mode = "ab"
        elif response.status == 200:
            total = segment_length = _length(response.headers)
            identity = _identity(response.headers, source, total)
            offset, mode = 0, "wb"
        else:
            raise AcquisitionError(f"Unexpected HTTP {response.status} for {source.name}")
        reclaimed = partial.stat().st_size if mode == "wb" and partial.is_file() else 0
        if segment_length is not None and segment_length > shutil.disk_usage(partial.parent).free + reclaimed:
            raise AcquisitionError(f"Insufficient free space to download {source.name}")
        with partial.open(mode) as target:
            _write_json(sidecar, identity)
            shutil.copyfileobj(response, target, length=_BUFFER)
    written = partial.stat().st_size
    if (segment_length is not None and written - offset != segment_length) or (total is not None and written != total):
        raise AcquisitionError(f"Incomplete download for {source.name}; rerun to resume")
    if not written:
        raise AcquisitionError(f"Server returned an empty file for {source.name}")


def fetch_source(
    source: Source, archive_dir: Path, expected_sha256: str | None = None, expected_bytes: int | None = None,
    *, range_bytes: int | None = None,
) -> Path:
    """Resume a transfer when its saved validator matches the response."""
    destination = archive_dir / source.name
    if destination.is_file():
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    sidecar = partial.with_suffix(partial.suffix + ".json")
    try:
        if range_bytes is None:
            _transfer(source, partial, sidecar)
        else:
            _transfer_bounded(source, partial, sidecar, expected_bytes, range_bytes)
    except (OSError, HTTPException) as error:
        raise AcquisitionError(f"Download failed for {source.name}; rerun to resume: {error}") from error
    if expected_bytes is not None and partial.stat().st_size != expected_bytes:
        raise AcquisitionError(f"Downloaded byte count for {source.name} differs from the source size estimate")
    if expected_sha256 is not None and _sha256(partial) != expected_sha256:
        raise AcquisitionError(f"SHA-256 mismatch for downloaded file {partial}; verify the source before retrying")
    partial.replace(destination)
    sidecar.unlink(missing_ok=True)
    return destination


def _transfer_bounded(source: Source, partial: Path, sidecar: Path, total: int | None, size: int) -> None:
    """Fetch explicit, validator-checked byte ranges for hosts with slow large responses."""
    if total is None or total <= 0 or size <= 0:
        raise AcquisitionError("Bounded transfer requires a known positive source and range size")
    identity = _partial_identity(sidecar, source) if partial.exists() else {}
    offset = partial.stat().st_size if identity else 0
    if offset > total or (identity and identity.get("bytes") not in (None, total)):
        raise AcquisitionError(f"Cached partial size conflicts with the current size of {source.name}")
    while offset < total:
        end = min(offset + size, total) - 1
        headers = {"Range": f"bytes={offset}-{end}"}
        if identity:
            headers["If-Range"] = identity["value"]
        with urlopen(_request(source.url, headers=headers), timeout=_TIMEOUT) as response:
            if response.status != 206 or response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise AcquisitionError(f"Server did not honor a bounded range for {source.name}")
            identity = identity or _identity(response.headers, source, total)
            actual_total, length = _range_total(response, identity, offset)
            if actual_total != total or length != end - offset + 1:
                raise AcquisitionError(f"Unexpected bounded range length for {source.name}")
            _write_json(sidecar, identity)
            with partial.open("ab" if offset else "wb") as target:
                remaining = length
                while remaining:
                    chunk = response.read(min(_BUFFER, remaining))
                    if not chunk:
                        raise AcquisitionError(f"Incomplete range for {source.name}; rerun to resume")
                    target.write(chunk)
                    remaining -= len(chunk)
                if _length(response.headers) is None and response.read(1):
                    target.truncate(offset)
                    raise AcquisitionError(f"Response exceeded the declared range for {source.name}")
        offset = end + 1


def _safe_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or "\x00" in name:
        raise AcquisitionError(f"Unsafe TAR path {name!r}")
    for part in path.parts:
        device = part.split(".", 1)[0].rstrip().upper()
        if re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", device) or (
            part.endswith((".", " "))
        ) or any(
            character in '<>:"|?*' or ord(character) < 32 for character in part
        ):
            raise AcquisitionError(f"Unsafe TAR path {name!r}")
    return path


def _check_tar_end(archive: tarfile.TarFile, size: int) -> None:
    if size % tarfile.BLOCKSIZE or archive.offset + 2 * tarfile.BLOCKSIZE > size:
        raise AcquisitionError(f"Missing complete TAR end records in {archive.name}")
    archive.fileobj.seek(archive.offset)
    while block := archive.fileobj.read(_BUFFER):
        if block.strip(b"\0"):
            raise AcquisitionError(f"Unexpected bytes after TAR members in {archive.name}")


def _record_path(paths: dict[str, tuple[PurePosixPath, bool]], path: PurePosixPath, directory: bool) -> None:
    for parent in reversed(path.parents):
        if parent.parts:
            _register_path(paths, parent, True)
    _register_path(paths, path, directory)


def _register_path(paths: dict[str, tuple[PurePosixPath, bool]], path: PurePosixPath, directory: bool) -> None:
    key = path.as_posix().casefold()
    previous = paths.get(key)
    if previous is not None and (previous != (path, directory) or not directory):
        raise AcquisitionError(f"Conflicting TAR member {path}")
    paths[key] = (path, directory)


def _extract_tar(path: Path, stage: Path, paths: dict[str, tuple[PurePosixPath, bool]]) -> None:
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            relative = _safe_path(member.name)
            if not member.isdir() and member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                raise AcquisitionError(f"Unsupported TAR member type for {member.name!r} in {path.name}")
            if not relative.parts:
                if member.isdir():
                    continue
                raise AcquisitionError(f"Unexpected empty file path in {path.name}")
            if relative.parts[0].casefold() in {MANIFEST_NAME, f"{MANIFEST_NAME}.tmp"}:
                raise AcquisitionError(f"TAR member conflicts with acquisition provenance at {relative}")
            target = stage.joinpath(*relative.parts)
            if (relative.as_posix() in {"README.txt", "LICENCE.txt"} and member.isfile()
                    and paths.get(relative.as_posix().casefold()) == (relative, False)):
                with archive.extractfile(member) as contents:
                    digest = hashlib.file_digest(contents, "sha256").hexdigest()
                    if member.size != target.stat().st_size or digest != _sha256(target):
                        raise AcquisitionError(f"Conflicting release document {relative}")
                continue
            _record_path(paths, relative, member.isdir())
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as contents, target.open("xb") as output:
                shutil.copyfileobj(contents, output, length=_BUFFER)
        _check_tar_end(archive, path.stat().st_size)


def _copy_replacement(path: Path, target: Path) -> bool:
    with path.open("rb") as stream:
        if stream.read(3) != b"\xff\xd8\xff":
            raise AcquisitionError(f"Expected a JPEG replacement at {path}")
    present = target.is_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    return present


def _release_sources(annotations_only: bool) -> tuple[Source, ...]:
    return SOURCES[:1] if annotations_only else SOURCES


def _release_scope(annotations_only: bool) -> str:
    return "annotations-only" if annotations_only else "full"


def existing_release(dataset_root: Path, *, annotations_only: bool = False) -> dict | None:
    """Read an owned target manifest or reject a populated unmanaged target."""
    if dataset_root.is_symlink() or (dataset_root.exists() and not dataset_root.is_dir()):
        raise AcquisitionError(f"Dataset root must be a normal directory: {dataset_root}")
    if not dataset_root.exists() or not any(dataset_root.iterdir()):
        return None
    manifest_path = dataset_root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise AcquisitionError(f"Dataset root is populated: {dataset_root}. Use verification or choose another root.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not manifest.get("release_fingerprint"):
        raise AcquisitionError(f"Unrecognized acquisition manifest {manifest_path}")
    expected_scope = _release_scope(annotations_only)
    installed_scope = manifest.get("scope", "full")
    if installed_scope != expected_scope:
        raise AcquisitionError(f"Dataset root has {installed_scope!r} scope. Choose another root for {expected_scope!r}.")
    return manifest


def install_release(
    archive_dir: Path, dataset_root: Path, checksums: dict[str, str], *, annotations_only: bool = False,
) -> dict:
    """Verify cached inputs and atomically publish a freshly extracted release."""
    if manifest := existing_release(dataset_root, annotations_only=annotations_only):
        confirm_installed_checksums(manifest, checksums)
        return manifest
    artifacts = []
    for source in _release_sources(annotations_only):
        path = archive_dir / source.name
        if not path.is_file() or not path.stat().st_size:
            raise AcquisitionError(f"Missing or empty source file {path}")
        actual = _sha256(path)
        expected = source.pinned_sha256 or checksums.get(source.name)
        if expected is not None and actual != expected:
            raise AcquisitionError(f"SHA-256 mismatch for {path}")
        artifacts.append({
            "name": source.name, "url": source.url, "bytes": path.stat().st_size, "sha256": actual,
            "integrity": "matched supplied SHA-256" if source.name in checksums else (
                "matched pinned SHA-256" if expected else "locally recorded SHA-256"
            ),
            "replacement": source.replacement,
        })

    dataset_root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dataset_root.parent).free < sum(entry["bytes"] for entry in artifacts) + _DISK_MARGIN:
        raise AcquisitionError(f"Insufficient free space to extract release at {dataset_root}")
    with tempfile.TemporaryDirectory(prefix=f".{dataset_root.name}-", dir=dataset_root.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        paths: dict[str, tuple[PurePosixPath, bool]] = {}
        for entry in artifacts:
            path = archive_dir / entry["name"]
            if not entry["replacement"]:
                try:
                    _extract_tar(path, stage, paths)
                except tarfile.TarError as error:
                    raise AcquisitionError(f"Invalid TAR {path}: {error}") from error
        for entry in artifacts:
            if entry["replacement"]:
                relative = PurePosixPath("images", entry["name"])
                previous = paths.get(relative.as_posix().casefold())
                if previous is not None and previous != (relative, False):
                    raise AcquisitionError(f"Archive path conflicts with pinned image replacement {relative}")
                entry["replaced_archive_image"] = _copy_replacement(
                    archive_dir / entry["name"], stage / "images" / entry["name"],
                )
        folders = ["bboxes", "labelIds/CropAndWeed", "params"]
        if not annotations_only:
            folders.append("images")
        for folder in folders:
            if not (stage / folder).is_dir():
                raise AcquisitionError(f"Expected dataset directory missing from TARs: {folder}")
        fingerprint_input = "\n".join(f"{entry['name']} {entry['sha256']}" for entry in artifacts)
        manifest = {
            "schema_version": 1,
            "scope": _release_scope(annotations_only),
            "upstream_commit": UPSTREAM_COMMIT,
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
            "release_fingerprint": hashlib.sha256(fingerprint_input.encode()).hexdigest(),
            "sources": artifacts,
        }
        _write_json(stage / MANIFEST_NAME, manifest)
        if dataset_root.exists():
            dataset_root.rmdir()  # A populated or competing target stays intact.
        stage.rename(dataset_root)
    return manifest


def confirm_installed_checksums(manifest: dict, checksums: dict[str, str]) -> None:
    """Check a completed installation's recorded provenance against expected digests."""
    installed = {entry["name"]: entry["sha256"] for entry in manifest.get("sources", [])}
    sources = _release_sources(manifest.get("scope") == "annotations-only")
    expected = {source.name: source.pinned_sha256 or checksums.get(source.name) for source in sources}
    if conflicts := [name for name, digest in expected.items() if digest and installed.get(name) != digest]:
        raise AcquisitionError(f"Installed release conflicts with expected checksums: {', '.join(conflicts)}")
