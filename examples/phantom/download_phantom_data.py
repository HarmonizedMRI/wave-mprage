#!/usr/bin/env python3
"""Download, verify and extract the phantom dataset of this repository.

The dataset is described by ``phantom_dataset.json`` beside this script. The
script asks before it downloads anything: interactively with a ``[y/N]``
prompt, or non-interactively with ``--yes``. Without a terminal on standard
input and without ``--yes`` it refuses. The archive is streamed to a ``.part``
file, its size and SHA-256 are checked against the manifest, it is extracted
with checks on every entry (no absolute paths, no ``..``, no symbolic links,
no entries missing from the manifest), and every expected file is verified.
Data that are already present and verified are not downloaded again.

Only the Python standard library is used, so the script runs before the
reconstruction environment is installed.

Exit codes:
    0  the dataset is present and verified
    1  manifest, download, verification or extraction error
    2  invalid command-line arguments
    3  the dataset is not published yet (``download_url`` is null)
    4  the download was declined at the prompt
    5  consent is needed: standard input is not a terminal and ``--yes`` is absent
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = SCRIPT_DIR / "phantom_dataset.json"
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"

SCHEMA_VERSION = 1
STATUSES = ("pending", "published")
URL_SCHEMES = ("https", "http", "file")
VERIFIED_STAMP = ".phantom_dataset_verified.json"
USER_AGENT = "phantom-dataset-downloader/1"
CHUNK_BYTES = 1 << 20
SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NOT_PUBLISHED = 3
EXIT_DECLINED = 4
EXIT_NOT_INTERACTIVE = 5


class PhantomDataError(Exception):
    """Base class of the manifest, download, verification and extraction errors."""


class ManifestError(PhantomDataError):
    """The manifest is missing, malformed or incomplete for the requested action."""


class VerificationError(PhantomDataError):
    """A downloaded or extracted file does not match the manifest."""


class UnsafeArchiveError(PhantomDataError):
    """An archive entry would be written outside the data folder or is not a plain file."""


def human_size(num_bytes):
    """Format a byte count for messages.

    Args:
        num_bytes: Non-negative byte count, or None when unknown.

    Returns:
        str: For example ``"1.5 GiB (1610612736 bytes)"``, or ``"unknown size"``.
    """
    if num_bytes is None:
        return "unknown size"
    value = float(num_bytes)
    for unit in ("bytes", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            break
        value /= 1024
    if unit == "bytes":
        return f"{num_bytes} bytes"
    return f"{value:.1f} {unit} ({num_bytes} bytes)"


def relative_path_problem(value):
    """Explain why a manifest or archive path is not a safe relative POSIX path.

    Args:
        value: Candidate path such as ``"scan/meas.dat"``.

    Returns:
        str | None: A short reason when the path is empty, absolute, carries a
        drive letter, backslash or NUL character, or has an empty, ``.`` or
        ``..`` component; None for a safe path.
    """
    if not isinstance(value, str) or not value:
        return "empty or not a string"
    if "\\" in value or "\x00" in value:
        return "contains a backslash or NUL character"
    if value.startswith("/") or re.match(r"[A-Za-z]:", value):
        return "is absolute"
    if any(part in ("", ".", "..") for part in value.split("/")):
        return "has an empty, '.' or '..' component"
    return None


def _is_byte_count(value):
    """Return True for a non-negative integer that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def validate_manifest(manifest, source="manifest"):
    """Check the download fields of a parsed manifest.

    Args:
        manifest: Parsed ``phantom_dataset.json`` content.
        source: Name used in error messages, normally the manifest path.

    Raises:
        ManifestError: When a required field is missing or malformed, a file
            path is unsafe or repeated, or a manifest with a ``download_url``
            lacks the archive size or SHA-256 or lists no files.
    """
    def fail(message):
        """Raise ManifestError with the manifest name prefixed to ``message``."""
        raise ManifestError(f"{source}: {message}")

    if not isinstance(manifest, dict):
        fail("the top level must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        fail(f"schema_version must be {SCHEMA_VERSION}")
    for key in ("name", "archive_filename"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            fail(f"'{key}' must be a non-empty string")
    if manifest.get("status") not in STATUSES:
        fail(f"'status' must be one of {', '.join(STATUSES)}")
    url = manifest.get("download_url")
    if url is not None:
        if not isinstance(url, str) or urllib.parse.urlsplit(url).scheme.lower() not in URL_SCHEMES:
            fail(f"'download_url' must be null or a URL with scheme {', '.join(URL_SCHEMES)}")
    name = manifest["archive_filename"]
    if "/" in name or "\\" in name or not name.endswith(".zip"):
        fail("'archive_filename' must be a plain file name ending in .zip")
    size = manifest.get("archive_size_bytes")
    if size is not None and not _is_byte_count(size):
        fail("'archive_size_bytes' must be null or a non-negative integer")
    digest = manifest.get("archive_sha256")
    if digest is not None and not (isinstance(digest, str) and SHA256_PATTERN.fullmatch(digest)):
        fail("'archive_sha256' must be null or 64 hexadecimal characters")
    files = manifest.get("files")
    if not isinstance(files, list):
        fail("'files' must be a list")
    seen = set()
    for index, entry in enumerate(files):
        if not isinstance(entry, dict):
            fail(f"files[{index}] must be an object")
        path = entry.get("path")
        problem = relative_path_problem(path)
        if problem:
            fail(f"files[{index}].path {path!r} {problem}")
        if path in seen:
            fail(f"files[{index}].path {path!r} is listed twice")
        seen.add(path)
        if entry.get("size_bytes") is not None and not _is_byte_count(entry["size_bytes"]):
            fail(f"files[{index}].size_bytes must be null or a non-negative integer")
        file_digest = entry.get("sha256")
        if file_digest is not None and not (isinstance(file_digest, str)
                                            and SHA256_PATTERN.fullmatch(file_digest)):
            fail(f"files[{index}].sha256 must be null or 64 hexadecimal characters")
        if entry.get("role") is not None and not isinstance(entry["role"], str):
            fail(f"files[{index}].role must be null or a string")
    if url is not None:
        if size is None or digest is None:
            fail("a manifest with a download_url needs archive_size_bytes and archive_sha256")
        if not files:
            fail("a manifest with a download_url must list the extracted files")


def load_manifest(path):
    """Read and validate a phantom dataset manifest.

    Args:
        path: Path of ``phantom_dataset.json``.

    Returns:
        dict: The parsed manifest.

    Raises:
        ManifestError: When the file is missing, is not valid JSON or fails
            :func:`validate_manifest`.
    """
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except FileNotFoundError as exc:
        raise ManifestError(f"manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path}: invalid JSON ({exc})") from exc
    validate_manifest(manifest, source=str(path))
    return manifest


def dropbox_direct_url(url):
    """Turn a Dropbox file share link into a direct-download link.

    Both link forms are handled: ``/s/<id>/<name>`` and
    ``/scl/fi/<id>/<name>?rlkey=...&st=...``. The ``dl`` parameter is set to
    1 (replaced in place or appended); every other query parameter, including
    ``rlkey`` and ``st``, is kept in order. URLs of other hosts are returned
    unchanged.

    Args:
        url: Share link as copied from Dropbox, or any other URL.

    Returns:
        str: The direct-download URL.

    Raises:
        ManifestError: For a Dropbox folder link or an unrecognized Dropbox
            path, which cannot be verified against one archive checksum.
    """
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in ("dropbox.com", "www.dropbox.com"):
        return url
    if parts.path.startswith(("/scl/fo/", "/sh/")):
        raise ManifestError("download_url is a Dropbox folder link; share the archive file itself")
    if not parts.path.startswith(("/s/", "/scl/fi/")):
        raise ManifestError(f"unrecognized Dropbox link {url}; expected a file link (/s/ or /scl/fi/)")
    query = []
    has_dl = False
    for key, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
        if key == "dl":
            if not has_dl:
                query.append(("dl", "1"))
                has_dl = True
            continue
        query.append((key, value))
    if not has_dl:
        query.append(("dl", "1"))
    encoded = urllib.parse.urlencode(query, quote_via=urllib.parse.quote)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, encoded, ""))


def ask_consent(question, assume_yes=False, stream=None, output=None):
    """Ask a yes/no question on the terminal; the default answer is no.

    Args:
        question: Prompt text, for example ``"Download it now? [y/N] "``.
        assume_yes: True when consent was given with ``--yes``.
        stream: Input stream; defaults to ``sys.stdin``.
        output: Output stream of the prompt; defaults to ``sys.stdout``.

    Returns:
        str: ``"yes"`` for consent, ``"no"`` for any other answer or end of
        input, and ``"not-interactive"`` when the input is not a terminal and
        ``assume_yes`` is False (no prompt is shown then).
    """
    if assume_yes:
        return "yes"
    stream = sys.stdin if stream is None else stream
    output = sys.stdout if output is None else output
    isatty = getattr(stream, "isatty", None)
    if isatty is None or not isatty():
        return "not-interactive"
    output.write(question)
    output.flush()
    answer = stream.readline()
    return "yes" if answer.strip().lower() in ("y", "yes") else "no"


def sha256_file(path):
    """Return the SHA-256 hex digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, size_bytes=None, sha256=None):
    """Check that a path is a regular file with the expected size and SHA-256.

    Args:
        path: File to check; a symbolic link is rejected.
        size_bytes: Expected size, or None to skip the size check.
        sha256: Expected hex digest, or None to skip the checksum.

    Raises:
        VerificationError: When the file is missing, not a regular file, or
            its size or checksum differs.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise VerificationError(f"missing: {path}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise VerificationError(f"not a regular file: {path}")
    if size_bytes is not None and info.st_size != size_bytes:
        raise VerificationError(f"size mismatch for {path}: expected {size_bytes} bytes, found {info.st_size}")
    if sha256 is not None:
        actual = sha256_file(path)
        if actual != sha256.lower():
            raise VerificationError(f"SHA-256 mismatch for {path}: expected {sha256.lower()}, found {actual}")


def _read_stamp(data_dir):
    """Return the per-file records of the verification stamp, or {} when absent or unreadable."""
    try:
        with (Path(data_dir) / VERIFIED_STAMP).open(encoding="utf-8") as handle:
            records = json.load(handle).get("files", {})
    except (OSError, ValueError, AttributeError):
        return {}
    return records if isinstance(records, dict) else {}


def _write_stamp(data_dir, records):
    """Record size, modification time and SHA-256 of verified files (best effort).

    Side effects:
        Writes ``.phantom_dataset_verified.json`` in ``data_dir`` so later runs
        can skip re-hashing unchanged files. Write errors are ignored.
    """
    try:
        path = Path(data_dir) / VERIFIED_STAMP
        path.write_text(json.dumps({"files": records}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass


def dataset_status(manifest, data_dir):
    """Check whether every file of the manifest is present and verified.

    Sizes are always compared. A file's SHA-256 is recomputed unless the
    verification stamp of an earlier run records the same size, modification
    time and checksum.

    Args:
        manifest: Validated manifest.
        data_dir: Folder the archive is extracted into.

    Returns:
        tuple[bool, list[str]]: True and an empty list when every file
        verifies; otherwise False and one message per problem.

    Side effects:
        Updates the verification stamp after a fully successful check.
    """
    files = manifest["files"]
    if not files:
        return False, ["the manifest lists no files"]
    data_dir = Path(data_dir)
    stamp = _read_stamp(data_dir)
    problems = []
    records = {}
    for entry in files:
        relative = entry["path"]
        target = data_dir.joinpath(*relative.split("/"))
        try:
            info = os.lstat(target)
        except FileNotFoundError:
            problems.append(f"missing: {relative}")
            continue
        if not stat.S_ISREG(info.st_mode):
            problems.append(f"not a regular file: {relative}")
            continue
        size, digest = entry.get("size_bytes"), entry.get("sha256")
        if size is not None and info.st_size != size:
            problems.append(f"size mismatch: {relative} ({info.st_size} bytes, expected {size})")
            continue
        if digest is not None:
            digest = digest.lower()
            cached = stamp.get(relative)
            unchanged = (isinstance(cached, dict) and cached.get("size") == info.st_size
                         and cached.get("mtime_ns") == info.st_mtime_ns and cached.get("sha256") == digest)
            if not unchanged and sha256_file(target) != digest:
                problems.append(f"SHA-256 mismatch: {relative}")
                continue
        records[relative] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "sha256": digest}
    if problems:
        return False, problems
    _write_stamp(data_dir, records)
    return True, []


class _Progress:
    """Print download progress: in place on a terminal, in 10% steps otherwise."""

    def __init__(self, total, stream=None):
        """Store the expected byte count (or None) and the output stream (default stderr)."""
        self.total = total
        self.stream = sys.stderr if stream is None else stream
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self.last_time = 0.0
        self.last_step = -1

    def _text(self, received):
        """Return the progress line for ``received`` bytes."""
        if self.total:
            return f"  {received / 2**20:,.1f} / {self.total / 2**20:,.1f} MiB ({100 * received / self.total:.0f}%)"
        return f"  {received / 2**20:,.1f} MiB"

    def update(self, received):
        """Report ``received`` bytes, rate-limited to keep the output readable."""
        if self.interactive:
            now = time.monotonic()
            if now - self.last_time >= 0.5:
                self.last_time = now
                self.stream.write("\r" + self._text(received))
                self.stream.flush()
        elif self.total:
            step = min(10, int(10 * received / self.total))
            if step > self.last_step:
                self.last_step = step
                self.stream.write(self._text(received) + "\n")
                self.stream.flush()

    def finish(self, received):
        """Print the final byte count and end the progress line."""
        if self.interactive:
            self.stream.write("\r" + self._text(received) + "\n")
        elif not self.total:
            self.stream.write(self._text(received) + "\n")
        self.stream.flush()


def download_archive(url, destination, size_bytes, sha256, progress_stream=None, timeout=60):
    """Stream a URL to ``<destination>.part``, verify it and rename it to ``destination``.

    Args:
        url: Direct-download URL (http, https or file).
        destination: Final archive path.
        size_bytes: Expected archive size; the transfer stops as soon as it
            is exceeded.
        sha256: Expected archive SHA-256.
        progress_stream: Stream of the progress output; defaults to stderr.
        timeout: Socket timeout in seconds.

    Returns:
        Path: ``destination`` after successful verification.

    Raises:
        PhantomDataError: When the transfer fails.
        VerificationError: When the server returns an HTML page, or the size
            or checksum differs.

    Side effects:
        Creates and finally renames ``<destination>.part``; it is removed on
        any failure, including an interrupt.
    """
    destination = Path(destination)
    part = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    received = 0
    progress = _Progress(size_bytes, progress_stream)
    try:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as handle:
                # A missing or private share link yields an HTML page, not the archive.
                content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if content_type == "text/html":
                    raise VerificationError("the server returned an HTML page instead of the archive; "
                                            "check that the share link is public and points to the archive file")
                for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
                    received += len(chunk)
                    if size_bytes is not None and received > size_bytes:
                        raise VerificationError(f"size mismatch: received more than the expected {size_bytes} bytes")
                    handle.write(chunk)
                    digest.update(chunk)
                    progress.update(received)
        except (urllib.error.URLError, OSError) as exc:
            raise PhantomDataError(f"download failed: {exc}") from exc
        progress.finish(received)
        if size_bytes is not None and received != size_bytes:
            raise VerificationError(f"size mismatch: received {received} bytes, expected {size_bytes}")
        if digest.hexdigest() != sha256.lower():
            raise VerificationError(f"SHA-256 mismatch: expected {sha256.lower()}, received {digest.hexdigest()}")
        os.replace(part, destination)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return destination


def _require_inside(path, root):
    """Raise UnsafeArchiveError unless the resolved ``path`` lies below ``root``."""
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise UnsafeArchiveError(f"{path} resolves outside {root}")


def safe_extract(archive_path, data_dir, expected_files=None):
    """Extract a zip archive below ``data_dir`` after checking every entry.

    All entries are checked before anything is written, so a rejected
    archive leaves no files behind. Each file is written to a ``.part`` name
    first and renamed when complete.

    Args:
        archive_path: The zip archive.
        data_dir: Destination folder; created when missing.
        expected_files: Mapping of relative path to expected size (or None).
            When given, file entries that it does not list are rejected.

    Returns:
        list[str]: Relative paths of the extracted files.

    Raises:
        UnsafeArchiveError: For an absolute path, a ``..`` component, a
            backslash, a symbolic link or other special file, a duplicate
            entry, an entry missing from ``expected_files``, or a destination
            that resolves outside ``data_dir``.
        VerificationError: When an entry's size differs from the manifest.
        PhantomDataError: When the archive is not a valid zip file or fails
            its CRC check.
    """
    data_root = Path(data_dir).resolve()
    plan = []
    try:
        with zipfile.ZipFile(archive_path) as archive:
            seen = set()
            for info in archive.infolist():
                name = info.filename
                kind = stat.S_IFMT(info.external_attr >> 16)
                if kind == stat.S_IFLNK:
                    raise UnsafeArchiveError(f"symbolic link entry rejected: {name!r}")
                if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise UnsafeArchiveError(f"special file entry rejected: {name!r}")
                is_dir = info.is_dir()
                relative = name[:-1] if is_dir else name
                problem = relative_path_problem(relative)
                if problem:
                    raise UnsafeArchiveError(f"unsafe archive entry {name!r}: path {problem}")
                if relative in seen:
                    raise UnsafeArchiveError(f"duplicate archive entry {name!r}")
                seen.add(relative)
                if not is_dir and expected_files is not None:
                    if relative not in expected_files:
                        raise UnsafeArchiveError(f"archive entry {name!r} is not listed in the manifest")
                    expected_size = expected_files[relative]
                    if expected_size is not None and info.file_size != expected_size:
                        raise VerificationError(f"size mismatch for archive entry {name!r}: "
                                                f"{info.file_size} bytes, expected {expected_size}")
                plan.append((info, relative, is_dir))

            # Every entry passed the checks; write them now.
            data_root.mkdir(parents=True, exist_ok=True)
            extracted = []
            for info, relative, is_dir in plan:
                target = data_root.joinpath(*relative.split("/"))
                if is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                    _require_inside(target, data_root)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                _require_inside(target.parent, data_root)
                if target.is_symlink():
                    raise UnsafeArchiveError(f"refusing to overwrite the symbolic link {target}")
                part = target.with_name(target.name + ".part")
                try:
                    with archive.open(info) as source, part.open("wb") as sink:
                        shutil.copyfileobj(source, sink, CHUNK_BYTES)
                    os.replace(part, target)
                except BaseException:
                    part.unlink(missing_ok=True)
                    raise
                extracted.append(relative)
    except zipfile.BadZipFile as exc:
        raise PhantomDataError(f"{archive_path} is not a valid zip archive: {exc}") from exc
    except OSError as exc:
        raise PhantomDataError(f"extraction of {archive_path} failed: {exc}") from exc
    return extracted


def print_not_published(manifest, manifest_path=None, output=None):
    """Explain that the dataset has no download link yet.

    Args:
        manifest: Validated manifest.
        manifest_path: Path of the manifest, used to point to it and to the
            README beside it.
        output: Output stream; defaults to stdout.
    """
    output = sys.stdout if output is None else output
    manifest_path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST
    output.write(
        f"The phantom dataset '{manifest['name']}' is not published yet.\n"
        f"Its download link has not been added to {manifest_path} (\"download_url\" is null).\n"
        f"See {manifest_path.parent / 'README.md'} for the dataset status.\n")
    output.flush()


def ensure_dataset(manifest, data_dir, *, assume_yes=False, keep_archive=False, manifest_path=None,
                   stdin=None, output=None):
    """Make sure the phantom dataset is present and verified, downloading it after consent.

    Args:
        manifest: Validated manifest.
        data_dir: Folder that receives the archive and its files.
        assume_yes: Consent to download without a prompt (``--yes``).
        keep_archive: Keep the verified archive after extraction.
        manifest_path: Path of the manifest, for messages.
        stdin: Input stream of the prompt; defaults to ``sys.stdin``.
        output: Output stream of messages; defaults to stdout. Progress goes
            to stderr.

    Returns:
        int: ``EXIT_OK``, ``EXIT_NOT_PUBLISHED``, ``EXIT_DECLINED`` or
        ``EXIT_NOT_INTERACTIVE``.

    Raises:
        PhantomDataError: When the link is unusable, there is not enough free
            space, or the download, verification or extraction fails.

    Side effects:
        Creates ``data_dir``, downloads and extracts the archive into it,
        writes the verification stamp and removes the archive unless
        ``keep_archive`` is set.
    """
    output = sys.stdout if output is None else output

    def say(message):
        """Write one line to the message stream."""
        output.write(message + "\n")
        output.flush()

    data_dir = Path(os.path.abspath(data_dir))
    name = manifest["name"]
    present, problems = dataset_status(manifest, data_dir)
    if present:
        say(f"Phantom dataset '{name}' is present and verified in {data_dir}.")
        return EXIT_OK
    url = manifest.get("download_url")
    if url is None:
        print_not_published(manifest, manifest_path, output)
        return EXIT_NOT_PUBLISHED
    existing = [problem for problem in problems if not problem.startswith("missing:")]
    if existing:
        say("Existing files will be replaced: " + "; ".join(existing))

    direct_url = dropbox_direct_url(url)
    size, digest = manifest["archive_size_bytes"], manifest["archive_sha256"]
    extracted_size = sum(entry.get("size_bytes") or 0 for entry in manifest["files"])
    archive_path = data_dir / manifest["archive_filename"]
    say(f"Phantom dataset: {name}")
    if manifest.get("description"):
        say(f"  {manifest['description']}")
    say(f"  Archive:     {manifest['archive_filename']}, {human_size(size)}")
    say(f"  Source:      {direct_url}")
    say(f"  Destination: {data_dir}")
    if extracted_size:
        say(f"  Extracted:   {human_size(extracted_size)}")
    if manifest.get("license"):
        say(f"  License:     {manifest['license']}")
    if manifest.get("status") != "published":
        say(f"  Note: the manifest status is '{manifest.get('status')}'.")

    # A verified archive left by an interrupted extraction is reused without a new download.
    reuse = False
    if archive_path.is_file():
        try:
            verify_file(archive_path, size, digest)
            reuse = True
        except VerificationError:
            pass
    if reuse:
        say(f"Reusing the verified archive {archive_path}.")
    else:
        consent = ask_consent("Download and extract it now? [y/N] ", assume_yes, stdin, output)
        if consent == "not-interactive":
            say("Not downloading: standard input is not a terminal. Rerun with --yes to consent.")
            return EXIT_NOT_INTERACTIVE
        if consent == "no":
            say("Download declined.")
            return EXIT_DECLINED
        data_dir.mkdir(parents=True, exist_ok=True)
        needed = size + extracted_size
        free = shutil.disk_usage(data_dir).free
        if free < needed:
            raise PhantomDataError(f"not enough free space in {data_dir}: "
                                   f"{human_size(needed)} needed, {human_size(free)} free")
        say(f"Downloading {manifest['archive_filename']} ...")
        download_archive(direct_url, archive_path, size, digest)
        say("Archive size and SHA-256 verified.")

    expected = {entry["path"]: entry.get("size_bytes") for entry in manifest["files"]}
    safe_extract(archive_path, data_dir, expected)
    present, problems = dataset_status(manifest, data_dir)
    if not present:
        raise VerificationError("extracted files do not match the manifest: " + "; ".join(problems))
    if not keep_archive:
        archive_path.unlink()
    say(f"Phantom dataset '{name}' is ready in {data_dir}.")
    return EXIT_OK


def main(argv=None):
    """Command-line entry point; see the module docstring for the exit codes.

    Args:
        argv: Argument list without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        int: Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Download, verify and extract the phantom dataset described by phantom_dataset.json.",
        epilog="Exit codes: 0 ready, 1 error, 2 usage, 3 not published yet, 4 declined, "
               "5 no terminal and no --yes.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Dataset manifest (default: phantom_dataset.json beside this script).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Folder that receives the data (default: data/ beside this script).")
    parser.add_argument("--yes", action="store_true",
                        help="Consent to the download without a prompt (needed without a terminal).")
    parser.add_argument("--keep-archive", action="store_true",
                        help="Keep the verified zip archive after extraction.")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        return ensure_dataset(manifest, args.data_dir, assume_yes=args.yes, keep_archive=args.keep_archive,
                              manifest_path=args.manifest)
    except (PhantomDataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("\nInterrupted; partial files were removed.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
