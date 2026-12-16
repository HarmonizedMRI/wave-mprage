#!/usr/bin/env python3
"""Package a folder of phantom files for release and fill the manifest (maintainer tool).

The archive is deterministic: entries are sorted by relative path, carry a
fixed timestamp (1980-01-01 00:00:00), fixed permissions (0644) and no
directory entries, so the same files give the same archive bytes with the
same zlib (``--compression store`` is byte-identical everywhere). The script
computes the size and SHA-256 of the archive and of every file, assigns the
reconstruction input roles, and writes the archive name, sizes, checksums and
file list into ``phantom_dataset.json``. It does not touch ``download_url``;
it sets ``status`` to ``"pending"`` until the archive is uploaded and the
link added.

Input roles come from ``reconstruction.inputs`` of the manifest: each role is
the one file whose name matches its ``pattern``, unless ``--role
ROLE=RELATIVE_PATH`` names the file.

Exit codes: 0 success, 1 error, 2 invalid command-line arguments.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

# The shared downloader module lives beside this script; make it importable
# even when the interpreter does not put the script folder on sys.path.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_phantom_data import (  # noqa: E402
    CHUNK_BYTES,
    DEFAULT_MANIFEST,
    ManifestError,
    PhantomDataError,
    human_size,
    load_manifest,
    relative_path_problem,
    sha256_file,
    validate_manifest,
)

FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
FILE_MODE = stat.S_IFREG | 0o644
UNIX_SYSTEM = 3
COMPRESSION = {"deflate": zipfile.ZIP_DEFLATED, "store": zipfile.ZIP_STORED}


def collect_release_files(source_dir):
    """List the regular files below a folder in sorted relative-path order.

    Args:
        source_dir: Folder that holds exactly the files to publish.

    Returns:
        list[tuple[str, Path]]: ``(relative POSIX path, absolute path)`` pairs.

    Raises:
        PhantomDataError: When the folder is missing or empty, or holds a
            symbolic link, a hidden entry (name starting with '.'), a special
            file, or a name that is not a safe relative path.
    """
    root = Path(source_dir)
    if not root.is_dir():
        raise PhantomDataError(f"source folder not found: {root}")
    files = []

    def walk(directory, prefix):
        """Add the files of ``directory`` (relative prefix ``prefix``) to ``files``."""
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            relative = prefix + entry.name
            if entry.name.startswith("."):
                raise PhantomDataError(f"hidden entry {relative!r} in the source folder; remove it first")
            if entry.is_symlink():
                raise PhantomDataError(f"symbolic link {relative!r} in the source folder; copy the file instead")
            if entry.is_dir(follow_symlinks=False):
                walk(entry.path, relative + "/")
            elif entry.is_file(follow_symlinks=False):
                problem = relative_path_problem(relative)
                if problem:
                    raise PhantomDataError(f"file name {relative!r} {problem}")
                files.append((relative, Path(entry.path).absolute()))
            else:
                raise PhantomDataError(f"special file {relative!r} in the source folder")

    walk(root, "")
    if not files:
        raise PhantomDataError(f"no files in {root}")
    files.sort(key=lambda item: item[0])
    return files


def parse_role_overrides(values):
    """Parse ``--role ROLE=RELATIVE_PATH`` options.

    Args:
        values: Option strings.

    Returns:
        dict[str, str]: Role to relative path.

    Raises:
        PhantomDataError: For a value without '=', an empty part or a repeated role.
    """
    overrides = {}
    for value in values:
        role, separator, path = value.partition("=")
        if not separator or not role or not path:
            raise PhantomDataError(f"--role expects ROLE=RELATIVE_PATH, got {value!r}")
        if role in overrides:
            raise PhantomDataError(f"--role {role} is given twice")
        overrides[role] = path
    return overrides


def assign_roles(manifest, relative_paths, overrides):
    """Map each reconstruction input role of the manifest to one release file.

    Args:
        manifest: Manifest whose ``reconstruction.inputs`` lists dictionaries
            with ``role`` and an optional file-name ``pattern``.
        relative_paths: Relative paths of the release files.
        overrides: Role to relative path from ``--role``.

    Returns:
        dict[str, str]: Relative path to role, for the files that have one.

    Raises:
        PhantomDataError: When a role matches no file or several files, an
            override names an unknown role or file, or one file gets two roles.
    """
    inputs = manifest.get("reconstruction", {}).get("inputs", [])
    known = {spec.get("role") for spec in inputs}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise PhantomDataError(f"--role names unknown roles {unknown}; the manifest defines {sorted(known)}")
    roles = {}
    for spec in inputs:
        role = spec["role"]
        if role in overrides:
            relative = overrides[role]
            if relative not in relative_paths:
                raise PhantomDataError(f"--role {role}={relative}: no such file in the source folder")
        else:
            pattern = spec.get("pattern")
            matches = [path for path in relative_paths
                       if pattern and fnmatch.fnmatchcase(PurePosixPath(path).name, pattern)]
            if len(matches) != 1:
                raise PhantomDataError(
                    f"role {role!r}: {len(matches)} files match {pattern!r} ({', '.join(matches) or 'none'}); "
                    f"pass --role {role}=RELATIVE_PATH")
            relative = matches[0]
        if relative in roles:
            raise PhantomDataError(f"{relative} is assigned to both {roles[relative]!r} and {role!r}")
        roles[relative] = role
    return roles


def write_deterministic_zip(files, archive_path, compression="deflate"):
    """Write the files into a zip archive whose bytes depend only on their names and contents.

    Args:
        files: ``(relative path, absolute path)`` pairs in archive order.
        archive_path: Archive to create; written as ``<name>.part`` first.
        compression: ``"deflate"`` or ``"store"``.

    Returns:
        dict[str, tuple[int, str]]: Relative path to ``(size in bytes, SHA-256)``
        of each file, computed while it is archived.

    Raises:
        PhantomDataError: When a file changes size while it is archived.

    Side effects:
        Creates ``archive_path``; the ``.part`` file is removed on failure.
    """
    archive_path = Path(archive_path)
    part = archive_path.with_name(archive_path.name + ".part")
    records = {}
    try:
        with zipfile.ZipFile(part, "w", compression=COMPRESSION[compression], allowZip64=True) as archive:
            for relative, path in files:
                # Fixed metadata keeps the archive independent of file times, owner and platform.
                info = zipfile.ZipInfo(relative, date_time=FIXED_DATE_TIME)
                info.compress_type = COMPRESSION[compression]
                info.create_system = UNIX_SYSTEM
                info.external_attr = FILE_MODE << 16
                size = path.stat().st_size
                info.file_size = size
                digest = hashlib.sha256()
                copied = 0
                with path.open("rb") as source, archive.open(info, "w") as sink:
                    for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                        digest.update(block)
                        sink.write(block)
                        copied += len(block)
                if copied != size:
                    raise PhantomDataError(f"{relative} changed size while it was archived")
                records[relative] = (size, digest.hexdigest())
        os.replace(part, archive_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return records


def update_manifest(manifest, archive_name, archive_size, archive_sha256, records, roles):
    """Return the manifest with the release fields filled.

    Descriptions of existing file entries are kept: by role for input files,
    by path for other files. ``download_url`` is not changed.

    Args:
        manifest: Current manifest.
        archive_name: Archive file name.
        archive_size: Archive size in bytes.
        archive_sha256: Archive SHA-256.
        records: Relative path to ``(size, sha256)``.
        roles: Relative path to role.

    Returns:
        dict: Updated copy of the manifest with ``status`` set to ``"pending"``.
    """
    updated = dict(manifest)
    by_role = {entry["role"]: entry for entry in manifest.get("files", []) if entry.get("role")}
    by_path = {entry["path"]: entry for entry in manifest.get("files", [])}
    files = []
    for relative in sorted(records):
        size, digest = records[relative]
        role = roles.get(relative)
        previous = by_role.get(role) if role else by_path.get(relative)
        entry = {"role": role, "path": relative, "size_bytes": size, "sha256": digest}
        if previous and previous.get("description"):
            entry["description"] = previous["description"]
        files.append(entry)
    updated["status"] = "pending"
    updated["archive_filename"] = archive_name
    updated["archive_size_bytes"] = archive_size
    updated["archive_sha256"] = archive_sha256
    updated["files"] = files
    return updated


def write_manifest(manifest, path):
    """Write the manifest as indented UTF-8 JSON with a final newline (via a temporary file)."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(part, path)


def main(argv=None):
    """Command-line entry point: build the archive, fill the manifest and print the next steps.

    Args:
        argv: Argument list without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        int: 0 on success, 1 on error (argparse exits with 2 on usage errors).

    Side effects:
        Writes the archive into ``--archive-dir`` and rewrites the manifest.
    """
    parser = argparse.ArgumentParser(
        description="Build the deterministic phantom release archive and fill phantom_dataset.json "
                    "(everything except download_url).")
    parser.add_argument("source_dir", type=Path,
                        help="Folder holding exactly the files to publish (de-identified).")
    parser.add_argument("--archive-dir", type=Path, required=True,
                        help="Existing folder, outside SOURCE_DIR, that receives the archive.")
    parser.add_argument("--archive-name",
                        help="Archive file name (default: archive_filename of the manifest).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Manifest to update (default: phantom_dataset.json beside this script).")
    parser.add_argument("--role", action="append", default=[], metavar="ROLE=RELATIVE_PATH",
                        help="Assign an input role to a file explicitly; repeat for several roles.")
    parser.add_argument("--compression", choices=sorted(COMPRESSION), default="deflate",
                        help="Zip compression (default: deflate; store is byte-identical on every platform).")
    parser.add_argument("--force", action="store_true", help="Replace an existing archive of the same name.")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        archive_name = args.archive_name or manifest["archive_filename"]
        if "/" in archive_name or "\\" in archive_name or not archive_name.endswith(".zip"):
            raise ManifestError("--archive-name must be a plain file name ending in .zip")
        source = Path(os.path.abspath(args.source_dir))
        archive_dir = Path(os.path.abspath(args.archive_dir))
        if not archive_dir.is_dir():
            raise PhantomDataError(f"archive folder not found: {archive_dir}")
        if archive_dir.resolve() == source.resolve() or source.resolve() in archive_dir.resolve().parents:
            raise PhantomDataError("the archive folder must lie outside the source folder")
        archive_path = archive_dir / archive_name
        if archive_path.exists() and not args.force:
            raise PhantomDataError(f"{archive_path} exists; pass --force to replace it")

        files = collect_release_files(source)
        roles = assign_roles(manifest, [relative for relative, _ in files], parse_role_overrides(args.role))
        print(f"Archiving {len(files)} files from {source} ...")
        records = write_deterministic_zip(files, archive_path, args.compression)
        archive_size = archive_path.stat().st_size
        archive_sha256 = sha256_file(archive_path)
        updated = update_manifest(manifest, archive_name, archive_size, archive_sha256, records, roles)
        validate_manifest(updated, source=str(args.manifest))
        write_manifest(updated, args.manifest)
    except (PhantomDataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"\nArchive: {archive_path}")
    print(f"  size    {human_size(archive_size)}")
    print(f"  sha256  {archive_sha256}")
    print("Files:")
    for entry in updated["files"]:
        print(f"  {entry['role'] or '-':<10} {entry['path']}  {entry['size_bytes']} bytes  {entry['sha256']}")
    print(f"\nUpdated {args.manifest}: archive and file fields filled, status \"pending\".")
    if updated.get("download_url"):
        print("Warning: download_url still holds the previous link; replace it after uploading this archive.")
    print(f"""
Next steps:
  1. Confirm that the TWIX headers are de-identified and that the .seq [DEFINITIONS] hold no local paths or user names.
  2. Upload {archive_name} to Dropbox.
  3. Create a share link that anyone with the link can view, and copy it.
  4. Paste the link into "download_url" in {args.manifest} and set "status" to "published".
  5. Test the link in an empty folder:
       python {Path(__file__).with_name('download_phantom_data.py')} --data-dir EMPTY_FOLDER --yes
  6. Run the demo on the downloaded data, record runtime and memory in the manifest, and commit it.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
