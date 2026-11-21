"""Offline tests of examples/phantom/prepare_phantom_release.py.

Run from the repository root with ``python -m pytest examples/phantom/tests -q``
or ``python -m unittest discover -s examples/phantom/tests``.
"""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PHANTOM_DIR = Path(__file__).resolve().parents[1]
if str(PHANTOM_DIR) not in sys.path:
    sys.path.insert(0, str(PHANTOM_DIR))

import download_phantom_data as dl  # noqa: E402
import prepare_phantom_release as release  # noqa: E402

SOURCE_FILES = {
    "meas_phantom.dat": b"\x00\x01twix" * 3000,
    "phantom.seq": b"[VERSION]\nmajor 1\n",
    "notes/info.txt": b"phantom notes\n",
}


def pending_manifest():
    """Return a pending manifest with twix and seq input roles and placeholder files."""
    return {
        "schema_version": 1,
        "name": "test-phantom",
        "description": "Synthetic test dataset.",
        "status": "pending",
        "download_url": None,
        "archive_filename": "test-phantom-v1.zip",
        "archive_size_bytes": None,
        "archive_sha256": None,
        "files": [
            {"role": "twix", "path": "placeholder.dat", "size_bytes": None, "sha256": None,
             "description": "TWIX description"},
            {"role": "seq", "path": "placeholder.seq", "size_bytes": None, "sha256": None,
             "description": "Sequence description"},
        ],
        "reconstruction": {
            "inputs": [
                {"role": "twix", "flag": "--twix", "pattern": "*.dat"},
                {"role": "seq", "flag": "--seq", "pattern": "*.seq"},
            ],
        },
    }


class ReleaseTestCase(unittest.TestCase):
    """Temporary source folder, archive folders and manifest."""

    def setUp(self):
        """Write the source files, two archive folders and the manifest."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "release"
        for name, content in SOURCE_FILES.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.archives = self.root / "archives"
        self.archives.mkdir()
        self.manifest_path = self.root / "phantom_dataset.json"
        self.manifest_path.write_text(json.dumps(pending_manifest(), indent=2) + "\n", encoding="utf-8")

    def tearDown(self):
        """Remove the temporary folders."""
        self.tmp.cleanup()

    def run_main(self, *extra, archive_dir=None):
        """Run ``main`` with captured output and return ``(code, stdout, stderr)``."""
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = [str(self.source), "--archive-dir", str(archive_dir or self.archives),
                "--manifest", str(self.manifest_path), *extra]
        with mock.patch.object(sys, "stdout", stdout), mock.patch.object(sys, "stderr", stderr):
            code = release.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def manifest(self):
        """Return the manifest as currently written."""
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))


class DeterministicArchiveTests(ReleaseTestCase):
    """Archive bytes depend only on file names and contents."""

    def test_archive_is_reproducible(self):
        """Two builds with different file times give identical archives with sorted, fixed entries."""
        self.assertEqual(self.run_main()[0], 0)
        first = (self.archives / "test-phantom-v1.zip").read_bytes()
        for path in self.source.rglob("*"):
            os.utime(path, (2_000_000_000, 2_000_000_000))
        second_dir = self.root / "archives2"
        second_dir.mkdir()
        self.manifest_path.write_text(json.dumps(pending_manifest()), encoding="utf-8")
        self.assertEqual(self.run_main(archive_dir=second_dir)[0], 0)
        self.assertEqual((second_dir / "test-phantom-v1.zip").read_bytes(), first)
        with zipfile.ZipFile(second_dir / "test-phantom-v1.zip") as archive:
            infos = archive.infolist()
        self.assertEqual([info.filename for info in infos], sorted(SOURCE_FILES))
        for info in infos:
            self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
            self.assertEqual(info.external_attr >> 16, release.FILE_MODE)

    def test_stored_archive(self):
        """--compression store writes uncompressed entries."""
        self.assertEqual(self.run_main("--compression", "store")[0], 0)
        with zipfile.ZipFile(self.archives / "test-phantom-v1.zip") as archive:
            self.assertEqual({info.compress_type for info in archive.infolist()}, {zipfile.ZIP_STORED})


class ManifestUpdateTests(ReleaseTestCase):
    """Filling the manifest and handing the result to the downloader."""

    def test_manifest_is_filled_except_download_url(self):
        """Sizes, checksums, roles and descriptions are filled; download_url stays null."""
        code, out, err = self.run_main()
        self.assertEqual(code, 0, err)
        manifest = self.manifest()
        archive = self.archives / "test-phantom-v1.zip"
        self.assertIsNone(manifest["download_url"])
        self.assertEqual(manifest["status"], "pending")
        self.assertEqual(manifest["archive_size_bytes"], archive.stat().st_size)
        self.assertEqual(manifest["archive_sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
        files = {entry["path"]: entry for entry in manifest["files"]}
        self.assertEqual(sorted(files), sorted(SOURCE_FILES))
        for name, content in SOURCE_FILES.items():
            self.assertEqual(files[name]["size_bytes"], len(content))
            self.assertEqual(files[name]["sha256"], hashlib.sha256(content).hexdigest())
        self.assertEqual(files["meas_phantom.dat"]["role"], "twix")
        self.assertEqual(files["meas_phantom.dat"]["description"], "TWIX description")
        self.assertEqual(files["phantom.seq"]["role"], "seq")
        self.assertIsNone(files["notes/info.txt"]["role"])
        self.assertIn("Upload test-phantom-v1.zip to Dropbox", out)
        self.assertIn('"download_url"', out)
        dl.validate_manifest(manifest)

    def test_release_round_trip_through_downloader(self):
        """After adding a (local) link, the downloader accepts the prepared archive."""
        self.assertEqual(self.run_main()[0], 0)
        manifest = self.manifest()
        manifest["download_url"] = (self.archives / "test-phantom-v1.zip").as_uri()
        manifest["status"] = "published"
        data_dir = self.root / "data"
        with mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "stderr", io.StringIO()):
            code = dl.ensure_dataset(manifest, data_dir, assume_yes=True)
        self.assertEqual(code, dl.EXIT_OK)
        for name, content in SOURCE_FILES.items():
            self.assertEqual((data_dir / name).read_bytes(), content)

    def test_existing_archive_needs_force(self):
        """An existing archive is replaced only with --force."""
        self.assertEqual(self.run_main()[0], 0)
        code, _, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("--force", err)
        self.assertEqual(self.run_main("--force")[0], 0)


class RoleAndSourceTests(ReleaseTestCase):
    """Role assignment and rejected source folders."""

    def test_ambiguous_role_needs_explicit_assignment(self):
        """Two files matching a role pattern require --role."""
        (self.source / "second.dat").write_bytes(b"other")
        code, _, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("--role twix=", err)
        self.assertFalse((self.archives / "test-phantom-v1.zip").exists())
        self.assertEqual(self.run_main("--role", "twix=meas_phantom.dat")[0], 0)
        roles = {entry["path"]: entry["role"] for entry in self.manifest()["files"]}
        self.assertEqual(roles["meas_phantom.dat"], "twix")
        self.assertIsNone(roles["second.dat"])

    def test_unknown_role_is_rejected(self):
        """--role with a role the manifest does not define is an error."""
        code, _, err = self.run_main("--role", "calibration=meas_phantom.dat")
        self.assertEqual(code, 1)
        self.assertIn("unknown roles", err)

    def test_symlink_in_source_is_rejected(self):
        """Symbolic links are not archived."""
        (self.source / "link.dat").symlink_to(self.source / "meas_phantom.dat")
        code, _, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("symbolic link", err)

    def test_hidden_file_is_rejected(self):
        """Hidden files such as .DS_Store must be removed first."""
        (self.source / ".DS_Store").write_bytes(b"x")
        code, _, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("hidden entry", err)

    def test_archive_folder_inside_source_is_rejected(self):
        """The archive must not be written into the folder it packages."""
        inside = self.source / "out"
        inside.mkdir()
        code, _, err = self.run_main(archive_dir=inside)
        self.assertEqual(code, 1)
        self.assertIn("outside the source folder", err)


if __name__ == "__main__":
    unittest.main()
