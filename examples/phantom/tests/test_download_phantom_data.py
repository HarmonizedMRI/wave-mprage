"""Offline tests of examples/phantom/download_phantom_data.py.

Downloads use local ``file://`` URLs; no network access is needed. Run from
the repository root with ``python -m pytest examples/phantom/tests -q`` or
``python -m unittest discover -s examples/phantom/tests``.
"""

import hashlib
import io
import json
import os
import stat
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

FILES = {"scan/meas.dat": b"twix" * 4096, "scan/sequence.seq": b"[VERSION]\nmajor 1\n"}


class FakeTerminal(io.StringIO):
    """In-memory standard input that reports itself as a terminal."""

    def isatty(self):
        """Return True, as an interactive terminal would."""
        return True


class FakePipe(io.StringIO):
    """In-memory standard input that reports itself as a pipe."""

    def isatty(self):
        """Return False, as a pipe or a batch job would."""
        return False


def sha256(data):
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def write_zip(path, entries):
    """Write a zip archive of ``{name: bytes}`` entries and return its path."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def manifest_for(archive, files=FILES, url=None):
    """Return a published manifest that describes ``archive`` holding ``files``."""
    data = archive.read_bytes()
    return {
        "schema_version": 1,
        "name": "test-phantom",
        "description": "Synthetic test dataset.",
        "status": "published",
        "download_url": url if url is not None else archive.as_uri(),
        "archive_filename": "phantom.zip",
        "archive_size_bytes": len(data),
        "archive_sha256": sha256(data),
        "files": [{"role": None, "path": name, "size_bytes": len(content), "sha256": sha256(content)}
                  for name, content in files.items()],
    }


class DownloadTestCase(unittest.TestCase):
    """Temporary source and data folders plus helpers to run the command line."""

    def setUp(self):
        """Create a source archive outside the data folder."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "source").mkdir()
        self.data_dir = self.root / "data"
        self.archive = write_zip(self.root / "source" / "phantom.zip", FILES)

    def tearDown(self):
        """Remove the temporary folders."""
        self.tmp.cleanup()

    def run_main(self, manifest, *extra, stdin=None):
        """Write ``manifest``, run ``main`` with captured output and return ``(code, stdout, stderr)``."""
        manifest_path = self.root / "phantom_dataset.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdin", stdin if stdin is not None else FakePipe()), \
                mock.patch.object(sys, "stdout", stdout), mock.patch.object(sys, "stderr", stderr):
            code = dl.main(["--manifest", str(manifest_path), "--data-dir", str(self.data_dir), *extra])
        return code, stdout.getvalue(), stderr.getvalue()

    def assert_no_data(self):
        """Assert that no expected file, archive or partial file is in the data folder."""
        if self.data_dir.exists():
            leftovers = sorted(str(path.relative_to(self.data_dir)) for path in self.data_dir.rglob("*")
                               if path.is_file())
            self.assertEqual(leftovers, [])


class DropboxUrlTests(unittest.TestCase):
    """Conversion of Dropbox share links to direct downloads."""

    def test_legacy_s_link(self):
        """A /s/ link gets dl=1 in place of dl=0."""
        self.assertEqual(dl.dropbox_direct_url("https://www.dropbox.com/s/abc123/phantom.zip?dl=0"),
                         "https://www.dropbox.com/s/abc123/phantom.zip?dl=1")

    def test_scl_link_keeps_rlkey_and_st(self):
        """A /scl/fi/ link keeps rlkey and st in order and sets dl=1."""
        url = "https://www.dropbox.com/scl/fi/x1y2z3/phantom.zip?rlkey=key123abc&st=st456def&dl=0"
        self.assertEqual(dl.dropbox_direct_url(url),
                         "https://www.dropbox.com/scl/fi/x1y2z3/phantom.zip?rlkey=key123abc&st=st456def&dl=1")

    def test_missing_dl_is_appended(self):
        """Links without dl, with or without www, get dl=1 appended."""
        self.assertEqual(dl.dropbox_direct_url("https://www.dropbox.com/scl/fi/x1y2z3/phantom.zip?rlkey=k1"),
                         "https://www.dropbox.com/scl/fi/x1y2z3/phantom.zip?rlkey=k1&dl=1")
        self.assertEqual(dl.dropbox_direct_url("https://dropbox.com/s/abc123/phantom.zip"),
                         "https://dropbox.com/s/abc123/phantom.zip?dl=1")

    def test_other_hosts_are_unchanged(self):
        """Non-Dropbox URLs pass through unchanged."""
        for url in ("https://example.org/files/phantom.zip?download=1", "file:///data/phantom.zip",
                    "https://dl.dropboxusercontent.com/s/abc123/phantom.zip"):
            self.assertEqual(dl.dropbox_direct_url(url), url)

    def test_folder_links_are_rejected(self):
        """Folder links cannot be checked against one archive checksum."""
        for url in ("https://www.dropbox.com/scl/fo/abc/def?rlkey=k&dl=0", "https://www.dropbox.com/sh/abc/def"):
            with self.assertRaises(dl.ManifestError):
                dl.dropbox_direct_url(url)


class PublicationTests(DownloadTestCase):
    """Behaviour while the dataset has no download link."""

    def test_missing_url_exits_with_not_published_code(self):
        """download_url null gives exit code 3 and a clear message, without prompting."""
        manifest = manifest_for(self.archive)
        manifest.update(status="pending", download_url=None, archive_size_bytes=None, archive_sha256=None)
        code, out, _ = self.run_main(manifest, stdin=FakeTerminal("y\n"))
        self.assertEqual(code, dl.EXIT_NOT_PUBLISHED)
        self.assertIn("not published yet", out)
        self.assertIn("README.md", out)
        self.assertNotIn("[y/N]", out)
        self.assert_no_data()

    def test_repository_manifest_is_valid(self):
        """The repository manifest loads; while unpublished, main exits with code 3."""
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        if manifest["download_url"] is not None:
            self.skipTest("the phantom dataset is published")
        self.assertEqual(manifest["status"], "pending")
        code, out, _ = self.run_main(manifest)
        self.assertEqual(code, dl.EXIT_NOT_PUBLISHED)

    def test_published_manifest_needs_checksum(self):
        """A download_url without archive size and SHA-256 is rejected."""
        manifest = manifest_for(self.archive)
        manifest["archive_sha256"] = None
        with self.assertRaises(dl.ManifestError):
            dl.validate_manifest(manifest)

    def test_unsafe_manifest_paths_are_rejected(self):
        """Manifest file paths must be safe relative paths."""
        for path in ("../outside.dat", "/abs/meas.dat", "scan/../meas.dat", "C:/meas.dat", "scan\\meas.dat"):
            manifest = manifest_for(self.archive)
            manifest["files"][0]["path"] = path
            with self.assertRaises(dl.ManifestError, msg=path):
                dl.validate_manifest(manifest)


class DownloadTests(DownloadTestCase):
    """Download, verification and idempotence."""

    def test_download_extract_and_verify(self):
        """--yes downloads, verifies and extracts; the archive and .part files are removed."""
        code, out, _ = self.run_main(manifest_for(self.archive), "--yes")
        self.assertEqual(code, dl.EXIT_OK, out)
        for name, content in FILES.items():
            self.assertEqual((self.data_dir / name).read_bytes(), content)
        self.assertFalse((self.data_dir / "phantom.zip").exists())
        self.assertEqual(list(self.data_dir.rglob("*.part")), [])

    def test_keep_archive(self):
        """--keep-archive leaves the verified archive in the data folder."""
        code, _, _ = self.run_main(manifest_for(self.archive), "--yes", "--keep-archive")
        self.assertEqual(code, dl.EXIT_OK)
        self.assertEqual((self.data_dir / "phantom.zip").read_bytes(), self.archive.read_bytes())

    def test_present_data_are_not_downloaded_again(self):
        """A second run skips the download and, thanks to the stamp, re-hashing."""
        manifest = manifest_for(self.archive)
        self.assertEqual(self.run_main(manifest, "--yes")[0], dl.EXIT_OK)
        with mock.patch.object(dl, "download_archive", side_effect=AssertionError("downloaded again")), \
                mock.patch.object(dl, "sha256_file", side_effect=AssertionError("hashed again")):
            code, out, _ = self.run_main(manifest)
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("present and verified", out)

    def test_present_data_need_no_download_url(self):
        """Verified data are accepted even while the manifest has no link."""
        manifest = manifest_for(self.archive)
        self.assertEqual(self.run_main(manifest, "--yes")[0], dl.EXIT_OK)
        manifest["download_url"] = None
        self.assertEqual(self.run_main(manifest)[0], dl.EXIT_OK)

    def test_corrupted_file_is_replaced(self):
        """A file whose checksum no longer matches triggers a new download."""
        manifest = manifest_for(self.archive)
        self.assertEqual(self.run_main(manifest, "--yes")[0], dl.EXIT_OK)
        target = self.data_dir / "scan" / "meas.dat"
        target.write_bytes(b"x" * len(FILES["scan/meas.dat"]))
        # Same size; a distinct modification time invalidates the verification stamp.
        os.utime(target, (1_000_000, 1_000_000))
        present, problems = dl.dataset_status(manifest, self.data_dir)
        self.assertFalse(present)
        self.assertTrue(any("SHA-256 mismatch" in problem for problem in problems))
        self.assertEqual(self.run_main(manifest, "--yes")[0], dl.EXIT_OK)
        self.assertEqual(target.read_bytes(), FILES["scan/meas.dat"])

    def test_checksum_mismatch_is_rejected(self):
        """A wrong archive SHA-256 fails with exit code 1 and leaves nothing behind."""
        manifest = manifest_for(self.archive)
        manifest["archive_sha256"] = "0" * 64
        code, _, err = self.run_main(manifest, "--yes")
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("SHA-256 mismatch", err)
        self.assert_no_data()

    def test_size_mismatch_is_rejected(self):
        """Archives shorter or longer than the manifest size are rejected."""
        for delta in (1, -1):
            manifest = manifest_for(self.archive)
            manifest["archive_size_bytes"] += delta
            code, _, err = self.run_main(manifest, "--yes")
            self.assertEqual(code, dl.EXIT_ERROR, delta)
            self.assertIn("size mismatch", err)
            self.assert_no_data()

    def test_extracted_file_checksum_mismatch_is_rejected(self):
        """An archive whose files differ from the manifest checksums is rejected after extraction."""
        manifest = manifest_for(self.archive)
        manifest["files"][0]["sha256"] = "f" * 64
        code, _, err = self.run_main(manifest, "--yes")
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("SHA-256 mismatch", err)

    def test_html_page_is_rejected(self):
        """An HTML page (for example a private share link) is reported as such."""
        page = self.root / "source" / "page.html"
        page.write_bytes(b"<html>sign in</html>")
        manifest = manifest_for(self.archive, url=page.as_uri())
        code, _, err = self.run_main(manifest, "--yes")
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("HTML page", err)
        self.assert_no_data()


class ConsentTests(DownloadTestCase):
    """Prompting and refusal without a terminal."""

    def test_non_tty_without_yes_refuses(self):
        """Without a terminal and without --yes nothing is downloaded (exit code 5)."""
        with mock.patch.object(dl, "download_archive", side_effect=AssertionError("downloaded")):
            code, out, _ = self.run_main(manifest_for(self.archive), stdin=FakePipe("y\n"))
        self.assertEqual(code, dl.EXIT_NOT_INTERACTIVE)
        self.assertIn("--yes", out)
        self.assert_no_data()

    def test_prompt_declined(self):
        """Answering anything but yes declines (exit code 4)."""
        for answer in ("n\n", "\n", ""):
            code, out, _ = self.run_main(manifest_for(self.archive), stdin=FakeTerminal(answer))
            self.assertEqual(code, dl.EXIT_DECLINED, repr(answer))
            self.assertIn("[y/N]", out)
            self.assert_no_data()

    def test_prompt_accepted(self):
        """Answering yes on a terminal downloads the data."""
        code, out, _ = self.run_main(manifest_for(self.archive), stdin=FakeTerminal("yes\n"))
        self.assertEqual(code, dl.EXIT_OK, out)
        self.assertIn("test-phantom", out)
        self.assertTrue((self.data_dir / "scan" / "meas.dat").is_file())


class SafeExtractTests(DownloadTestCase):
    """Rejection of archive entries that could escape the data folder."""

    def patched_zip(self, safe_name, unsafe_name):
        """Return a zip whose entry ``safe_name`` is renamed to the equally long ``unsafe_name``."""
        self.assertEqual(len(safe_name), len(unsafe_name))
        path = write_zip(self.root / "source" / "unsafe.zip", {safe_name: b"payload"})
        path.write_bytes(path.read_bytes().replace(safe_name.encode(), unsafe_name.encode()))
        return path

    def assert_rejected(self, archive):
        """Assert that extraction raises UnsafeArchiveError and writes no file."""
        with self.assertRaises(dl.UnsafeArchiveError):
            dl.safe_extract(archive, self.data_dir)
        self.assert_no_data()
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["source"])

    def test_parent_traversal_is_rejected(self):
        """An entry with a '..' component is rejected."""
        self.assert_rejected(self.patched_zip("aa/evil.txt", "../evil.txt"))

    def test_nested_traversal_is_rejected(self):
        """A '..' component inside the path is rejected too."""
        self.assert_rejected(self.patched_zip("scan/aa/evil.txt", "scan/../evil.txt"))

    def test_absolute_path_is_rejected(self):
        """An absolute entry name is rejected."""
        self.assert_rejected(self.patched_zip("xabs.txt", "/abs.txt"))

    def test_symlink_is_rejected(self):
        """A symbolic-link entry is rejected."""
        path = self.root / "source" / "link.zip"
        with zipfile.ZipFile(path, "w") as archive:
            info = zipfile.ZipInfo("scan/link")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "/etc/passwd")
        self.assert_rejected(path)

    def test_unlisted_entry_is_rejected(self):
        """With a manifest file list, extra entries are rejected before anything is written."""
        archive = write_zip(self.root / "source" / "extra.zip", dict(FILES, **{"scan/extra.txt": b"x"}))
        with self.assertRaises(dl.UnsafeArchiveError):
            dl.safe_extract(archive, self.data_dir, {name: len(data) for name, data in FILES.items()})
        self.assert_no_data()

    def test_unsafe_archive_fails_the_command(self):
        """A traversal entry fails the command line with exit code 1 even with a matching checksum."""
        archive = self.patched_zip("aa/evil.txt", "../evil.txt")
        manifest = manifest_for(archive, files={"aa/evil.txt": b"payload"})
        code, _, err = self.run_main(manifest, "--yes")
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("unsafe archive entry", err)
        self.assertFalse((self.root / "evil.txt").exists())


if __name__ == "__main__":
    unittest.main()
