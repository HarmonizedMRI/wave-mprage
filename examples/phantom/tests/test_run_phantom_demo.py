"""Tests of examples/phantom/run_phantom_demo.py with this repository's manifest.

No reconstruction is run: ``subprocess.run`` is replaced wherever a test can
reach it. Run from the repository root with
``python -m pytest examples/phantom/tests -q`` or
``python -m unittest discover -s examples/phantom/tests``.
"""

import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
PHANTOM_DIR = REPO_ROOT / "examples" / "phantom"
for _path in (PHANTOM_DIR, REPO_ROOT / "recon"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import download_phantom_data as dl  # noqa: E402
import run_phantom_demo as demo  # noqa: E402

# Repository-specific expectations, verified against the CLI's argparse below.
CLI_SCRIPT = "recon/recon_wave_mprage_from_twix_integrated_nifti.py"
CLI_MODULE = "recon_wave_mprage_from_twix_integrated_nifti"
INPUT_FLAGS = {"twix": "--twix", "seq": "--seq"}
OUTPUT_FLAG = "--out"
FIXED_ARGUMENTS = ["--wave-mode", "auto"]
EXTRA_ARGUMENTS = ["--no-resume"]
EXPECTED_SETTINGS = {"mode": "auto", "resume": False}
NEEDS_BART_AND_GPU = True


def parse_with_cli(arguments):
    """Parse reconstruction arguments with the reconstruction CLI's own parser.

    Args:
        arguments: Command-line arguments after the script path.

    Returns:
        tuple[dict[str, str], str, argparse.Namespace]: Input path per role,
        output folder and the parsed namespace.

    Raises:
        ImportError: When the reconstruction dependencies are not installed.
    """
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    cli = importlib.import_module(CLI_MODULE)
    with mock.patch.object(sys, "argv", [CLI_SCRIPT, *arguments]):
        namespace = cli._parse_cli_args()
    return {"twix": str(namespace.twix), "seq": str(namespace.seq)}, str(namespace.out), namespace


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


class DemoTestCase(unittest.TestCase):
    """Repository manifest, temporary data and output folders."""

    def setUp(self):
        """Load the manifest and create the temporary folders."""
        self.manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_dir = self.root / "data"
        self.output_dir = self.root / "output"
        self.files = {entry["role"]: entry["path"] for entry in self.manifest["files"] if entry.get("role")}

    def tearDown(self):
        """Remove the temporary folders."""
        self.tmp.cleanup()

    def local_manifest(self):
        """Write a copy of the manifest without file checksums and return its path.

        Placeholder files then count as present when they exist, whatever
        the published sizes and checksums are.
        """
        manifest = json.loads(json.dumps(self.manifest))
        for entry in manifest["files"]:
            entry["size_bytes"] = entry["sha256"] = None
        path = self.root / "phantom_dataset.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def create_placeholder_data(self):
        """Create empty files at every manifest path in the data folder."""
        for entry in self.manifest["files"]:
            path = self.data_dir / entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    def run_main(self, *argv, stdin=None, checks=(), run_result=None):
        """Run ``demo.main`` with stubbed checks and subprocess; return ``(code, stdout, stderr, run_mock)``."""
        stdout, stderr = io.StringIO(), io.StringIO()
        run_mock = mock.Mock(side_effect=AssertionError("the reconstruction was started"))
        if run_result is not None:
            run_mock = mock.Mock(return_value=run_result)
        with mock.patch.object(demo, "check_prerequisites", return_value=list(checks)), \
                mock.patch.object(demo.subprocess, "run", run_mock), \
                mock.patch.object(sys, "stdin", stdin if stdin is not None else FakePipe()), \
                mock.patch.object(sys, "stdout", stdout), mock.patch.object(sys, "stderr", stderr):
            code = demo.main(["--data-dir", str(self.data_dir), "--output-dir", str(self.output_dir), *argv])
        return code, stdout.getvalue(), stderr.getvalue(), run_mock


class CommandTests(DemoTestCase):
    """Command construction from the manifest."""

    def test_manifest_maps_roles_to_cli_flags(self):
        """The manifest names this repository's CLI, flags, arguments and requirements."""
        recon = demo.validate_reconstruction(self.manifest)
        self.assertEqual(recon["script"], CLI_SCRIPT)
        self.assertEqual({spec["role"]: spec["flag"] for spec in recon["inputs"]}, INPUT_FLAGS)
        self.assertEqual(recon["output_flag"], OUTPUT_FLAG)
        self.assertEqual(recon["arguments"], FIXED_ARGUMENTS)
        requirements = recon["requirements"]
        names = [executable["name"] for executable in requirements["executables"]]
        self.assertEqual("bart" in names, NEEDS_BART_AND_GPU)
        self.assertEqual(requirements["nvidia_gpu"], NEEDS_BART_AND_GPU)
        for module in requirements["python_modules"]:
            self.assertTrue(module.isidentifier(), module)

    def test_default_command_uses_repository_relative_paths(self):
        """With the default folders, the command is relative to the repository root."""
        command = demo.build_command(self.manifest, dl.DEFAULT_DATA_DIR, demo.DEFAULT_OUTPUT_DIR, python="python")
        expected = ["python", CLI_SCRIPT]
        for role, flag in INPUT_FLAGS.items():
            expected += [flag, f"examples/phantom/data/{self.files[role]}"]
        expected += [OUTPUT_FLAG, "examples/phantom/output", *FIXED_ARGUMENTS]
        self.assertEqual(command, expected)

    def test_outside_paths_are_absolute_and_extras_are_appended(self):
        """Folders outside the repository stay absolute; extra arguments come last."""
        command = demo.build_command(self.manifest, self.data_dir, self.output_dir, python="python",
                                     extra_args=EXTRA_ARGUMENTS)
        for role, flag in INPUT_FLAGS.items():
            self.assertEqual(command[command.index(flag) + 1], str(self.data_dir / self.files[role]))
        self.assertEqual(command[command.index(OUTPUT_FLAG) + 1], str(self.output_dir))
        self.assertEqual(command[-len(EXTRA_ARGUMENTS):], EXTRA_ARGUMENTS)
        self.assertEqual(command[0], "python")

    def test_command_is_accepted_by_the_cli_parser(self):
        """The reconstruction CLI's own argparse accepts the demo command."""
        command = demo.build_command(self.manifest, self.data_dir, self.output_dir, python="python",
                                     extra_args=EXTRA_ARGUMENTS)
        try:
            inputs, output, namespace = parse_with_cli(command[2:])
        except ImportError as exc:
            self.skipTest(f"reconstruction dependencies are not installed: {exc}")
        for role in INPUT_FLAGS:
            self.assertEqual(inputs[role], str(self.data_dir / self.files[role]))
        self.assertEqual(output, str(self.output_dir))
        for name, value in EXPECTED_SETTINGS.items():
            self.assertEqual(getattr(namespace, name), value, name)

    def test_environment_defaults(self):
        """Environment defaults fill unset variables only and expand {python}."""
        defaults = self.manifest["reconstruction"].get("environment_defaults", {})
        with mock.patch.dict(os.environ, {name: "" for name in defaults}):
            environment, applied = demo.command_environment(self.manifest, python="/opt/python")
        self.assertEqual(applied, {name: value.replace("{python}", "/opt/python")
                                   for name, value in defaults.items()})
        for name, value in applied.items():
            self.assertEqual(environment[name], value)
        with mock.patch.dict(os.environ, {name: "preset" for name in defaults}):
            _, applied = demo.command_environment(self.manifest, python="/opt/python")
        self.assertEqual(applied, {})


class PrerequisiteTests(unittest.TestCase):
    """Generic prerequisite checks with synthetic requirements."""

    def test_missing_module_and_executable(self):
        """Unknown modules and executables are reported as missing."""
        results = demo.check_prerequisites({
            "python_modules": ["json", "phantom_demo_missing_module"],
            "executables": [{"name": "phantom-demo-missing-tool", "env_var": "PHANTOM_DEMO_TOOL"}],
        })
        self.assertEqual([ok for ok, _ in results], [False, False])
        self.assertIn("phantom_demo_missing_module", results[0][1])
        self.assertIn("PHANTOM_DEMO_TOOL", results[1][1])

    def test_executable_probe_and_env_override(self):
        """The env_var override selects the executable whose probe output is checked."""
        spec = {"name": "phantom-demo-missing-tool", "env_var": "PHANTOM_DEMO_TOOL",
                "probe": ["-c", "print('CUDA=1')"], "probe_expect": "CUDA=1"}
        with mock.patch.dict(os.environ, {"PHANTOM_DEMO_TOOL": sys.executable}):
            self.assertTrue(demo.check_prerequisites({"executables": [spec]})[0][0])
            spec = dict(spec, probe=["-c", "print('CUDA=0')"], probe_hint="no CUDA support")
            ok, message = demo.check_prerequisites({"executables": [spec]})[0]
        self.assertFalse(ok)
        self.assertIn("no CUDA support", message)

    def test_gpu_check_without_nvidia_smi(self):
        """Without nvidia-smi the GPU check fails."""
        with mock.patch.object(demo.shutil, "which", return_value=None):
            ok, message = demo.check_prerequisites({"nvidia_gpu": True})[0]
        self.assertFalse(ok)
        self.assertIn("NVIDIA GPU", message)


class MainTests(DemoTestCase):
    """Dry run, prompts and the guarded run."""

    def test_dry_run_prints_command_and_runs_nothing(self):
        """--dry-run prints the command, downloads nothing and exits 0 without a terminal."""
        with mock.patch.object(dl, "ensure_dataset", side_effect=AssertionError("download offered")):
            code, out, _, run_mock = self.run_main("--dry-run")
        self.assertEqual(code, 0)
        self.assertIn(CLI_SCRIPT, out)
        for flag in [*INPUT_FLAGS.values(), OUTPUT_FLAG]:
            self.assertIn(flag, out)
        self.assertIn("Dry run", out)
        if self.manifest["download_url"] is None:
            self.assertIn("not published yet", out)
        run_mock.assert_not_called()

    def test_dry_run_appends_arguments_after_double_dash(self):
        """Arguments after '--' end the printed command."""
        code, out, _, _ = self.run_main("--dry-run", "--", *EXTRA_ARGUMENTS)
        self.assertEqual(code, 0)
        command_line = next(line for line in out.splitlines() if CLI_SCRIPT in line)
        self.assertTrue(command_line.rstrip().endswith(" ".join(EXTRA_ARGUMENTS)), command_line)

    def test_dry_run_reports_missing_prerequisites(self):
        """Missing prerequisites are listed but do not fail a dry run."""
        code, out, _, _ = self.run_main("--dry-run", checks=[(False, "'bart' not found on PATH")])
        self.assertEqual(code, 0)
        self.assertIn("[MISSING] 'bart' not found on PATH", out)

    def test_missing_prerequisite_stops_before_download(self):
        """A real run stops with exit code 6 before offering the download."""
        with mock.patch.object(dl, "ensure_dataset", side_effect=AssertionError("download offered")):
            code, _, err, run_mock = self.run_main("--yes", checks=[(False, "'bart' not found on PATH")])
        self.assertEqual(code, demo.EXIT_PREREQUISITES)
        self.assertIn("missing prerequisites", err)
        run_mock.assert_not_called()

    def test_unpublished_dataset_stops_before_running(self):
        """Without data and without a link, the demo exits with code 3."""
        if self.manifest["download_url"] is not None:
            self.skipTest("the phantom dataset is published")
        code, out, _, run_mock = self.run_main("--yes")
        self.assertEqual(code, dl.EXIT_NOT_PUBLISHED)
        self.assertIn("not published yet", out)
        run_mock.assert_not_called()

    def test_run_after_consent(self):
        """With data present and --yes, the command runs once from the repository root."""
        self.create_placeholder_data()
        manifest_path = self.local_manifest()
        result = subprocess.CompletedProcess(args=[], returncode=0)
        code, _, _, run_mock = self.run_main("--yes", "--manifest", str(manifest_path), run_result=result)
        self.assertEqual(code, 0)
        run_mock.assert_called_once()
        args, kwargs = run_mock.call_args
        expected = demo.build_command(dl.load_manifest(manifest_path), self.data_dir, self.output_dir)
        self.assertEqual(args[0], expected)
        self.assertEqual(kwargs["cwd"], demo.REPO_ROOT)

    def test_reconstruction_exit_code_is_returned(self):
        """A failing reconstruction's exit code is passed on."""
        self.create_placeholder_data()
        result = subprocess.CompletedProcess(args=[], returncode=7)
        code, _, _, _ = self.run_main("--yes", "--manifest", str(self.local_manifest()), run_result=result)
        self.assertEqual(code, 7)

    def test_run_without_terminal_needs_yes(self):
        """Without a terminal and without --yes the reconstruction is not started (exit code 5)."""
        self.create_placeholder_data()
        code, out, _, run_mock = self.run_main("--manifest", str(self.local_manifest()), stdin=FakePipe("y\n"))
        self.assertEqual(code, dl.EXIT_NOT_INTERACTIVE)
        self.assertIn("--yes", out)
        run_mock.assert_not_called()

    def test_run_declined_at_prompt(self):
        """Declining the prompt does not start the reconstruction (exit code 4)."""
        self.create_placeholder_data()
        code, out, _, run_mock = self.run_main("--manifest", str(self.local_manifest()),
                                               stdin=FakeTerminal("n\n"))
        self.assertEqual(code, dl.EXIT_DECLINED)
        self.assertIn("[y/N]", out)
        run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
