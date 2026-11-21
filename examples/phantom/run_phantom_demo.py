#!/usr/bin/env python3
"""Run the phantom reconstruction demo of this repository.

The steps follow ``phantom_dataset.json`` beside this script:

1. check the prerequisites of the reconstruction command (Python modules,
   executables such as BART, an NVIDIA GPU where the command needs one);
2. make sure the phantom data are present and verified, offering the
   download prompt of ``download_phantom_data.py`` when they are not;
3. build the reconstruction command from the manifest (input-file roles to
   command-line flags), print it, ask for confirmation and run it from the
   repository root.

``--dry-run`` prints the command without downloading or running anything.
Arguments after ``--`` are appended to the reconstruction command.

Exit codes: 0, 1, 3, 4 and 5 as in ``download_phantom_data.py``; 6 when a
prerequisite is missing; otherwise the exit code of the reconstruction.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# The shared downloader module lives beside this script; make it importable
# even when the interpreter does not put the script folder on sys.path.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import download_phantom_data as dl  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output"
EXIT_PREREQUISITES = 6


def validate_reconstruction(manifest):
    """Check the ``reconstruction`` section of the manifest.

    Args:
        manifest: Manifest validated by ``download_phantom_data.load_manifest``.

    Returns:
        dict: The ``reconstruction`` section.

    Raises:
        download_phantom_data.ManifestError: When the script path, an input
            role or flag, the output flag, the fixed arguments, the
            requirements or the environment defaults are malformed, or an
            input role is not assigned to exactly one file.
    """
    def fail(message):
        """Raise ManifestError for the reconstruction section."""
        raise dl.ManifestError(f"reconstruction section: {message}")

    recon = manifest.get("reconstruction")
    if not isinstance(recon, dict):
        fail("missing")
    problem = dl.relative_path_problem(recon.get("script"))
    if problem:
        fail(f"'script' {problem}")
    roles = [entry.get("role") for entry in manifest["files"] if entry.get("role")]
    inputs = recon.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        fail("'inputs' must be a non-empty list")
    for spec in inputs:
        if not isinstance(spec, dict) or not isinstance(spec.get("flag"), str) or not spec["flag"].startswith("--"):
            fail(f"input {spec!r} needs a 'flag' starting with '--'")
        if roles.count(spec.get("role")) != 1:
            fail(f"input role {spec.get('role')!r} must be assigned to exactly one file")
    if not isinstance(recon.get("output_flag"), str) or not recon["output_flag"].startswith("--"):
        fail("'output_flag' must start with '--'")
    arguments = recon.get("arguments", [])
    if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
        fail("'arguments' must be a list of strings")
    requirements = recon.get("requirements", {})
    if not isinstance(requirements, dict):
        fail("'requirements' must be an object")
    for module in requirements.get("python_modules", []):
        if not isinstance(module, str) or not module.isidentifier():
            fail(f"invalid Python module name {module!r}")
    for executable in requirements.get("executables", []):
        if not isinstance(executable, dict) or not isinstance(executable.get("name"), str):
            fail(f"executable {executable!r} needs a 'name'")
    defaults = recon.get("environment_defaults", {})
    if not isinstance(defaults, dict) or not all(isinstance(value, str) for value in defaults.values()):
        fail("'environment_defaults' must map names to strings")
    return recon


def check_prerequisites(requirements):
    """Check the software and hardware that the reconstruction command needs.

    Args:
        requirements: ``reconstruction.requirements`` of the manifest:
            ``python_modules`` (import names), ``executables`` (objects with
            ``name``, optional ``env_var`` that overrides the command, optional
            ``probe`` arguments whose output must contain ``probe_expect``,
            ``probe_hint`` and ``purpose``) and ``nvidia_gpu`` (bool).

    Returns:
        list[tuple[bool, str]]: One ``(ok, message)`` pair per check.

    Side effects:
        Runs each executable probe and ``nvidia-smi -L`` (30 s timeout each).
    """
    results = []
    modules = requirements.get("python_modules", [])
    if modules:
        missing = []
        for module in modules:
            try:
                found = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                missing.append(module)
        if missing:
            results.append((False, f"Python modules not importable by {sys.executable}: {', '.join(missing)}"))
        else:
            results.append((True, f"Python modules: {', '.join(modules)}"))

    for spec in requirements.get("executables", []):
        name = spec["name"]
        env_var = spec.get("env_var")
        command = os.environ.get(env_var) if env_var and os.environ.get(env_var) else name
        purpose = f" ({spec['purpose']})" if spec.get("purpose") else ""
        path = shutil.which(command)
        if path is None:
            hint = f"; set {env_var} to its path" if env_var else ""
            results.append((False, f"'{command}' not found on PATH{purpose}{hint}"))
            continue
        probe, expect = spec.get("probe"), spec.get("probe_expect")
        if probe and expect:
            try:
                completed = subprocess.run([path, *probe], capture_output=True, text=True, timeout=30)
                report = completed.stdout + completed.stderr
            except (OSError, subprocess.TimeoutExpired) as exc:
                report = str(exc)
            if expect not in report:
                hint = spec.get("probe_hint") or f"'{command} {' '.join(probe)}' does not report {expect}"
                results.append((False, f"{path}: {hint}"))
                continue
            results.append((True, f"{name}: {path} ({expect})"))
        else:
            results.append((True, f"{name}: {path}"))

    if requirements.get("nvidia_gpu"):
        smi = shutil.which("nvidia-smi")
        gpus = []
        if smi is not None:
            try:
                completed = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=30)
                gpus = [line.split(" (UUID")[0] for line in completed.stdout.splitlines() if line.startswith("GPU ")]
            except (OSError, subprocess.TimeoutExpired):
                gpus = []
        if gpus:
            results.append((True, f"NVIDIA GPU: {gpus[0]}" + (f" (+{len(gpus) - 1} more)" if len(gpus) > 1 else "")))
        else:
            results.append((False, "no NVIDIA GPU found (nvidia-smi -L); the default reconstruction path needs one"))
    return results


def display_path(path, repo_root=REPO_ROOT):
    """Return a path relative to the repository root when it lies inside it, else absolute.

    Args:
        path: File or folder path, absolute or relative to the working directory.
        repo_root: Repository root that the reconstruction runs from.

    Returns:
        str: Path string valid with the repository root as working directory.
    """
    absolute = Path(os.path.abspath(path))
    root = Path(os.path.abspath(repo_root))
    try:
        return str(absolute.relative_to(root))
    except ValueError:
        return str(absolute)


def build_command(manifest, data_dir, output_dir, *, repo_root=REPO_ROOT, python=None, extra_args=()):
    """Build the reconstruction command from the manifest.

    The command is ``python <script> <input flag> <file> ... <output flag>
    <output dir> <fixed arguments> <extra arguments>``, with the inputs in the
    order of ``reconstruction.inputs``.

    Args:
        manifest: Validated manifest.
        data_dir: Folder holding the extracted phantom files.
        output_dir: Reconstruction output folder.
        repo_root: Repository root; paths inside it are given relative to it.
        python: Interpreter; defaults to the one running this script.
        extra_args: Arguments appended at the end.

    Returns:
        list[str]: The command, to run with ``repo_root`` as working directory.

    Raises:
        download_phantom_data.ManifestError: When the reconstruction section
            is malformed or the script does not exist.
    """
    recon = validate_reconstruction(manifest)
    script = recon["script"]
    if not (Path(repo_root) / script).is_file():
        raise dl.ManifestError(f"reconstruction script not found: {Path(repo_root) / script}")
    files_by_role = {entry["role"]: entry["path"] for entry in manifest["files"] if entry.get("role")}
    command = [python or sys.executable, script]
    for spec in recon["inputs"]:
        path = Path(data_dir).joinpath(*files_by_role[spec["role"]].split("/"))
        command += [spec["flag"], display_path(path, repo_root)]
    command += [recon["output_flag"], display_path(output_dir, repo_root)]
    command += recon.get("arguments", [])
    command += list(extra_args)
    return command


def command_environment(manifest, python=None):
    """Return the environment of the reconstruction and the defaults applied to it.

    ``reconstruction.environment_defaults`` sets variables that are unset or
    empty; ``{python}`` in a value stands for the interpreter.

    Args:
        manifest: Validated manifest.
        python: Interpreter; defaults to the one running this script.

    Returns:
        tuple[dict[str, str], dict[str, str]]: Full environment and the
        variables set from the defaults.
    """
    environment = dict(os.environ)
    applied = {}
    for name, value in manifest["reconstruction"].get("environment_defaults", {}).items():
        if not environment.get(name):
            applied[name] = value.replace("{python}", python or sys.executable)
            environment[name] = applied[name]
    return environment, applied


def print_resource_notes(recon):
    """Print the runtime and memory notes of the reconstruction section."""
    resources = recon.get("resources", {})
    measured = {key: value for key, value in resources.items() if value is not None}
    if measured:
        print("Expected resources: " + ", ".join(f"{key} {value}" for key, value in measured.items()))
    elif resources:
        print("Expected resources: not measured on the phantom dataset yet.")
    for note in recon.get("notes", []):
        print(f"  - {note}")


def split_extra_arguments(argv):
    """Split the arguments at the first ``--``.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        tuple[list[str], list[str]]: Arguments of this script and arguments
        to append to the reconstruction command.
    """
    if "--" in argv:
        index = argv.index("--")
        return list(argv[:index]), list(argv[index + 1:])
    return list(argv), []


def main(argv=None):
    """Command-line entry point; see the module docstring for the steps and exit codes.

    Args:
        argv: Argument list without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        int: Process exit code.

    Side effects:
        May download the phantom data (after consent) and run the
        reconstruction (after confirmation), which writes to the output folder.
    """
    own_args, extra_args = split_extra_arguments(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Download the phantom dataset if needed and run this repository's reconstruction on it.",
        epilog="Arguments after '--' are appended to the reconstruction command. Exit codes: 0 success, "
               "1 error, 3 dataset not published yet, 4 declined, 5 no terminal and no --yes, "
               "6 missing prerequisite, otherwise the reconstruction's exit code.")
    parser.add_argument("--data-dir", type=Path, default=dl.DEFAULT_DATA_DIR,
                        help="Folder of the phantom data (default: examples/phantom/data/).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Reconstruction output folder (default: examples/phantom/output/).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the checks and the command; download and run nothing.")
    parser.add_argument("--yes", action="store_true",
                        help="Consent to the download and the run without prompts.")
    parser.add_argument("--manifest", type=Path, default=dl.DEFAULT_MANIFEST,
                        help="Dataset manifest (default: phantom_dataset.json beside this script).")
    args = parser.parse_args(own_args)

    try:
        manifest = dl.load_manifest(args.manifest)
        recon = validate_reconstruction(manifest)
    except dl.PhantomDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return dl.EXIT_ERROR
    data_dir = Path(os.path.abspath(args.data_dir))
    output_dir = Path(os.path.abspath(args.output_dir))
    print(f"Phantom demo: {manifest['name']} (dataset status: {manifest['status']})")

    # Check the software first, so that a missing tool is reported before a long download.
    print("Prerequisites:")
    checks = check_prerequisites(recon.get("requirements", {}))
    for ok, message in checks:
        print(f"  [{'ok' if ok else 'MISSING'}] {message}")
    missing = [message for ok, message in checks if not ok]
    if missing and not args.dry_run:
        print("Install the missing prerequisites (see README.md beside this script) and rerun. "
              "--dry-run prints the command regardless.", file=sys.stderr)
        return EXIT_PREREQUISITES

    try:
        present, problems = dl.dataset_status(manifest, data_dir)
        if present:
            print(f"Phantom data: present and verified in {data_dir}")
        elif args.dry_run:
            print(f"Phantom data: not present in {data_dir} ({'; '.join(problems)}).")
            if manifest.get("download_url") is None:
                dl.print_not_published(manifest, args.manifest)
            else:
                print("A run without --dry-run offers to download them.")
        else:
            code = dl.ensure_dataset(manifest, data_dir, assume_yes=args.yes, manifest_path=args.manifest)
            if code != dl.EXIT_OK:
                return code
        command = build_command(manifest, data_dir, output_dir, extra_args=extra_args)
    except (dl.PhantomDataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return dl.EXIT_ERROR

    environment, applied = command_environment(manifest)
    print(f"\nReconstruction command (working directory {REPO_ROOT}):")
    print("  " + shlex.join([f"{name}={value}" for name, value in applied.items()] + command))
    print_resource_notes(recon)
    if args.dry_run:
        print("\nDry run: nothing was downloaded or run.")
        return dl.EXIT_OK

    consent = dl.ask_consent("\nRun this reconstruction now? [y/N] ", args.yes)
    if consent == "not-interactive":
        print("Not running: standard input is not a terminal. Rerun with --yes to consent.")
        return dl.EXIT_NOT_INTERACTIVE
    if consent == "no":
        print("Reconstruction not started.")
        return dl.EXIT_DECLINED
    completed = subprocess.run(command, cwd=REPO_ROOT, env=environment)
    print(f"Reconstruction finished with exit code {completed.returncode}; outputs in {output_dir}")
    return completed.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
