# Phantom example

This example downloads a public Wave-MPRAGE phantom scan, after asking for
consent, and reconstructs it with
`recon/recon_wave_mprage_from_twix_integrated_nifti.py`.

| File | Purpose |
|---|---|
| `phantom_dataset.json` | dataset manifest: link, archive size and SHA-256, expected files, reconstruction arguments, runtime notes |
| `download_phantom_data.py` | asks for consent, downloads, verifies and extracts the data (Python standard library only) |
| `run_phantom_demo.py` | checks prerequisites, gets the data, prints and runs the reconstruction command |
| `prepare_phantom_release.py` | maintainer tool: builds the release archive and fills the manifest |
| `tests/` | offline tests of the three scripts |

## Dataset

The archive holds the two inputs of an integrated reconstruction:

| Role | Flag | File |
|---|---|---|
| `twix` | `--twix` | one integrated Siemens TWIX `.dat`: MPRAGE k-space in the `image` container, the appended FLASH calibration in `refscan` SETs 0–4 (four PSF projection sets, then the ACS) and the embedded noise scan |
| `seq` | `--seq` | the exact integrated Pulseq `.seq` file that acquired the TWIX file: a July 2026 export (Pulseq v1.5.1, Prisma system limits) of an earlier version of `seq/mprage_3d_wave_with_flash_calibration.m` |

The phantom was scanned on a 3T Siemens MAGNETOM Cima.X with a 32-channel
head coil: sagittal 3D Wave-MPRAGE, 1 mm isotropic, 192 x 256 x 256, Ry = 3.
Its calibration labels use the phase-encode polarity of that earlier
generator version; the reconstruction measures the polarity from the `.seq`
file (see [Reconstruction](../../docs/reconstruction.md#phase-encode-label-polarity)).

The TWIX headers are de-identified: site, scanner serial number, dates,
times and the placeholder patient values are overwritten; geometry, coil
selection, the noise scan and the k-space data are unchanged. The file
names, sizes and checksums are listed in `phantom_dataset.json`. The data
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Run the demo

From the repository root, inside the reconstruction environment of the main
README:

```bash
uv run python examples/phantom/run_phantom_demo.py --dry-run   # checks and command only
uv run python examples/phantom/run_phantom_demo.py             # download prompt, then run prompt
```

The demo

1. checks the Python modules of the reconstruction, `bash`, a BART build with
   CUDA (`bart version -V` must report `CUDA=1`; set `BART_BIN` for a BART
   executable that is not on `PATH`) and an NVIDIA GPU (`nvidia-smi -L`);
2. verifies the data in `examples/phantom/data/`, or offers to download them;
3. prints the reconstruction command, asks for confirmation and runs it from
   the repository root:

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix examples/phantom/data/<TWIX file> \
  --seq examples/phantom/data/<sequence file> \
  --out examples/phantom/output \
  --wave-mode auto
```

Unless `PYTHON_BIN` is already set, the demo sets it to its own interpreter so
that the BART wrapper converts the results with the same environment.

| Option | Meaning |
|---|---|
| `--data-dir DIR` | phantom data folder (default `examples/phantom/data/`) |
| `--output-dir DIR` | reconstruction output folder (default `examples/phantom/output/`) |
| `--dry-run` | print the checks and the command; download and run nothing |
| `--yes` | consent to the download and the run without prompts; required without a terminal |
| `-- ARGS...` | append `ARGS` to the reconstruction command, for example `-- --no-resume` |

Both default folders are ignored by Git. Exit codes: 0 success, 1 error, 3
dataset not published yet, 4 declined at a prompt, 5 no terminal and no
`--yes`, 6 missing prerequisite; otherwise the exit code of the
reconstruction.

To download the data only:

```bash
python examples/phantom/download_phantom_data.py            # asks before downloading
python examples/phantom/download_phantom_data.py --yes      # non-interactive consent
```

The downloader needs only Python 3.8 or newer. It accepts `--data-dir`,
`--keep-archive` and `--manifest`, converts Dropbox share links to direct
downloads, checks the archive size and SHA-256, rejects archive entries with
absolute paths, `..` components or symbolic links, and verifies every
extracted file. Data that are already present and verified are not downloaded
again.

## Outputs, runtime and memory

The reconstruction writes BART inputs, maps and images to
`examples/phantom/output/` and magnitude NIfTI files below
`examples/phantom/output/nifti/`. A rerun reuses complete BART results.

On one NVIDIA RTX 6000 Ada (48 GB) the demo took about 6 minutes, including
the checksum test of the data, with peaks of 13.4 GiB GPU memory and 18 GiB
RAM, and wrote 7.3 GiB of outputs (`reconstruction.resources` in the
manifest). GPU memory grows with the matrix
and the number of virtual coils (default 12); for reference, a 1 mm
whole-head Wave-MPRAGE with 24 virtual coils peaked at about 23 GB in
`bart wave`.

## Tests

From the repository root (no network access needed):

```bash
uv run --with pytest python -m pytest examples/phantom/tests -q
uv run python -m unittest discover -s examples/phantom/tests   # without pytest
```

The command-line test of `run_phantom_demo.py` parses the demo command with
the reconstruction's own argument parser and is skipped when the
reconstruction dependencies are not installed.

## Release checklist (maintainer)

1. **Acquire.** Scan the phantom with the integrated sequence of
   `seq/mprage_3d_wave_with_flash_calibration.m`: both Wave axes on (or both
   off for a no-Wave example), the integrated FLASH calibration appended, and
   an FOV that covers the whole phantom. Keep the exact `.seq` file that was
   run and the single TWIX file that holds the image data, the calibration
   and the noise scan.
2. **Collect.** Copy the TWIX and `.seq` files into a new, empty release
   folder. The folder must contain only the files to publish: no hidden
   files, no symbolic links. Neutral names such as
   `meas_wave_mprage_phantom.dat` are fine; the reconstruction does not check
   the file names.
3. **De-identify the TWIX headers** before anything is uploaded. A
   multi-measurement TWIX file has a header for every measurement, and the
   same values can appear in several header sections. Remove or overwrite
   with neutral values:
   - patient name, patient ID, birth date, sex, age, weight and height;
   - study, series and acquisition dates and times, including the dates and
     scanner serial numbers that are embedded in UIDs such as the frame of
     reference;
   - institution name and address, station name, operator and physician
     names;
   - device serial number.

   Keep the fields that the reconstruction reads: the geometry (`MeasYaps`
   slice array and FOV), the receive-coil selection and the noise scan. Use a
   TWIX anonymizer that overwrites values in place without changing the
   header length.
4. **Verify the de-identification.** Search the de-identified file for every
   original value, for example
   `grep -a -c -e "<patient name>" -e "<patient ID>" -e "<scan date as YYYYMMDD>" -e "<serial number>" meas_wave_mprage_phantom.dat`;
   every count must be 0. Also check the `[DEFINITIONS]` of the `.seq` file
   for local paths or user names.
5. **Choose the data license** and enter it as `license` in
   `phantom_dataset.json`.
6. **Build the archive and fill the manifest:**

   ```bash
   python examples/phantom/prepare_phantom_release.py RELEASE_FOLDER --archive-dir ARCHIVE_FOLDER
   ```

   It writes a deterministic zip archive, fills the archive name, size,
   SHA-256 and the file list with roles into the manifest, and leaves
   `download_url` unchanged. If a pattern matches several files, assign the
   role explicitly, for example `--role twix=meas_wave_mprage_phantom.dat`.
7. **Test the release files.** Reconstruct the de-identified files with
   `uv run python examples/phantom/run_phantom_demo.py --data-dir RELEASE_FOLDER --output-dir TEST_OUTPUT`
   and check the images. Record runtime, peak GPU memory, peak RAM and the
   output size under `reconstruction.resources` in the manifest.
8. **Upload and link.** Upload the archive to Dropbox, create a share link
   that anyone with the link can view, paste it into `download_url` and set
   `status` to `"published"`. Both `/s/` and `/scl/fi/` links work; the
   downloader adds `dl=1` and keeps `rlkey` and `st`.
9. **Test the download** into an empty folder:
   `python examples/phantom/download_phantom_data.py --data-dir EMPTY_FOLDER --yes`.
10. **Publish.** Remove the status notes from this README and from the main
    README, and commit the manifest.
