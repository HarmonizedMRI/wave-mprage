# Reconstruction

## Entry point

```text
recon/recon_wave_mprage_from_twix_integrated_nifti.py
```

Run it from the repository root, with the reconstruction environment active, so that the relative `recon/utils/` imports are resolved consistently:

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py --help
```

## Inputs

The script requires:

- one integrated Siemens TWIX `.dat` file
- the matching integrated Pulseq `.seq` file
- an output directory
- a wave-mode selection: `auto`, `wave`, or `nowave`

The preferred command-line arguments are:

```text
--twix PATH       integrated Wave-MPRAGE + calibration TWIX .dat file
--seq PATH        matching integrated Wave-MPRAGE + calibration .seq file
--out PATH        reconstruction output directory
--wave-mode MODE  auto, wave, or nowave; default auto
```

The paths passed to `--twix` and `--seq` may be absolute or relative to the current working directory. A separate shared data-folder argument is not required.

The TWIX containers are expected to be:

```text
image   -> MPRAGE k-space
refscan -> FLASH projection calibration and ACS
```

The integrated refscan SET convention is:

| SET | Purpose |
|---:|---|
| 0 | no-wave sine-projection calibration |
| 1 | sine-wave projection calibration |
| 2 | no-wave cosine-projection calibration |
| 3 | cosine-wave projection calibration |
| last / 4 | no-wave ACS for coil compression and ESPIRiT |

Calibration dimensions are read from `Calibration_Ncalib1` and `Calibration_Nacs` in the sequence definitions, with defaults of 72 and 32.

## Wave-mode selection

`--wave-mode` accepts:

```text
auto    inspect the MPRAGE imaging trajectory and select wave or nowave
wave    require a two-axis wave imaging trajectory
nowave  require a no-wave imaging trajectory
```

`auto` is the default. The mode detector excludes the appended integrated FLASH calibration and ACS trajectory before inspecting the MPRAGE imaging trajectory.

The supported imaging configurations are:

| Detected imaging trajectory | Result |
|---|---|
| sine and cosine wave axes both active | `wave` |
| sine and cosine wave axes both inactive | `nowave` |
| sine only | rejected |
| cosine only | rejected |

When the user explicitly selects `wave` or `nowave`, the script verifies that the requested mode agrees with the detected trajectory. A mismatch raises an error rather than running the wrong forward model.

## Phase-encode label polarity

The LIN and PAR labels of the `.seq` file become the TWIX MDH counters. Whether
a counter increases or decreases with the physical phase-encode k-space
position depends on the generator version. The MPRAGE imaging readouts of every
version decrease. The FLASH calibration (`REF`) readouts increase in sequences
exported with generator commit `e0231e5` (2026-10-07) or later, and decrease in
sequences exported before it.

The reconstruction measures both polarities from the sequence labels and the
ADC k-space trajectory and derives three conventions from them:

| Quantity (LIN and PAR) | Sequences from `e0231e5` on | Earlier sequences |
|---|---|---|
| Imaging label polarity | -1 | -1 |
| Refscan label polarity | +1 | -1 |
| Default `--yflip`/`--zflip` (refscan polarity) | +1 | -1 |
| PSF calibration-to-imaging coordinate sign (product) | -1 | +1 |
| Refscan ACS index transform | centered reversal | identity |

Each PE axis is measured separately, so a reversal is applied only to an axis
whose two polarities differ. The startup summary prints the measured values,
and the BART manifest records them under `coil_calibration.sequence_pe_polarity`.
Explicit `--yflip`/`--zflip` values still take precedence; the reconstruction
prints a warning when they differ from the measured values. Reconstruction
stops with an error when a sequence has no `REF`-labelled calibration readouts
or when its label-to-k relation is not linear.

Earlier releases of this reconstruction assumed the conventions of the
current generator for the refscan and PSF composition, but defaulted to
`--yflip -1 --zflip -1`. Sequences exported before `e0231e5` therefore failed
to reconstruct. For current sequences, the projection fit had to absorb twice
the nominal Wave phase unless `--yflip 1 --zflip 1` was passed. Both cases now
use the measured values.

## Compatibility aliases

The concise direct-path arguments are preferred, but the earlier MPRAGE-specific names remain accepted:

| Preferred argument | Compatibility aliases | Parsed destination |
|---|---|---|
| `--twix` | `--mprage-data-file` | `twix` |
| `--seq` | `--mprage-seq-file` | `seq` |
| `--out` | `--out-folder` | `out` |
| `--wave-mode` | `--mode`, `--tag-wave` | `mode` |

For example, these are equivalent:

```bash
--wave-mode auto
--mode auto
```

The old `--data-folder` argument is not part of the direct-path interface. Supply the complete relative or absolute path to each input instead.

## Pipeline

1. Read geometry and acceleration definitions from the `.seq` file.
2. Inspect the MPRAGE imaging trajectory, resolve the requested wave mode, and
   measure the LIN/PAR label polarity of the imaging and refscan readouts.
3. Load MPRAGE k-space from the TWIX `image` container.
4. Load the integrated ACS block from the final `refscan` SET.
5. Estimate a 32-to-12 coil-compression matrix on CPU.
6. Apply coil compression on CPU.
7. For the default BART backend, skip SigPy ESPIRiT and export the compressed
   integrated ACS for `bart ecalib`.
8. Only for the explicit SENSE backend, estimate and interpolate SigPy ESPIRiT maps.
9. For wave data, fit the FLASH projection phase deviation and construct the calibrated wave PSF.
10. For no-wave data, use a centered readout IFFT, central image-domain crop
    by the sequence oversampling factor (normally four), and centered FFT to
    produce alias-free logical-grid Cartesian k-space.
11. By default, run `bart ecalib`, followed by `bart wave -w -f -g` for wave
    data or GPU `bart pics` for no-wave data.
12. When `--reconstruction-backend sense` is explicitly selected, run the
    legacy wave or no-wave CG-SENSE solver on CPU.
13. Save backend-appropriate outputs, diagnostic plots, and optional NIfTI outputs.

## BART Wave-CAIPI input export

The default `--reconstruction-backend bart` writes BART-compatible `.hdr`/`.cfl`
pairs under `<out>/bart_inputs` (or `bart_inputs_<tag>` when `--file-tag` is
set), then reconstructs under the matching `bart_output` directory. With the
explicit SENSE backend, `--save-bart-inputs` remains available as export-only
compatibility behavior.

| Basename | BART shape | Contents |
|---|---|---|
| `wave_kspace` | `(Nx_os, Ny, Nz, Ncc, 1)` | Coil-compressed acquired k-space |
| `psf` | `(Nx_os, Ny, Nz, 1, 1)` | Calibrated wave PSF |
| `coil_sens` | `(Nx, Ny, Nz, Ncc, 1)` | Optional; exported only from the explicit SENSE path for `--maps-source existing` |
| `kspace_calib` | `(Nx, Ny, Nz, Ncc)` | Coil-compressed, centered integrated ACS |

The companion script runs BART ESPIRiT calibration, Wave-CAIPI reconstruction,
and NIfTI conversion:

```bash
recon/bart/run_wave_recon.sh \
  --bart-input /path/to/output/bart_inputs \
  --bart-output /path/to/output/bart_reconstruction \
  --maps-source bart \
  --twix /path/to/meas_integrated_wave_mprage.dat \
  --seq /path/to/matching_wave_mprage.seq \
  --save-phase \
  --ecalib-options -c 0.8 --end-ecalib-options \
  --wave-options -w -r 0.001 -f -i 100 -t 1e-6 --end-wave-options
```

Options inside the `--ecalib-options` and `--wave-options` sections are passed
unchanged to the corresponding BART commands. The helper prints each complete
command before running it. If `--wave-options` is omitted, it uses `-w -f -g`.
Pass `--resume` when invoking the wrapper directly to retain complete CFL maps
and images that are at least as new as their BART inputs. The integrated
reconstruction enables this behavior automatically. It skips TWIX
preprocessing both when every output is current and when modern, provenance-
matched BART inputs are complete but maps or images are missing after an
interrupted run. Partial resume does not infer provenance for legacy inputs.
Pass `--skip-nifti` to stop after BART reconstruction. Otherwise, if
`--nifti-output` is omitted, converted files are
written to `BART_OUTPUT/nifti`; pass the option only to override that location.
Conversion uses `python` from the active Conda environment or virtual
environment. Set `PYTHON_BIN` to select a different interpreter. To skip
`ecalib`, use existing maps explicitly:

```bash
recon/bart/run_wave_recon.sh \
  --bart-input /path/to/output/bart_inputs \
  --bart-output /path/to/output/bart_reconstruction \
  --maps-source existing \
  --existing-maps /path/to/output/bart_inputs/coil_sens \
  --twix /path/to/meas_integrated_wave_mprage.dat \
  --seq /path/to/matching_wave_mprage.seq \
  --nifti-output /path/to/custom/nifti \
  --wave-options -l -r 0.002 -b 8 -f -i 100 --end-wave-options
```

The final converter uses matching TWIX geometry and Pulseq metadata, restores
the k-space norm removed internally by `bart wave`, and does not crop BART's
already de-oversampled readout. Use `--help` for the complete interface.

### BART no-wave Cartesian input and PICS

No-wave data contain no PSF. Before export, the acquired readout k-space is
converted to the nominal grid as follows:

```text
centered IFFT along RO -> central 1/os_factor image crop -> centered FFT along RO
```

For the standard `ReadoutOversamplingFactor=4`, the retained image-domain RO
extent is exactly the central one quarter. This avoids the aliasing caused by
selecting every fourth k-space sample. The resulting input is written as
`cartesian_kspace` with shape `(Nx, Ny, Nz, Ncc, 1)`; the reconstruction output
is `image_nowave`. The integrated command invokes `run_cartesian_recon.sh`,
whose default PICS options are:

```text
-l1 -r 1e-5 --fista -i 300 -g -S
```

Thus GPU execution is enabled by default, and `-S` restores BART's internal
data scaling before NIfTI conversion. The lower-level wrapper accepts an
explicit delimited override through
`--pics-options ... --end-pics-options`.

For CSM support inspection when anatomical orientation is not required, the
lightweight converter needs only the BART map basename and an output path:

```bash
python recon/bart/csm_to_nifti_local.py \
  --csm /path/to/coil_sens_bart \
  --out /path/to/coil_sens_bart_rss.nii.gz \
  --voxel-size 0.64 0.64 0.64
```

It writes RSS magnitude in unchanged logical `(RO, LIN, PAR)` order. Its affine
is synthetic, so use `recon/bart/csm_to_nifti.py` with TWIX and sequence inputs
when anatomical orientation must match the reconstruction.

## PSF coefficient processing

For wave reconstruction, the projection calibration first estimates the readout-dependent phase-plane coefficients `a(kx)`, `b(kx)`, and `c(kx)`. The final coefficient-processing method is selected with:

```text
--psf-coefficient-processing smooth      default
--psf-coefficient-processing sine-line
```

`yflip` and `zflip` set the sign of the nominal Wave phase in the projection
calibration; by default they equal the measured refscan label polarity (see
[Phase-encode label polarity](#phase-encode-label-polarity)). The fitted
projection planes are expressed in refscan array coordinates. PSF composition
maps them, together with the theoretical spatial phase, onto the MPRAGE array
coordinates with the measured calibration-to-imaging sign of each PE axis. The
coordinate-independent `c` phase keeps its sign. BART's forward Wave operator
multiplies this imaging-grid PSF directly; the conjugate is used only by the
adjoint operator. The manifest records this versioned composition identity,
including the coordinate signs. Resume therefore rejects outputs made with a
different PSF polarity while retaining compatibility with older manifests that
predate this provenance field.

### `smooth`

The default path applies NaN-aware one-dimensional smoothing to the directly estimated coefficients. This preserves the established reconstruction behavior and should be used for routine data when the fitted coefficient curves remain stable across readout.

### `sine-line`

The optional path fits each coefficient within one shared high-fidelity readout interval to:

```text
A * sin(w * kx + phi) + C1 * kx + C2
```

The fitted model is then evaluated over the complete oversampled readout and becomes the coefficient curve used to construct the calibrated PSF. The automatic and manual variants differ only in range selection and fit-input preprocessing:

| Variant | Range | Fit input |
|---|---|---|
| Automatic | Omit both kx bounds | Common quality/stability-selected interval; quality-masked window-9 NaN-aware smoothing before sine-line fitting |
| Manual override | Supply both kx bounds | Exact user-selected half-open interval fitted from the raw finite coefficients |

Neither variant changes the default processing mode: users must explicitly select `--psf-coefficient-processing sine-line`. Automatic preprocessing is part of the sine-line fit and is not a fallback to the standalone `smooth` output path.

Use this option when a sine-plus-linear coefficient model is scientifically appropriate, including when the direct coefficient estimates become noisy, discontinuous, or contaminated over part of the readout. When both range arguments are omitted, the reconstruction automatically selects one interval shared by `a`, `b`, and `c` from the coefficient stability and common sin/cos projection-fit quality:

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode wave \
  --psf-coefficient-processing sine-line
```

Automatic selection uses the versioned `psf-sine-line-auto-range` algorithm. Version 9 requires at least 75% reliable common support in the central 80-sample coordinate span. When the raw coefficients contain no sustained internal blow-up or discontinuity, it fits almost the complete readout after excluding the 2% edge guards. A sustained coefficient-corruption region at least 5% of the readout long instead triggers selection of the stable contiguous region containing the center. Corruption detection uses the middle 20% of each smoothed coefficient to establish maximum-slope and local-variance reference limits; samples with excessive post-smoothing slope or variance are rejected before nonlinear fitting. Unreliable samples inside either coordinate interval remain excluded from all three regressions. The retained coefficient samples are processed with the existing window-9 NaN-aware smoother and the sine-plus-line model is fitted to those smoothed values. The nonlinear optimizer is capped at 500 function evaluations so malformed inputs fail rather than stall indefinitely. The selector also excludes non-finite coefficients, skipped wrapped-plane fits, low calibration support, and high wrapped residuals. It fails when center support, accepted sample count, overall interval support, or fit validation is inadequate; it never silently falls back to the standalone smooth processing mode.

For a reproducible manual override, provide both range arguments:

```text
--psf-fit-kx-min INTEGER
--psf-fit-kx-max INTEGER
```

The selected interval follows the half-open Python convention `[kx_min, kx_max)` and must satisfy:

```text
0 <= kx_min < kx_max <= Nx_os
```

Example:

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode wave \
  --psf-coefficient-processing sine-line \
  --psf-fit-kx-min 200 \
  --psf-fit-kx-max 512
```

Choose a manual high-fidelity interval from the saved coefficient and PSF diagnostic plots. It should exclude visibly corrupted readout regions while retaining enough finite samples and oscillatory structure for a stable fit. Providing only one bound is an error. The selected interval, selection method, automatic algorithm/version, quality thresholds, and nonlinear-fit diagnostics are saved in `psf_sine_line_fit_<tag>.json`. The same provenance is included in exported BART manifests and Wave NIfTI sidecars. The coefficient plot overlays raw samples and processed curves for `a`, `b`, and `c` and marks both the readout center and selected fit interval.

## CPU and GPU behavior

The current implementation does not move the full reconstruction to GPU.

| Operation | Current device |
|---|---|
| Coil-compression estimation | CPU / NumPy and SciPy |
| Coil-compression application | CPU / PyTorch tensor |
| Default sensitivity-map calibration | BART `ecalib` |
| Native `3d` / `slice2d` SigPy ESPIRiT | Explicit SENSE backend only |
| Default Wave reconstruction | BART GPU wavelet/FISTA |
| Default no-wave reconstruction | BART Cartesian GPU PICS |
| Explicit legacy Wave/no-wave CG-SENSE | CPU / PyTorch tensor |

### ESPIRiT calibration mode

```text
--espirit-calib-mode 3d       default; native joint 3D SigPy ESPIRiT
--espirit-calib-mode slice2d  CPU-parallel hybrid-space 2D ESPIRiT
```

`3d` remains the reference mode. It estimates one joint 3D calibration and can use either CPU or GPU.

`slice2d` is an optional CPU-only acceleration path. For both calibration modes, the integrated ACS is first transformed along the full oversampled readout, center-cropped in image space to the nominal FOV, and transformed back to logical readout k-space. Coil-compression estimation and ESPIRiT therefore use the same alias-free logical ACS ordered as `(coil, RO, LIN, PAR)`. `slice2d` then inverse-transforms logical RO and runs independent 2D ESPIRiT calibrations over the joint LIN-PAR plane. This preserves calibration coupling across both accelerated phase-encoding dimensions while removing coupling only along the fully sampled readout direction.

Directly selecting every fourth readout k-space sample is not equivalent to removing fourfold readout oversampling: it aliases the extended readout FOV into the nominal FOV. The reconstruction does not use that legacy stride operation. The acquired Wave image k-space and PSF retain their oversampled readout because the Wave forward model requires it; the ACS and no-wave Cartesian image k-space are converted to the logical readout grid by centered image-domain cropping.

Because `slice2d` estimates logical-RO positions independently, it is not mathematically identical to joint 3D ESPIRiT. Validate representative datasets by comparing CSM support, magnitude and phase continuity along logical RO, low-SNR anterior anatomy, final reconstruction differences, runtime, and peak memory.

### Virtual coil count

```text
--coil-compression-channels N  virtual coils retained after SVD compression; default 12
--vcc-channels N               compatibility alias
--ncc N                        compatibility alias
--no-vcc                       retain all physical channels without compression
--no-coil-compression          descriptive alias for --no-vcc
```

The selected count is used by both BART and SENSE backends. Cache filenames
and BART manifest provenance include the value, so changing it cannot silently
reuse a compression matrix, sensitivity map, or completed reconstruction from
a different count. The value must not exceed the physical receiver count.
The no-VCC mode uses an identity physical-to-virtual basis and `nccall` cache
names. It can require much more CPU/GPU memory, especially during BART `ecalib`
and Wave reconstruction.

### Optional noise prewhitening

```text
--prewhiten             estimate covariance from the embedded TWIX noise scan
--no-prewhiten          retain the historical unwhitened model; default
```

Prewhitening is applied before VCC to the integrated ACS, image data, and PSF
projection calibration. The physical-coil whitener and PCA compression are
combined into one streaming basis. Covariance, whitener, eigenvalues, and
validation diagnostics are saved under
`<out>/diagnostics/noise_prewhitening`. Manifest and cache identities prevent
prewhitened inputs from being resumed as unwhitened inputs or vice versa.

### Integrated BART wavelet regularization

```text
--wavelet-regularization FLOAT
--wavelet-lambda FLOAT              compatibility alias
```

For wave acquisitions, the integrated command passes a supplied value to BART
as `wave -w -r FLOAT -f -g`. For no-wave Cartesian acquisitions, it passes the
same value as `pics -l1 -r FLOAT --fista -i 300 -g -S`. With no value, each
wrapper retains its historical default. A custom value reuses validated BART
inputs but deliberately reruns BART outputs because older output manifests do
not record the solver weight.

### ESPIRiT crop threshold

```text
--espirit-crop FLOAT  eigenvalue support threshold; default 0.8
```

For the default BART backend, the crop threshold is passed to BART as
`ecalib -c FLOAT`. For the explicit SENSE backend, it is passed directly to
SigPy in both `3d` and `slice2d` modes. Higher values apply a stricter support
mask and set more low-eigenvalue locations to zero; lower values retain broader
support. In `slice2d`, the crop is applied independently within each logical-RO
plane.

Use `--espirit-crop FLOAT` with the integrated Python command. The delimited
`--ecalib-options ... --end-ecalib-options` interface is available only when
calling `recon/bart/run_wave_recon.sh` directly. BART crop provenance is stored
in the manifest so resume rejects maps generated with a different recorded
threshold. Legacy manifests remain reusable at the historical default `0.8`,
but a requested non-default crop forces recalibration because its old value
cannot be established safely.

Testing with the current Wave-MPRAGE implementation found `0.8–0.9` to be a reasonable practical range:

- start with `0.8` when preserving low-SNR anatomy and broader map support is important;
- use `0.9` when a somewhat stricter, cleaner support mask is preferred;
- inspect the saved CSM magnitude and phase plots rather than selecting the value from background suppression alone.

Changing `--espirit-crop` requires recomputing sensitivity maps. The integrated
BART resume check now performs this invalidation automatically. When the SENSE
backend's `--reuse-coil-calib` loads an existing CSM cache, the new crop value
is not reapplied.

### Slice2d CPU workers

```text
--espirit-cpu-workers N  process workers used only by slice2d
```

When this argument is omitted, joblib selects the available physical-core count and the implementation caps it by the number of logical-RO slices. Each worker calibrates one `(coil, LIN, PAR)` plane, and native BLAS threads are limited to one per worker to avoid nested oversubscription.

Automatic worker selection is a useful first choice on a dedicated system. Set an explicit value when sharing a node, following a scheduler allocation, controlling RAM, or benchmarking. More workers are not always faster because the independent SVDs compete for memory bandwidth and create process overhead. See the troubleshooting guide for `lscpu`, `nproc`, CPU-affinity checks, and worker-count tuning.

### ESPIRiT device selection

```text
--espirit-device auto   default; use a visible compatible GPU, otherwise CPU
--espirit-device cpu    always use SigPy CPU device
--espirit-device gpu    require a usable CuPy/CUDA device
--espirit-gpu-index N   select GPU index, default 0
```

This `auto` setting is independent of `--wave-mode auto`:

- `--wave-mode auto` selects the reconstruction forward model from the sequence trajectory.
- `--espirit-device auto` selects CPU or GPU for ESPIRiT calibration.

ESPIRiT device auto-selection catches missing CuPy, CUDA initialization failures, and an unavailable requested GPU index, then reports the reason and uses CPU. Explicit `gpu` mode raises an error for those conditions.

Device selection applies directly to the native `3d` backend. The `slice2d` backend always runs on CPU: `--espirit-device cpu` and `--espirit-device auto` are accepted, while `--espirit-device gpu` with `--espirit-calib-mode slice2d` is rejected.

For acquisitions with more than 32 receive channels, consider CPU calibration when CPU memory and runtime are more suitable than the available GPU resources, or when GPU ESPIRiT is unstable. The ESPIRiT input is coil-compressed, but high-channel-count acquisitions still increase TWIX loading and coil-compression preparation demands.

CuPy is therefore optional for CPU reconstruction. Install the `gpu` dependency group only on a host whose NVIDIA driver supports CUDA 13 (NVIDIA driver 580 or newer) where GPU-assisted native 3D ESPIRiT is desired.

## Examples

### Automatic wave-mode and ESPIRiT device selection

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode auto \
  --file-tag test01 \
  --espirit-device auto
```

### Explicit wave reconstruction on CPU

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode wave \
  --espirit-device cpu
```

### CPU-parallel slice2d ESPIRiT

Let the implementation select the available physical-core count automatically:

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode wave \
  --espirit-device cpu \
  --espirit-calib-mode slice2d \
  --espirit-crop 0.8
```

Limit the run to a selected number of CPU workers:

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode wave \
  --espirit-device cpu \
  --espirit-calib-mode slice2d \
  --espirit-crop 0.9 \
  --espirit-cpu-workers 16
```

### Explicit no-wave reconstruction

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_nowave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_nowave.seq \
  --out /path/to/output \
  --wave-mode nowave
```

### Require GPU 1

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --twix /path/to/data/meas_integrated_wave_mprage.dat \
  --seq /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out /path/to/output \
  --wave-mode auto \
  --espirit-device gpu \
  --espirit-gpu-index 1
```

### Compatibility aliases

```bash
python recon/recon_wave_mprage_from_twix_integrated_nifti.py \
  --mprage-data-file /path/to/data/meas_integrated_wave_mprage.dat \
  --mprage-seq-file /path/to/data/mprage_3d_flashcalib_wave.seq \
  --out-folder /path/to/output \
  --tag-wave wave
```

### Reuse cached coil calibration

```text
--reuse-coil-calib
```

This reuses the coil-compression matrix and the CSM cache for the selected ESPIRiT calibration mode when both exist. It is useful when ESPIRiT completed successfully but reconstruction failed later: rerun with the same output directory, `--file-tag`, and `--espirit-calib-mode`, then add `--reuse-coil-calib`.

For `--file-tag test01`, the corrected cache names are:

```text
compression: coil_compression_energy_ncc12_roimgcrop_test01.npy
3d CSM:     csm_full_ncc12_pealign_roimgcrop_test01.npy
slice2d CSM: csm_full_ncc12_slice2d_sagmask_pealign_roimgcrop_test01.npy
```

The `pealign` part names the refscan PE alignment of a current-generator sequence. Sequences exported before generator commit `e0231e5` use `pekeep` instead (no refscan reversal), so maps made under one alignment are never reused under the other. The `roimgcrop` identity prevents corrected runs from silently reusing legacy stride-derived PCA or CSM caches. The mode-specific names also prevent a `slice2d` run from silently reusing a 3D CSM, or vice versa. The coil-compression matrix remains shared between ESPIRiT modes because calibration mode does not change coil compression. Use cached files only when the TWIX measurement, acquisition geometry, coil configuration, ACS data, compression settings, reconstruction dimensions, ESPIRiT mode, and intended crop setting match. A different `--espirit-crop` value is not applied to a reused map.

The supported option name is `--reuse-coil-calib`.

## Sagittal logical-axis convention

The current integrated sequence uses:

```text
RO  = physical z = defs["Nz"]
LIN = physical y = defs["Ny"]
PAR = physical x = defs["Nx"]
```

The reconstructed array is stored as:

```text
axis 0 = oversampled readout / physical z
axis 1 = LIN / physical y
axis 2 = PAR / physical x
```

FOV and resolution are remapped in the same order.

## NIfTI export

Magnitude export is enabled by default. Disable it with:

```text
--no-save-nifti
```

Also export phase in radians with:

```text
--save-nifti-phase
```

The helper reads orientation from the MPRAGE TWIX MeasYaps geometry, center-crops the reconstructed image readout for the NIfTI output, and writes `.nii.gz` plus JSON sidecars. This final image export crop is separate from the IFFT-crop-FFT operation applied to integrated ACS k-space before coil calibration.

Important defaults:

```text
output folder:        <out>/nifti/
axis roles:           phase,readout,slice
axis flips:           true,false,false
Twix coordinate mode: LPS
in-plane rotation:    sign -1.0
```

BART images are converted by `bart/wave_to_nifti.py`, which passes
`BART_AFFINE_AXIS_FLIPS = (False, False, False)` instead of the writer's default
affine flips `(True, False, True)`. After the physical array flips
`true,false,false`, the TWIX header directions already describe the BART image
axes: for the sagittal protocol, RO points superior, LIN anterior and PAR along
the slice normal. The sidecars record both flip sets
(`NIfTIPhysicalArrayFlipsApplied`, `NIfTIAffineAxisFlips`). Native CG-SENSE
exports store images in the same orientation and pass the same flips
(`RECON_NIFTI_AFFINE_AXIS_FLIPS`). The writer default is unchanged for external
callers that compensate for it. NIfTIs written before this change record
`NIfTIAffineAxisFlips` `[true, false, true]` and are rotated by 180 degrees
about the A-P axis.

Relevant options include:

```text
--nifti-out-folder
--nifti-sub
--nifti-suffix
--nifti-axis-roles
--nifti-axis-flips
--twix-coord-system
--twix-inplane-rot-sign
--twix-use-fov-for-voxel-size
```

## Outputs

The output folder may contain:

- coil-compression matrix
- low- and full-resolution sensitivity maps
- CSM magnitude and phase plots
- coil-compressed MPRAGE k-space
- PSF phase-fit arrays and plots
- BART Wave-CAIPI or Cartesian PICS CFL images by default
- wave or no-wave CG-SENSE image as `.npy` with the explicit SENSE backend
- optional magnitude and phase NIfTI files and JSON sidecars
