"""Phase-encode label polarity of integrated Wave-MPRAGE sequences.

The integrated Wave-MPRAGE sequence writes its LIN and PAR labels into the
TWIX MDH counters. Whether a counter increases or decreases with the physical
phase-encode k-space position is a property of the sequence generator, not of
the scanner. Generator versions differ: the MPRAGE imaging readouts of the
July 2026 and the current generator share one polarity, whereas the FLASH
calibration (REF) readouts reversed theirs in October 2026.

Three reconstruction conventions follow from the two polarities of each PE
axis, with this reconstruction's centered FFT convention:

* the sign of the nominal Wave phase in the projection calibration
  (``--yflip``/``--zflip``) equals the refscan polarity;
* the sign that maps calibration PE coordinates onto imaging coordinates in
  PSF composition is the product of the refscan and imaging polarities;
* the ACS block needs a centered index reversal on every PE axis whose
  refscan and imaging polarities differ.

This module measures both polarities directly from the Pulseq file, so that
sequences from either generator version reconstruct without manual flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

PE_AXES = ("LIN", "PAR")

# Physical gradient channel (0 = x, 1 = y, 2 = z) of each logical PE axis in
# the hard-coded sagittal convention: LIN = physical y, PAR = physical x.
SAG_PE_PHYSICAL_AXIS_INDEX = {"LIN": 1, "PAR": 0}

# Minimum |correlation| between label and k-space position within one ADC
# group. Integrated sequences give |r| = 1 to numerical precision.
MIN_ABS_LABEL_K_CORRELATION = 0.99

POLARITY_PROVENANCE_VERSION = 1


@dataclass(frozen=True)
class SequencePEPolarity:
    """Measured LIN/PAR label polarity of the imaging and refscan readouts.

    Attributes:
        imaging: ``(LIN, PAR)`` signs of d(k)/d(label) for MPRAGE readouts.
        refscan: ``(LIN, PAR)`` signs of d(k)/d(label) for REF readouts.
    """

    imaging: tuple[int, int]
    refscan: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate that every stored polarity is +1 or -1.

        Raises:
            ValueError: If a polarity tuple does not hold one +/-1 per axis.
        """
        for name in ("imaging", "refscan"):
            values = tuple(getattr(self, name))
            if len(values) != len(PE_AXES) or any(v not in (-1, 1) for v in values):
                raise ValueError(
                    f"{name} polarity must hold one +/-1 value per PE axis; "
                    f"received {values!r}."
                )

    @property
    def calibration_wave_sign(self) -> tuple[int, int]:
        """Return the ``(yflip, zflip)`` signs of the projection calibration."""
        return tuple(int(v) for v in self.refscan)

    @property
    def calibration_to_imaging_sign(self) -> tuple[int, int]:
        """Return the PSF-composition coordinate sign of each PE axis."""
        return tuple(
            int(ref * img) for ref, img in zip(self.refscan, self.imaging)
        )

    @property
    def reversed_axes(self) -> tuple[str, ...]:
        """Return the PE axes whose refscan indices must be reversed."""
        return tuple(
            axis
            for axis, sign in zip(PE_AXES, self.calibration_to_imaging_sign)
            if sign < 0
        )

    def refscan_to_imaging_index_transform(self) -> dict[str, Any]:
        """Return the manifest identity of the refscan-to-imaging transform.

        Returns:
            The established ``centered-reverse`` identity when at least one
            axis is reversed (unchanged for both axes, so existing outputs of
            the current generator stay resumable), otherwise an identity
            transform record.
        """
        return refscan_index_transform_record(self.reversed_axes)

    def provenance(self) -> dict[str, Any]:
        """Return a JSON-serializable record of the measured polarities."""
        return {
            "version": POLARITY_PROVENANCE_VERSION,
            "source": "pulseq-labels-and-kspace",
            "imaging_label_k_sign": dict(zip(PE_AXES, map(int, self.imaging))),
            "refscan_label_k_sign": dict(zip(PE_AXES, map(int, self.refscan))),
        }


def refscan_index_transform_record(reversed_axes) -> dict[str, Any]:
    """Return the manifest record of a refscan-to-imaging index transform.

    Args:
        reversed_axes: Iterable of PE axis names (``LIN``/``PAR``) whose
            refscan indices are reversed about the k-space center.

    Returns:
        A ``centered-reverse`` record listing the reversed axes in LIN, PAR
        order, or an ``identity`` record when no axis is reversed.

    Raises:
        ValueError: If an axis name is not LIN or PAR.
    """
    axes = _normalize_axes(reversed_axes)
    if not axes:
        return {"version": 1, "method": "identity", "axes": []}
    return {
        "version": 1,
        "method": "centered-reverse",
        "axes": list(axes),
        "roll_after_flip": 1,
    }


def _normalize_axes(axes) -> tuple[str, ...]:
    """Return PE axis names in canonical LIN, PAR order without duplicates.

    Raises:
        ValueError: If an axis name is not LIN or PAR.
    """
    requested = {str(axis).upper() for axis in axes}
    unknown = sorted(requested.difference(PE_AXES))
    if unknown:
        raise ValueError(f"Unknown PE axes {unknown}; expected a subset of {PE_AXES}.")
    return tuple(axis for axis in PE_AXES if axis in requested)


def label_k_sign(labels, k_positions, *, min_abs_correlation=MIN_ABS_LABEL_K_CORRELATION):
    """Return the sign of the linear k-space slope against a PE label.

    Args:
        labels: Label value of each ADC in one group.
        k_positions: Mean phase-encode k-space position of the same ADCs.
        min_abs_correlation: Minimum |Pearson r| for an unambiguous sign.

    Returns:
        ``+1`` or ``-1``, or ``None`` when the label is constant in the group
        and therefore carries no polarity information.

    Raises:
        ValueError: If the shapes differ or the relation is not close to linear.
    """
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    k_positions = np.asarray(k_positions, dtype=np.float64).reshape(-1)
    if labels.shape != k_positions.shape:
        raise ValueError(
            f"Label and k-space arrays differ in length: {labels.size} vs "
            f"{k_positions.size}."
        )
    if labels.size < 2 or np.ptp(labels) == 0:
        return None
    if np.ptp(k_positions) == 0:
        raise ValueError(
            "PE label varies but the k-space position is constant; the label "
            "does not encode this phase-encode axis."
        )
    correlation = float(np.corrcoef(labels, k_positions)[0, 1])
    if not np.isfinite(correlation) or abs(correlation) < min_abs_correlation:
        raise ValueError(
            "PE label and k-space position are not linearly related "
            f"(|r| = {abs(correlation):.4f} < {min_abs_correlation})."
        )
    return 1 if correlation > 0 else -1


def measure_pe_polarity(
    adc_labels: Mapping[str, Any],
    adc_kspace,
    *,
    physical_axis_index: Mapping[str, int] = SAG_PE_PHYSICAL_AXIS_INDEX,
) -> SequencePEPolarity:
    """Measure imaging and refscan PE polarity from per-ADC labels and k-space.

    ADCs are split into imaging (REF false) and refscan (REF true) readouts.
    Each class is further split by its SET label, because the calibration
    SETs use different label origins; the polarity is measured within each
    group and must agree across all informative groups of a class.

    Args:
        adc_labels: Mapping with per-ADC ``REF``, ``LIN``, ``PAR`` and
            optionally ``SET`` label arrays, as returned by
            ``pypulseq.Sequence.evaluate_labels(evolution="adc")``.
        adc_kspace: Array shaped ``(3, n_adc)`` with the mean physical k-space
            position of each ADC.
        physical_axis_index: Physical gradient channel of LIN and PAR.

    Returns:
        The measured :class:`SequencePEPolarity`.

    Raises:
        ValueError: If labels are missing, array sizes differ, a class has no
            informative group, or groups disagree.
    """
    missing = [name for name in ("REF", "LIN", "PAR") if name not in adc_labels]
    if missing:
        raise ValueError(
            f"Sequence ADC labels are missing {missing}; an integrated "
            "Wave-MPRAGE sequence with REF-labelled calibration is required."
        )
    kspace = np.asarray(adc_kspace, dtype=np.float64)
    ref = np.asarray(adc_labels["REF"]).astype(bool).reshape(-1)
    n_adc = ref.size
    if kspace.ndim != 2 or kspace.shape[1] != n_adc:
        raise ValueError(
            f"adc_kspace must have shape (3, {n_adc}); received {kspace.shape}."
        )
    sets = np.asarray(adc_labels.get("SET", np.zeros(n_adc)), dtype=np.int64).reshape(-1)
    if sets.size != n_adc:
        raise ValueError("SET labels and REF labels differ in length.")

    classes = (("imaging", ~ref), ("refscan", ref))
    for class_name, class_mask in classes:
        if not class_mask.any():
            raise ValueError(
                f"The sequence has no {class_name} ADCs; cannot determine "
                "its phase-encode polarity."
            )

    signs: dict[str, list[int]] = {}
    for class_name, class_mask in classes:
        class_signs = []
        for axis in PE_AXES:
            labels = np.asarray(adc_labels[axis], dtype=np.float64).reshape(-1)
            if labels.size != n_adc:
                raise ValueError(f"{axis} labels and REF labels differ in length.")
            k_axis = kspace[int(physical_axis_index[axis])]
            found = set()
            for set_value in np.unique(sets[class_mask]):
                group = class_mask & (sets == set_value)
                sign = label_k_sign(labels[group], k_axis[group])
                if sign is not None:
                    found.add(sign)
            if not found:
                raise ValueError(
                    f"No {class_name} ADC group varies the {axis} label; "
                    "cannot determine its phase-encode polarity."
                )
            if len(found) > 1:
                raise ValueError(
                    f"{class_name} ADC groups disagree on the {axis} label "
                    "polarity; this sequence layout is not supported."
                )
            class_signs.append(found.pop())
        signs[class_name] = class_signs
    return SequencePEPolarity(
        imaging=tuple(signs["imaging"]), refscan=tuple(signs["refscan"])
    )


def adc_mean_kspace(seq, ktraj_adc):
    """Average the ADC k-space trajectory over the samples of each ADC.

    Args:
        seq: Loaded ``pypulseq.Sequence``; its ADC events define how many
            trajectory samples belong to each readout.
        ktraj_adc: ADC k-space trajectory from ``seq.calculate_kspace()``,
            shaped ``(3, total_adc_samples)``.

    Returns:
        Array shaped ``(3, n_adc)`` with the mean k-space position per ADC.

    Raises:
        ValueError: If the ADC sample counts do not match the trajectory.
    """
    ktraj_adc = np.asarray(ktraj_adc, dtype=np.float64)
    lengths = []
    for block_id in seq.block_events:
        adc_id = int(seq.block_events[block_id][5])
        if adc_id:
            lengths.append(int(seq.adc_library.data[adc_id][0]))
    lengths = np.asarray(lengths, dtype=np.int64)
    if lengths.size == 0 or np.any(lengths < 1) or int(lengths.sum()) != ktraj_adc.shape[1]:
        raise ValueError(
            "ADC sample counts do not match the ADC trajectory: "
            f"{int(lengths.sum())} samples in {lengths.size} ADCs versus "
            f"{ktraj_adc.shape[1]} trajectory samples."
        )
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return np.add.reduceat(ktraj_adc, starts, axis=1) / lengths[None, :]


def read_sequence_pe_polarity(seq, ktraj_adc) -> SequencePEPolarity:
    """Measure the PE polarity of a loaded integrated Wave-MPRAGE sequence.

    Args:
        seq: Loaded ``pypulseq.Sequence`` of the integrated acquisition.
        ktraj_adc: ADC k-space trajectory from ``seq.calculate_kspace()``.

    Returns:
        The measured :class:`SequencePEPolarity`.

    Raises:
        ValueError: If labels or trajectory are inconsistent or ambiguous.
    """
    adc_labels = seq.evaluate_labels(evolution="adc")
    return measure_pe_polarity(adc_labels, adc_mean_kspace(seq, ktraj_adc))
