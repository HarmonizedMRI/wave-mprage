from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

RECON_ROOT = Path(__file__).resolve().parents[1]
if str(RECON_ROOT) not in sys.path:
    sys.path.insert(0, str(RECON_ROOT))

from utils.sequence_pe_polarity import (  # noqa: E402
    SequencePEPolarity,
    label_k_sign,
    measure_pe_polarity,
    read_sequence_pe_polarity,
    refscan_index_transform_record,
)

DELTA_K_LIN = 1.0 / 0.256
DELTA_K_PAR = 1.0 / 0.192


def _synthetic_adcs(imaging_sign, refscan_sign):
    """Return per-ADC labels and mean k-space for an integrated layout.

    The imaging block samples a LIN x PAR grid (SET 0). The refscan block
    mimics the integrated calibration: LIN projections (SET 0), PAR
    projections (SET 2) and a centred ACS block (SET 4), each with its own
    label origin, so that a polarity fit across SETs would be ambiguous.

    Args:
        imaging_sign: ``(LIN, PAR)`` label polarity of the imaging ADCs.
        refscan_sign: ``(LIN, PAR)`` label polarity of the refscan ADCs.

    Returns:
        Tuple of the label mapping and the ``(3, n_adc)`` mean k-space array.
    """
    rows = []

    def add(ref, set_id, lin, par, lin_center, par_center, sign):
        """Append one ADC with physical k from its labels and polarity."""
        k_lin = sign[0] * DELTA_K_LIN * (lin - lin_center)
        k_par = sign[1] * DELTA_K_PAR * (par - par_center)
        # Physical x holds PAR and physical y holds LIN in the SAG convention.
        rows.append((ref, set_id, lin, par, k_par, k_lin, 0.0))

    for lin in range(0, 16, 3):
        for par in range(12):
            add(False, 0, lin, par, 8, 6, imaging_sign)
    for lin in range(8):
        add(True, 0, lin, 0, 4, 0, refscan_sign)
    for par in range(8):
        add(True, 2, 0, par, 0, 4, refscan_sign)
    for lin in range(4):
        for par in range(4):
            add(True, 4, lin, par, 2, 2, refscan_sign)
    table = np.asarray(rows, dtype=np.float64)
    labels = {
        "REF": table[:, 0].astype(bool),
        "SET": table[:, 1].astype(int),
        "LIN": table[:, 2].astype(int),
        "PAR": table[:, 3].astype(int),
    }
    return labels, table[:, 4:7].T.copy()


class SequencePEPolarityMeasurementTests(unittest.TestCase):
    """Measure label polarity from per-ADC labels and k-space positions."""

    def test_current_generator_reverses_refscan_relative_to_imaging(self) -> None:
        """The current generator gives the established PE conventions."""

        labels, kspace = _synthetic_adcs((-1, -1), (1, 1))
        polarity = measure_pe_polarity(labels, kspace)

        self.assertEqual(polarity.imaging, (-1, -1))
        self.assertEqual(polarity.refscan, (1, 1))
        self.assertEqual(polarity.calibration_wave_sign, (1, 1))
        self.assertEqual(polarity.calibration_to_imaging_sign, (-1, -1))
        self.assertEqual(polarity.reversed_axes, ("LIN", "PAR"))
        self.assertEqual(
            polarity.refscan_to_imaging_index_transform(),
            {
                "version": 1,
                "method": "centered-reverse",
                "axes": ["LIN", "PAR"],
                "roll_after_flip": 1,
            },
        )

    def test_july_2026_generator_shares_one_polarity(self) -> None:
        """July 2026 sequences need no refscan reversal and yflip = -1."""

        labels, kspace = _synthetic_adcs((-1, -1), (-1, -1))
        polarity = measure_pe_polarity(labels, kspace)

        self.assertEqual(polarity.calibration_wave_sign, (-1, -1))
        self.assertEqual(polarity.calibration_to_imaging_sign, (1, 1))
        self.assertEqual(polarity.reversed_axes, ())
        self.assertEqual(
            polarity.refscan_to_imaging_index_transform(),
            {"version": 1, "method": "identity", "axes": []},
        )
        self.assertEqual(
            polarity.provenance()["refscan_label_k_sign"], {"LIN": -1, "PAR": -1}
        )

    def test_mixed_axes_reverse_only_the_differing_axis(self) -> None:
        """Per-axis polarity should select a single-axis reversal."""

        labels, kspace = _synthetic_adcs((-1, 1), (1, 1))
        polarity = measure_pe_polarity(labels, kspace)

        self.assertEqual(polarity.reversed_axes, ("LIN",))
        self.assertEqual(polarity.calibration_to_imaging_sign, (-1, 1))
        self.assertEqual(
            refscan_index_transform_record(("PAR", "LIN")),
            refscan_index_transform_record(("LIN", "PAR")),
        )

    def test_groups_with_disagreeing_polarity_are_rejected(self) -> None:
        """A refscan SET with the opposite polarity is an unsupported layout."""

        labels, kspace = _synthetic_adcs((-1, -1), (1, 1))
        acs = labels["REF"] & (labels["SET"] == 4)
        kspace[1, acs] *= -1.0
        with self.assertRaisesRegex(ValueError, "disagree"):
            measure_pe_polarity(labels, kspace)

    def test_missing_labels_or_refscan_are_rejected(self) -> None:
        """Integrated sequences must expose REF-labelled calibration ADCs."""

        labels, kspace = _synthetic_adcs((-1, -1), (1, 1))
        without_ref = {key: value for key, value in labels.items() if key != "REF"}
        with self.assertRaisesRegex(ValueError, "missing"):
            measure_pe_polarity(without_ref, kspace)

        imaging_only = dict(labels)
        imaging_only["REF"] = np.zeros_like(labels["REF"])
        with self.assertRaisesRegex(ValueError, "no refscan ADCs"):
            measure_pe_polarity(imaging_only, kspace)

        with self.assertRaisesRegex(ValueError, "shape"):
            measure_pe_polarity(labels, kspace[:, :-1])

    def test_label_k_sign_handles_constant_and_nonlinear_groups(self) -> None:
        """Constant labels are uninformative; nonlinear relations are errors."""

        self.assertIsNone(label_k_sign([3, 3, 3], [0.0, 1.0, 2.0]))
        self.assertEqual(label_k_sign([0, 1, 2], [2.0, 1.0, 0.0]), -1)
        with self.assertRaisesRegex(ValueError, "linearly"):
            label_k_sign([0, 1, 2, 3], [0.0, 3.0, -3.0, 0.5])
        with self.assertRaisesRegex(ValueError, "constant"):
            label_k_sign([0, 1, 2], [1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "length"):
            label_k_sign([0, 1, 2], [1.0, 2.0])

    def test_polarity_values_are_validated(self) -> None:
        """Only one +/-1 value per PE axis is accepted."""

        with self.assertRaises(ValueError):
            SequencePEPolarity(imaging=(-1, 0), refscan=(1, 1))
        with self.assertRaises(ValueError):
            SequencePEPolarity(imaging=(-1,), refscan=(1, 1))
        with self.assertRaises(ValueError):
            refscan_index_transform_record(("RO",))


class SequencePEPolarityPulseqTests(unittest.TestCase):
    """Measure polarity from a small Pulseq sequence of each convention."""

    @staticmethod
    def _build_sequence(imaging_sign, refscan_sign):
        """Build a tiny integrated-like sequence with labelled PE lines.

        Args:
            imaging_sign: ``(LIN, PAR)`` polarity of the REF-false lines.
            refscan_sign: ``(LIN, PAR)`` polarity of the REF-true lines.

        Returns:
            The ``pypulseq.Sequence``.
        """
        import pypulseq as pp

        system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
        seq = pp.Sequence(system)
        rf = pp.make_block_pulse(flip_angle=np.deg2rad(5), duration=2e-4, system=system)
        readout = pp.make_trapezoid("z", flat_area=8 / 0.256, flat_time=1.6e-3, system=system)
        adc = pp.make_adc(num_samples=8, duration=1.6e-3, delay=readout.rise_time, system=system)

        def line(ref, set_id, lin, par, lin_center, par_center, sign):
            """Add excitation, labelled PE prephasers and one readout."""
            seq.add_block(rf)
            gy = pp.make_trapezoid(
                "y", area=sign[0] * DELTA_K_LIN * (lin - lin_center), duration=1e-3, system=system
            )
            gx = pp.make_trapezoid(
                "x", area=sign[1] * DELTA_K_PAR * (par - par_center), duration=1e-3, system=system
            )
            seq.add_block(
                gy,
                gx,
                pp.make_label(type="SET", label="LIN", value=int(lin)),
                pp.make_label(type="SET", label="PAR", value=int(par)),
                pp.make_label(type="SET", label="SET", value=int(set_id)),
                pp.make_label(type="SET", label="REF", value=bool(ref)),
            )
            seq.add_block(readout, adc)

        for lin in range(0, 6, 2):
            for par in range(3):
                line(False, 0, lin, par, 3, 1, imaging_sign)
        for lin in range(4):
            line(True, 0, lin, 0, 2, 0, refscan_sign)
        for par in range(4):
            line(True, 2, 0, par, 0, 2, refscan_sign)
        return seq

    def test_pulseq_labels_and_trajectory_give_both_conventions(self) -> None:
        """Polarity measured from Pulseq events should match the generator."""

        try:
            import pypulseq  # noqa: F401
        except ImportError:  # pragma: no cover - optional in minimal envs
            self.skipTest("pypulseq is not installed")

        for imaging, refscan, reversed_axes in (
            ((-1, -1), (1, 1), ("LIN", "PAR")),
            ((-1, -1), (-1, -1), ()),
        ):
            with self.subTest(imaging=imaging, refscan=refscan):
                seq = self._build_sequence(imaging, refscan)
                ktraj_adc = seq.calculate_kspace()[0]
                polarity = read_sequence_pe_polarity(seq, ktraj_adc)
                self.assertEqual(polarity.imaging, imaging)
                self.assertEqual(polarity.refscan, refscan)
                self.assertEqual(polarity.reversed_axes, reversed_axes)


if __name__ == "__main__":
    unittest.main()
