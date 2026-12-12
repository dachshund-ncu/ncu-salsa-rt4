"""Exercise the proposed S.6F.2 projection with the retained SSDDR session."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ncu_salsa_rt4.calibration import unscale_supplied_calibrated_row
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
from tests.reference.ssddr.supplied_compatibility import FITS_CASES, check_retained_gates, session_for
from tests.reference.ssddr.test_supplied_compatibility import OPTIONS, project_session


def check_manual_edits(session_type):
    session = session_type(None, load_calibration=False)
    session.actualBBC = 1
    spectrum = np.array([0., 5., 20., 1., -5.])
    positive = np.full(5, 1e18)
    negative = np.full(5, -1e18)
    session.obs = SimpleNamespace(mergedScans=[
        SimpleNamespace(pols=[row, row.copy()]) for row in (positive, spectrum, negative)
    ])
    session.velTab = np.tile(np.arange(5.), (2, 1))
    session.clearStackedData()
    session.remove_channels(1, 1, ((2, 2),))
    session.remove_channels(1, 1, ((3, 3),))
    edited = session.scan_samples(1, 1)
    np.testing.assert_array_equal(edited, [0., 10., 5.5, 1., -5.])
    np.testing.assert_array_equal(session.scan_samples(2, 1), spectrum)
    assert session.scan_samples(1, 1) is edited
    session.scansInStack, session.stack = [0, 1, 2], [positive, edited, negative]
    np.testing.assert_array_equal(session.stack_mean(), np.zeros(5))
    session.scansInStack, session.stack = [0, 2, 1], [positive, negative, edited]
    np.testing.assert_array_equal(session.stack_mean(), edited / 3)


def verify(historical, output):
    from simpleSingleDishDataReductor.data.caltabClass import CalibrationProvenance
    from simpleSingleDishDataReductor.data.dataClass import dataContainter
    from simpleSingleDishDataReductor.data.exports import publish

    output.mkdir(parents=True, exist_ok=False)

    def publish_supplied(session, target, *, before_publish=None, overwrite=True):
        factors, provenance = session._result_calibration()
        spectra = (session.finalLHC, session.finalRHC)
        session._validate_polarizations(*spectra, *session.bbcs_used, coefficients=factors)
        product = project_session(session.obs, spectra, session.bbcs_used, session.freqTab, session.velTab,
                                  factors, provenance)

        def write(stage):
            write_reduced_fits(product, stage, **OPTIONS)
            if before_publish is not None:
                before_publish()

        publish(target, write, overwrite=overwrite)
        return product

    def compare_supplied(session, expected):
        target = output / f"salsa-{expected.name}"
        product = publish_supplied(session, target, overwrite=False)
        assert target.read_bytes() == expected.read_bytes(), expected.name
        return product

    for case in FITS_CASES:
        session = session_for(case, dataContainter, CalibrationProvenance)
        expected = historical / f"{case}.fits"
        with patch("simpleSingleDishDataReductor.data.dataClass.write_fits",
                   side_effect=AssertionError("The replacement called the retained writer")):
            compare_supplied(session, expected)

    # The helper exercises the retained binding checks and writes one independent reference.
    (output / "flattened-and-replaced.fits").write_bytes((historical / "flattened-and-replaced.fits").read_bytes())
    check_retained_gates(dataContainter, CalibrationProvenance, output, compare_supplied)

    def cancelled():
        raise RuntimeError("cancelled")

    target = output / "existing.fits"
    target.write_bytes(b"previous")
    session = session_for("one", dataContainter, CalibrationProvenance)
    try:
        publish_supplied(session, target, before_publish=cancelled)
    except RuntimeError as exc:
        assert str(exc) == "cancelled"
    else:
        raise AssertionError("Publication did not report cancellation")
    assert target.read_bytes() == b"previous"
    assert all(path.is_file() for path in output.iterdir())

    session.finalFitRes = np.array([0.1, 0.2, 0.7])
    working = session.calibrate(coefficient=3.)
    assigned = np.nextafter(working, 2.)
    expected = unscale_supplied_calibrated_row(assigned, 3.)
    session.finalFitRes = assigned
    assert session._final_unscaled.tobytes() == expected.tobytes()
    check_manual_edits(dataContainter)
    print(f"{len(FITS_CASES) + 1} exact FITS projections, publication rollback, inverse assignment "
          "and sequential manual edits verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.historical, args.output)
