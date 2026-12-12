"""Deterministic inputs and independent S.6F.1 capture through SSDDR sessions."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


PRODUCER_RELEASE = "1.31"
POLS = ("LHC", "RHC")
BBCS = (2, 1)
TABLE_TEXT = ("1000 1\n2000 3\n", "1000 2\n2000 4\n")
FITS_CASES = {
    "one": (1, "same"),
    "two": (2, "same"),
    "short": (7, "same"),
    "edge-limit": (50, "same"),
    "above-edge-limit": (51, "same"),
    "non-increasing": (64, "non-increasing"),
    "axis-input-dtype": (64, "float32"),
    "flattened-and-replaced": (64, "legacy-calibrated"),
    "unknown-table-fields": (64, "unknown"),
    "manual-unity": (64, "manual"),
}
INVERSE_CASES = {
    "unity": (np.array([-0.0, 0.125, -1.5], dtype=np.float32), 1.0),
    "float64-rounding": (np.array([np.nextafter(1., 0.), np.nextafter(1., 2.), -0.0]), 3.0),
    "float32-input": (np.array([0.1, 0.2, 0.7], dtype=np.float32), 1.3),
    "integer-input": (np.array([2, -3, 10]), 7.0),
    "empty": (np.empty(0), 2.0),
    "nonfinite-assignment": (np.array([np.nan, np.inf, -np.inf]), 3.0),
    "overflow": (np.array([np.finfo(float).max]), 0.25),
}


def fits_case(name):
    size, mode = FITS_CASES[name]
    index = np.arange(size)
    spectra = ((index / 7 - 2).astype(np.float32), index / -13 + 3)
    spectra[0][0] = -0.0
    rest = [6668.518, 6668.518]
    frequency = np.tile(6667 + index / 16, (2, 1))
    velocity = np.tile(-4 + index / 8, (2, 1))
    if mode == "non-increasing":
        frequency[1] = frequency[1, ::-1]
        frequency[1, 16] = 6700.
        velocity[1, 12:14] = -19.
        velocity[1, -1] = -10.
        frequency[0, 22] = 6600.
        velocity[0, 27] = 20.
        rest[0] = 6035.092
    if mode == "float32":
        frequency = (frequency + 0.00029).astype(np.float32)
        velocity = (velocity + 0.00019).astype(np.float32)
        frequency[1, 32] = 6630.
        velocity[1, 2] = 10.
    if mode == "legacy-calibrated":
        frequency[1] += 5.0
        velocity[0] += 2.0
    first = SimpleNamespace(
        sourcename="external", isotime="2020-02-29T04:05:06.010",
        rah=6, ram="08", ras=3.25, decd="-0", decm=2, decs="09",
        AZ=13.456789, EL=23.456789, rest=rest, vlsr=[-2.0, 3.25],
        bbcnr=[77], tsys=[np.nan, 12345.6], baryvel=np.inf,
    )
    if mode in ("manual", "legacy-calibrated"):
        first.lsrvel = -7.125
        first.baryvel = 0.03125
    observation = SimpleNamespace(scans=[first], mjd=58908.6)
    provenance = {}
    factors = dict(LHC=None, RHC=None)
    if mode in ("legacy-calibrated", "unknown", "manual"):
        factors = dict(LHC=1.0 if mode == "manual" else 2.0, RHC=3.0)
    if mode == "legacy-calibrated":
        for pol, member, table in zip(POLS, ("L1", "R1"), TABLE_TEXT, strict=True):
            provenance[pol] = dict(
                method="INTERP", table=f"CALTAB_M/CALTAB_{member}",
                checksum=sha256(table.encode()).hexdigest(), generation="old-generation",
                observation_mjd=51500., epochs=(51000., 52000.), coverage=(51000., 52000.),
            )
    if mode == "unknown":
        provenance = dict(
            LHC=dict(method="EXACT", epochs=(51000., 51000.), table="CALTAB źródło"),
            RHC=dict(method="ENDPOINT", epochs=(52000., 52000.)),
        )
    return observation, spectra, frequency, velocity, factors, provenance


def session_for(name, session_type, provenance_type):
    observation, spectra, frequency, velocity, factors, declarations = fits_case(name)
    session = session_type(None, load_calibration=False)
    session.obs = observation
    session.bbcs_used = list(BBCS)
    session.finalLHC, session.finalRHC = spectra
    session.freqTab, session.velTab = frequency, velocity
    session.saved_calibration = {
        pol: (factors[pol], provenance_type(**declarations[pol]) if pol in declarations else None)
        for pol in POLS
    }
    return session


def check_retained_gates(session_type, provenance_type, output, compare_supplied=None):
    """Run the retained app with the installed entry SALSA to exercise both gates."""
    from ncu_salsa_rt4.calibration import (
        CalibrationBand, UnscaledSpectrum, apply_calibration, manual_calibration, table_calibration,
    )
    from ncu_salsa_rt4.reduced_product import ProductObservation
    from simpleSingleDishDataReductor.data.salsa_backend import retains_fits_provenance

    session = session_for("flattened-and-replaced", session_type, provenance_type)
    session.prepared_observation = SimpleNamespace(
        metadata=ProductObservation("external", 58908.6, "2020-02-29T04:05:06.010",
                                    (6, 8, 3.25), ("-0", 2, 9), 13.456789, 23.456789),
        bbc=lambda slot: SimpleNamespace(hardware_id=None, first_tsys_mk=None),
    )
    samples = session.finalLHC
    unscaled = UnscaledSpectrum(samples, amplitude_unit="K")
    manual = apply_calibration(unscaled, manual_calibration(2.0))
    _, flattened = session.saved_calibration["LHC"]
    assert session._product_row(manual, 2, "LHC", flattened) is None

    original = table_calibration(
        (CalibrationBand("CALTAB_M", (5.9, 7.0), lhc=TABLE_TEXT[0], rhc=TABLE_TEXT[1],
                         generation="old-generation"),),
        rest_mhz=6035.092, observation_mjd=51500., polarization="LHC",
    )
    bound_elsewhere = replace(flattened, scientific=original)
    table_row = apply_calibration(unscaled, original)

    assert retains_fits_provenance(original, bound_elsewhere)
    assert session._product_row(table_row, 2, "LHC", bound_elsewhere) is None
    session.saved_calibration["LHC"] = (original.factor, bound_elsewhere)
    with patch("simpleSingleDishDataReductor.data.exports.version", return_value=PRODUCER_RELEASE):
        bound_path = output / "different-original-binding.fits"
        session.saveReducedDataToFits(destination=bound_path)
    assert bound_path.read_bytes() == (output / "flattened-and-replaced.fits").read_bytes()
    if compare_supplied is not None:
        supplied = compare_supplied(session, bound_path)
        assert supplied.lhc.calibration.rest_mhz == original.table.rest_mhz
        assert supplied.lhc.calibration.observation_mjd == original.table.observation_mjd

    left = session._product_row(manual, 2, "LHC", None)
    right = session._product_row(manual, 1, "RHC", None)
    rows = dict(LHC=left, RHC=right)
    spectra = (left.spectrum.samples, right.spectrum.samples)
    assert session._science_product(rows, spectra, BBCS) is not None
    assert session._science_product(rows, (spectra[0].copy(), spectra[1]), BBCS) is None
    session.velTab[1, 0] += 0.125
    assert session._science_product(rows, spectra, BBCS) is None

    non_increasing = session_for("non-increasing", session_type, provenance_type)
    session.freqTab, session.velTab = non_increasing.freqTab, non_increasing.velTab
    assert session._product_row(manual, 2, "LHC", None) is None


def capture(output):
    # Imports resolve from the specified external checkout, with its appropriate SALSA pin.
    from simpleSingleDishDataReductor.data import dataClass, exports
    from simpleSingleDishDataReductor.data.caltabClass import CalibrationProvenance

    output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for case in FITS_CASES:
        session = session_for(case, dataClass.dataContainter, CalibrationProvenance)
        path = output / f"{case}.fits"
        with patch.object(exports, "version", return_value=PRODUCER_RELEASE):
            session.saveReducedDataToFits(destination=path)
        cases[case] = sha256(path.read_bytes()).hexdigest()
    if hasattr(dataClass.dataContainter, "_product_row"):
        check_retained_gates(dataClass.dataContainter, CalibrationProvenance, output)

    inverse = {}
    for case, (samples, factor) in INVERSE_CASES.items():
        session = dataClass.dataContainter(None, load_calibration=False)
        session.finalFitRes = np.ones(3)
        session.calibrate(coefficient=factor)
        with np.errstate(over="ignore"):
            session.finalFitRes = samples
        inverse[case] = session._final_unscaled.astype("<f8").tobytes().hex()
    invalid_factors = {}
    for factor in (None, np.nan, np.inf, -1., 0.):
        session = dataClass.dataContainter(None, load_calibration=False)
        session.finalFitRes = np.ones(3)
        try:
            session.calibrate(coefficient=factor)
        except ValueError as exc:
            invalid_factors[str(factor)] = str(exc)
        else:
            raise AssertionError(f"Accepted invalid factor {factor!r}")

    session = dataClass.dataContainter(None, load_calibration=False)
    session.finalFitRes = np.array([0.1, 0.2, 0.7])
    working = session.calibrate(coefficient=3.)
    session.finalFitRes = working
    identical_assignment = session._final_unscaled.astype("<f8").tobytes().hex()
    result = {
        "sources": {Path(module.__file__).name: sha256(Path(module.__file__).read_bytes()).hexdigest()
                    for module in (dataClass, exports)},
        "producer_release": PRODUCER_RELEASE,
        "fits_sha256": cases,
        "inverse_float64_le_hex": inverse,
        "invalid_factors": invalid_factors,
        "identical_assignment_float64_le_hex": identical_assignment,
    }
    (output / "compatibility.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    capture(parser.parse_args().output)
