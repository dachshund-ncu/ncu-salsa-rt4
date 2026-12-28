"""S.3 identical-input parity against checksum-pinned S.2 Desktop 2.10 captures."""
from dataclasses import replace
from pathlib import Path
import csv
import hashlib
import json
import os

import numpy as np
import pytest

from ncu_salsa_rt4 import IntegrationModel, NativeSpectrum, NativeVelocityAxis, SpectralDataset
from ncu_salsa_rt4.observation import ObservationIdentity, PolarizationRms, UnitDeclaration, _ArrayStorage
from ncu_salsa_rt4.spectral_analysis import (
    POLARIZATIONS, ChannelInterval, VelocityInterval, NearestVelocity, ReferenceChannels,
    FullNative, Coverage, IncompatibleGridError, compatible_velocity_grids,
    average_over_velocity, integrated_flux_density, average_over_time, peak_light_curve, variability,
)
from ncu_salsa_rt4.scientific_exports import serialize_result
from .test_input_validation import HISTORICAL

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT/"tests/s2/reference_inventory.json").read_text())
DESKTOP_ROOT = Path(os.environ.get("SALSA_DESKTOP_REFERENCE", ROOT/INVENTORY["artifact_root"]))
RTOL = 2e-12
ATOL = 2e-12


def checked(name):
    path = DESKTOP_ROOT/name
    if not path.is_file():
        pytest.skip("S.2 Desktop reference unavailable; run tests/s2/prepare_desktop.sh")
    expected = INVENTORY["numerical_tsv_sha256"][name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    return path


def read_table(name):
    with checked(name).open() as file:
        return list(csv.DictReader(file, delimiter="\t"))


def identical_input_dataset(case):
    base = NativeSpectrum.from_fits(HISTORICAL)
    records = []
    samples = np.loadtxt(checked(case+"/samples.tsv"), delimiter="\t", skiprows=1)
    for row in read_table(case+"/epochs.tsv"):
        epoch = int(row["epoch"])
        subset = samples[samples[:,0] == epoch]
        meta = replace(base.metadata, iso_time=row["ISO"], mjd=float(row["MJD"]))
        if case == "capture-native-v2":
            # Tagged velocity fixture generator explicitly declares K for both columns.
            meta = replace(meta, lhc_unit=UnitDeclaration("TUNIT1", True, "K", False, None),
                           rhc_unit=UnitDeclaration("TUNIT2", True, "K", False, None))
        # Desktop stores L/R as compact E where exact, and computes in double.
        pols = []
        for index, col in enumerate(subset[:,3:].T):
            if index >= 2 and np.array_equal(col, col.astype("f4").astype("f8"), equal_nan=True):
                col = col.astype("f4")
            pols.append(_ArrayStorage.capture(col))
        records.append(NativeSpectrum(
            ObservationIdentity.create(row["filename"], input_index=epoch-1),
            meta, NativeVelocityAxis.from_values(subset[:,2]),
            PolarizationRms(*(float(row["RMS_"+pol]) for pol in POLARIZATIONS)), *pols))
    return SpectralDataset(tuple(records))


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)


@pytest.mark.parametrize("case", ["capture-native-v2", "capture-real-v2"])
def test_tagged_desktop_identical_input_parity(case):
    dataset = identical_input_dataset(case)
    selected = {
        "nearest": NearestVelocity(1.2), "interval": VelocityInterval(-2,4),
        "out_of_coverage": NearestVelocity(1000), "local_channels": ChannelInterval(25,60),
        "reference_channels": ReferenceChannels(dataset[0].identity.observation_id,25,60),
    }
    aov = {key: average_over_velocity(dataset, v) for key,v in selected.items()}
    for expected in read_table(case+"/aov.tsv"):
        row = aov[expected["selection"]].rows[int(expected["epoch"])-1]
        assert row.selected.count == int(expected["count"])
        assert (row.selected.first or 0) == int(expected["first"])
        assert (row.selected.last or 0) == int(expected["last"])
        near([row.selected.minimum, row.selected.maximum, row.selected.mean],
             [float(expected[k]) for k in ("min","max","mean")])
        near(row.flux,[float(expected[p]) for p in POLARIZATIONS])
        near([row.channel_rms.i, row.channel_rms.v, row.channel_rms.lhc, row.channel_rms.rhc],
             [float(expected["RMS_"+p]) for p in POLARIZATIONS])
    selected = {
        "full": FullNative(), "physical": VelocityInterval(-2,4),
        "single": VelocityInterval(1.2,1.2),
        "single_center": VelocityInterval(dataset[0].velocity[50], dataset[0].velocity[50]),
        "disjoint": VelocityInterval(1000,1001), "legacy": ChannelInterval(25,60),
    }
    if case == "capture-native-v2":
        with pytest.raises(IncompatibleGridError):
            integrated_flux_density(dataset, selected.pop("legacy"))
    # Desktop 2.10 integrated with independent channel errors. The template's
    # historical RT4 provenance now makes AUTO use Hanning covariance.
    integrals = {key: integrated_flux_density(dataset, v, model=IntegrationModel.INDEPENDENT)
                 for key, v in selected.items()}
    automatic = {key: integrated_flux_density(dataset, v) for key, v in selected.items()}
    for expected in read_table(case+"/integrals.tsv"):
        row = integrals[expected["selection"]].rows[int(expected["epoch"])-1]
        historical_flux = [float(expected[p]) for p in POLARIZATIONS]
        historical_errors = [float(expected["error_"+p]) for p in POLARIZATIONS]
        if row.selected.count == 1:
            # Desktop 2.10 returned empty sums. Since SALSA 0.5.0 a single
            # centre provides no trapezoid and both quantities are undefined.
            assert expected["selection"] == "single_center"
            assert historical_flux == historical_errors == [0.] * 4
            assert np.isnan(row.flux).all() and np.isnan(row.integration_uncertainty).all()
        else:
            near(row.flux, historical_flux)
            near(row.integration_uncertainty, historical_errors)
        auto = automatic[expected["selection"]].rows[int(expected["epoch"])-1]
        near(auto.flux, row.flux)
        near(auto.independent_uncertainty, row.integration_uncertainty)
    matched = SpectralDataset(tuple(r for r in dataset if compatible_velocity_grids(dataset[0].axis,r.axis)
                                    and all(np.isfinite(r.samples(p)).all() for p in POLARIZATIONS)))
    avg = average_over_time(matched)
    var = variability(matched, relative_error=.05)
    common = np.loadtxt(checked(case+"/common.tsv"), delimiter="\t", skiprows=1)
    np.testing.assert_array_equal(avg.axis.values, common[:,1])
    for base, series in [(2,avg.flux), (6,var.vi), (10,var.fi), (14,var.reduced_chi_squared)]:
        for i,p in enumerate(POLARIZATIONS):
            near(series.samples(p), common[:,base+i])
    rms = np.loadtxt(checked(case+"/mean_rms.tsv"), delimiter="\t", skiprows=1)
    near(avg.rms, rms)
    peaks = peak_light_curve(matched, ChannelInterval(25,60))
    for row, expected in zip(peaks.rows, read_table(case+"/peaks.tsv"), strict=True):
        assert row.observation.identity.filename == expected["filename"]
        near(row.peak_velocity, float(expected["velocity"]))
        near(row.flux,[float(expected[p]) for p in POLARIZATIONS])
    # Tagged unrounded values versus exported 7-decimal formatting.
    rendered = list(csv.DictReader(serialize_result(integrals["full"]).splitlines()))
    desktop = DESKTOP_ROOT/case/"full.csv"
    if desktop.exists():
        with desktop.open() as file:
            original = list(csv.DictReader(file))
        assert list(rendered[0])[:len(original[0])] == list(original[0])
        for row, expected in zip(rendered, original, strict=True):
            assert row["MJD"] == expected["MJD"]
            assert row["year"] == expected["year"]
            assert row["coverage"] == expected["coverage"]
            assert row["native_channel_count"] == expected["native_channel_count"]
            for field in list(expected)[3:11]:
                assert row[field] == expected[field]
            for key in ("actual_lower_km_s", "actual_upper_km_s"):
                near(float(row[key]), float(expected[key]))
