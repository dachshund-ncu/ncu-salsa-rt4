"""S.3 independent expectations and additive API ownership/contract checks."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from io import StringIO
import csv
import math

import numpy as np
import pytest

from ncu_salsa_rt4 import NativeSpectrum, NativeVelocityAxis, SpectralDataset
from ncu_salsa_rt4.observation import ObservationIdentity, PolarizationRms, UnitDeclaration, _ArrayStorage
from ncu_salsa_rt4.spectral_analysis import (
    POLARIZATIONS, ChannelInterval, VelocityInterval, NearestVelocity, ReferenceChannels,
    FullNative, Coverage, VariabilityFlag, IncompatibleGridError, select_channels,
    compatible_velocity_grids, average_over_velocity, light_curve_at_velocity,
    integrated_flux_density, average_over_time, peak_light_curve, variability, _peak_indices,
)
from ncu_salsa_rt4.scientific_exports import serialize_result, write_result, VariabilityStatistic
from .test_input_validation import HISTORICAL


@pytest.fixture(scope="module")
def template():
    return NativeSpectrum.from_fits(HISTORICAL)


def record(template, axis, intensity, *, pols=None, rms=(1., 2., 3., 4.), epoch=60000,
           name="synthetic", dtype="f8", unit=None, right=None):
    length = len(axis)
    if pols is None:
        pols = [intensity, np.arange(length), np.arange(length)+10, np.arange(length)+20]
    metadata = replace(template.metadata, taper_provenance="unknown", mjd=epoch, iso_time="2024-01-01T00:00:00",
                       lhc_unit=UnitDeclaration("TUNIT1", unit is not None, unit, False, None),
                       rhc_unit=UnitDeclaration("TUNIT2", right is not None, right, False, None))
    return NativeSpectrum(
        ObservationIdentity.create(name), metadata,
        NativeVelocityAxis.from_values(np.array(axis, dtype=np.float64)),
        PolarizationRms(*rms),
        *(_ArrayStorage.capture(np.array(p, dtype=dtype)) for p in pols),
    )


def test_midpoint_ties_and_exact_intervals():
    axis = NativeVelocityAxis.from_values(np.array([-3., -1., 4., 6.]))
    for v, expected in [(-4, 1), (-2, 2), (1.5, 3), (5, 4), (7, 4)]:
        assert select_channels(axis, NearestVelocity(v)).first == expected
    for v in [np.nextafter(-4., -np.inf), np.nextafter(7., np.inf)]:
        assert select_channels(axis, NearestVelocity(v)).coverage is Coverage.UNAVAILABLE
    assert select_channels(axis, VelocityInterval(-1., 4.)).count == 2
    assert select_channels(axis, VelocityInterval(-9., 4.)).coverage is Coverage.PARTIAL
    assert select_channels(axis, VelocityInterval(-2., -1.1)).count == 0
    chosen = select_channels(axis, VelocityInterval(np.nextafter(-1., np.inf), 4.))
    assert chosen.first == 3 == chosen.last
    assert select_channels(axis, FullNative()).coverage is Coverage.FULL_NATIVE
    single = NativeVelocityAxis.from_values(np.array([2.]))
    assert select_channels(single, NearestVelocity(2.5)).first == 1
    assert select_channels(single, NearestVelocity(2.51)).count == 0
    empty = NativeVelocityAxis.from_values(np.array([], dtype=float))
    assert select_channels(empty, FullNative()).count == 0
    with pytest.raises(ValueError):
        NativeVelocityAxis.from_values(np.array([2., 1., 3.]))
    for bad in [(0, 1), (3, 2)]:
        with pytest.raises(ValueError):
            ChannelInterval(*bad)
    with pytest.raises(TypeError):
        ChannelInterval(1.0, 2)
    with pytest.raises(ValueError):
        VelocityInterval(1., float("nan"))


def test_native_ragged_duplicate_coverage_and_units(template):
    a = record(template, [-2, 0, 3, 7], [1, 4, 9, 16], dtype="f4", unit="K", right="Jy")
    b = record(template, [2, 6], [8, 10], unit=42)
    c = record(template, [20, 21, 22], [0, 0, 0])
    dataset = SpectralDataset((a, b, c))
    result = average_over_velocity(dataset, VelocityInterval(-2, 3))
    assert [r.observation.identity for r in result.rows] == [a.identity, b.identity, c.identity]
    assert [r.observation.mjd for r in result.rows] == [60000]*3
    assert result.rows[0].flux.i == 14/3
    assert result.rows[0].selected.mean == 1/3
    assert result.rows[1].flux.i == 8
    assert result.rows[1].selected.coverage is Coverage.PARTIAL
    assert result.rows[2].selected.coverage is Coverage.UNAVAILABLE
    assert math.isnan(result.rows[2].flux.i)
    assert result.rows[2].channel_rms is c.rms
    assert result.unit_diagnostics.conflicting
    assert result.rows[1].unit_diagnostics.malformed_count == 1
    mapped = average_over_velocity(dataset, ReferenceChannels(a.identity.observation_id, 2, 3))
    assert mapped.selection.physical_bounds == (0., 3.)
    assert mapped.rows[0].selected.first == 2
    assert mapped.rows[1].selected.count == 1
    assert light_curve_at_velocity(dataset, 3.).rows[1].flux.i == 8
    local = average_over_velocity(dataset, ChannelInterval(1, 2))
    assert local.rows[0].flux.i == 2.5 and local.rows[1].flux.i == 9
    with pytest.raises(ValueError):
        average_over_velocity(dataset, ChannelInterval(1, 3))
    with pytest.raises(ValueError):
        average_over_velocity(dataset, ReferenceChannels("not present", 1, 2))
    for op in (average_over_time, variability):
        with pytest.raises(IncompatibleGridError):
            op(dataset)
    with pytest.raises(IncompatibleGridError):
        integrated_flux_density(dataset, ChannelInterval(1, 2))
    for op in (lambda: integrated_flux_density(SpectralDataset(()), FullNative()),
               lambda: average_over_time(SpectralDataset(())),
               lambda: average_over_velocity(SpectralDataset(()), FullNative())):
        with pytest.raises(ValueError, match="at least one observation"):
            op()


def test_trapezoid_irregular_missing_and_singleton(template):
    a = record(template, [-2, 0, 3, 7], [1, 4, 9, 16], rms=(2, 2, 2, 2), dtype="f4")
    b = record(template, [0, 3, 7], [np.nan, 9, 16], rms=(2, 2, 2, 2))
    c = record(template, [18], [99])
    d = record(template, [], [])
    result = integrated_flux_density(SpectralDataset((a, b, c, d)), FullNative())
    # widths 2,3,4 and trapezoid weights 1, 2.5, 3.5, 2.
    weights = np.array([1., 2.5, 3.5, 2.])
    assert result.rows[0].flux.i == np.dot(weights, [1, 4, 9, 16])
    assert result.rows[0].integration_uncertainty.i == pytest.approx(2*np.linalg.norm(weights))
    assert math.isnan(result.rows[1].flux.i)
    assert isfinite(result.rows[1].integration_uncertainty.i)
    assert np.isnan(result.rows[2].flux).all()
    assert np.isnan(result.rows[2].integration_uncertainty).all()
    assert result.rows[3].selected.coverage is Coverage.UNAVAILABLE
    assert math.isnan(result.rows[3].integration_uncertainty.i)
    r = integrated_flux_density(SpectralDataset((a, b)), VelocityInterval(-1, 6))
    assert r.rows[0].flux.i == 19.5
    assert r.rows[1].selected.coverage is Coverage.PARTIAL
    gap = integrated_flux_density(SpectralDataset((b,)), ChannelInterval(1, 2)).rows[0]
    assert math.isnan(gap.flux.i) and math.isnan(gap.integration_uncertainty.i)
    assert isfinite(gap.integration_uncertainty.v)
    singleton = integrated_flux_density(SpectralDataset((a,)), ChannelInterval(2, 2))
    assert np.isnan(singleton.rows[0].flux).all()


def isfinite(value):
    return math.isfinite(value)


def test_common_grid_average_precision_and_invalid(template):
    a = record(template, [0, 1, 3], [1e8, 2, 4], dtype="f4", rms=(3, 3, 3, 3))
    b = record(template, [0, 1, 3], [1, 4, 6], rms=(4, 4, 4, 4))
    c = record(template, [0, 1, 3], [-1e8, np.nan, 8], rms=(12, 12, 12, 12))
    d = SpectralDataset((a, b, c))
    result = average_over_time(d)
    assert result.axis is d[0].axis
    np.testing.assert_array_equal(result.flux.i, [1/3, np.nan, 6.])
    assert result.rms.i == 13/3
    assert average_over_time(d[:1]).rms.i == 3
    assert result.flux.i.dtype == np.float64
    with pytest.raises(ValueError):
        result.flux.i.setflags(write=True)
    with pytest.raises(ValueError, match="complete samples"):
        peak_light_curve(d, ChannelInterval(1, 1))
    with pytest.raises(ValueError, match="complete samples"):
        variability(d)
    near = NativeVelocityAxis.from_values(np.array([0., 1., 3.0000005]))
    far = NativeVelocityAxis.from_values(np.array([0., 1., 3.000002]))
    assert compatible_velocity_grids(d[0].axis, near)
    assert not compatible_velocity_grids(d[0].axis, far)
    close_spacing = NativeVelocityAxis.from_values(np.array([0., 1e-5, 2e-5]))
    shifted = NativeVelocityAxis.from_values(close_spacing.values + 3e-8)
    assert not compatible_velocity_grids(close_spacing, shifted)
    large = record(template, [0, 1], [1, 2], rms=(1e200,)*4)
    huge = SpectralDataset((large, replace(large, identity=ObservationIdentity.create("copy"))))
    assert average_over_time(huge).rms.i == pytest.approx(1e200 / np.sqrt(2))


def _strict_sort(values):
    order = list(range(len(values)))
    for i in range(len(order)-1):
        for j in range(i+1, len(order)):
            if values[order[j]] < values[order[i]]:
                order[i], order[j] = order[j], order[i]
    return tuple(order[-min(len(order), 3):][::-1])


def test_peak_strict_ties_and_companion_pols(template):
    # Exhaustively cover ties, including reorderings caused by smaller values.
    for n in range(1, 8):
        for values in product(range(3), repeat=n):
            assert _peak_indices(np.array(values)) == _strict_sort(values)
    a = record(template, [0., 1., 3., 4., 8.], [3, 3, 0, 3, 3])
    d = SpectralDataset((a,))
    r = peak_light_curve(d, ChannelInterval(1, 5)).rows[0]
    ids = _strict_sort(a.stokes_i)
    assert r.peak_channels == tuple(i+1 for i in ids)
    assert r.flux.rhc == sum(a.rhc[list(ids)])/3
    assert r.peak_velocity == sum(a.velocity[list(ids)])/3
    small = peak_light_curve(d, ChannelInterval(2, 3)).rows[0]
    assert small.peak_channels == (2, 3)
    assert small.channel_rms is a.rms


def test_variability_formula_and_diagnostics(template):
    a = record(template, [0, 1, 2], [2, -4, 10], rms=(1, 1, 1, 1))
    b = record(template, [0, 1, 2], [8, -2, 10], rms=(2, 2, 2, 2))
    d = SpectralDataset((a, b))
    r = variability(d)
    # Equal mean 5, adjusted upper/lower 6 and 3, weighted moment.
    assert r.vi.i[0] == 1/3
    assert r.reduced_chi_squared.i[0] == 11.25
    weighted_moment = 2*(2-5) + 8*(8-5)/4
    assert weighted_moment == 0
    assert r.fi.i[0] == 0
    assert r.vi.i[1] == 0
    assert r.flags.i[1] & VariabilityFlag.VI_SIGNIFICANCE_CUT
    assert r.flags.i[2] & VariabilityFlag.FI_SIGNIFICANCE_CUT
    z = replace(a, rms=PolarizationRms(0., 0., 0., 0.))
    zero = variability(SpectralDataset((z, b)))
    assert zero.reduced_chi_squared.i[0] == 0
    assert zero.fi.i[0] == 0
    assert zero.flags.i[0] & VariabilityFlag.ZERO_ERROR
    assert zero.vi.i[0] > 0
    bad = replace(a, rms=PolarizationRms(np.nan, 1., 1., 1.))
    invalid = variability(SpectralDataset((bad, b)))
    assert (invalid.vi.i == 0).all() and (invalid.fi.i == 0).all()
    assert (invalid.flags.i & VariabilityFlag.INVALID_INPUT).all()
    assert (variability(d[:1]).flags.i == VariabilityFlag.INSUFFICIENT_EPOCHS).all()
    with pytest.raises(ValueError):
        variability(d, relative_error=-.1)
    # Independent positive FI case with relative calibration error.
    a = record(template, [0., 1.], [10., 15.], rms=(1.,)*4)
    b = record(template, [0., 1.], [30., 15.], rms=(1.,)*4)
    r = variability(SpectralDataset((a,b)), relative_error=.05)
    flux = np.array([10.,30.])
    errors = np.hypot(1.,.05*flux)
    weights = 1/errors**2
    mean = 20.
    moment = np.sum(weights*flux*(flux-mean))
    expected = np.sqrt((moment-1)*2/weights.sum())/mean
    assert r.fi.i[0] == pytest.approx(expected)


def test_export_schema_precision_and_independent_calls(template, tmp_path):
    a = record(template, [0., 1.2345678901234567, 3.], [1.234567891, 2, 5], unit="K", right="K")
    b = record(template, [0., 1.2345678901234567, 3.], [3, 4, 5], unit="Jy")
    d = SpectralDataset((a,b))
    before = [(r.velocity.tobytes(), r.stokes_i.tobytes(), r.stokes_i.dtype) for r in d]
    with ThreadPoolExecutor(4) as workers:
        results = list(workers.map(lambda _: integrated_flux_density(d, FullNative()), range(8)))
    assert all(r.rows[0].flux == results[0].rows[0].flux for r in results)
    assert before == [(r.velocity.tobytes(), r.stokes_i.tobytes(), r.stokes_i.dtype) for r in d]
    aov = average_over_velocity(d, ChannelInterval(2, 2))
    text = serialize_result(aov)
    row = next(csv.DictReader(StringIO(text)))
    assert row["sampled_min (km/s)"] == "1.2345678901234567"
    assert row["I"] == "2.0000000"
    assert row["observation_id"] == a.identity.observation_id
    assert row["uncertainty_model"] == "original_channel_rms_not_mean_uncertainty"
    content = serialize_result(results[0])
    header = next(csv.reader(StringIO(content)))
    assert header[:11] == ["time_in_isoformat", "MJD", "year", "I", "I_error", "V", "V_error",
                           "LHC", "LHC_error", "RHC", "RHC_error"]
    assert next(csv.DictReader(StringIO(content)))["uncertainty_model"] == "independent_channel_trapezoid_weights"
    path = tmp_path/"result.csv"
    write_result(results[0], path)
    assert path.read_text() == content
    with pytest.raises(FileExistsError):
        write_result(results[0], path)
    spectrum = serialize_result(average_over_time(d))
    assert spectrum.startswith("# analysis ")
    assert len([s for s in spectrum.splitlines() if s.startswith("# observation ")]) == 2
    assert next(s for s in spectrum.splitlines() if not s.startswith("#")).startswith("channel,V_lsr (km/s),I,I_error")
    for stat in VariabilityStatistic:
        content = serialize_result(variability(d), statistic=stat, delimiter="\t")
        assert "I_flags" in content
    assert "peak_channels" in serialize_result(peak_light_curve(d, ChannelInterval(1, 3)))


def test_significance_boundaries_and_nonfinite_derived_values(template):
    a = record(template, [0., 1., 2.], [0., 0., 0.], rms=(0.,)*4)
    b = record(template, [0., 1., 2.], [.1, np.nextafter(.1, np.inf), 3.], rms=(0.,)*4)
    v = variability(SpectralDataset((a,b)))
    assert v.vi.i[0] == 0.  # strict > 0.1, not >=
    assert v.vi.i[1] == 1.
    assert (v.fi.i == 0.).all()
    c = record(template, [0.,1.,2.], [3., 3.0001, 6.], rms=(1.,)*4)
    d = record(template, [0.,1.,2.], [0., 0., 0.], rms=(1.,)*4)
    v = variability(SpectralDataset((d,c)))
    assert v.vi.i[0] == 0.  # strict max > 3*error
    assert v.vi.i[1] > 0.
    assert v.fi.i[2] > 0.  # inclusive mean >= 3*mean RMS
    huge = record(template, [0., 1.], [np.inf, 3.], rms=(np.inf,1.,1.,1.))
    aot = average_over_time(SpectralDataset((huge,)))
    assert aot.invalid_flux("I").tolist() == [True, False]
    assert aot.invalid_rms == (True,False,False,False)
    row = integrated_flux_density(SpectralDataset((huge,)), FullNative()).rows[0]
    assert row.invalid_flux[0] and row.invalid_uncertainty[0]


def test_float32_axis_exact_bounds_and_concurrent_analyses(template):
    axis = NativeVelocityAxis.from_values(np.array([1.,2.,3.],dtype=np.float32))
    assert select_channels(axis, VelocityInterval(np.nextafter(1.,2.),2.)).first == 2
    a = record(template,[0.,1.,2.,3.],[1.,4.,3.,2.], dtype="f4")
    b = record(template,[0.,1.,2.,3.],[2.,9.,3.,2.], dtype="f8")
    dataset = SpectralDataset((a,b))
    def snapshot(_):
        v = variability(dataset,relative_error=.05)
        m = average_over_time(dataset)
        p = peak_light_curve(dataset,ChannelInterval(1,4))
        c = average_over_velocity(dataset,FullNative())
        return v.vi.i.tobytes(),v.fi.i.tobytes(),v.flags.i.tobytes(),m.flux.i.tobytes(),p.rows[0].peak_channels,c.rows[0].flux
    expected = snapshot(0)
    with ThreadPoolExecutor(4) as pool:
        assert all(result==expected for result in pool.map(snapshot,range(12)))


def test_descending_closed_velocity_and_coverage(template):
    wanted = VelocityInterval(-1, 3)
    records = (record(template, [3, 1, 0, -2], [3, 1, 0, -2]),
               record(template, [0, 1, 3], [0, 1, 3]))
    ds = SpectralDataset(records)
    for result in (integrated_flux_density(ds, wanted), average_over_velocity(ds, wanted)):
        assert [row.selected.count for row in result.rows] == [3, 3]
        assert [row.selected.coverage for row in result.rows] == [Coverage.COMPLETE, Coverage.PARTIAL]
        assert result.rows[0].flux.i == result.rows[1].flux.i
    assert integrated_flux_density(ds, wanted).rows[0].flux.i == 4.5
