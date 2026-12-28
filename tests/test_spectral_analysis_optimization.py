"""S.5E exact ordered arithmetic, bounded scratch and ownership regression."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import math
import weakref

import numpy as np
import pytest

from ncu_salsa_rt4 import NativeSpectrum, NativeVelocityAxis, SpectralDataset
from ncu_salsa_rt4.observation import ObservationIdentity, PolarizationRms, UnitDeclaration, _ArrayStorage
from ncu_salsa_rt4 import spectral_analysis as s
from tests.test_input_validation import HISTORICAL


@pytest.fixture(scope="module")
def template():
    return NativeSpectrum.from_fits(HISTORICAL)


def record(template, axis, rows, i, rms=(.1, .2, .3, .4), units=(None, "K")):
    metadata = replace(template.metadata, taper_provenance="unknown", mjd=60000 + (i // 3) / 86400,
                       lhc_unit=UnitDeclaration("TUNIT1", True, units[0], True, "K"),
                       rhc_unit=UnitDeclaration("TUNIT2", True, units[1], False, None))
    return NativeSpectrum(
        ObservationIdentity.create(f"edge-{i}.fits", input_index=i),
        metadata, axis, PolarizationRms(*rms),
        *(_ArrayStorage.capture(np.asarray(row)) for row in rows),
    )


def ordered(values):
    # Independent explicit prefix and exact historical left-to-right order.
    work = np.empty(len(values) + 1, dtype=np.float64)
    work[0], work[1:] = 0., values
    return float(np.add.accumulate(work)[-1])


def exact_numbers(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def expected_curve(record, selected, integral):
    n = selected.count
    if not n:
        return (float("nan"),)*4, (float("nan"),)*4
    rows = [record.samples(p)[selected.slice] for p in s.POLARIZATIONS]
    if not integral:
        return tuple(float(row[0]) if n == 1 else ordered(row)/n for row in rows), None
    if n == 1:
        return (0.,)*4, (0.,)*4
    widths = np.abs(np.diff(record.velocity[selected.slice].astype(np.float64, copy=False)))
    flux = tuple(ordered(widths*(row.astype(np.float64)[:-1] + row.astype(np.float64)[1:])/2.) for row in rows)
    half = widths/2.
    weights = np.r_[half[0], half[:-1]+half[1:], half[-1]]
    factor = math.sqrt(ordered(weights*weights))
    return flux, tuple(float(v)*factor for v in (record.rms.i, record.rms.v, record.rms.lhc, record.rms.rhc))


@pytest.mark.parametrize("budget", [4096, 256*1024])
def test_bounded_aov_integration_order_and_nonfinite(template, monkeypatch, budget):
    rng = np.random.default_rng(125)
    axes = [NativeVelocityAxis.from_values(np.linspace(-8, 9, n)**3/50) for n in (31, 42, 103)]
    records = []
    for i in range(269):
        axis = axes[i % 3]
        n = axis.size
        a = rng.normal(size=n).astype(">f4")
        b = rng.normal(size=n).astype("f8")
        c = rng.integers(-100, 100, size=n, dtype=np.int16)
        d = rng.normal(size=n).astype(">f8")
        a[:4] = [0., -0., 1e15, -1e15]
        if i % 13 == 0:
            b[3] = np.array([0xfff8000000001234], dtype=np.uint64).view(np.float64)[0]
        if i % 17 == 0:
            d[7] = np.inf
        records.append(record(template, axis, [a, b, c, d], i, units=(42, "Jy") if i%3==0 else (None, "K")))
    ds = SpectralDataset(tuple(records))
    monkeypatch.setattr(s, "_BLOCK_BYTES", budget)
    calls = []
    original = s._Scratch.matrix
    def observed(self, rows, columns):
        calls.append(rows*columns*8)
        return original(self, rows, columns)
    monkeypatch.setattr(s._Scratch, "matrix", observed)
    for selection in (s.FullNative(), s.VelocityInterval(-1.2, 2.8), s.VelocityInterval(-20., -18.),
                      s.NearestVelocity(0.), s.ChannelInterval(3, 17),
                      s.ReferenceChannels(ds[0].identity.observation_id, 5, 15)):
        result = s.average_over_velocity(ds, selection)
        assert result.unit_diagnostics == ds.unit_diagnostics
        for source, row in zip(ds, result.rows, strict=True):
            assert row.observation.identity is source.identity and row.observation.metadata is source.metadata
            assert row.channel_rms is source.rms
            chosen = s.select_channels(source.axis, result.selection.local)
            assert (row.selected.start, row.selected.stop, row.selected.coverage) == (chosen.start, chosen.stop, chosen.coverage)
            with np.errstate(all="ignore"):
                flux, _ = expected_curve(source, chosen, False)
            exact_numbers(row.flux, flux)
        if isinstance(selection, (s.FullNative, s.VelocityInterval)):
            result = s.integrated_flux_density(ds, selection)
            for source, row in zip(ds, result.rows, strict=True):
                chosen = s.select_channels(source.axis, selection)
                with np.errstate(all="ignore"):
                    flux, err = expected_curve(source, chosen, True)
                exact_numbers(row.flux, flux)
                exact_numbers(row.integration_uncertainty, err)
    assert calls and max(calls) <= budget
    assert all(r.identity == source.identity for r, source in zip(ds, records))


def test_width_reuse_is_exact_axis_only_and_bounded(template, monkeypatch):
    axes = [NativeVelocityAxis.from_values(np.linspace(-2, 4, 31)+i*1e-8) for i in range(3)]
    ds = SpectralDataset(tuple(record(template, axes[i%3], [np.arange(31)]*4, i) for i in range(150)))
    calls, noises = [], []
    width, noise = s._widths, s.noise_factors
    def widths(axis, selected):
        calls.append(id(axis))
        return width(axis, selected)
    def factor(values, **kwargs):
        noises.append(values.nbytes)
        return noise(values, **kwargs)
    monkeypatch.setattr(s, "_widths", widths)
    monkeypatch.setattr(s, "noise_factors", factor)
    normal = s.integrated_flux_density(ds, s.FullNative())
    assert len(calls) == len(set(calls)) == len(noises) == 3
    monkeypatch.setattr(s, "_WIDTH_BYTES", 0)
    bounded = s.integrated_flux_density(ds, s.FullNative())
    for a, b in zip(normal.rows, bounded.rows, strict=True):
        exact_numbers(a.flux, b.flux)
        exact_numbers(a.integration_uncertainty, b.integration_uncertainty)
    assert [r.observation.identity for r in bounded.rows] == [r.identity for r in ds]


def test_exact_common_grid_reference_tolerance_reuse(template, monkeypatch):
    base = np.array([-2., -1., -.3, 0., 2., 6.])
    axes = [NativeVelocityAxis.from_values(base+i*1e-8) for i in range(19)]
    ds = SpectralDataset(tuple(record(template, ax, [np.arange(len(base))]*4, i) for i, ax in enumerate(axes)))
    assert all(s.compatible_velocity_grids(axes[0], a) for a in axes[1:])
    original = np.diff
    calls = []
    def diff(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(np, "diff", diff)
        assert s._common_grid(ds) is ds[0].axis
    assert len(calls) == 1
    far = NativeVelocityAxis.from_values(base+2e-6)
    bad = record(template, far, [np.ones(len(base))]*4, 20)
    with pytest.raises(s.IncompatibleGridError, match="edge-20.fits"):
        s.average_over_time(SpectralDataset((*ds.records, bad)))
    singleton = NativeVelocityAxis.from_values(np.array([0.]))
    single = record(template, singleton, [[-0.]]*4, 1)
    with pytest.raises(s.IncompatibleGridError):
        s.average_over_time(SpectralDataset((single, replace(single, identity=ObservationIdentity.create("second")))))


def strict_top(values):
    indices = list(range(len(values)))
    for i in range(len(indices)-1):
        for j in range(i+1,len(indices)):
            if values[indices[j]] < values[indices[i]]:
                indices[i],indices[j] = indices[j],indices[i]
    return tuple(indices[-min(3,len(indices)):][::-1])


def test_block_peak_strict_ties_and_complete_sample_validation(template, monkeypatch):
    rng = np.random.default_rng(725)
    axis = NativeVelocityAxis.from_values(np.linspace(-3, 4, 20))
    records = []
    for i in range(157):
        intensity = rng.integers(-4, 5, size=20).astype("f8")
        if i%5 == 0:
            intensity[:] = -0.; intensity[::2] = 0.
        elif i%5 == 1:
            intensity[[0,4,9,19]] = 8.
        elif i%5 == 2:
            intensity[:] = rng.permutation(np.arange(20))
        rows = [intensity, rng.normal(size=20).astype("f4"), rng.normal(size=20), rng.integers(-8, 8, size=20)]
        records.append(record(template, axis, rows, i))
    ds = SpectralDataset(tuple(records))
    monkeypatch.setattr(s, "_BLOCK_BYTES", 4096)
    result = s.peak_light_curve(ds, s.ChannelInterval(1,20))
    for r, row in zip(ds,result.rows,strict=True):
        ids = strict_top(r.stokes_i)
        assert row.peak_channels == tuple(i+1 for i in ids)
        exact_numbers(row.flux, tuple(ordered(r.samples(p)[list(ids)])/len(ids) for p in s.POLARIZATIONS))
        exact_numbers(row.peak_velocity, ordered(r.velocity[list(ids)])/len(ids))
        assert row.channel_rms is r.rms
    invalid = record(template, axis, [np.r_[np.ones(19), np.nan]]*4, 200)
    with pytest.raises(ValueError, match="edge-200.fits"):
        s.peak_light_curve(SpectralDataset((*ds.records, invalid)), s.ChannelInterval(1,3))


def test_variability_reused_scratch_matches_original_epoch_path(template, monkeypatch):
    rng = np.random.default_rng(418)
    axis = NativeVelocityAxis.from_values(np.linspace(-2, 3, 128))
    records = []
    for i in range(73):
        rows = [rng.normal(4,2,size=128).astype("f4"),rng.normal(size=128).astype(">f8"),
                rng.normal(2,4,size=128),rng.integers(-8,12,size=128,dtype=np.int16)]
        rows[0][:5] = [2.,2.,-0.,0.,1e-20]
        records.append(record(template, axis, rows, i, rms=(0. if i%11==0 else .2, -.2, .03, 1e-100)))
    ds = SpectralDataset(tuple(records))
    used = []
    original = s._variability_reuse
    def tracked(*args):
        r = original(*args)
        used.append(r)
        return r
    monkeypatch.setattr(s, "_variability_reuse", tracked)
    for relative in (0., .05, 1e-200):
        fast = s.variability(ds, relative_error=relative)
        with monkeypatch.context() as m:
            m.setattr(s, "_BLOCK_BYTES", 1)
            scalar = s.variability(ds, relative_error=relative)
        for name in ("vi","fi","reduced_chi_squared","flags"):
            for p in s.POLARIZATIONS:
                exact_numbers(getattr(fast,name).samples(p), getattr(scalar,name).samples(p))
        assert fast.observations == scalar.observations
        assert fast.unit_diagnostics == scalar.unit_diagnostics
    assert any(used) and not all(used)
    # Invalid/nonfinite intermediate cases retain original flags/values.
    bad = replace(ds[0], rms=PolarizationRms(np.nan, np.inf, 1e200, 0.))
    special = SpectralDataset((bad, *ds.records[1:]))
    a = s.variability(special, relative_error=.05)
    with monkeypatch.context() as m:
        m.setattr(s, "_BLOCK_BYTES", 1)
        b = s.variability(special, relative_error=.05)
    for name in ("vi","fi","reduced_chi_squared","flags"):
        for p in s.POLARIZATIONS:
            exact_numbers(getattr(a,name).samples(p),getattr(b,name).samples(p))


def test_aot_accumulates_epochs_in_order_and_scaled_error(template):
    axis = NativeVelocityAxis.from_values(np.array([0., 1., 4.]))
    raw = [[1e16,-0.,3.], [1.,0.,3.], [-1e16,-0.,3.], [1.,-0.,3.]]
    ds = SpectralDataset(tuple(record(template,axis,[a]*4,i,rms=(1e200,0.,-0.,.3)) for i,a in enumerate(raw)))
    result = s.average_over_time(ds)
    for p in s.POLARIZATIONS:
        expected = np.zeros(3)
        for r in ds:
            expected += r.samples(p)
        expected /= len(ds)
        exact_numbers(result.flux.samples(p),expected)
    error=0.
    for _ in ds:
        error=math.hypot(error,1e200/len(ds))
    exact_numbers(result.rms.i,error)


def test_parallel_read_only_and_external_result_lifetime(template):
    axis = NativeVelocityAxis.from_values(np.linspace(-5, 5, 101))
    ds = SpectralDataset(tuple(record(template,axis,[np.arange(101)+i]*4,i) for i in range(129)))
    def run():
        return s.integrated_flux_density(ds,s.VelocityInterval(-1.,2.))
    expected=run()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda _:run(),range(8)))
    for result in results:
        for a,b in zip(result.rows,expected.rows,strict=True):
            exact_numbers(a.flux,b.flux)
            exact_numbers(a.integration_uncertainty,b.integration_uncertainty)
    refs=[weakref.ref(ds),*(weakref.ref(r) for r in ds)]
    del ds,results
    assert all(ref() is None for ref in refs)
    assert expected.rows[0].observation.metadata and expected.rows[0].selected.count>0


def test_broad_integral_retains_one_row_order_without_block(template, monkeypatch):
    axis=NativeVelocityAxis.from_values(np.linspace(-10,10,1024))
    values=np.sin(axis.values)*1e16
    values[20:24]=[0.,-0.,1.,-1.]
    records=[record(template,axis,[values,values[::-1],np.ones(1024),-np.zeros(1024)],i) for i in range(5)]
    ds=SpectralDataset(tuple(records))
    def reject(*args):
        raise AssertionError("broad integration allocated a row block")
    monkeypatch.setattr(s._Scratch,"matrix",reject)
    out=s.integrated_flux_density(ds,s.FullNative())
    for r,row in zip(ds,out.rows,strict=True):
        flux,err=expected_curve(r,s.select_channels(r.axis,s.FullNative()),True)
        exact_numbers(row.flux,flux)
        exact_numbers(row.integration_uncertainty,err)


def test_single_scalar_native_bytes_endian_and_ieee_identity():
    from struct import pack
    rng=np.random.default_rng(53)
    for dtype in s._SCALAR_READERS:
        raw=rng.integers(0,256,size=4096*dtype.itemsize,dtype=np.uint8).tobytes()
        row=_ArrayStorage(dtype,raw)
        native=row.values
        with np.errstate(all="ignore"):
            assert all(pack("=d",s._sample_float(row,i))==pack("=d",float(native[i])) for i in range(len(native)))
    for values in (np.array([-0.,0.,np.nan,np.inf],dtype="f2"),np.array([-0.,0.,np.nan,np.inf],dtype=np.longdouble)):
        row=_ArrayStorage.capture(values)
        assert all(pack("=d",s._sample_float(row,i))==pack("=d",float(values[i])) for i in range(len(values)))
