"""Exact S.5F output fixtures and S.5G stream lifecycle/ownership checks."""
from contextlib import closing
from dataclasses import fields, replace
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from ncu_salsa_rt4 import NativeSpectrum, NativeVelocityAxis, SpectralDataset
from ncu_salsa_rt4 import scientific_exports as exports
from ncu_salsa_rt4 import spectral_analysis as sa
from ncu_salsa_rt4 import time_series_analysis as ts
from ncu_salsa_rt4.observation import ObservationIdentity, PolarizationRms, UnitDeclaration, _ArrayStorage

DATA = Path(__file__).parent / "data"
FROZEN = DATA / "scientific_exports_s5f.json"


def cases():
    from ncu_salsa_rt4.spectral_analysis import ChannelInterval, VelocityInterval, FullNative

    template = NativeSpectrum.from_fits(DATA / "fits_files/cepa_58341422_AVR.fits")
    axis = NativeVelocityAxis.from_values([-4.,-2.,0.,2.,4.])
    units = [UnitDeclaration("TUNIT1",True,u,True,"K") for u in ("Jy",None,"K",float("nan"))]
    unusual = '/obs/Ω,"🚀\twith\r\nline.fits'
    records = []
    for i, unit in enumerate(units):
        ident = ObservationIdentity(f"frozen-{i}",i,f"source-{i}.fits",unusual+str(i)+("α"*2500 if i==3 else ""))
        date = ("2024-02-29T23:59:59.5Z","2024-02-29T23:59:59.5Z",
                "2024-03-01 00:01:02","bad\nISO")[i]
        # This fixture models a pre-RT4-014 export of an explicit synthetic axis.
        metadata = replace(template.metadata, coordinate_policy="legacy_salsa", input_axis=None, taper_provenance="unknown",
                           mjd=60369.+i//2, iso_time=date,
                           lhc_unit=unit, rhc_unit=UnitDeclaration("TUNIT2",i!=3,"K" if i!=3 else None,False,None))
        rows = [np.array([i+pol,2.,5.,4.,8.],dtype="f4" if i%2 else "f8") for pol in range(4)]
        records.append(NativeSpectrum(ident,metadata,axis,PolarizationRms(.5,.25,.5,.5),
                                      *(_ArrayStorage.capture(row) for row in rows)))
    d=SpectralDataset(tuple(records))
    nearest=sa.light_curve_at_velocity(d,0.)
    special=replace(nearest.rows[0],flux=sa.PolarValues(-0.,np.nextafter(0.,1.),float("inf"),-float("inf")))
    yield "nearest",replace(nearest,rows=(special,*nearest.rows[1:])),{}
    yield "empty_curve",replace(nearest,rows=()),{}
    yield "single_curve",replace(nearest,rows=(special,)),{}
    yield "channel_aov",sa.average_over_velocity(d,ChannelInterval(2,4)),{}
    yield "physical_aov",sa.average_over_velocity(d,VelocityInterval(-5.,2.)),{}
    yield "reference_aov",sa.average_over_velocity(d,sa.ReferenceChannels(records[1].identity.observation_id,2,4)),{}
    yield "unavailable_aov",sa.average_over_velocity(d,VelocityInterval(20.,24.)),{}
    yield "full_integral",sa.integrated_flux_density(d,FullNative()),{}
    yield "physical_integral",sa.integrated_flux_density(d,VelocityInterval(-6.,2.)),{}
    yield "channel_integral",sa.integrated_flux_density(d,ChannelInterval(2,4)),{}
    yield "peak",sa.peak_light_curve(d,ChannelInterval(2,4)),{}
    aot=sa.average_over_time(d)
    yield "aot",aot,{}
    yield "single_aot",replace(aot,axis=NativeVelocityAxis.from_values([-0.]),
        flux=sa.PolarizationSeries.from_rows(([v] for v in (-0.,np.nan,np.inf,-np.inf)))),{}
    var=sa.variability(d,relative_error=.05)
    for stat in exports.VariabilityStatistic:
        yield stat.value,var,dict(statistic=stat.value)

    # Curve-backed provenance, duplicate and rejected explicit memberships.
    source=ts.TimeSeries.from_curve(nearest,label='Ω,"title\r\n🚀')
    p0=ts.prepare_time_series(source,ts.TimeSeriesSelection(60369.,60370.,weighted=False))
    yield "curve_prepared",p0,{}
    info=[ts.TimeSeriesObservation(identity=records[i%4].identity,ordinal=i+1,
            iso_time=records[i%4].metadata.iso_time,declarations=(units[i%4],),
            selected=nearest.rows[i%4].selected,channel_rms=None if i%2 else -0.) for i in range(10)]
    p=ts.prepare_time_series(ts.TimeSeries.from_arrays(
        [float("nan"),60000.,60000.,60001.,60002.,60003.,60004.,60005.,60006.,60007.],
        [0.,-0.,7.,1.,np.inf,3.,4.,5.,6.,7.],[1.,1.,1.,1.,1.,-1.,1.,0.,1.,1.],
        observations=info,label='测试,"label"\r\n'),ts.TimeSeriesSelection(60000.,60006.))
    yield "prepared",p,{}
    yield "prepared_unsorted_rejections",replace(p,rejected=tuple(reversed(p.rejected))),{}
    empty=ts.prepare_time_series(ts.TimeSeries.from_arrays([],[]),ts.TimeSeriesSelection(0.,0.,weighted=False))
    yield "empty_prepared",empty,{}
    grid=ts.FrequencyGrid.from_frequencies([.0625,.125,.25,.5,1.,2.])
    store=ts._storage
    win=ts.SpectralWindowResult(p,grid._frequencies,store([-0.,.5,1.,.25,np.nan,np.inf]),
                                store([.125,np.nan,.5,np.inf,-np.inf,np.nextafter(0.,1.)]))
    model=ts.PeriodicModel(p,.5,p.origin,-0.,-0.,0.,.5,ts.TrialStatus.VALID)
    pg=ts.PeriodogramResult(p,grid,store([-0.,np.nextafter(0.,1.),np.nan,np.inf,-np.inf,.5]),
        store([np.nan,1.,.25,0.,np.inf,.125]),store(list(ts.TrialStatus),np.uint8),win,
        (ts.PeriodogramPeak(5,2.,.5,.5,.125),ts.PeriodogramPeak(1,.125,8.,np.nextafter(0.,1.),1.)),
        (ts.SignificanceLevel(.1,.5),ts.SignificanceLevel(.01,.75),ts.SignificanceLevel(.001,np.nan),
         ts.SignificanceLevel(.003,-0.)),model)
    yield "periodogram",pg,{}
    yield "periodogram_no_window",replace(pg,window=None),{}
    for kind in ("ordinary_window","weighted_window","peaks","significance","model"):
        yield "periodogram_"+kind,pg,dict(time_series_kind=kind)
    for kind in ("ordinary_window","weighted_window"):
        yield kind,win,dict(time_series_kind=kind)
    yield "single_zero_window",replace(win,_frequencies=store([-0.]),_ordinary=store([-0.]),_weighted=store([np.nan])),{}
    yield "model",model,{}
    fold=ts.FoldedTimeSeries(p,2.,p.origin,store([0.,.5,0.,0.]),model,store([-0.,np.nan,np.inf,-np.inf]))
    yield "folded_fit",fold,{}
    yield "folded",replace(fold,model=None,_model_values=None),{}


def option_cases():
    for name,result,options in cases():
        for delimiter in (",","\t"):
            for iso in (True,False):
                key=f"{name}:{'csv' if delimiter==',' else 'tsv'}:{int(iso)}"
                yield key,result,dict(options,delimiter=delimiter,include_iso=iso)


def test_pinned_s5f_bytes_materialized_stream_and_file(tmp_path):
    inventory=json.loads(FROZEN.read_text())["sha256"]
    seen=set()
    for name,result,options in option_cases():
        options["legacy_integral"] = True
        expected=exports.serialize_result(result,**options).encode("utf-8")
        assert hashlib.sha256(expected).hexdigest()==inventory[name],name
        for size in (1,113,1024,64*1024):
            with closing(exports.iter_serialized_result(result,chunk_bytes=size,**options)) as stream:
                chunks=list(stream)  # tests only, never benchmarked this way
            assert b"".join(chunks)==expected,name
            assert all(part and part.endswith(b"\n") for part in chunks)
            assert all(part.decode("utf-8").encode("utf-8")==part for part in chunks)
        path=tmp_path/"destination"
        exports.write_result(result,path,overwrite=True,**options)
        assert path.read_bytes()==expected,name
        seen.add(name)
    assert seen==set(inventory)


def test_validation_eager_and_path_left_untouched(tmp_path):
    _,r,_=next(cases())
    path=tmp_path/"untouched"
    path.write_text("existing")
    for opts in (dict(delimiter=";"),dict(statistic="VI"),dict(time_series_kind="model")):
        with pytest.raises(ValueError):
            exports.iter_serialized_result(r,**opts)
        with pytest.raises(ValueError):
            exports.write_result(r,path,overwrite=True,**opts)
        assert path.read_text()=="existing"
    for size in (0,-1,False,1.5,"7",np.bool_(True)):
        with pytest.raises(ValueError,match="positive integer"):
            exports.iter_serialized_result(r,chunk_bytes=size)
    with pytest.raises(FileExistsError):
        exports.write_result(r,path)
    assert path.read_text()=="existing"
    with pytest.raises(FileNotFoundError):
        exports.write_result(r,tmp_path/"missing"/"result")


def test_close_releases_inputs_without_background_work(monkeypatch):
    class Tracked(sa.CurveResult):
        __slots__=("__weakref__",)
    _,r,_=next(cases())
    calls=[]
    original=exports._metadata
    def watched(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(exports,"_metadata",watched)
    for start in (False,True):
        tracked=Tracked(*(getattr(r,f.name) for f in fields(r)))
        ref=weakref.ref(tracked)
        iterator=exports.iter_serialized_result(tracked,chunk_bytes=1)
        del tracked
        assert ref() is not None
        before=len(calls)
        if start:
            assert next(iterator).startswith(b"time_in_isoformat")
        # A header emitted at this budget does not visit the source rows.
        assert len(calls)==before
        iterator.close()
        assert ref() is None
        assert list(iterator)==[]


def test_consumer_short_write_and_exception_are_caller_owned():
    _,r,_=next(cases())
    expected=exports.serialize_result(r).encode()
    sink=io.BytesIO()
    def short_write(data):
        return sink.write(data[:min(7,len(data))])
    with closing(exports.iter_serialized_result(r,chunk_bytes=47)) as chunks:
        for chunk in chunks:
            view=memoryview(chunk)
            while view:
                view=view[short_write(view):]
    assert not sink.closed and sink.getvalue()==expected
    with pytest.raises(OSError,match="consumer"):
        with closing(exports.iter_serialized_result(r,chunk_bytes=1)) as chunks:
            next(chunks)
            raise OSError("consumer")
    assert list(chunks)==[]
    assert b"".join(exports.iter_serialized_result(r))==expected


def test_oversized_record_and_encoding_failure_are_not_silently_truncated(tmp_path):
    _,r,_=next(cases())
    # Rechunk individual logical records, not physical lines inside quotes.
    records=list(exports.iter_serialized_result(r,chunk_bytes=1))
    for limit in (113,4096):
        merged=list(exports.iter_serialized_result(r,chunk_bytes=limit))
        assert b"".join(merged)==b"".join(records)
        assert all(len(part)<=limit or part in records for part in merged)
        assert any(len(part)>limit for part in merged)
    row=r.rows[0]
    identity=replace(row.observation.identity,source_path="/invalid-utf8-\ud800")
    invalid=replace(r,rows=(replace(row,observation=replace(row.observation,identity=identity)),))
    assert "\ud800" in exports.serialize_result(invalid)
    chunks=exports.iter_serialized_result(invalid,chunk_bytes=1)
    assert next(chunks)==records[0]
    with pytest.raises(UnicodeEncodeError):
        next(chunks)
    assert list(chunks)==[]
    path=tmp_path/"partial"
    with pytest.raises(UnicodeEncodeError):
        exports.write_result(invalid,path)
    assert path.read_bytes()==records[0]


def test_write_failure_is_nontransactional_and_closes(monkeypatch,tmp_path):
    _,r,_=next(cases())
    entered=[]
    class Broken:
        def __enter__(self):return self
        def __exit__(self,*args):entered.append("closed")
        def write(self,text):
            entered.append(text[:3])
            raise OSError("partial export")
    monkeypatch.setattr(exports,"open",lambda *a,**k:Broken(),raising=False)
    with pytest.raises(OSError,match="partial export"):
        exports.write_result(r,tmp_path/"result")
    assert entered==["tim","closed"]


def test_write_permission_error_does_not_consume_rows(tmp_path,monkeypatch):
    _,r,_=next(cases())
    def deny(*args,**kwargs):
        raise PermissionError("denied export")
    def unexpected(*args):
        pytest.fail("formatted rows after destination was denied")
    monkeypatch.setattr(exports,"open",deny,raising=False)
    monkeypatch.setattr(exports,"_metadata",unexpected)
    with pytest.raises(PermissionError,match="denied export"):
        exports.write_result(r,tmp_path/"unavailable")


def test_raw_snapshot_and_nonstandard_fallback(tmp_path,monkeypatch):
    from ncu_salsa_rt4 import ScanSet
    import ncu_salsa_rt4.scan_set as mod
    from builtins import open as real_open
    spectra=np.array([[-0.,np.nan,np.inf,-np.inf],[np.nextafter(0.,1.),.125,.5,0.]])
    other=np.array([[1,2]])
    for arrays in ([],[spectra],[spectra,other],[other,spectra]):
        obj=ScanSet.__new__(ScanSet)
        obj.scans=[SimpleNamespace(spectr_bbc_final=s) for s in arrays]
        expected=json.dumps([{f"bbc_{i+1}":v.tolist() for i,v in enumerate(s)} for s in arrays],indent=4)
        path=tmp_path/"raw"
        obj.save_to_file_json(path)
        assert path.read_bytes()==expected.encode()
    # Existing snapshot boundary: a later mutation of live samples (even at
    # destination open) cannot enter the already-captured output.
    obj.scans=[SimpleNamespace(spectr_bbc_final=spectra)]
    expected=json.dumps([{"bbc_1":spectra[0].tolist(),"bbc_2":spectra[1].tolist()}],indent=4)
    def mutate(*args,**kwargs):
        spectra[:]=42.
        return real_open(*args,**kwargs)
    monkeypatch.setattr(mod,"open",mutate,raising=False)
    obj.save_to_file_json(path)
    assert path.read_bytes()==expected.encode()


def test_raw_nonstandard_encoding_failure_leaves_legacy_prefix(tmp_path):
    from ncu_salsa_rt4 import ScanSet
    expected=io.StringIO()
    with pytest.raises(TypeError):
        json.dump([{"bbc_1":[1+3j]}],expected,indent=4)
    obj=ScanSet.__new__(ScanSet)
    obj.scans=[SimpleNamespace(spectr_bbc_final=np.array([[1+3j]]))]
    path=tmp_path/"partial"
    with pytest.raises(TypeError):
        obj.save_to_file_json(path)
    assert path.read_bytes()==expected.getvalue().encode()
