"""Read-only RT4-042 fixture and historical FITS inventory. Emit grouped JSON to stdout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import fitsio

from ncu_salsa_rt4 import ScanSet, load_transition_registry
from ncu_salsa_rt4.scientific_contracts import _token_hz
from tests.regression.environment import FIXTURES, load_manifest, reference_astronomy, sha256


CARDS = """FREQ RESTFRQ RESTFREQ FREQ1 FREQ2 MOLECULE RESTPOL RDECL1 RDECL2
RCHANG1 RCHANG2 RDECIS1 RDECIS2 RCORR1 RCORR2 TRNID1 TRNID2 TRNMAT1 TRNMAT2
TRNVER TRNSHA TRNCONF GRIDMATCH""".split()


def classify(previous, current, hz):
    old, new = previous.identify(hz), current.identify(hz)
    return dict(previous=old.transition.id if old.transition else None,
                current=new.transition.id if new.transition else None, offset_hz=new.offset_hz)


def raw_census(paths, previous, current):
    seen = set()
    for path in paths:
        digest = sha256(path)
        if digest in seen:
            continue
        seen.add(digest)
        raw = ScanSet(path, on_off=path.parent.name == "sample_data_k", compact_memory=True)
        groups = Counter()
        for scan in raw.scans:
            for i, record in enumerate(scan.rest_frequencies):
                groups[scan.isotime[:10], record.token, record.declared_mhz, record.effective_mhz,
                       record.correction_hz, float(scan.bw[i]), record.bbc_slot,
                       int(scan.bbcnr[i]), str(scan.polnames[i])] += 1
        # Combine slots only when all their other fields and counts agree.
        rows = defaultdict(list)
        for (*settings, slot, bbc, pol), count in groups.items():
            rows[(*settings, count)].append([slot, bbc, pol])
        for (day, token, declared, effective, correction, width, count), slots in rows.items():
            yield dict(archive=path.name, date=day, token=token, declared_mhz=declared,
                       bounded_mhz=effective, correction_hz=correction, bandwidth_mhz=width,
                       slot_bbc_pol=slots, scans_per_slot=count,
                       **classify(previous, current, _token_hz(token)))


def fits_census(collections, previous, current):
    seen = set()
    epochs = set()
    for name, paths in collections.items():
        duplicates = Counter()
        repeated_epochs = Counter()
        groups = defaultdict(list)
        for path in paths:
            digest = sha256(path)
            if digest in seen:
                duplicates[path.parent.name] += 1
                continue
            seen.add(digest)
            with fitsio.FITS(str(path), mode="r") as hdus:
                primary = hdus[0].read_header()
                h = hdus[1].read_header()
            fields = {k: h[k] for k in CARDS if k in h}
            # Report possible re-exports separately. A common epoch does not prove equality.
            epoch = (h["OBJECT"], h["DATE-OBS"], h["FREQ"])
            if epoch in epochs:
                repeated_epochs[h["FREQ"]] += 1
            epochs.add(epoch)
            key = (path.parent.name, primary.get("SOFTWARE"), primary.get("VERSION"),
                   tuple(fields.items()))
            groups[key].append(h["DATE-OBS"])
        entries = []
        for (folder, software, version, fields), dates in groups.items():
            header = dict(fields)
            entries.append(dict(folder=folder, software=software, version=version, header=header,
                                first=min(dates), last=max(dates), by_year=Counter(d[:4] for d in sorted(dates)),
                                count=len(dates), **classify(previous, current, header["FREQ"])))
        yield dict(collection=name, files=len(paths), byte_duplicates_by_folder=duplicates,
                   repeated_object_date_freq_by_hz=repeated_epochs, groups=entries)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("previous_registry", type=Path)
    parser.add_argument("fits_sources", type=Path)
    parser.add_argument("siblings", type=Path)
    args = parser.parse_args()
    previous = load_transition_registry(args.previous_registry)
    current = load_transition_registry()
    desktop = args.siblings / "simpleSingleDishDataReductor/tests"
    paths = sorted((FIXTURES / "archives").glob("*.tar.bz2"))
    paths += sorted(desktop.glob("sample_data*/*.tar.bz2"))
    paths += sorted(args.siblings.glob("automated_data_reductor/tests/sample_data/*.tar.bz2"))
    with reference_astronomy(load_manifest()):
        raw = list(raw_census(paths, previous, current))
    collections = {
        "archive": sorted(p for p in args.fits_sources.rglob("*")
                          if p.suffix.lower() == ".fits" and not p.is_symlink() and p.is_file()),
        "SALSA": sorted((FIXTURES / "fits_files").glob("*.fits")),
        "viewer": sorted(args.siblings.glob("rt4-simple-fits-viewer/sample_data/*.fits")),
        "rt4svpp": sorted(args.siblings.glob("rt4svpp/sample_data/*.fits")),
    }
    products = list(fits_census(collections, previous, current))
    frozen = sorted(FIXTURES.parent.glob("reference/ssddr/products/*.fits"))
    reference = list(fits_census({"frozen_ssddr": frozen}, previous, current))
    print(json.dumps(dict(previous_sha256=previous.digest, current_sha256=current.digest,
                          raw_files=len(paths), raw=raw, products=products, reference=reference),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
