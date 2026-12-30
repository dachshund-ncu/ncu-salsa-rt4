"""Disposable G30 prefixes for RT4-104 library and cross-application comparisons."""

from io import BytesIO
from pathlib import Path
import tarfile


SOURCE = Path(__file__).resolve().parents[1] / "data/archives/g30p398_20160517.tar.bz2"


def prefixes(root):
    with tarfile.open(SOURCE) as src:
        scans = [src.extractfile(member).read() for member in src if member.isfile()]
    assert len(scans) == 30
    paths = {}
    for count in (2, 3, 28, 29, 30):
        paths[count] = root / f"prefix-{count}.tar.bz2"
        with tarfile.open(paths[count], "w:bz2") as out:
            folder = tarfile.TarInfo("scans")
            folder.type = tarfile.DIRTYPE
            out.addfile(folder)
            for i, body in enumerate(scans[:count]):
                # Sorting by member name would reverse the observing sequence.
                info = tarfile.TarInfo(f"scans/{30-i:02d}.DAT")
                info.size = len(body)
                out.addfile(info, BytesIO(body))
    return paths
