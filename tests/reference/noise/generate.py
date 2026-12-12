from decimal import Decimal, localcontext
import random
import struct
from pathlib import Path

cases = [
    ("one", "f64", "0:3", [1, 2, 3]),
    ("two_unequal", "f64", "0:2,3:7", [0, 2, 999, 13, 17, 15, 15]),
    ("three", "f64", "5:6,0:3,3:5", [1, 3, 5, 10, 12, 100]),
    ("regional_constants", "f64", "0:2,2:6", [1, 1, 5, 5, 5, 5]),
    ("independent_offsets", "f64", "0:2,3:7", [-100, -98, 999, 113, 117, 115, 115]),
    ("negative_scale", "f64", "0:2,3:7", [0, -6, -2997, -39, -51, -45, -45]),
    ("common_offset", "f64", "0:2,3:7", [100, 102, 999, 113, 117, 115, 115]),
    ("opposite_offsets", "f64", "0:2,2:6", [-10, -8, 8, 12, 10, 10]),
    ("different_variances", "f64", "0:2,2:6", [-1, 1, -8, 8, -8, 8]),
    ("slope", "f64", "0:4,6:10", list(range(10))),
    ("broad_structure", "f64", "0:4,4:8", [1, 3, 20, 20, 21, 21, 20, 20]),
    ("outlier", "f64", "0:5,5:8", [1, 1, 1, 1, 200, 1, 1, 1]),
    ("large_offset", "f64", "0:3,3:6", [1e15, 1e15+.125, 1e15+.25, -1e15, -1e15+.25, -1e15+.5]),
    ("large_range", "f64", "0:4", [-1e308, 1e308, 1e-300, -1e-300]),
    ("tiny", "f64", "0:3", [1e-210, 2e-210, 3e-210]),
    ("empty", "f64", "0:0,1:3", [1, 2, 3]),
    ("no_regions", "f64", "-", [1, 2, 3]),
    ("overlap", "f64", "0:2,1:3", [1, 2, 3]),
    ("no_degrees", "f64", "0:1,1:2", [1, 2]),
    ("nonfinite", "f64", "0:3", [1, float("nan"), 3]),
    ("infinite", "f64", "0:3", [1, float("inf"), 3]),
    ("excluded_missing", "f64", "0:2,3:5", [1, 2, float("nan"), 2, 5]),
    ("masked_zeros", "f64", "0:3,4:7", [0, 0, 6, 100, 4, 0, 0]),
    ("short_out_of_bounds", "f64", "0:2,3:7", [1, 2, 3, 4]),
    ("float32", "f32", "0:3,3:6", [1e6, 1e6+.07, 1e6+.17, -3.1, -3.2, -3.3]),
]
rng = random.Random(726141)
cases.append(("gaussian", "f64", "0:20,20:48", [rng.gauss(0, 1) for _ in range(48)]))
lines = ["case\tdtype\tregions\tsamples\tnoise_std"]
for name, dtype, windows, values in cases:
    if dtype == "f32":
        values = [struct.unpack("f", struct.pack("f", v))[0] for v in values]
    values = list(map(float, values))
    regions = [] if windows == "-" else [tuple(map(int, x.split(":"))) for x in windows.split(",")]
    selected = [i for start, stop in regions for i in range(start, stop)]
    expected = "nan"
    if (regions and all(0 <= a < b <= len(values) for a, b in regions)
            and len(set(selected)) == len(selected) > len(regions)):
        with localcontext() as ctx:
            ctx.prec = 100
            groups = [[Decimal.from_float(values[i]) for i in range(a, b)] for a, b in regions]
            if all(x.is_finite() for group in groups for x in group):
                total = Decimal(0)
                for group in groups:
                    # Pairwise squared-distance identity, independent of production centering.
                    total += sum(((x-y)**2 for j, x in enumerate(group) for y in group[:j]), Decimal(0))/len(group)
                expected = str((total/(len(selected)-len(groups))).sqrt())
    lines.append("\t".join((name, dtype, windows, ",".join(map(repr, values)), expected)))
Path("tests/reference/noise/pooled_within_region_std_v1.tsv").write_text("\n".join(lines)+"\n")
