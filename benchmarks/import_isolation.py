"""Measure SALSA entry-point imports and first use in fresh offline processes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import warnings

from .metrics import process_metrics


def block_network(event, _):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise OSError("Import isolation benchmark prohibits network access")


def worker(scenario, input_file, resources):
    sys.addaudithook(block_network)
    result = {}
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"ncu_salsa_rt4\.scan")

    def snapshot(started):
        return {"seconds": perf_counter() - started, "rss_bytes": process_metrics()["rss_bytes"],
                "modules": sorted(sys.modules)}

    result["before"] = {"rss_bytes": process_metrics()["rss_bytes"], "modules": sorted(sys.modules)}
    started = perf_counter()
    if scenario == "package":
        import ncu_salsa_rt4  # noqa: F401
    elif scenario == "fits":
        from ncu_salsa_rt4 import FitsSpectrum
    else:
        from ncu_salsa_rt4 import ScanSet
    result["import"] = snapshot(started)

    if scenario == "raw":
        started = perf_counter()
        from unittest.mock import patch

        from astropy.utils import iers

        # Pin the frozen UT1 table without importing barycorrpy or warming the kernel.
        bundled = iers.IERS_B.read(resources / "IERS_B_bundled")
        with patch.object(iers.IERS_B, "iers_table", bundled):
            iers.earth_orientation_table.set(iers.IERS_Auto.read(file=resources / "IERS_A"))
        iers.conf.auto_download = False
        result["raw_prepare"] = snapshot(started)
        constructor = ScanSet
    elif scenario == "fits":
        constructor = FitsSpectrum
    else:
        return result

    for stage in ("first", "subsequent"):
        started = perf_counter()
        observation = constructor(input_file)
        result[stage] = snapshot(started)
        assert observation.mjd > 0
        del observation
    return result


def launch(scenario, path, resources, cache, config):
    env = dict(os.environ, XDG_CACHE_HOME=str(cache), XDG_CONFIG_HOME=str(config),
               PYTHONDONTWRITEBYTECODE="1")
    return json.loads(subprocess.check_output(
        [sys.executable, "-m", "benchmarks.import_isolation", "--worker", scenario,
         "--input", path, "--resources", str(resources)],
        env=env, text=True, timeout=60,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", default=5, type=int)
    parser.add_argument("--worker", choices=("package", "fits", "raw"))
    parser.add_argument("--input")
    parser.add_argument("--resources", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.input, args.resources)))
        return

    from .concurrency_cases import prepared_cache

    with tempfile.TemporaryDirectory(prefix="salsa-import-benchmark-") as directory:
        root = Path(directory)
        with prepared_cache(root / "prepared", ("astronomy",)) as plan:
            empty = root / "empty"
            empty.mkdir()
            config = Path(plan["root"]) / "config"
            raw_path = plan["raw"]["astronomy"][0]
            fits_path = next(iter(plan["fits"].values()))
            result = {
                scenario: [
                    launch(scenario, path, Path(plan["root"]), cache, config)
                    for _ in range(args.reps)
                ]
                for scenario, path, cache in (
                    ("package", "", empty), ("fits", fits_path, empty),
                    ("raw", raw_path, Path(plan["root"]) / "cache"),
                )
            }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
