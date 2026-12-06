import json
import os
import subprocess
import sys

from .regression.environment import ROOT, find_de430, load_manifest


def run_probe(case):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if case != "cold":
        resource = load_manifest()["astronomy"]["resources"]["DE430"]
        env["SALSA_DE430_FILE"] = str(find_de430(resource).resolve())
    result = subprocess.run(
        [sys.executable, "-m", "tests.astronomy_probe", "lifecycle", case],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True, timeout=60,
    )
    return json.loads(result.stdout)


def test_cold_offline_fits_defers_raw_astronomy():
    package, fits, raw = run_probe("cold")["steps"]
    assert package["result"] == "ncu_salsa_rt4"
    assert isinstance(fits["result"], float)
    for row in (package, fits):
        assert not row["after"]["barycorrpy_imported"]
        assert row["before"]["auto_max_age"] == row["after"]["auto_max_age"]
        assert not (row["cache_misses"] or row["opens"])
    iers_b_url = load_manifest()["astronomy"]["resources"]["IERS_B"]["url"]
    assert raw["after"]["barycorrpy_imported"]
    assert raw["error"]["type"] == "URLError"
    assert iers_b_url in raw["error"]["message"]
    assert iers_b_url in raw["cache_misses"]
    assert all(not row["socket_events"] for row in (package, fits, raw))


def test_prepared_cache_supports_repeated_offline_loads():
    probe = run_probe("prepared")
    if os.name == "posix" and os.geteuid() != 0:
        assert probe["cache_write_denied"]
    package, fits, first, repeated = probe["steps"]
    assert package["result"] == "ncu_salsa_rt4"
    assert isinstance(fits["result"], float)
    assert first["result"] == repeated["result"] == 20
    assert all(row["error"] is None for row in probe["steps"])
    assert all(not (row["cache_misses"] or row["socket_events"]) for row in probe["steps"])
    assert first["opens"]["IERS_B"] == 1
    assert all("IERS_B" not in row["opens"] for row in (package, fits, repeated))


def test_recovery_after_missing_iers_b_and_de430():
    rows = {row["step"]: row for row in run_probe("recovery")["steps"]}
    assert rows["cold raw"]["error"]["type"] == "URLError"
    assert rows["retry import"]["result"] == "ncu_salsa_rt4"
    assert rows["FITS without DE430"]["error"] is None
    assert rows["raw without DE430"]["error"]["type"] == "URLError"
    assert rows["raw without DE430"]["cache_misses"] == [
        load_manifest()["astronomy"]["resources"]["DE430"]["url"]
    ]
    assert rows["retry raw"]["result"] == 20
    assert not rows["retry raw"]["cache_misses"]
    assert all(not row["socket_events"] for row in rows.values())
