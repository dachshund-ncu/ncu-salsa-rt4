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


def test_characterize_cold_offline_fits_import_requires_iers_b():
    rows = run_probe("cold")["steps"]
    resource = load_manifest()["astronomy"]["resources"]["IERS_B"]
    assert [row["error"]["type"] for row in rows] == ["URLError", "URLError"]
    assert all(row["cache_misses"] == [resource["url"]] for row in rows)
    assert all(not row["socket_events"] for row in rows)
    assert not rows[0]["after"]["salsa_imported"]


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


def test_recovery_after_missing_iers_b_and_de430():
    rows = {row["step"]: row for row in run_probe("recovery")["steps"]}
    assert rows["cold import"]["error"]["type"] == "URLError"
    assert rows["retry import"]["result"] == "ncu_salsa_rt4"
    assert rows["FITS without DE430"]["error"] is None
    assert rows["raw without DE430"]["error"]["type"] == "URLError"
    assert rows["raw without DE430"]["cache_misses"] == [
        load_manifest()["astronomy"]["resources"]["DE430"]["url"]
    ]
    assert rows["retry raw"]["result"] == 20
    assert not rows["retry raw"]["cache_misses"]
