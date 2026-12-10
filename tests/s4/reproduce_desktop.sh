#!/usr/bin/env bash
# Reference-only C++ probe; no sibling modifications and no SALSA backend.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
desktop=${DESKTOP_ROOT:-"$root/../rt4svpp"}
source=${SALSA_DESKTOP_REFERENCE:-"$root/build/s2/desktop"}
python=${SALSA_PYTHON:-"$root/.venv/bin/python"}
out=${1:?provide a new reference output directory}
revision=ef979aec254ad3bb1f7ef3a2a93d9dc50507891f
test "$(git -C "$desktop" rev-parse '2.10^{commit}')" = "$revision"
"$python" -B - "$root/tests/s2/reference_inventory.json" "$source" <<'PY'
import hashlib,json,sys
from pathlib import Path
inventory=json.loads(Path(sys.argv[1]).read_text())
source=Path(sys.argv[2])
for name,digest in inventory["numerical_tsv_sha256"].items():
    if name.startswith("reference/"):
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest,name
PY
mkdir "$out"
out=$(cd "$out" && pwd)
git -C "$desktop" archive "$revision" data tests VERSION.txt | tar -x -C "$out"
cd "$out"
test "$(cat VERSION.txt)" = 2.10
cxx=${CXX:-g++}
read -r -a cflags <<< "$(pkg-config --cflags cfitsio)"
read -r -a libs <<< "$(pkg-config --libs cfitsio)"
"$cxx" -std=c++17 -O2 -pthread -I. "${cflags[@]}" -c data/*.cpp
"$cxx" -std=c++17 -O2 -pthread -I. "${cflags[@]}" "$root/tests/s4/desktop_reference.cpp" *.o -lCCfits "${libs[@]}" -o capture
"$cxx" -std=c++17 -O2 -pthread -I. "${cflags[@]}" tests/test_time_series.cpp *.o -lCCfits "${libs[@]}" -o test_time_series
./capture "$source/reference" captures
cp -a "$source/reference" independent-copy
./test_time_series independent-copy
