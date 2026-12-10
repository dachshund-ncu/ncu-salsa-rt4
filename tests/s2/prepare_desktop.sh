#!/usr/bin/env bash
# Reference-only build of RT4SV++ 2.1, with no sibling writes.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
desktop=${DESKTOP_ROOT:-"$root/../rt4svpp"}
python=${SALSA_PYTHON:-"$root/.venv/bin/python"}
out=${1:?provide a new output directory}
revision=ef979aec254ad3bb1f7ef3a2a93d9dc50507891f
test "$(git -C "$desktop" rev-parse '2.10^{commit}')" = "$revision"
mkdir "$out"
out=$(cd "$out" && pwd)
git -C "$desktop" archive "$revision" data tests VERSION.txt | tar -x -C "$out"
cd "$out"
test "$(cat VERSION.txt)" = 2.10
printf '%s\n' "$revision" > revision.txt
mkdir fixtures numerical reference
cxx=${CXX:-g++}
read -r -a cflags <<< "$(pkg-config --cflags cfitsio)"
read -r -a libs <<< "$(pkg-config --libs cfitsio)"
"$cxx" -std=c++17 -O2 -pthread -I. "${cflags[@]}" -c data/*.cpp
for test in velocity_fixtures test_velocity_aware test_numerical test_time_series; do
    "$cxx" -std=c++17 -O2 -pthread -I. "${cflags[@]}" "tests/$test.cpp" *.o -lCCfits "${libs[@]}" -o "$test"
done
"$cxx" -std=c++17 -O2 -pthread -I. "${cflags[@]}" "$root/tests/s2/desktop_reference.cpp" *.o -lCCfits "${libs[@]}" -o capture_reference
./velocity_fixtures fixtures
./test_velocity_aware fixtures
./test_numerical numerical
"$python" tests/generate_time_series_reference.py reference
./test_time_series reference
./capture_reference fixtures/list-8 capture-native-v2
find "$root/tests/data/fits_files" -name 'cepa_*_AVR.fits' | sort > real-list
./capture_reference real-list capture-real-v2
