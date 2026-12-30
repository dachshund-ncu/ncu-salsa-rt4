"""RT4-015. Independent voltage autocorrelation model. Frequencies in MHz."""

import io
import tarfile

import numpy as np


def acf(k, bandwidth, video, components, *, seed=None):
    """Lag zero first. Nonnegative line powers, optional finite white-noise realization."""
    lag = np.arange(k)
    result = np.zeros(k)
    for offset, power in components:
        tone = video + offset * bandwidth / k
        if abs(tone) >= bandwidth or power < 0:
            raise ValueError("Tone outside the Nyquist interval or negative power")
        result += power * np.cos(np.pi * lag * tone / bandwidth)
    if seed is not None:
        voltage = np.random.default_rng(seed).standard_normal(2 * k)
        noise = np.fft.irfft(abs(np.fft.rfft(voltage)) ** 2)[:k]
        result += 0.02 * noise / noise[0]
    return result


def reference(k, offset, on_off):
    """Zero-based velocity index from sky displacement, independent of mixer signs."""
    return (k if on_off else k // 2) // 2 - offset


def phases(k=4096, bandwidth=4., offset=0., *, on_off=False, detune=0., seed=None, blend=False):
    """An ideal mixer pair. LO1 moves by ±BW/4 for FS, stays fixed for ON/OFF."""
    for phase in range(2):
        shift = 0 if on_off else (1 - 2 * phase) * bandwidth / 4
        rows = []
        for slot, sign in enumerate((1, -1, 1, -1)):
            video = sign * bandwidth / 2 + detune * bandwidth / k + shift
            components = [(offset, 1 + slot / 4)]
            if blend:
                components.append((offset + 7, .3))
            if on_off and phase:
                components = []
            rows.append(acf(k, bandwidth, video, components,
                            seed=None if seed is None else seed + 4 * phase + slot))
        yield np.array(rows)


def raw_archive(path, *, on_off=False, offset=0, switch=False, dc=False,
                bandwidth=4., first_if=700., detune=0., seed=None, rest=6600.):
    """Two pairs of synthetic 3-level counter records for a stationary test observer.

    Small correlations on a white pedestal. This exercises the count decoder and
    Van Vleck correction, but does not model an analogue filter or quantizer.
    """
    header = """INT 31.0 'synthetic'
RADEC 18 47 52 -2 23 16 2000.000
AZEL -48.098 30.075
LB 31.439 -0.492
UTST 23 32 57 16 31 24
DATE 1463527977 138 Tue May 17 23:32:57 2016
FREQ 6600 6600 6600 6600
FREQA 6600 6600 6600 6600
REST 6600 6600 6600 6600
BBCFR 698 702 698 702
BBC 7 2 3 8
BW 4 4 4 4
POL A C A C
VLSR 0 0 0 0
LO 5900 -1 5900 -1
TSYS 20 21 22 23
DATA2 0 0 0 0
DATA3 0 0 0 0
DATA4 0 0 0 0
"""
    # The mixer crosses neither LO nor Nyquist on either FS phase.
    video = bandwidth * (np.array([.5, -.5] * 2) + detune / 4096)
    if abs(first_if) <= bandwidth:
        raise ValueError("First IF must exceed the test bandwidth in magnitude")
    bbc = abs(first_if - video)
    if dc:
        bbc[2] = abs(first_if + bandwidth / 4)
    # Preserve the original integral tokens of the default counter fixture.
    def token(value):
        return str(int(value)) if float(value).is_integer() else str(value)

    header = header.replace("6600", token(rest)).replace("5900", token(rest - first_if))
    header = header.replace("BW 4 4 4 4", "BW " + " ".join([token(bandwidth)] * 4))
    with tarfile.open(path, 'x:bz2') as archive:
        pair = list(phases(bandwidth=bandwidth, offset=offset, on_off=on_off,
                           detune=detune, seed=seed))
        for i, rows in enumerate(pair * 2):
            swap = switch and i >= 2
            tuning = bbc[[1, 0, 3, 2]] if swap else bbc
            text = header.replace("698 702 698 702", " ".join(map(token, tuning)))
            if swap:
                rows = rows[[1, 0, 3, 2]]
            data = io.StringIO(text)
            data.seek(0, 2)
            for row in rows:
                counts = np.rint(1e8 + row * 1e5)
                counts[0] = 155000000
                np.savetxt(data, np.column_stack([np.arange(4097), np.r_[8e8, counts]]), fmt="%d")
            payload = data.getvalue().encode()
            info = tarfile.TarInfo(f"SYN_{i:04d}.DAT")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
