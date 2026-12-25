"""Radio LSR channel centres of finished products. Independent of RAW grids."""

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from operator import index

import numpy as np

C_KMS = 299792.458
FULL_BAND = "rt4-full-band-v2"
EXPLICIT = "rt4-explicit-v1"
ROW_CENTRES = "rt4-row-centres-v1"


@dataclass(frozen=True, slots=True)
class SpectralAxis:
    """Linear calibration in reader order. Reference index is zero based."""

    count: int
    rest_hz: float
    reference_index: float
    reference_kms: float
    step_kms: float
    convention: str = "explicit-linear-v1"

    def __post_init__(self):
        if (
            index(self.count) < 1
            or self.rest_hz <= 0
            or self.step_kms == 0
            or not all(map(isfinite, (self.rest_hz, self.reference_index, self.reference_kms, self.step_kms)))
        ):
            raise ValueError("Invalid spectral calibration")

    @classmethod
    def full_band(cls, count, rest_hz, bandwidth_mhz, tracking_kms):
        if not (count > 0 and rest_hz > 0 and bandwidth_mhz > 0 and abs(tracking_kms) < C_KMS):
            raise ValueError("Invalid full-band parameters")
        rest = rest_hz / 1e6
        beta = tracking_kms / C_KMS
        tuning = rest * ((1.0 / sqrt(1.0 - beta * beta)) * (1.0 - beta))
        return cls(
            count,
            rest_hz,
            count // 2,
            C_KMS * (1.0 - tuning / rest),
            C_KMS * (bandwidth_mhz / count) / rest,
            FULL_BAND,
        )

    def fits_frequencies_mhz(self):
        """Centres in file order. Tuning is at one-based row count-reference_index."""
        rest = self.rest_hz / 1e6
        return rest * (1.0 - self.centres()[::-1] / C_KMS)

    def centres(self):
        return (
            self.reference_kms + (np.arange(self.count, dtype=np.float64) - self.reference_index) * self.step_kms
        )

    def reversed(self):
        return replace(self, reference_index=self.count - 1 - self.reference_index, step_kms=-self.step_kms)


@dataclass(frozen=True, slots=True)
class TabulatedAxis:
    """The actual coordinates live in the native array, not this descriptor."""
    count: int
    rest_hz: float
    convention: str = EXPLICIT


def fits_axis(header, count, rest_hz, span_mhz, tracking_kms):
    """RT4 nominal bandwidth is authoritative unless calibration is explicit."""
    policy = header.get("RT4AXIS", FULL_BAND)
    ref = header.get("RT4REF")
    if "RT4REF" in header and type(ref) not in (int, float):
        raise ValueError("Invalid RT4REF FITS tuning row")
    if policy == EXPLICIT:
        if ref is not None:
            raise ValueError("Tabulated coordinates cannot declare RT4REF")
        return TabulatedAxis(count, rest_hz)
    if policy == ROW_CENTRES:
        if ref is not None:
            raise ValueError("Row centres cannot declare a full-band RT4REF")

        def number(key):
            value = header.get(key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
                raise ValueError(f"Missing or invalid row calibration {key}")
            return float(value)

        first, last = number("FRQ_BEG"), number("FRQ_END")
        low, high = number("VEL_END"), number("VEL_BEG")
        # These tolerances cover decimal card serialization only. They are
        # never used for selecting centres or deciding grid compatibility.
        if (
            last <= first
            or high <= low
            or abs(number("FREQ1") - rest_hz) > 1e-5
            or abs(last - first - span_mhz) > 1e-9
            or abs(number("FRQ_MID") - (first + last) / 2) > 1e-9
            or abs(first - number("FRQ_MIN1")) > 1e-9
            or abs(last - number("FRQ_MAX1")) > 1e-9
            or abs(low - number("VEL_MIN1")) > 1e-8
            or abs(high - number("VEL_MAX1")) > 1e-8
            or abs(low - C_KMS * (1 - last / (rest_hz / 1e6))) > 1e-8
            or abs(high - C_KMS * (1 - first / (rest_hz / 1e6))) > 1e-8
        ):
            raise ValueError("Conflicting LHC row calibration")
        return SpectralAxis(
            count, rest_hz, (count - 1) / 2, (low + high) / 2, (high - low) / (count - 1), ROW_CENTRES
        )
    if policy != FULL_BAND:
        raise ValueError(f"Unknown RT4AXIS {policy!r}")
    if ref is not None and ref != count - count // 2:
        raise ValueError("RT4REF conflicts with one-based FITS tuning row")
    return SpectralAxis.full_band(count, rest_hz, span_mhz, tracking_kms)


def calibration_warning(header, model, bandwidth_mhz):
    """Check optional diagnostics without using them to select a grid."""
    if model.convention != FULL_BAND:
        return None
    rest = model.rest_hz / 1e6
    tune = rest * (1 - model.reference_kms / C_KMS)
    for key, expected, tolerance in (("RESTFRQ", model.rest_hz, 1e-5), ("FREQ1", model.rest_hz, 1e-5),
                                     ("FRQ_MID", tune, 1e-8)):
        value = header.get(key)
        if value is not None and (type(value) not in (int, float) or not abs(value - expected) <= tolerance):
            return f"{key} inconsistent with full-band tuning"
    first, last = header.get("FRQ_BEG"), header.get("FRQ_END")
    if first is not None and last is not None:
        if type(first) not in (int, float) or type(last) not in (int, float):
            return "Invalid frequency endpoints"
        span = last - first
        widths = (bandwidth_mhz, bandwidth_mhz * (model.count - 1) / model.count)
        if not any(abs(span - width) <= 1e-8 for width in widths):
            return "Frequency endpoints inconsistent with FRQ_RANG"
    return None
