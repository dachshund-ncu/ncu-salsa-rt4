"""Radio LSR channel centres of finished products. Independent of RAW grids."""

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from operator import index

import numpy as np

C_KMS = 299792.458
FULL_BAND = "rt4-full-band-v1"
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

    def centres(self):
        return (
            self.reference_kms + (np.arange(self.count, dtype=np.float64) - self.reference_index) * self.step_kms
        )

    def reversed(self):
        return replace(self, reference_index=self.count - 1 - self.reference_index, step_kms=-self.step_kms)


def fits_axis(header, count, rest_hz, span_mhz, tracking_kms):
    """Recognize the redundant SALSA/SSDDR LHC row calibration, never just endpoints."""
    if header.get("GRIDMATCH") is not None and header.get("VEL_BEG") is not None:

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
    return SpectralAxis.full_band(count, rest_hz, span_mhz, tracking_kms)
