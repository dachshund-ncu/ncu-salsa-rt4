"""Validated transition identities, reference data and opt-in RAW correction intervals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal
from enum import StrEnum
from functools import cache
from hashlib import sha256
from importlib.resources import files
import json
from math import isfinite
from numbers import Real
from os import PathLike
from pathlib import Path
import re


class TransitionLabelPolicy(StrEnum):
    """FITS metadata contract, independent of RAW REST processing."""

    REGISTRY = "registry"
    LEGACY = "legacy"


class MatchKind(StrEnum):
    EXACT = "exact"
    RANGE = "range"
    UNKNOWN = "unknown"


def _text(value, field_name, *, fits=False):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} requires nonempty text without surrounding whitespace.")
    if fits and (not value.isascii() or not value.isprintable() or len(value.replace("'", "''")) > 68):
        raise ValueError(f"{field_name} must fit a printable ASCII FITS string card.")


def _hz(value, field_name):
    if type(value) is not int or not 0 < value <= 2**53:
        raise ValueError(f"{field_name} requires positive integer Hz up to 2**53.")


def _interval(values, name):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"{name} requires two inclusive endpoints.")
    for endpoint in values:
        _hz(endpoint, name)
    if values[0] > values[1]:
        raise ValueError(f"{name} must contain ordered endpoints.")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class LaboratoryReference:
    authors: str
    year: int

    def __post_init__(self):
        _text(self.authors, "laboratory_reference.authors")
        if type(self.year) is not int or not 1 <= self.year <= 9999:
            raise ValueError("Invalid laboratory_reference.year.")


@dataclass(frozen=True, slots=True)
class Transition:
    """rest_frequency_hz and frequency_range_hz retain the v1 identification API."""

    id: str
    molecule: str
    fits_label: str
    rest_frequency_hz: int
    frequency_range_hz: tuple[int, int] | None = None
    aliases: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    description: str | None = None
    reduction_frequency_hz: int | None = None
    correction_range_hz: tuple[int, int] | None = None
    laboratory_frequency_hz: int | float | None = None
    laboratory_uncertainty_hz: int | float | None = None
    laboratory_reference: LaboratoryReference | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,67}", self.id):
            raise ValueError(f"Invalid transition ID {self.id!r}. Use lowercase ASCII letters, digits and underscores.")
        _text(self.molecule, f"{self.id}.molecule")
        _text(self.fits_label, f"{self.id}.fits_label", fits=True)
        _hz(self.rest_frequency_hz, f"{self.id}.rest_frequency_hz")
        if self.description is not None:
            _text(self.description, f"{self.id}.description")
        for key in ("aliases", "references"):
            entries = getattr(self, key)
            if not isinstance(entries, (list, tuple)):
                raise ValueError(f"{self.id}.{key} must be a list.")
            for entry in entries:
                _text(entry, f"{self.id}.{key}", fits=key == "aliases")
            object.__setattr__(self, key, tuple(entries))
        if self.frequency_range_hz is not None:
            bounds = _interval(self.frequency_range_hz, f"{self.id}.identification_range_hz")
            if not bounds[0] <= self.rest_frequency_hz <= bounds[1]:
                raise ValueError(f"{self.id}.frequency_range_hz must contain its nominal frequency.")
            object.__setattr__(self, "frequency_range_hz", bounds)
        if self.reduction_frequency_hz is not None:
            _hz(self.reduction_frequency_hz, f"{self.id}.reduction_frequency_hz")
        if self.correction_range_hz is not None:
            lower, upper = _interval(self.correction_range_hz, f"{self.id}.correction_range_hz")
            if self.reduction_frequency_hz is None or not lower <= self.reduction_frequency_hz <= upper:
                raise ValueError(f"{self.id}.correction_range_hz must contain a reduction_frequency_hz.")
            if lower < self.bounds_hz[0] or upper > self.bounds_hz[1]:
                raise ValueError(f"{self.id}.correction_range_hz must be inside the identification interval.")
            object.__setattr__(self, "correction_range_hz", (lower, upper))
        lab, uncertainty = self.laboratory_frequency_hz, self.laboratory_uncertainty_hz
        if lab is not None and (type(lab) not in (int, float) or not 0 < lab <= 2**53):
            raise ValueError(f"Invalid {self.id}.laboratory_frequency_hz.")
        if uncertainty is not None and (type(uncertainty) not in (int, float) or not 0 <= uncertainty <= 2**53):
            raise ValueError(f"Invalid {self.id}.laboratory_uncertainty_hz.")
        if lab is None and (uncertainty is not None or self.laboratory_reference is not None):
            raise ValueError(f"{self.id} needs a laboratory_frequency_hz for laboratory metadata.")
        if self.laboratory_reference is not None and not isinstance(self.laboratory_reference, LaboratoryReference):
            raise ValueError(f"Invalid {self.id}.laboratory_reference.")

    @property
    def identification_frequency_hz(self) -> int:
        return self.rest_frequency_hz

    @property
    def identification_range_hz(self) -> tuple[int, int] | None:
        return self.frequency_range_hz

    @property
    def bounds_hz(self) -> tuple[int, int]:
        return self.frequency_range_hz or (self.rest_frequency_hz, self.rest_frequency_hz)


@dataclass(frozen=True, slots=True)
class TransitionMatch:
    frequency_hz: float
    kind: MatchKind
    transition: Transition | None

    @property
    def nominal_hz(self) -> int | None:
        return self.transition.rest_frequency_hz if self.transition else None

    @property
    def offset_hz(self) -> float | None:
        """Input minus nominal, without applying the offset to any data."""
        return self.frequency_hz - self.nominal_hz if self.transition else None

    @property
    def fits_label(self) -> str:
        return self.transition.fits_label if self.transition else "UNKNOWN"


@dataclass(frozen=True, slots=True)
class TransitionRegistry:
    """A complete, validated snapshot with disjoint closed intervals."""

    schema_version: int
    registry_version: str
    transitions: tuple[Transition, ...]
    digest: str = field(init=False)

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version not in (1, 2):
            raise ValueError("Expected integer schema_version 1 or 2.")
        _text(self.registry_version, "registry_version", fits=True)
        items = tuple(self.transitions)
        if not items or not all(isinstance(item, Transition) for item in items):
            raise ValueError("transitions must contain at least one transition definition.")
        ordered = tuple(sorted(items, key=lambda item: item.bounds_hz))
        names = {"UNKNOWN"}
        for item in ordered:
            if self.schema_version == 1 and (item.reduction_frequency_hz is not None
                                             or item.laboratory_frequency_hz is not None):
                raise ValueError("schema_version 1 supports identification only.")
            for name in (item.id, item.fits_label, *item.aliases):
                if name in names:
                    raise ValueError(f"{item.id} has a reserved or duplicate ID, label or alias {name!r}.")
                names.add(name)
        for previous, item in zip(ordered, ordered[1:]):
            if previous.bounds_hz[1] >= item.bounds_hz[0]:
                raise ValueError(f"Identification ranges overlap for {previous.id} and {item.id}.")
        object.__setattr__(self, "transitions", ordered)
        # Correction intervals are disjoint by containment in disjoint identification intervals.
        definitions = [asdict(item) for item in ordered]
        if self.schema_version == 1:
            # Preserve the S.T1 canonical form and SHA for archived snapshots.
            definitions = [{k: d[k] for k in _V1_FIELDS | {"id"}} for d in definitions]
        payload = [self.schema_version, self.registry_version, definitions]
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
        object.__setattr__(self, "digest", sha256(canonical).hexdigest())

    def __getitem__(self, identifier: str) -> Transition:
        for item in self.transitions:
            if identifier == item.id:
                return item
        raise KeyError(identifier)

    def by_label(self, label: str) -> Transition | None:
        """Resolve only exact labels or explicitly configured aliases."""
        return next((t for t in self.transitions if label == t.fits_label or label in t.aliases), None)

    def identify(self, frequency_hz: float | Decimal) -> TransitionMatch:
        """Look up a frequency in Hz, retaining the supplied value even for a range match."""
        if isinstance(frequency_hz, Decimal):
            valid = frequency_hz.is_finite()
        else:
            valid = isinstance(frequency_hz, Real) and not isinstance(frequency_hz, bool) and isfinite(frequency_hz)
        if not valid:
            raise ValueError("Identification requires a finite frequency in Hz.")
        # Compare before conversion, including decimal tokens adjacent to closed endpoints.
        hz = frequency_hz
        for item in self.transitions:
            lower, upper = item.bounds_hz
            if lower <= hz <= upper:
                kind = MatchKind.EXACT if hz == item.rest_frequency_hz else MatchKind.RANGE
                return TransitionMatch(float(hz), kind, item)
        return TransitionMatch(float(hz), MatchKind.UNKNOWN, None)


_COMMON_FIELDS = frozenset({"molecule", "fits_label", "aliases", "references"})
_V1_FIELDS = _COMMON_FIELDS | {"rest_frequency_hz", "frequency_range_hz", "description"}
_V2_FIELDS = _COMMON_FIELDS | {
    "identification_frequency_hz", "identification_range_hz", "reduction_frequency_hz",
    "correction_range_hz", "laboratory_frequency_hz", "laboratory_uncertainty_hz",
    "laboratory_reference", "notes",
}


def _definition(identifier, definition, version):
    if not isinstance(definition, dict):
        raise ValueError(f"{identifier} must be a mapping.")
    if any(value is None for value in definition.values()):
        raise ValueError(f"{identifier} has a null field. Omit unused optional fields.")
    unknown = definition.keys() - (_V1_FIELDS if version == 1 else _V2_FIELDS)
    if unknown:
        raise ValueError(f"Unknown fields in schema_version {version} for {identifier}: {sorted(unknown)}")
    fields = definition.copy()
    if version == 2:
        fields["rest_frequency_hz"] = fields.pop("identification_frequency_hz", fields.get("reduction_frequency_hz"))
        fields["frequency_range_hz"] = fields.pop("identification_range_hz", None)
        if "notes" in fields:
            notes = fields.pop("notes")
            fields["description"] = notes.rstrip("\n") if isinstance(notes, str) else notes
        if "laboratory_reference" in fields:
            fields["laboratory_reference"] = LaboratoryReference(**fields["laboratory_reference"])
    return Transition(identifier, **fields)


def _parse(text: str) -> TransitionRegistry:
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            seen = set()
            for key, _ in node.value:
                if key.tag != "tag:yaml.org,2002:str" or key.value in seen:
                    raise ValueError(f"Duplicate or non-text key {key.value!r} at line {key.start_mark.line + 1}.")
                seen.add(key.value)
            return super().construct_mapping(node, deep=deep)

    try:
        data = yaml.load(text, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"schema_version", "registry_version", "transitions"}:
        raise ValueError("Expected only schema_version, registry_version and transitions.")
    if not isinstance(data["transitions"], dict):
        raise ValueError("transitions must map stable IDs to definitions.")
    version = data["schema_version"]
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Expected integer schema_version 1 or 2.")
    items = []
    for identifier, definition in data["transitions"].items():
        try:
            items.append(_definition(identifier, definition, version))
        except TypeError as exc:
            raise ValueError(f"Invalid fields for {identifier}: {exc}") from exc
    return TransitionRegistry(data["schema_version"], data["registry_version"], tuple(items))


def _bind_registry(registry: TransitionRegistry | None,
                   bound: TransitionRegistry | None = None) -> TransitionRegistry:
    if registry is not None and not isinstance(registry, TransitionRegistry):
        raise TypeError("Supply a validated TransitionRegistry.")
    if registry is not None and bound is not None and registry.digest != bound.digest:
        raise ValueError("Registry differs from the bound observation. Reload RAW to change the registry.")
    return bound or registry or load_transition_registry()


@cache
def _packaged() -> TransitionRegistry:
    resource = files("ncu_salsa_rt4").joinpath("configs", "transitions.yaml")
    return _parse(resource.read_text(encoding="utf-8"))


def load_transition_registry(path: str | PathLike | None = None) -> TransitionRegistry:
    """Load the cached package snapshot or validate an explicit replacement YAML file."""
    if path is None:
        return _packaged()
    try:
        return _parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load transition registry {path}: {exc}") from exc
