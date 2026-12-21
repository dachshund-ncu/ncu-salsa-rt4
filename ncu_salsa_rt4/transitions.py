"""Immutable metadata identification. No tuning, inference or archive policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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


@dataclass(frozen=True, slots=True)
class Transition:
    id: str
    molecule: str
    fits_label: str
    rest_frequency_hz: int
    frequency_range_hz: tuple[int, int] | None = None
    aliases: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    description: str | None = None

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
        bounds = self.frequency_range_hz
        if bounds is not None:
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"{self.id}.frequency_range_hz requires two inclusive endpoints.")
            for value in bounds:
                _hz(value, f"{self.id}.frequency_range_hz")
            if not bounds[0] <= self.rest_frequency_hz <= bounds[1]:
                raise ValueError(f"{self.id}.frequency_range_hz must contain its nominal frequency.")
            object.__setattr__(self, "frequency_range_hz", tuple(bounds))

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
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Expected integer schema_version 1.")
        _text(self.registry_version, "registry_version", fits=True)
        items = tuple(self.transitions)
        if not items or not all(isinstance(item, Transition) for item in items):
            raise ValueError("transitions must contain at least one transition definition.")
        ordered = tuple(sorted(items, key=lambda item: item.bounds_hz))
        names = {"UNKNOWN"}
        for item in ordered:
            for name in (item.id, item.fits_label, *item.aliases):
                if name in names:
                    raise ValueError(f"{item.id} has a reserved or duplicate ID, label or alias {name!r}.")
                names.add(name)
        for previous, item in zip(ordered, ordered[1:]):
            if previous.bounds_hz[1] >= item.bounds_hz[0]:
                raise ValueError(f"Identification ranges overlap for {previous.id} and {item.id}.")
        object.__setattr__(self, "transitions", ordered)
        payload = [self.schema_version, self.registry_version, [asdict(item) for item in ordered]]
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

    def identify(self, frequency_hz: float) -> TransitionMatch:
        """Look up a frequency in Hz, retaining the supplied value even for a range match."""
        if isinstance(frequency_hz, bool) or not isinstance(frequency_hz, Real) or not isfinite(frequency_hz):
            raise ValueError("Identification requires a finite frequency in Hz.")
        hz = float(frequency_hz)
        for item in self.transitions:
            lower, upper = item.bounds_hz
            if lower <= hz <= upper:
                kind = MatchKind.EXACT if hz == item.rest_frequency_hz else MatchKind.RANGE
                return TransitionMatch(hz, kind, item)
        return TransitionMatch(hz, MatchKind.UNKNOWN, None)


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
    items = []
    for identifier, definition in data["transitions"].items():
        if not isinstance(definition, dict):
            raise ValueError(f"{identifier} must be a mapping.")
        if any(value is None for value in definition.values()):
            raise ValueError(f"{identifier} has a null field. Omit unused optional fields.")
        try:
            items.append(Transition(identifier, **definition))
        except TypeError as exc:
            raise ValueError(f"Invalid fields for {identifier}: {exc}") from exc
    return TransitionRegistry(data["schema_version"], data["registry_version"], tuple(items))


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
