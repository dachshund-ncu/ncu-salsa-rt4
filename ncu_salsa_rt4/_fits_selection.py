"""Explicit FITS selection shared by native and compatibility loaders."""
from collections.abc import Iterable
from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class ExcludedObservation:
    input_index: int
    filename: str
    source_path: str | None
    reason: str = "flagged"


@dataclass(frozen=True, slots=True)
class FitsLoadDiagnostics:
    """Immutable selection at load time. Indices are zero-based in input order.

    File names omit directories. None means unavailable or inapplicable.
    A failed load raises the original error instead of returning a partial cube.
    """

    input_count: int
    loaded_count: int
    excluded: tuple[ExcludedObservation, ...]
    flag_mode: Literal["explicit", "disabled", "inherited"]
    flag_file: str | None = None
    flag_file_exists: bool | None = None
    flags_empty: bool | None = None
    archive_exists: bool | None = None
    unnamed_indices: tuple[int, ...] = ()
    loaded_indices: tuple[int, ...] = ()

    @classmethod
    def inherited(cls, records, excluded, names):
        return cls(
            input_count=len(records) + len(excluded), loaded_count=len(records),
            excluded=_public_exclusions(excluded), flag_mode="inherited", flags_empty=not names,
            loaded_indices=tuple(record.identity.input_index for record in records),
        )


def _public_exclusions(excluded):
    return tuple(replace(entry, source_path=None,
                         filename=os.path.basename(entry.filename.replace("\\", "/")))
                 for entry in excluded)


def _flag_names(names: Iterable[str]) -> set[str]:
    if isinstance(names, (str, bytes)):
        raise TypeError("flagged_names must be an iterable of basenames")
    result = set()
    for name in names:
        if not isinstance(name, str):
            raise TypeError("Flagged names must be strings")
        if (not name.strip() or name in (".", "..") or not name.isprintable()
                or "/" in name or "\\" in name):
            raise ValueError("Expected a nonempty flag basename without directory components")
        result.add(name)
    return result


def _read_flags(path) -> set[str]:
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("flag_file must be a filesystem path")
    with open(path, encoding="utf-8") as file:
        # Keep the original loadtxt whitespace, comments and rectangular rows.
        names = set()
        columns = None
        for line_number, line in enumerate(file, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if columns is not None and len(fields) != columns:
                raise ValueError(f"Inconsistent flag column count on line {line_number}")
            columns = len(fields)
            names.update(_flag_names(fields))
        return names


def _input_basename(source) -> str | None:
    if isinstance(source, str):
        return os.path.basename(source)
    # A missing upload filename must never fall back to the HTML form field
    # or the synthetic display name used by FitsSpectrum.
    name = source.filename if hasattr(source, "filename") else getattr(source, "name", None)
    if isinstance(name, os.PathLike):
        name = os.fspath(name)
    if isinstance(name, str):
        return os.path.basename(name.replace("\\", "/")) or None
    return None


def select_inputs(files, flagged_names, flag_file, *, absolute=False):
    """Filter before decoding. Native records retain absolute paths privately."""
    if flagged_names is not None and flag_file is not None:
        raise ValueError("Supply either flagged_names or flag_file")
    explicit = flagged_names is not None or flag_file is not None
    if flag_file is not None:
        names = _read_flags(flag_file)
    else:
        names = _flag_names(flagged_names) if flagged_names is not None else set()

    admitted = []
    indices = []
    excluded = []
    unnamed = []
    matched_stream = {}
    for index, item in enumerate(files):
        source = os.fspath(item) if isinstance(item, os.PathLike) else item
        if absolute and isinstance(source, str):
            source = str(Path(source).absolute())
        name = _input_basename(source)
        if name is None:
            unnamed.append(index)
        elif name in names:
            stream = not isinstance(source, str)
            if name in matched_stream and (stream or matched_stream[name]):
                raise ValueError(f"Ambiguous flagged stream basename {name!r}")
            matched_stream[name] = stream
            excluded.append(ExcludedObservation(index, name, source if absolute and not stream else None))
            continue
        admitted.append(source)
        indices.append(index)
    excluded = tuple(excluded)
    info = FitsLoadDiagnostics(
        input_count=len(admitted) + len(excluded), loaded_count=len(admitted),
        excluded=_public_exclusions(excluded) if absolute else excluded,
        flag_mode="explicit" if explicit else "disabled",
        flag_file=os.path.basename(flag_file) if flag_file is not None else None,
        flag_file_exists=True if flag_file is not None else None,
        flags_empty=not names if explicit else None, unnamed_indices=tuple(unnamed),
    )
    return admitted, indices, excluded, frozenset(names), info
