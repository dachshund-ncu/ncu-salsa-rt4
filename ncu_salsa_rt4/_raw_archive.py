"""One-pass validation and extraction of bzip2-compressed raw scan archives."""

from contextlib import ExitStack, suppress
from dataclasses import dataclass, fields, replace
import io
import ntpath
import os
from pathlib import PureWindowsPath
import tarfile
import warnings

from ._raw_decoder import (
    ArchiveDecoder, _CHUNK_SIZE, _RandomizedBlock,
    select_reader, standard_reader,
)


@dataclass(frozen=True)
class ArchiveLimits:
    """Optional nonnegative archive budgets. Each None disables that budget."""

    max_compressed_bytes: int | None = None
    max_expanded_bytes: int | None = None
    max_member_bytes: int | None = None
    max_members: int | None = None
    max_scans: int | None = None

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field.name} must be a nonnegative integer or None")


class ArchiveLimitError(ValueError):
    """The input archive exceeded a configured budget."""


DEFAULT_ARCHIVE_LIMITS = ArchiveLimits()


def _check_limit(name, limit, value):
    if limit is not None and value > limit:
        raise ArchiveLimitError(f"Archive exceeds {name} ({limit})")


class _LimitedReader:
    def __init__(self, source, name, limit):
        self.source = source
        self.name = name
        self.limit = limit
        self.total = 0

    def read(self, size):
        if self.limit is not None:
            size = min(size, self.limit - self.total + 1)
        data = self.source.read(size)
        self.total += len(data)
        _check_limit(self.name, self.limit, self.total)
        return data


def _tarinfo_type(limits):
    # Count extension headers before tarfile reads their bodies or resolves their names.
    count = 0

    class CheckedTarInfo(tarfile.TarInfo):
        @classmethod
        def fromtarfile(cls, archive):
            try:
                return super().fromtarfile(archive)
            except (tarfile.EOFHeaderError, ArchiveLimitError):
                raise
            except (tarfile.HeaderError, IndexError, ValueError, RecursionError) as exc:
                raise tarfile.ReadError("Malformed tar header") from exc

        def _proc_member(self, archive):
            nonlocal count
            count += 1
            _check_limit("max_members", limits.max_members, count)
            if self.size < 0:
                raise tarfile.ReadError(f"Negative size for archive member {self.name!r}")
            _check_limit("max_member_bytes", limits.max_member_bytes, self.size)
            return super()._proc_member(archive)

    return CheckedTarInfo


def _path_parts(name):
    # Check Windows path syntax as well as native syntax before normalization.
    portable = name.replace("\\", "/")
    if not name or portable.startswith("/") or ntpath.splitdrive(portable)[0] or "\0" in name:
        raise ValueError(f"Unsafe archive member path: {name!r}")
    if ".." in portable.split("/"):
        raise ValueError(f"Unsafe archive member path: {name!r}")
    if os.sep == "\\":
        name = portable
    parts = [part for part in name.split("/") if part and part != "."]
    if os.sep == "\\" and any(
        ":" in part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
        for part in parts
    ):
        raise ValueError(f"Unsafe archive member path: {name!r}")
    return parts


def _validate_sparse(member, next_offset):
    if member.sparse is None:
        return
    end = stored_bytes = 0
    for offset, length in member.sparse:
        if offset < 0 or length < 0 or offset + length > member.size:
            raise tarfile.ReadError(f"Invalid sparse map for {member.name!r}")
        if length == 0:  # GNU sparse headers can include unused zero-length slots.
            continue
        if offset < end:
            raise tarfile.ReadError(f"Overlapping sparse extents for {member.name!r}")
        end = offset + length
        stored_bytes += length
    padded_bytes = (stored_bytes + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE * tarfile.BLOCKSIZE
    if padded_bytes != next_offset - member.offset_data:
        raise tarfile.ReadError(f"Invalid sparse size for {member.name!r}")


def _data_filter(member, directory):
    filtered = tarfile.data_filter(member, directory)
    if filtered.name != member.name:
        raise ValueError(f"Archive filter changed the validated path: {member.name!r}")
    return filtered


def _remove_created(path, remove):
    with suppress(FileNotFoundError, NotADirectoryError):
        remove(path)


def _extract_members(archive, directory, limits, rollback):
    names = set()
    paths = []
    logical_bytes = 0
    while (member := archive.next()) is not None:
        if member.name in names:
            raise ValueError(f"Duplicate archive member name: {member.name!r}")
        names.add(member.name)
        parts = _path_parts(member.name)
        if member.size < 0:
            raise tarfile.ReadError(f"Negative size for archive member {member.name!r}")
        _check_limit("max_member_bytes", limits.max_member_bytes, member.size)
        if not member.isfile():
            continue

        _check_limit("max_scans", limits.max_scans, len(paths) + 1)
        logical_bytes += member.size
        _check_limit("max_expanded_bytes", limits.max_expanded_bytes, logical_bytes)
        _validate_sparse(member, archive.offset)

        if not parts:
            raise ValueError(f"Empty archive member path: {member.name!r}")
        destination = os.path.join(directory, *parts)
        if os.path.lexists(destination):
            raise ValueError(f"Archive destination collision: {member.name!r}")
        # Register the file before tarfile starts writing. A decoder error
        # can arrive halfway through a member. Preserve all pre-existing paths.
        parent = directory
        for part in parts[:-1]:
            parent = os.path.join(parent, part)
            if not os.path.lexists(parent):
                rollback.callback(_remove_created, parent, os.rmdir)
        rollback.callback(_remove_created, destination, os.unlink)
        try:
            canonical = member.replace(name="/".join(parts), deep=False)
            archive.extract(canonical, path=directory, filter=_data_filter)
        except (FileExistsError, NotADirectoryError) as exc:
            raise ValueError(f"Archive destination collision: {member.name!r}") from exc
        paths.append(destination)

    # tarfile stops at the first zero header. Consume padding and verify bzip2 EOF.
    while data := archive.fileobj.read(_CHUNK_SIZE):
        if data.strip(b"\0"):
            raise tarfile.ReadError("Unexpected data after tar end marker")
    return paths


class UnpairedScanWarning(UserWarning):
    """The last regular file had no partner. Available even if DAT parsing fails."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(
            f"Discarded unpaired scan {diagnostics.discarded_scan_position} "
            f"({diagnostics.discarded_scan_name!r}), retained "
            f"{diagnostics.retained_scan_count} of {diagnostics.original_scan_count} scans"
        )


def _extract(reader, directory, limits, diagnostics):
    # Unwind the decoder and every path from this attempt before retrying.
    with ExitStack() as rollback:
        with io.BufferedReader(reader) as decoded:
            expanded = _LimitedReader(decoded, "max_expanded_bytes", limits.max_expanded_bytes)
            with tarfile.open(
                fileobj=expanded, mode="r|", bufsize=_CHUNK_SIZE, errorlevel=2,
                tarinfo=_tarinfo_type(limits),
            ) as archive:
                paths = _extract_members(archive, directory, limits, rollback)
        # Select the complete prefix only after the entire stream passed validation.
        # Pairing follows physical archive order, including for AUTO mode detection.
        count = len(paths)
        if count < 2:
            raise ValueError(f"Archive contains {count} scans, need at least two for a complete pair")
        discarded = paths.pop() if count % 2 else None
        diagnostics = replace(
            diagnostics, original_scan_count=count, retained_scan_count=len(paths),
            discarded_scan_position=count if discarded else None,
            discarded_scan_name=os.path.relpath(discarded, directory) if discarded else None,
        )
        if discarded:
            os.unlink(discarded)
            warnings.warn(UnpairedScanWarning(diagnostics), stacklevel=3)
        rollback.pop_all()
        return paths, diagnostics


def unpack_with_diagnostics(filename, directory, limits, *, decoder=None):
    config = ArchiveDecoder.from_environment() if decoder is None else decoder
    if not isinstance(config, ArchiveDecoder):
        raise TypeError("decoder must be an ArchiveDecoder")
    directory = os.path.abspath(directory)
    with open(filename, "rb") as source:
        _check_limit("max_compressed_bytes", limits.max_compressed_bytes,
                     os.fstat(source.fileno()).st_size)
        compressed = _LimitedReader(source, "max_compressed_bytes", limits.max_compressed_bytes)
        reader, diagnostics = select_reader(compressed, config)
        try:
            return _extract(reader, directory, limits, diagnostics)
        except _RandomizedBlock:
            # Only the indexed reader can signal this exact incompatibility.
            # Replay the same fully counted bytes, even if the filename changed.
            reader, diagnostics = standard_reader(
                io.BytesIO(reader.payload), config, "historical randomized bzip2 block"
            )
            return _extract(reader, directory, limits, diagnostics)


def unpack_archive(filename, directory, limits, *, decoder=None):
    return unpack_with_diagnostics(filename, directory, limits, decoder=decoder)[0]
