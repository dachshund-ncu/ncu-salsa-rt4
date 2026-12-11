"""Small record helpers shared by scientific text exporters."""
import csv
from dataclasses import asdict, fields
from operator import attrgetter


class _RecordTarget:
    @staticmethod
    def write(text: str) -> str:
        # csv.writer returns the value of its write call.
        return text


def csv_row(delimiter: str):
    return csv.writer(_RecordTarget(), delimiter=delimiter, lineterminator="\n").writerow


def scalar_projection(cls):
    """Project a known immutable scalar record in dataclass declaration order."""
    names = tuple(field.name for field in fields(cls))
    get = attrgetter(*names)

    def project(value):
        if type(value) is cls:
            return dict(zip(names, get(value)))
        # Retain dataclass handling for externally supplied subclasses.
        return asdict(value)

    return project
