import pytest

from .environment import load_manifest, reference_astronomy


@pytest.fixture(scope="session")
def manifest():
    return load_manifest()


@pytest.fixture(scope="package")
def astronomy(manifest):
    with reference_astronomy(manifest):
        yield
