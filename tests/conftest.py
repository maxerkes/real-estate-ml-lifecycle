import pytest

from tests.sample_data import SAMPLE_PAYLOAD


@pytest.fixture
def valid_payload():
    return SAMPLE_PAYLOAD.copy()
