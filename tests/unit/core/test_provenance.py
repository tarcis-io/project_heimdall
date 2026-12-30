import pytest

from heimdall.core import (
    AlgorithmIdentity,
    AnalysisConfig,
    DataProvenance,
    InvalidInput,
    Mission,
    Target,
)


def test_canonical_identity() -> None:
    assert Target(Mission.TESS, " 00123 ").catalog_id == "00123"
    config = AnalysisConfig(" Stub ", " 1 ", 0, (("z", "0"), (" a ", "1")))
    assert config.identity == AlgorithmIdentity("stub", "1")
    assert config.parameters == (("a", "1"), ("z", "0"))


@pytest.mark.parametrize("seed", [-1, 2**64, True])
def test_invalid_seed(seed: int) -> None:
    with pytest.raises(InvalidInput):
        AnalysisConfig("stub", "1", seed)


def test_invalid_metadata() -> None:
    with pytest.raises(InvalidInput):
        DataProvenance("source", " ")
    with pytest.raises(InvalidInput):
        DataProvenance("", "1")
    with pytest.raises(InvalidInput):
        AnalysisConfig("stub", "1", parameters=(("a", "1"), (" a", "2")))
    with pytest.raises(InvalidInput):
        AnalysisConfig("stub", "1", parameters=((" ", "1"),))
