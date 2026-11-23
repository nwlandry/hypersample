import pytest
import xgi

import hypersample


def test_auto_correlation():
    sequence = [1, 2, 3, 4, 7]
    assert hypersample.auto_correlation(sequence, lag=1) == pytest.approx(0.27547169)

    with pytest.raises(ValueError):
        hypersample.auto_correlation(sequence, lag=0)

    with pytest.raises(ValueError):
        hypersample.auto_correlation(sequence, lag=5)


def test_auto_correlation_test():
    sequence = [1, 2, 3, 4, 5]
    assert hypersample.auto_correlation_test(sequence, lag=1) == True
    assert hypersample.auto_correlation_test(sequence, lag=2) == False
