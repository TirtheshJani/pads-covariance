import numpy as np
from variance_retained import retained


def test_retained():
    e = np.array([4., 3., 2., 1.])
    assert retained(e, 2) == 0.7
    assert retained(e, len(e)) == 1.0
    shares = [retained(e, M) for M in range(1, 5)]
    assert all(a < b for a, b in zip(shares, shares[1:]))
