"""Evidence from a few outlined cases that a promised miss rate is broken (note 90)."""

from __future__ import annotations

import numpy as np


def e_value(x: np.ndarray, alpha: float, n_bets: int) -> np.ndarray:
    """Evidence that the true mean miss rate is above alpha, from k outlined cases.

    Think of a game: stake 1, bet `b` that the next case misses more than alpha; the money is
    multiplied by `1 + b * (x_i - alpha)`. If the true mean is at most alpha no bet wins on
    average, so the expected money at the end is at most 1. By Markov's inequality the chance of
    reaching 10 is then at most 10%: that is the false-alarm guarantee of `E >= 10`. (It also
    holds for cases drawn without replacement, as here.) We do not know which bet size is best,
    so we average over a fixed set of them. The average of products does not depend on the order
    of the cases. The largest bet is `1/alpha`: any larger and a case with nothing missed would
    make the money negative.

    Args:
        x: Miss rates in [0, 1], `(D, k)`: D draws of k cases.
        alpha: Promised mean miss rate.
        n_bets: Number of equally spaced bet sizes from 0 to 1/alpha.

    Returns:
        `(D,)`, the E-value of each draw.
    """
    bets = np.linspace(0.0, 1.0 / alpha, n_bets)  # (B,)
    factors = 1.0 + bets[None, :, None] * (x[:, None, :] - alpha)  # (D, B, k)
    # Rounding can leave -1e-16 at the largest bet and x = 0; the money cannot go below 0.
    return np.maximum(factors, 0.0).prod(axis=2).mean(axis=1)
