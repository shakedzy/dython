import numpy as np
from .typing import Number, OneDimArray


__all__ = ["boltzmann_sampling", "weighted_sampling"]


def _w_sampling(
    numbers: OneDimArray, weights: np.ndarray, k: int, with_replacement: bool
) -> Number | OneDimArray:
    sampled = np.random.choice(
        numbers, size=k, replace=with_replacement, p=weights / weights.sum()
    )
    if isinstance(numbers, list) and k is not None:
        sampled = sampled.tolist()
    return sampled


def weighted_sampling(
    numbers: OneDimArray, k: int = 1, with_replacement: bool = False
) -> Number | OneDimArray:
    """
    Return k numbers from a weighted-sampling over the supplied numbers. The
    probability of each number is proportional to its value

    Parameters:
    -----------
    numbers : List or np.ndarray
        numbers to sample. Must be non-negative, with at least one positive
        number
    k : int, default = 1
        How many numbers to sample. Choosing `k=None` will yield a single
        number
    with_replacement : Boolean, default = False
        Allow replacement or not

    Returns:
    --------
    List, np.ndarray or a single number (depending on the input)
    """
    weights = np.asarray(numbers, dtype=float)
    if (weights < 0).any() or weights.sum() == 0:
        raise ValueError(
            "numbers must be non-negative, with at least one positive number"
        )
    return _w_sampling(numbers, weights, k, with_replacement)


def boltzmann_sampling(
    numbers: OneDimArray, k: int = 1, with_replacement: bool = False
) -> Number | OneDimArray:
    """
    Return k numbers from a boltzmann-sampling over the supplied numbers. The
    probability of each number is proportional to its exponent

    Parameters:
    -----------
    numbers : List or np.ndarray
        numbers to sample
    k : int, default = 1
        How many numbers to sample. Choosing `k=None` will yield a single
        number
    with_replacement : Boolean, default = False
        Allow replacement or not

    Returns:
    --------
    List, np.ndarray or a single number (depending on the input)
    """
    energies = np.asarray(numbers, dtype=float)
    # subtracting the maximum doesn't change the probabilities, but avoids
    # an overflow in the exponent
    weights = np.exp(energies - energies.max())
    return _w_sampling(numbers, weights, k, with_replacement)
