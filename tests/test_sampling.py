import pytest
import numpy as np
from dython.sampling import boltzmann_sampling, weighted_sampling


@pytest.fixture(params=["list", "array"])
def population(request):
    if request.param == "list":
        return [0.0, 1.0, 2.0, 3.0, 4.0]
    elif request.param == "array":
        return np.array([0.0, 1.0, 2.0, 3.0, 4.0])


parametrize_sampling_funcs = pytest.mark.parametrize(
    "func", [boltzmann_sampling, weighted_sampling]
)


@parametrize_sampling_funcs
def test_k_none(func, population):
    result = func(population, k=None)
    assert type(result) is np.float64


@parametrize_sampling_funcs
@pytest.mark.parametrize("k", [1, 2])
def test_k_number(func, population, k):
    result = func(population, k=k)
    assert type(result) == type(
        population
    ), "Sampling with k != None should return same type as input"


@parametrize_sampling_funcs
def test_samples_are_taken_from_the_numbers(func, population):
    result = func(population, k=4)
    assert set(result) <= set(population)
    assert len(set(result)) == 4


def test_weighted_sampling_frequencies():
    np.random.seed(0)
    result = weighted_sampling([1, 9], k=10_000, with_replacement=True)
    assert np.mean(np.array(result) == 9) == pytest.approx(0.9, abs=0.02)


@pytest.mark.parametrize("offset", [0, 1000, -1000])
def test_boltzmann_sampling_frequencies(offset):
    """Only the differences between the numbers matter, not their size"""
    np.random.seed(0)
    numbers = [offset, offset + 1]
    result = boltzmann_sampling(numbers, k=10_000, with_replacement=True)
    expected = np.e / (1 + np.e)
    assert np.mean(np.array(result) == numbers[1]) == pytest.approx(
        expected, abs=0.02
    )


@pytest.mark.parametrize("numbers", [[-1, 2, 3], [0, 0]])
def test_weighted_sampling_invalid_weights(numbers):
    with pytest.raises(ValueError, match="non-negative"):
        weighted_sampling(numbers)
