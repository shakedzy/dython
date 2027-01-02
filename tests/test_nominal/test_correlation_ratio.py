import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st, assume, settings, example

from dython.nominal import associations, correlation_ratio


categories = st.text(alphabet=list("ABCDE"), min_size=1, max_size=1)


@st.composite
def categories_and_measurements(draw):
    n = draw(st.integers(min_value=2, max_value=30))
    category_lists = st.lists(categories, min_size=n, max_size=n)
    measurement_lists = st.lists(st.floats(), min_size=n, max_size=n)

    return draw(category_lists), draw(measurement_lists)


@given(c_m=categories_and_measurements())
def test_correlation_ratio_value_range(c_m):
    category, measurement = c_m

    corr_ratio = correlation_ratio(category, measurement)

    assert 0.0 <= corr_ratio <= 1.0 or np.isnan(corr_ratio)


# Issue #183: large offsets and low-precision floats must not distort eta.
OFFSET_CATEGORIES = ["a", "a", "b", "b", "c", "c"]
OFFSET_MEASUREMENTS = np.array([0.0, 2.0, 2.0, 4.0, 6.0, 10.0])
ASSOCIATIONS_NAN_STRATEGY = {"replace": "replace", "drop": "drop_samples"}


@pytest.mark.parametrize("nan_strategy", ["replace", "drop"])
@pytest.mark.parametrize("offset", [1e8, 2.0**53, -1e16])
def test_correlation_ratio_offset_invariance(offset, nan_strategy):
    expected = correlation_ratio(
        OFFSET_CATEGORIES, OFFSET_MEASUREMENTS, nan_strategy=nan_strategy
    )
    shifted = correlation_ratio(
        OFFSET_CATEGORIES,
        OFFSET_MEASUREMENTS + offset,
        nan_strategy=nan_strategy,
    )
    assert shifted == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("nan_strategy", ["replace", "drop"])
@pytest.mark.parametrize(
    "dtype, offset", [(np.float16, 2048), (np.float32, 2**25)]
)
def test_correlation_ratio_low_precision_matches_float64(
    dtype, offset, nan_strategy
):
    measurements = (OFFSET_MEASUREMENTS + offset).astype(dtype)
    expected = correlation_ratio(
        OFFSET_CATEGORIES,
        measurements.astype(np.float64),
        nan_strategy=nan_strategy,
    )
    result = correlation_ratio(
        OFFSET_CATEGORIES, measurements, nan_strategy=nan_strategy
    )
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "measurements, expected",
    [
        (
            np.array(
                [100_000_000, 100_000_008, 100_000_008, 100_000_016],
                dtype=np.float32,
            ),
            1 / np.sqrt(2),
        ),
        (
            np.array(
                [100_000_000, 100_000_008, 100_000_016, 100_000_024],
                dtype=np.float32,
            ),
            2 / np.sqrt(5),
        ),
        (1e16 + np.array([0.0, 2.0, 2.0, 4.0]), 1 / np.sqrt(2)),
        (2**53 + np.array([0, 2, 1, 1], dtype=np.int64), 0.0),
    ],
)
@pytest.mark.parametrize("nan_strategy", ["replace", "drop"])
def test_correlation_ratio_issue_183_repro(
    measurements, expected, nan_strategy
):
    categories = ["a", "a", "b", "b"]
    result = correlation_ratio(
        categories, measurements, nan_strategy=nan_strategy
    )
    assert result == pytest.approx(expected)
    df = pd.DataFrame({"category": categories, "value": measurements})
    corr = associations(
        df,
        nominal_columns=["category"],
        nan_strategy=ASSOCIATIONS_NAN_STRATEGY[nan_strategy],
        plot=False,
    )["corr"]
    assert corr.loc["category", "value"] == pytest.approx(expected)
