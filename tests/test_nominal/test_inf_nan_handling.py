import pytest
import numpy as np
import pandas as pd
from dython.nominal import associations, theils_u, correlation_ratio, cramers_v


def test_theils_u_single_category():
    """Test Theil's U with single category returns 1"""
    # When x and y are completely determined by each other
    x = ['a'] * 100
    y = ['a'] * 100

    result = theils_u(x, y)
    assert result == 1.0


def test_theils_u_with_replace_strategy():
    """Test Theil's U with replace nan strategy"""
    x = pd.Series(['a', 'b', 'c', None, 'a'])
    y = pd.Series(['x', 'y', 'z', 'w', 'x'])

    result = theils_u(x, y, nan_strategy='replace', nan_replace_value='missing')
    assert isinstance(result, float)


def test_correlation_ratio_with_replace_strategy():
    """Test correlation ratio with replace nan strategy"""
    categories = pd.Series(['a', 'b', 'c', None, 'a'])
    measurements = pd.Series([1.0, 2.0, 3.0, 4.0, 1.5])

    result = correlation_ratio(categories, measurements, nan_strategy='replace', nan_replace_value='missing')
    assert isinstance(result, float)


def test_correlation_ratio_zero_numerator():
    """Test correlation ratio with zero numerator"""
    # All measurements are the same
    categories = ['a', 'b', 'c', 'a']
    measurements = [5.0, 5.0, 5.0, 5.0]

    result = correlation_ratio(categories, measurements)
    assert result == 0.0


def test_correlation_ratio_precision_warning():
    """Test correlation ratio with values that need precision rounding"""
    # Create data that produces eta slightly > 1
    np.random.seed(42)
    categories = ['a'] * 50 + ['b'] * 50
    measurements = [1.0] * 50 + [2.0] * 50

    result = correlation_ratio(categories, measurements)
    assert 0.0 <= result <= 1.0


def test_cramers_v_without_bias_correction():
    """Test Cramer's V without bias correction"""
    x = ['a', 'b', 'c', 'a']
    y = ['x', 'y', 'x', 'y']

    result = cramers_v(x, y, bias_correction=False)
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


def test_associations_with_inf_nan_values():
    """Test associations with inf/nan producing columns"""
    df = pd.DataFrame({
        'cat1': ['a'] * 10,  # Single value
        'cat2': ['x', 'y'] * 5,
        'num1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    })

    result = associations(df, nominal_columns=['cat1', 'cat2'], plot=False)
    assert 'corr' in result


def test_cramers_v_with_drop_strategy_and_strings():
    """Test Cramer's V with drop nan strategy on string data"""
    x = ['a', 'a', 'b', 'b', None, 'c']
    y = ['x', 'x', 'x', 'y', 'y', 'y']

    result = cramers_v(x, y, nan_strategy='drop')

    # Dropping the null row must be equivalent to computing on the clean data.
    x_clean = ['a', 'a', 'b', 'b', 'c']
    y_clean = ['x', 'x', 'x', 'y', 'y']
    expected = cramers_v(x_clean, y_clean, nan_strategy='drop')

    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0
    assert result == pytest.approx(expected)


def test_theils_u_with_drop_strategy_and_strings():
    """Test Theil's U with drop nan strategy on string data"""
    x = ['a', 'a', 'b', 'b', np.nan, 'c']
    y = ['x', 'x', 'x', 'y', 'y', 'y']

    result = theils_u(x, y, nan_strategy='drop')

    # Dropping the null row must be equivalent to computing on the clean data.
    x_clean = ['a', 'a', 'b', 'b', 'c']
    y_clean = ['x', 'x', 'x', 'y', 'y']
    expected = theils_u(x_clean, y_clean, nan_strategy='drop')

    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0
    assert result == pytest.approx(expected)


def test_correlation_ratio_with_drop_strategy_and_strings():
    """Test correlation ratio with drop nan strategy on string categories"""
    categories = ['a', 'a', 'b', 'b', None, 'b']
    measurements = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    result = correlation_ratio(categories, measurements, nan_strategy='drop')

    # Dropping the null row must be equivalent to computing on the clean data.
    categories_clean = ['a', 'a', 'b', 'b', 'b']
    measurements_clean = [1.0, 2.0, 3.0, 4.0, 6.0]
    expected = correlation_ratio(categories_clean, measurements_clean, nan_strategy='drop')

    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0
    assert result == pytest.approx(expected)


def test_correlation_ratio_drop_preserves_numeric_precision():
    """Dropping incomplete samples must not downcast the measurements dtype.

    With float32 measurements, computing eta in float32 yields sqrt(2) > 1.
    The drop path must preserve NumPy's numeric promotion (int categories +
    float32 measurements -> float64), exactly as the non-drop path does.
    """
    categories = np.array([0, 0, 1, 1])
    measurements = np.array(
        [100000000, 100000008, 100000008, 100000016], dtype=np.float32
    )

    result = correlation_ratio(categories, measurements, nan_strategy='drop')

    assert result <= 1.0
    assert result == pytest.approx(0.7071067811865476)
