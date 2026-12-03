import numpy as np
import pytest

from analysis_tools.metrics import (
    binned_bootstrap_resolution,
    binned_bootstrap_resolution_bias,
    bootstrap_resolution,
    bootstrap_resolution_bias,
    central_interval_resolution,
)
from analysis_tools.metrics.statistics import (
    bias_magnitude,
    bias_vector,
    binned_absolute_quantile,
    binned_bias,
    median,
    pearson_correlation,
    quantile,
    standard_error,
)


def test_bias_vector() -> None:
    residuals = np.array(
        [
            [1.0, 0.0, -1.0],
            [1.0, 2.0, 1.0],
        ]
    )

    actual = bias_vector(residuals)

    np.testing.assert_allclose(actual, [1.0, 1.0, 0.0])


def test_bias_magnitude() -> None:
    residuals = np.array(
        [
            [1.0, 0.0, -1.0],
            [1.0, 2.0, 1.0],
        ]
    )

    actual = bias_magnitude(residuals)

    assert actual == pytest.approx(np.sqrt(2.0))


def test_median() -> None:
    actual = median([1.0, 2.0, 10.0])

    assert actual == 2.0


def test_median_ignores_non_finite_values() -> None:
    actual = median([1.0, np.nan, 3.0, np.inf])

    assert actual == 2.0


def test_quantile() -> None:
    actual = quantile(
        [1.0, 2.0, 3.0, 4.0],
        0.5,
    )

    assert actual == 2.5


def test_quantile_rejects_invalid_q() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        quantile([1.0, 2.0], 1.5)


def test_central_interval_resolution_uses_signed_values() -> None:
    actual = central_interval_resolution(
        [-10.0, -2.0, 0.0, 2.0, 10.0, np.nan],
        lower_quantile=0.2,
        upper_quantile=0.8,
    )

    assert actual == pytest.approx(7.2)


def test_central_interval_resolution_rejects_invalid_quantiles() -> None:
    with pytest.raises(ValueError, match="quantiles"):
        central_interval_resolution(
            [1.0, 2.0],
            lower_quantile=0.8,
            upper_quantile=0.2,
        )


def test_bootstrap_resolution_bias() -> None:
    result = bootstrap_resolution_bias(
        [-4.0, -2.0, 0.0, 2.0, 4.0],
        resolution_quantiles=(0.2, 0.8),
        confidence_quantiles=(0.16, 0.84),
        n_bootstrap=100,
        seed=17,
        minimum_events=5,
    )

    assert result.event_count == 5
    assert result.resolution.estimate == pytest.approx(4.8)
    assert result.bias.estimate == pytest.approx(0.0)
    assert result.resolution.lower <= result.resolution.upper
    assert result.bias.lower <= result.bias.upper


def test_bootstrap_resolution_is_reproducible() -> None:
    arguments = {
        "resolution_quantiles": (0.2, 0.8),
        "confidence_quantiles": (0.16, 0.84),
        "n_bootstrap": 100,
        "seed": 23,
        "minimum_events": 3,
    }

    first = bootstrap_resolution([1.0, 2.0, 3.0], **arguments)
    second = bootstrap_resolution([1.0, 2.0, 3.0], **arguments)

    assert first == second


def test_bootstrap_resolution_bias_requires_minimum_events() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        bootstrap_resolution_bias(
            [1.0, 2.0],
            resolution_quantiles=(0.16, 0.84),
            confidence_quantiles=(0.16, 0.84),
            n_bootstrap=10,
            seed=1,
            minimum_events=3,
        )


def test_binned_bootstrap_resolution_bias_and_counts() -> None:
    result = binned_bootstrap_resolution_bias(
        x=[0.5, 1.0, 1.5, 2.5, 3.0],
        residuals=[-2.0, -1.0, 1.0, 3.0, np.nan],
        edges=[0.0, 2.0, 4.0],
        resolution_quantiles=(0.16, 0.84),
        confidence_quantiles=(0.16, 0.84),
        n_bootstrap=50,
        seed=7,
        minimum_events=3,
    )

    np.testing.assert_array_equal(result.bias.counts, [3, 1])
    assert np.isnan(result.bias.estimate[1])
    assert result.bias.estimate[0] == pytest.approx(-2.0 / 3.0)
    assert result.resolution.lower[0] <= result.resolution.upper[0]


def test_binned_bootstrap_resolution_returns_all_counts() -> None:
    result = binned_bootstrap_resolution(
        x=[0.5, 1.5, 2.5],
        values=[-1.0, 1.0, 3.0],
        edges=[0.0, 2.0, 4.0],
        resolution_quantiles=(0.16, 0.84),
        confidence_quantiles=(0.16, 0.84),
        n_bootstrap=20,
        seed=3,
        minimum_events=2,
    )

    np.testing.assert_array_equal(result.counts, [2, 1])
    assert np.isnan(result.estimate[1])


def test_median_rejects_empty_finite_values() -> None:
    with pytest.raises(ValueError, match="finite value"):
        median([np.nan, np.inf])


def test_binned_bias() -> None:
    centers, values, counts = binned_bias(
        x=[0.5, 1.5, 2.5, 3.5],
        residuals=[1.0, 3.0, -2.0, 2.0],
        edges=[0.0, 2.0, 4.0],
    )

    np.testing.assert_allclose(centers, [1.0, 3.0])
    np.testing.assert_allclose(values, [2.0, 0.0])
    np.testing.assert_array_equal(counts, [2, 2])


def test_binned_absolute_quantile() -> None:
    centers, values, counts = binned_absolute_quantile(
        x=[0.5, 1.5, 2.5, 3.5],
        residuals=[-1.0, 3.0, -2.0, 4.0],
        edges=[0.0, 2.0, 4.0],
        quantile_level=0.5,
    )

    np.testing.assert_allclose(centers, [1.0, 3.0])
    np.testing.assert_allclose(values, [2.0, 3.0])
    np.testing.assert_array_equal(counts, [2, 2])


def test_binned_statistics_mask_low_statistics_bins() -> None:
    _, bias, counts = binned_bias(
        x=[0.5, 2.5],
        residuals=[1.0, 2.0],
        edges=[0.0, 2.0, 4.0],
        minimum_events=2,
    )

    assert np.all(np.isnan(bias))
    np.testing.assert_array_equal(counts, [1, 1])


def test_binned_statistics_ignore_nonfinite_values() -> None:
    _, bias, counts = binned_bias(
        x=[0.5, 1.5, np.nan],
        residuals=[1.0, np.nan, 5.0],
        edges=[0.0, 2.0],
    )

    np.testing.assert_allclose(bias, [1.0])
    np.testing.assert_array_equal(counts, [1])


def test_binned_absolute_quantile_rejects_invalid_quantile() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        binned_absolute_quantile(
            x=[1.0],
            residuals=[1.0],
            edges=[0.0, 2.0],
            quantile_level=1.5,
        )


def test_pearson_correlation() -> None:
    actual = pearson_correlation(
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
    )

    assert actual == pytest.approx(1.0)


def test_pearson_correlation_negative() -> None:
    actual = pearson_correlation(
        [1.0, 2.0, 3.0],
        [6.0, 4.0, 2.0],
    )

    assert actual == pytest.approx(-1.0)


def test_pearson_correlation_ignores_nonfinite_pairs() -> None:
    actual = pearson_correlation(
        [1.0, 2.0, np.nan, 3.0],
        [2.0, 4.0, 5.0, 6.0],
    )

    assert actual == pytest.approx(1.0)


def test_pearson_correlation_rejects_different_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        pearson_correlation(
            [1.0, 2.0],
            [1.0],
        )


def test_pearson_correlation_rejects_constant_values() -> None:
    with pytest.raises(ValueError, match="constant"):
        pearson_correlation(
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0],
        )


def test_pearson_correlation_requires_two_finite_pairs() -> None:
    with pytest.raises(ValueError, match="two finite pairs"):
        pearson_correlation(
            [1.0, np.nan],
            [2.0, 3.0],
        )


def test_standard_error() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])

    actual = standard_error(values)

    expected = np.std(values, ddof=1) / np.sqrt(len(values))

    assert actual == pytest.approx(expected)


def test_standard_error_along_axis() -> None:
    values = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
        ]
    )

    actual = standard_error(
        values,
        axis=0,
    )

    expected = np.std(
        values,
        axis=0,
        ddof=1,
    ) / np.sqrt(len(values))

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_standard_error_rejects_nonfinite_values() -> None:
    with pytest.raises(
        ValueError,
        match="finite",
    ):
        standard_error([1.0, np.nan, 3.0])


def test_standard_error_requires_more_values_than_ddof() -> None:
    with pytest.raises(
        ValueError,
        match="greater than ddof",
    ):
        standard_error([1.0])
