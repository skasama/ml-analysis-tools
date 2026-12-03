from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from analysis_tools.data.arrays import (
    as_scalar_array,
    validate_same_length,
)
from analysis_tools.metrics.common import bin_centers


@dataclass(frozen=True)
class BootstrapEstimate:
    """Point estimate and percentile confidence interval from bootstrap samples."""

    estimate: float
    lower: float
    upper: float

    @property
    def lower_error(self) -> float:
        """Return the distance from the estimate to the lower bound."""
        return self.estimate - self.lower

    @property
    def upper_error(self) -> float:
        """Return the distance from the estimate to the upper bound."""
        return self.upper - self.estimate


@dataclass(frozen=True)
class ResolutionBiasEstimate:
    """Bootstrap estimates for central-interval resolution and mean residual."""

    resolution: BootstrapEstimate
    bias: BootstrapEstimate
    event_count: int


@dataclass(frozen=True)
class BinnedBootstrapEstimate:
    """Bootstrap estimates and event counts for a binned statistic."""

    centers: NDArray[np.float64]
    estimate: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    counts: NDArray[np.int64]


@dataclass(frozen=True)
class BinnedResolutionBiasEstimate:
    """Binned resolution and bias estimates with bootstrap confidence bounds."""

    resolution: BinnedBootstrapEstimate
    bias: BinnedBootstrapEstimate


def bias_vector(
    residuals: ArrayLike,
) -> NDArray[np.float64] | np.float64:
    """

    Calculate the mean residual over the first axis.

    Parameters
    ----------
    residuals : ArrayLike
        The residuals to calculate the bias vector from. Can be a 1D or 2D array.
        If 1D, the bias vector will be a scalar.
        If 2D, the bias vector will be a 1D array with the mean of each column.

    Returns
    -------
    NDArray[np.float64] | np.float64
        The bias vector.
    """
    residuals = np.asarray(residuals, dtype=float)

    if residuals.ndim == 0:
        raise ValueError("residuals must have at least one dimension.")

    if residuals.shape[0] == 0:
        raise ValueError("residuals must contain at least one entry.")

    return np.mean(residuals, axis=0)


def bias_magnitude(
    residuals: ArrayLike,
) -> float:
    """

    Calculate the magnitude of the mean residual.

    Parameters
    ----------
    residuals : ArrayLike
        The residuals to calculate the bias magnitude from.

    Returns
    -------
    float
        The magnitude of the mean residual.
    """
    bias = np.asarray(bias_vector(residuals), dtype=float)

    return float(np.linalg.norm(bias))


def median(
    values: ArrayLike,
) -> float:
    """

    Calculate the median of finite values.

    Parameters
    ----------
    values : ArrayLike
        The values to calculate the median from.

    Returns
    -------
    float
        The median of the finite values.
    """
    values = _finite_values(values)

    return float(np.median(values))


def quantile(
    values: ArrayLike,
    q: float,
) -> float:
    """

    Calculate a quantile of finite values.

    Parameters
    ----------
    values : ArrayLike
        The values to calculate the quantile from.
    q : float
        The quantile to calculate, between 0 and 1.

    Returns
    -------
    float
        The quantile of the finite values.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1.")

    values = _finite_values(values)

    return float(np.quantile(values, q))


def central_interval_resolution(
    values: ArrayLike,
    *,
    lower_quantile: float,
    upper_quantile: float,
) -> float:
    """Calculate half the width of a central quantile interval."""
    values = _finite_vector(values)
    _validate_quantiles(lower_quantile, upper_quantile, name="resolution")

    lower, upper = np.quantile(values, [lower_quantile, upper_quantile])

    return float((upper - lower) / 2.0)


def bootstrap_resolution(
    values: ArrayLike,
    *,
    resolution_quantiles: tuple[float, float],
    confidence_quantiles: tuple[float, float],
    n_bootstrap: int,
    seed: int | None,
    minimum_events: int,
) -> BootstrapEstimate:
    """Estimate central-interval resolution and its bootstrap confidence interval."""
    values = _prepare_bootstrap_values(values, minimum_events=minimum_events)
    resolution_lower, resolution_upper = resolution_quantiles
    confidence_lower, confidence_upper = confidence_quantiles
    _validate_quantiles(resolution_lower, resolution_upper, name="resolution")
    _validate_quantiles(confidence_lower, confidence_upper, name="confidence")
    _validate_bootstrap_count(n_bootstrap)

    estimate = central_interval_resolution(
        values,
        lower_quantile=resolution_lower,
        upper_quantile=resolution_upper,
    )
    samples = np.empty(n_bootstrap, dtype=float)
    rng = np.random.default_rng(seed)

    for index in range(n_bootstrap):
        resampled = values[rng.integers(0, len(values), size=len(values))]
        samples[index] = central_interval_resolution(
            resampled,
            lower_quantile=resolution_lower,
            upper_quantile=resolution_upper,
        )

    return _bootstrap_estimate(
        estimate,
        samples,
        confidence_quantiles=(confidence_lower, confidence_upper),
    )


def bootstrap_resolution_bias(
    residuals: ArrayLike,
    *,
    resolution_quantiles: tuple[float, float],
    confidence_quantiles: tuple[float, float],
    n_bootstrap: int,
    seed: int | None,
    minimum_events: int,
) -> ResolutionBiasEstimate:
    """Estimate residual resolution and mean bias in one bootstrap loop."""
    residuals = _prepare_bootstrap_values(
        residuals,
        minimum_events=minimum_events,
        name="residuals",
    )
    resolution_lower, resolution_upper = resolution_quantiles
    confidence_lower, confidence_upper = confidence_quantiles
    _validate_quantiles(resolution_lower, resolution_upper, name="resolution")
    _validate_quantiles(confidence_lower, confidence_upper, name="confidence")
    _validate_bootstrap_count(n_bootstrap)

    resolution_estimate = central_interval_resolution(
        residuals,
        lower_quantile=resolution_lower,
        upper_quantile=resolution_upper,
    )
    bias_estimate = float(np.mean(residuals))
    resolution_samples = np.empty(n_bootstrap, dtype=float)
    bias_samples = np.empty(n_bootstrap, dtype=float)
    rng = np.random.default_rng(seed)

    for index in range(n_bootstrap):
        resampled = residuals[rng.integers(0, len(residuals), size=len(residuals))]
        resolution_samples[index] = central_interval_resolution(
            resampled,
            lower_quantile=resolution_lower,
            upper_quantile=resolution_upper,
        )
        bias_samples[index] = np.mean(resampled)

    confidence = (confidence_lower, confidence_upper)

    return ResolutionBiasEstimate(
        resolution=_bootstrap_estimate(
            resolution_estimate,
            resolution_samples,
            confidence_quantiles=confidence,
        ),
        bias=_bootstrap_estimate(
            bias_estimate,
            bias_samples,
            confidence_quantiles=confidence,
        ),
        event_count=len(residuals),
    )


def binned_bootstrap_resolution_bias(
    x: ArrayLike,
    residuals: ArrayLike,
    edges: ArrayLike,
    *,
    resolution_quantiles: tuple[float, float],
    confidence_quantiles: tuple[float, float],
    n_bootstrap: int,
    seed: int | None,
    minimum_events: int,
) -> BinnedResolutionBiasEstimate:
    """Calculate binned resolution and bias with joint bootstrap resampling."""
    x_values = np.asarray(x, dtype=float)
    residual_values = np.asarray(residuals, dtype=float)
    edges = np.asarray(edges, dtype=float)

    if x_values.ndim != 1 or residual_values.ndim != 1:
        raise ValueError("x and residuals must be one-dimensional.")
    validate_same_length(x_values, residual_values, names=("x", "residuals"))
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("edges must be one-dimensional with at least two values.")
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("edges must be finite and strictly increasing.")
    if minimum_events < 1:
        raise ValueError("minimum_events must be at least 1.")

    resolution_lower, resolution_upper = resolution_quantiles
    confidence_lower, confidence_upper = confidence_quantiles
    _validate_quantiles(resolution_lower, resolution_upper, name="resolution")
    _validate_quantiles(confidence_lower, confidence_upper, name="confidence")
    _validate_bootstrap_count(n_bootstrap)

    centers = bin_centers(edges)
    bin_count = len(centers)
    counts = np.zeros(bin_count, dtype=np.int64)
    resolution_estimate = np.full(bin_count, np.nan)
    resolution_lower_bound = np.full(bin_count, np.nan)
    resolution_upper_bound = np.full(bin_count, np.nan)
    bias_estimate = np.full(bin_count, np.nan)
    bias_lower_bound = np.full(bin_count, np.nan)
    bias_upper_bound = np.full(bin_count, np.nan)

    finite = np.isfinite(x_values) & np.isfinite(residual_values)
    valid_x = x_values[finite]
    valid_residuals = residual_values[finite]
    indices = np.digitize(valid_x, edges) - 1
    indices[valid_x == edges[-1]] = bin_count - 1
    rng = np.random.default_rng(seed)

    for bin_index in range(bin_count):
        values = valid_residuals[indices == bin_index]
        counts[bin_index] = len(values)
        if counts[bin_index] < minimum_events:
            continue

        resolution_estimate[bin_index] = central_interval_resolution(
            values,
            lower_quantile=resolution_lower,
            upper_quantile=resolution_upper,
        )
        bias_estimate[bin_index] = np.mean(values)
        resampled = values[
            rng.integers(
                0,
                len(values),
                size=(n_bootstrap, len(values)),
            )
        ]
        quantiles = np.quantile(
            resampled,
            [resolution_lower, resolution_upper],
            axis=1,
        )
        resolution_samples = (quantiles[1] - quantiles[0]) / 2.0
        bias_samples = np.mean(resampled, axis=1)

        resolution_lower_bound[bin_index], resolution_upper_bound[bin_index] = (
            np.quantile(
                resolution_samples,
                [confidence_lower, confidence_upper],
            )
        )
        bias_lower_bound[bin_index], bias_upper_bound[bin_index] = np.quantile(
            bias_samples,
            [confidence_lower, confidence_upper],
        )

    return BinnedResolutionBiasEstimate(
        resolution=BinnedBootstrapEstimate(
            centers=centers,
            estimate=resolution_estimate,
            lower=resolution_lower_bound,
            upper=resolution_upper_bound,
            counts=counts.copy(),
        ),
        bias=BinnedBootstrapEstimate(
            centers=centers,
            estimate=bias_estimate,
            lower=bias_lower_bound,
            upper=bias_upper_bound,
            counts=counts,
        ),
    )


def binned_bootstrap_resolution(
    x: ArrayLike,
    values: ArrayLike,
    edges: ArrayLike,
    *,
    resolution_quantiles: tuple[float, float],
    confidence_quantiles: tuple[float, float],
    n_bootstrap: int,
    seed: int | None,
    minimum_events: int,
) -> BinnedBootstrapEstimate:
    """Calculate binned central-interval resolution with bootstrap intervals."""
    result = binned_bootstrap_resolution_bias(
        x,
        values,
        edges,
        resolution_quantiles=resolution_quantiles,
        confidence_quantiles=confidence_quantiles,
        n_bootstrap=n_bootstrap,
        seed=seed,
        minimum_events=minimum_events,
    )
    return result.resolution


def _prepare_bootstrap_values(
    values: ArrayLike,
    *,
    minimum_events: int,
    name: str = "values",
) -> NDArray[np.float64]:
    if not isinstance(minimum_events, (int, np.integer)) or minimum_events < 1:
        raise ValueError("minimum_events must be a positive integer.")

    values = _finite_vector(values, name=name)

    if len(values) < minimum_events:
        raise ValueError(
            f"{name} has {len(values)} finite events; "
            f"at least {minimum_events} are required."
        )

    return values


def _finite_vector(
    values: ArrayLike,
    *,
    name: str = "values",
) -> NDArray[np.float64]:
    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError(f"{name} must contain at least one finite value.")

    return values


def _validate_quantiles(
    lower: float,
    upper: float,
    *,
    name: str,
) -> None:
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(f"{name} quantiles must satisfy 0 <= lower < upper <= 1.")


def _validate_bootstrap_count(n_bootstrap: int) -> None:
    if (
        not isinstance(n_bootstrap, (int, np.integer))
        or isinstance(n_bootstrap, bool)
        or n_bootstrap < 1
    ):
        raise ValueError("n_bootstrap must be a positive integer.")


def _bootstrap_estimate(
    estimate: float,
    samples: NDArray[np.float64],
    *,
    confidence_quantiles: tuple[float, float],
) -> BootstrapEstimate:
    lower, upper = np.quantile(samples, confidence_quantiles)

    return BootstrapEstimate(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
    )


def _finite_values(
    values: ArrayLike,
) -> NDArray[np.float64]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError("values must contain at least one finite value.")

    return values


def binned_bias(
    x: ArrayLike,
    residuals: ArrayLike,
    edges: ArrayLike,
    *,
    minimum_events: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """

    Calculate the mean residual in each x bin.

    Parameters
    ----------
    x : ArrayLike
        The x-values to bin the residuals by.
    residuals : ArrayLike
        The residuals to calculate the bias from.
    edges : ArrayLike
        The bin edges to use for binning the x-values.
    minimum_events : int, optional
        The minimum number of events required in a bin to calculate the bias.
        Bins with fewer events will be assigned NaN. Default is 1.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]
        A tuple containing the bin centers, the mean residuals in each bin,
        and the number of events in each bin.
    """
    return _binned_statistic(
        x,
        residuals,
        edges,
        statistic="mean",
        minimum_events=minimum_events,
    )


def binned_absolute_quantile(
    x: ArrayLike,
    residuals: ArrayLike,
    edges: ArrayLike,
    *,
    quantile_level: float = 0.68,
    minimum_events: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """Calculate an absolute-residual quantile in each x bin."""
    if not 0.0 <= quantile_level <= 1.0:
        raise ValueError("quantile_level must be between 0 and 1.")

    return _binned_statistic(
        x,
        residuals,
        edges,
        statistic="absolute_quantile",
        quantile_level=quantile_level,
        minimum_events=minimum_events,
    )


def _binned_statistic(
    x: ArrayLike,
    values: ArrayLike,
    edges: ArrayLike,
    *,
    statistic: str,
    quantile_level: float = 0.68,
    minimum_events: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    x = as_scalar_array(x, name="x").astype(float)
    values = as_scalar_array(values, name="values").astype(float)
    edges = as_scalar_array(edges, name="edges").astype(float)

    validate_same_length(
        x,
        values,
        names=("x", "values"),
    )

    if minimum_events < 1:
        raise ValueError("minimum_events must be at least 1.")

    centers = bin_centers(edges)
    results = np.full(len(centers), np.nan, dtype=float)
    counts = np.zeros(len(centers), dtype=np.int64)

    finite_mask = np.isfinite(x) & np.isfinite(values)
    valid_x = x[finite_mask]
    valid_values = values[finite_mask]

    indices = np.digitize(valid_x, edges) - 1
    indices[valid_x == edges[-1]] = len(centers) - 1

    for index in range(len(centers)):
        selected = valid_values[indices == index]
        counts[index] = len(selected)

        if counts[index] < minimum_events:
            continue

        if statistic == "mean":
            results[index] = np.mean(selected)
        elif statistic == "absolute_quantile":
            results[index] = np.quantile(
                np.abs(selected),
                quantile_level,
            )
        else:
            raise ValueError(f"Unknown statistic: {statistic}")

    return centers, results, counts


def pearson_correlation(
    x: ArrayLike,
    y: ArrayLike,
) -> float:
    """

    Calculate the Pearson correlation coefficient.

    Parameters
    ----------
    x : ArrayLike
        The first set of values.
    y : ArrayLike
        The second set of values.

    Returns
    -------
    float
        The Pearson correlation coefficient between x and y.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape:
        raise ValueError(
            f"x and y must have the same shape, got {x.shape} and {y.shape}."
        )

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite].ravel()
    y = y[finite].ravel()

    if x.size < 2:
        raise ValueError("At least two finite pairs are required.")

    if np.all(x == x[0]) or np.all(y == y[0]):
        raise ValueError("Pearson correlation is undefined for constant values.")

    return float(np.corrcoef(x, y)[0, 1])


def standard_error(
    values: ArrayLike,
    *,
    axis: int | None = None,
    ddof: int = 1,
) -> float | NDArray[np.float64]:
    """

    Calculate the standard error of the mean.

    Parameters
    ----------
    values : ArrayLike
        The values for which to calculate the standard error.
    axis : int | None, optional
        The axis along which to calculate the standard error.
        If None, the standard error is calculated over the entire array.
    ddof : int, optional
        The degrees of freedom to use in the calculation. Default is 1.

    Returns
    -------
    float | NDArray[np.float64]
        The standard error of the mean.
    """
    values = np.asarray(
        values,
        dtype=float,
    )

    if values.size == 0:
        raise ValueError("At least one value is required.")

    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite values.")

    sample_size = values.size if axis is None else values.shape[axis]

    if sample_size <= ddof:
        raise ValueError("The number of values must be greater than ddof.")

    return np.std(
        values,
        axis=axis,
        ddof=ddof,
    ) / np.sqrt(sample_size)
