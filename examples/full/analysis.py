"""Compare aligned ML reconstruction results with fiTQun.

Edit the input and analysis settings below, then run:

    uv run python examples/full/analysis.py
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

from analysis_tools.data import as_scalar_array
from analysis_tools.io import PredictionData, load_hdf5, load_prediction_data
from analysis_tools.metrics import (
    BootstrapEstimate,
    ResolutionBiasEstimate,
    binned_bootstrap_resolution_bias,
    binned_classification_counts,
    bootstrap_resolution,
    bootstrap_resolution_bias,
    classification_efficiency,
    classification_purity,
    confusion_matrix,
    make_bin_edges,
    predicted_labels,
    wilson_interval,
)
from analysis_tools.plotting.classification import plot_confusion_matrix
from analysis_tools.quantities import (
    calculate_direction_quantities as calculate_direction_analysis_quantities,
)
from analysis_tools.quantities import (
    calculate_energy_quantities,
)
from analysis_tools.quantities import (
    calculate_vertex_quantities as calculate_vertex_analysis_quantities,
)
from analysis_tools.splitting import fully_contained_cut
from analysis_tools.transforms.geometry import (
    compute_towall,
    compute_wall,
    normalize_vectors,
)

logger = logging.getLogger(__name__)


class MLData:
    """Machine-learning output and its aligned source-event data."""

    def __init__(
        self,
        name: str,
        targets_path: str | Path,
        predictions_path: str | Path,
        indices_path: str | Path,
        data_path: str | Path,
    ) -> None:
        self.name = name
        self.targets_path = Path(targets_path)
        self.predictions_path = Path(predictions_path)
        self.indices_path = Path(indices_path)
        self.data_path = Path(data_path)
        self.result: PredictionData | None = None
        self.event_data: dict[str, NDArray] = {}
        self.quantities: dict[str, NDArray] = {}

    def load(self) -> None:
        """Load predictions, targets, and source-event indices."""
        self.result = load_prediction_data(
            predictions_path=self.predictions_path,
            targets_path=self.targets_path,
            indices_path=self.indices_path,
        )

    def load_event_data(self, keys: list[str] | tuple[str, ...]) -> None:
        """Load selected event-level HDF5 arrays in prediction-row order."""
        indices = self._get_indices()
        if len(indices) == 0:
            raise ValueError(f"{self.name} contains no events.")

        order = np.argsort(indices)
        sorted_indices = indices[order]
        inverse_order = np.empty_like(order)
        inverse_order[order] = np.arange(len(order))

        with h5py.File(self.data_path, "r") as h5_file:
            for key in keys:
                if key in self.event_data:
                    continue
                if key not in h5_file:
                    raise KeyError(
                        f"Dataset '{key}' was not found in {self.data_path}."
                    )

                dataset = h5_file[key]
                if dataset.ndim == 0:
                    raise ValueError(
                        f"Dataset '{key}' does not have an event dimension."
                    )

                maximum_index = int(sorted_indices[-1])
                if maximum_index >= len(dataset):
                    raise IndexError(
                        f"Index {maximum_index} is outside dataset "
                        f"'{key}' with {len(dataset)} events."
                    )

                sorted_values = dataset[sorted_indices]
                self.event_data[key] = np.asarray(sorted_values[inverse_order])

    def get_event_data(self, key: str) -> NDArray:
        """Return one loaded event-level array."""
        if key not in self.event_data:
            raise KeyError(f"Event data '{key}' has not been loaded for {self.name}.")
        return self.event_data[key]

    def set_quantity(self, name: str, values: NDArray) -> None:
        """Store an event-level derived quantity."""
        values = np.asarray(values)
        if values.ndim == 0:
            raise ValueError(f"Quantity '{name}' must have an event dimension.")
        if len(values) != self.event_count:
            raise ValueError(
                f"Quantity '{name}' has {len(values)} events, "
                f"but {self.name} has {self.event_count}."
            )
        self.quantities[name] = values

    def get_quantity(self, name: str) -> NDArray:
        """Return one previously calculated quantity."""
        if name not in self.quantities:
            raise KeyError(
                f"Quantity '{name}' has not been calculated for {self.name}."
            )
        return self.quantities[name]

    def clear_event_data(self) -> None:
        """Release loaded source-event arrays."""
        self.event_data.clear()

    def clear_quantities(self) -> None:
        """Release calculated quantities."""
        self.quantities.clear()

    @property
    def event_count(self) -> int:
        """Return the number of ML output events."""
        self._require_loaded()
        return self.result.event_count

    @property
    def predictions(self) -> NDArray:
        """Return loaded predictions."""
        self._require_loaded()
        return self.result.predictions

    @property
    def targets(self) -> NDArray:
        """Return loaded targets."""
        self._require_loaded()
        return self.result.targets

    @property
    def indices(self) -> NDArray[np.int64]:
        """Return source-event indices."""
        return self._get_indices()

    def _require_loaded(self) -> None:
        """Check that the ML result has been loaded."""
        if self.result is None:
            raise RuntimeError(f"{self.name} has not been loaded. Call load() first.")

    def _get_indices(self) -> NDArray[np.int64]:
        """Return loaded source-event indices."""
        self._require_loaded()
        if self.result.indices is None:
            raise RuntimeError(f"{self.name} does not have source-event indices.")
        return self.result.indices


class FitQunData:
    """Selected arrays from one fiTQun HDF5 file."""

    def __init__(self, name: str, data_path: str | Path) -> None:
        self.name = name
        self.data_path = Path(data_path)
        self.result: dict[str, np.ndarray] | None = None

    def load(self, keys: list[str] | tuple[str, ...]) -> None:
        """Load the selected HDF5 datasets."""
        self.result = load_hdf5(self.data_path, keys=keys)


@dataclass(frozen=True)
class DetectorConfig:
    radius_cm: float = 1690.0
    half_height_cm: float = 1810.0


def calculate_vertex_residual_quantities(
    predictions: ArrayLike,
    targets: ArrayLike,
) -> dict[str, NDArray[np.float64]]:
    """Calculate signed x, y, z, and r residuals plus 3D error."""
    quantities = calculate_vertex_analysis_quantities(predictions, targets)
    return {
        "x": quantities.residual_x,
        "y": quantities.residual_y,
        "z": quantities.residual_z,
        "r": quantities.residual_r,
        "error_3d": quantities.errors_3d,
    }


def inverse_minmax_normalize(
    values: ArrayLike,
    *,
    minimum: ArrayLike,
    maximum: ArrayLike,
) -> NDArray[np.float64]:
    """Convert values normalized to [0, 1] back to the original range."""
    values = np.asarray(values, dtype=float)
    minimum = np.asarray(minimum, dtype=float)
    maximum = np.asarray(maximum, dtype=float)

    if np.any(maximum <= minimum):
        raise ValueError("maximum must be greater than minimum.")
    try:
        return values * (maximum - minimum) + minimum
    except ValueError as error:
        raise ValueError(
            "values, minimum, and maximum have incompatible shapes: "
            f"values={values.shape}, minimum={minimum.shape}, "
            f"maximum={maximum.shape}."
        ) from error


def vertex_normalization_range(
    config: DetectorConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return minimum and maximum vertex coordinates in cm."""
    minimum = np.array(
        [-config.radius_cm, -config.radius_cm, -config.half_height_cm],
        dtype=float,
    )
    maximum = np.array(
        [config.radius_cm, config.radius_cm, config.half_height_cm],
        dtype=float,
    )
    return minimum, maximum


def plot_truth_vs_prediction(
    targets: ArrayLike,
    predictions: ArrayLike,
    *,
    ax: Axes | None = None,
    x_label: str | None = "Truth",
    y_label: str | None = "Prediction",
    title: str | None = None,
    label: str | None = None,
    color: str | None = "tab:blue",
    alpha: float = 0.18,
    marker_size: float = 5.0,
    reference_line: bool = True,
    equal_aspect: bool = True,
    **scatter_kwargs,
) -> tuple[Figure, Axes]:
    """Plot predicted values against their targets."""
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if targets.ndim != 1:
        raise ValueError("targets must be one-dimensional.")
    if predictions.ndim != 1:
        raise ValueError("predictions must be one-dimensional.")
    if len(targets) != len(predictions):
        raise ValueError(
            "targets and predictions must have the same length: "
            f"{len(targets)} != {len(predictions)}."
        )

    valid_mask = np.isfinite(targets) & np.isfinite(predictions)
    targets = targets[valid_mask]
    predictions = predictions[valid_mask]
    if len(targets) == 0:
        raise ValueError("No finite target-prediction pairs remain.")

    if ax is None:
        figure, ax = plt.subplots()
    else:
        figure = ax.figure

    ax.scatter(
        targets,
        predictions,
        label=label,
        color=color,
        alpha=alpha,
        s=marker_size,
        **scatter_kwargs,
    )

    if reference_line:
        minimum = float(min(np.min(targets), np.min(predictions)))
        maximum = float(max(np.max(targets), np.max(predictions)))
        if maximum <= minimum:
            padding = 1.0 if minimum == 0.0 else 0.05 * abs(minimum)
            minimum -= padding
            maximum += padding
        ax.plot(
            [minimum, maximum],
            [minimum, maximum],
            color="black",
            linestyle="--",
            linewidth=1.0,
        )
        ax.set_xlim(minimum, maximum)
        ax.set_ylim(minimum, maximum)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title is not None:
        ax.set_title(title)
    if label is not None:
        ax.legend()
    if equal_aspect:
        ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    return figure, ax


def plot_vertex_truth_vs_prediction(
    targets: ArrayLike,
    predictions: ArrayLike,
    *,
    name: str,
    color: str = "tab:blue",
) -> Figure:
    """Plot x, y, z, and r truth versus prediction."""
    quantities = calculate_vertex_analysis_quantities(predictions, targets)
    figure, axes = plt.subplots(1, 4, figsize=(18.0, 4.5))
    for axis, target, prediction, label in zip(
        axes,
        (
            quantities.targets[:, 0],
            quantities.targets[:, 1],
            quantities.targets[:, 2],
            quantities.target_r,
        ),
        (
            quantities.predictions[:, 0],
            quantities.predictions[:, 1],
            quantities.predictions[:, 2],
            quantities.prediction_r,
        ),
        ("x", "y", "z", "r"),
        strict=True,
    ):
        plot_truth_vs_prediction(
            target,
            prediction,
            ax=axis,
            x_label=f"True {label} [cm]",
            y_label=f"Predicted {label} [cm]",
            title=label,
            color=color,
            marker_size=2.0,
        )

    figure.suptitle(name)
    figure.tight_layout()
    return figure


def _log_vertex_statistics(
    name: str,
    residual_estimates: dict[str, ResolutionBiasEstimate],
    error_estimate: BootstrapEstimate,
) -> None:
    """Log point estimates and bootstrap 68% confidence intervals."""
    logger.info("%s vertex statistics [cm]", name)
    for label, estimate in residual_estimates.items():
        logger.info(
            "  %s: resolution=%.6g [%.6g, %.6g], bias=%.6g [%.6g, %.6g]",
            label,
            estimate.resolution.estimate,
            estimate.resolution.lower,
            estimate.resolution.upper,
            estimate.bias.estimate,
            estimate.bias.lower,
            estimate.bias.upper,
        )
    logger.info(
        "  3D error: resolution=%.6g [%.6g, %.6g]",
        error_estimate.estimate,
        error_estimate.lower,
        error_estimate.upper,
    )


def calculate_direction_residuals(
    predictions: ArrayLike,
    targets: ArrayLike,
) -> tuple[dict[str, NDArray], dict[str, NDArray], dict[str, NDArray]]:
    """Calculate angular residuals and opening angle in radians."""
    quantities = calculate_direction_analysis_quantities(
        predictions,
        targets,
        degrees=False,
    )
    predicted_unit = normalize_vectors(quantities.predictions)
    target_unit = normalize_vectors(quantities.targets)
    predicted = {
        "dx": predicted_unit[:, 0],
        "dy": predicted_unit[:, 1],
        "dz": predicted_unit[:, 2],
        "theta": quantities.prediction_angles[:, 0],
        "phi": quantities.prediction_angles[:, 1],
    }
    truth = {
        "dx": target_unit[:, 0],
        "dy": target_unit[:, 1],
        "dz": target_unit[:, 2],
        "theta": quantities.target_angles[:, 0],
        "phi": quantities.target_angles[:, 1],
    }
    residuals = {
        "theta": quantities.theta_residuals,
        "phi": quantities.phi_residuals,
        "opening_angle": quantities.opening_angles,
    }
    return truth, predicted, residuals


def make_common_bin_edges(
    values_by_method: list[ArrayLike],
    *,
    width: float,
) -> NDArray[np.float64]:
    """Build aligned, width-sized bin edges spanning all finite method values."""
    if width <= 0.0:
        raise ValueError("bin width must be positive.")
    finite_arrays = [
        np.asarray(values, dtype=float).ravel() for values in values_by_method
    ]
    finite_arrays = [values[np.isfinite(values)] for values in finite_arrays]
    finite_arrays = [values for values in finite_arrays if values.size]
    if not finite_arrays:
        raise ValueError("No finite values are available to construct bin edges.")
    values = np.concatenate(finite_arrays)
    minimum = np.floor(np.min(values) / width) * width
    maximum = np.ceil(np.max(values) / width) * width
    if maximum <= minimum:
        maximum = minimum + width
    return make_bin_edges(minimum, maximum, width)


def _plot_event_count_bars(
    axis: Axes,
    centers: NDArray,
    counts_by_method: dict[str, NDArray],
    *,
    bin_width: float,
) -> None:
    """Draw grouped, translucent event-count bars below a profile."""
    method_count = len(counts_by_method)
    if method_count == 0:
        return
    bar_width = bin_width * 0.8 / method_count
    for index, (name, counts) in enumerate(counts_by_method.items()):
        offset = (index - (method_count - 1) / 2) * bar_width
        axis.bar(
            centers + offset,
            counts,
            width=bar_width,
            color=METHOD_COLORS.get(name, f"C{index}"),
            alpha=EVENT_COUNT_ALPHA,
            label=f"{name} (N={int(np.sum(counts)):,})",
            linewidth=0.4,
        )
    axis.set_ylabel("Events / bin")
    axis.grid(alpha=0.25, axis="y")
    axis.legend(fontsize=8)


def apply_event_selections(
    event_variables: dict[str, NDArray],
) -> NDArray[np.bool_]:
    """Build a common event mask from configured numeric selection rules."""
    if not event_variables:
        raise ValueError("Event variables are required to apply selections.")
    event_count = len(next(iter(event_variables.values())))
    mask = np.ones(event_count, dtype=bool)
    for name, rule in EVENT_SELECTIONS.items():
        if name not in event_variables:
            raise KeyError(f"Selection variable '{name}' is not available.")
        values = np.asarray(event_variables[name])
        if values.ndim > 1 and "component" in rule:
            component = rule["component"]
            if not isinstance(component, int) or not 0 <= component < values.shape[1]:
                raise ValueError(
                    f"Selection component for '{name}' is outside its dimensions."
                )
            values = values[:, component]
        if values.ndim != 1 or len(values) != event_count:
            raise ValueError(
                f"Selection variable '{name}' must be one-dimensional and aligned."
            )
        values = values.astype(float)
        mask &= np.isfinite(values)
        if "minimum" in rule:
            mask &= values >= rule["minimum"]
        if "maximum" in rule:
            mask &= values <= rule["maximum"]
        if "equals" in rule:
            mask &= values == rule["equals"]
        if "in" in rule:
            mask &= np.isin(values, rule["in"])
    if USE_FULLY_CONTAINED_SELECTION:
        required = ("positions", "directions", "true_energy", "label")
        missing = [key for key in required if key not in event_variables]
        if missing:
            raise KeyError(
                "Fully-contained selection requires event variables: "
                f"{', '.join(missing)}."
            )
        mask &= fully_contained_cut(
            event_variables["positions"],
            event_variables["directions"],
            event_variables["true_energy"],
            event_variables["label"],
            detector_radius=DETECTOR_CONFIG.radius_cm,
            detector_half_height=DETECTOR_CONFIG.half_height_cm,
            axis=DETECTOR_AXIS,
            range_scale=FULLY_CONTAINED_RANGE_SCALE,
            threshold_energy=FULLY_CONTAINED_THRESHOLD_ENERGY_MEV,
        )
    return mask


def _selection_keys() -> tuple[str, ...]:
    derived_variables = {
        *EVENT_VARIABLE_ALIASES,
        "wall",
        "towall",
        "source_index",
    }
    keys = [key for key in EVENT_SELECTIONS if key not in derived_variables]
    if USE_FULLY_CONTAINED_SELECTION:
        keys.append(EVENT_VARIABLE_ALIASES["label"])
    return tuple(dict.fromkeys(keys))


def _ml_event_variables(
    ml_data: MLData,
    *,
    required_keys: tuple[str, ...],
) -> dict[str, NDArray]:
    selected_alias_keys = tuple(
        EVENT_VARIABLE_ALIASES[alias]
        for alias in EVENT_SELECTIONS
        if alias in EVENT_VARIABLE_ALIASES
    )
    if USE_FULLY_CONTAINED_SELECTION:
        selected_alias_keys = (
            *selected_alias_keys,
            EVENT_VARIABLE_ALIASES["label"],
        )
    source_required_keys = tuple(
        EVENT_VARIABLE_ALIASES.get(key, key) for key in required_keys
    )
    keys = list(
        dict.fromkeys((*source_required_keys, *selected_alias_keys, *_selection_keys()))
    )
    ml_data.load_event_data(keys)
    variables = {
        alias: (
            as_scalar_array(
                ml_data.get_event_data(source_key),
                name=alias,
            ).astype(float)
            if alias in {"true_energy", "label", "nhit"}
            else np.asarray(ml_data.get_event_data(source_key))
        )
        for alias, source_key in EVENT_VARIABLE_ALIASES.items()
        if source_key in keys
    }
    if "positions" in variables:
        positions = variables["positions"]
        variables["wall"] = compute_wall(
            positions,
            radius=DETECTOR_CONFIG.radius_cm,
            half_height=DETECTOR_CONFIG.half_height_cm,
        )
    if "positions" in variables and "directions" in variables:
        variables["towall"] = compute_towall(
            variables["positions"],
            variables["directions"],
            radius=DETECTOR_CONFIG.radius_cm,
            half_height=DETECTOR_CONFIG.half_height_cm,
        )
    for key in keys:
        if key in ml_data.event_data:
            variables[key] = np.asarray(ml_data.get_event_data(key))
    variables["source_index"] = ml_data.indices
    return variables


def _fitqun_event_variables(
    fitqun_data: FitQunData,
    *,
    required_keys: tuple[str, ...],
) -> dict[str, NDArray]:
    if fitqun_data.result is None:
        raise RuntimeError(f"{fitqun_data.name} has not been loaded.")
    variables = {
        alias: (
            as_scalar_array(fitqun_data.result[key], name=alias).astype(float)
            if alias in {"true_energy", "label", "nhit"}
            else np.asarray(fitqun_data.result[key])
        )
        for alias, key in FITQUN_EVENT_VARIABLE_KEYS.items()
        if key in fitqun_data.result and alias in required_keys
    }
    if "positions" in variables:
        variables["wall"] = compute_wall(
            variables["positions"],
            radius=DETECTOR_CONFIG.radius_cm,
            half_height=DETECTOR_CONFIG.half_height_cm,
        )
    if "positions" in variables and "directions" in variables:
        variables["towall"] = compute_towall(
            variables["positions"],
            variables["directions"],
            radius=DETECTOR_CONFIG.radius_cm,
            half_height=DETECTOR_CONFIG.half_height_cm,
        )
    for alias, key in FITQUN_EVENT_VARIABLE_KEYS.items():
        if key in fitqun_data.result:
            variables[alias] = (
                as_scalar_array(fitqun_data.result[key], name=alias).astype(float)
                if alias in {"true_energy", "label", "nhit"}
                else np.asarray(fitqun_data.result[key])
            )
    for key in EVENT_SELECTIONS:
        if key in fitqun_data.result and key not in variables:
            variables[key] = np.asarray(fitqun_data.result[key])
    variables["source_index"] = np.arange(
        len(fitqun_data.result[FITQUN_TRUTH_POSITIONS_KEY]),
        dtype=np.int64,
    )
    return variables


def _fitqun_loaded_keys() -> tuple[str, ...]:
    keys = {
        FITQUN_EVENT_VARIABLE_KEYS["positions"],
        FITQUN_EVENT_VARIABLE_KEYS["directions"],
        FITQUN_EVENT_VARIABLE_KEYS["true_energy"],
    }
    keys.update(FITQUN_RECONSTRUCTION_KEYS.get(ANALYSIS_TYPE, ()))
    if ANALYSIS_TYPE == "energy":
        truth_key = FITQUN_TRUTH_ENERGY_KEYS[ENERGY_QUANTITY]
        reco_key = FITQUN_RECO_ENERGY_KEYS[ENERGY_QUANTITY]
        if truth_key is not None:
            keys.add(truth_key)
        if reco_key is not None:
            keys.add(reco_key)
        if ENERGY_QUANTITY == "total_energy" and reco_key is None:
            keys.add(FITQUN_RECO_MOMENTUM_KEY)
    if ANALYSIS_TYPE == "classification":
        keys.add(FITQUN_TRUTH_LABELS_KEY)
        keys.update(FITQUN_CLASSIFICATION_KEYS.values())
    if USE_FULLY_CONTAINED_SELECTION:
        keys.add(FITQUN_EVENT_VARIABLE_KEYS["label"])
    keys.update(
        key
        for alias, key in FITQUN_EVENT_VARIABLE_KEYS.items()
        if alias in EVENT_SELECTIONS
    )
    keys.update(
        key
        for key in EVENT_SELECTIONS
        if key
        not in {
            *EVENT_VARIABLE_ALIASES,
            "wall",
            "towall",
            "source_index",
            *FITQUN_EVENT_VARIABLE_KEYS,
        }
    )
    return tuple(sorted(keys))


def _common_source_indices(
    ml_datasets: list[MLData],
    fitqun_data: FitQunData | None,
) -> NDArray[np.int64] | None:
    if not USE_COMMON_EVENT_SELECTION or not ml_datasets or fitqun_data is None:
        return None
    if fitqun_data.result is None:
        raise RuntimeError(f"{fitqun_data.name} has not been loaded.")
    common = np.arange(len(fitqun_data.result[FITQUN_TRUTH_POSITIONS_KEY]))
    for ml_data in ml_datasets:
        common = np.intersect1d(common, ml_data.indices, assume_unique=True)
    if common.size == 0:
        raise ValueError("No common source-event indices are available.")
    return common


def _shared_selection_for_methods(
    event_variables: dict[str, dict[str, NDArray]],
) -> dict[str, NDArray[np.bool_]]:
    masks = {
        name: apply_event_selections(variables)
        for name, variables in event_variables.items()
    }
    for name, mask in masks.items():
        logger.info(
            "%s event selection: %d/%d events retained.",
            name,
            np.count_nonzero(mask),
            len(mask),
        )
    return masks


def _save_figure(figure: Figure, filename: str) -> None:
    output_path = OUTPUT_DIRECTORY / filename
    figure.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    logger.info("Saved figure: %s", output_path)
    if not SHOW_FIGURES:
        plt.close(figure)


def save_binned_profile_results(
    results: dict[str, dict[str, dict[str, object]]],
    filename: str,
    *,
    bias_quantities: tuple[str, ...] | None = None,
) -> None:
    """Persist plotted binned estimates, confidence bounds, and event counts."""
    arrays: dict[str, NDArray] = {}
    for independent, methods in results.items():
        for method, quantities in methods.items():
            for quantity, estimate in quantities.items():
                for statistic in ("resolution", "bias"):
                    if (
                        statistic == "bias"
                        and bias_quantities is not None
                        and quantity not in bias_quantities
                    ):
                        continue
                    binned = getattr(estimate, statistic)
                    prefix = f"{independent}/{method}/{quantity}/{statistic}"
                    arrays[f"{prefix}/centers"] = binned.centers
                    arrays[f"{prefix}/estimate"] = binned.estimate
                    arrays[f"{prefix}/lower"] = binned.lower
                    arrays[f"{prefix}/upper"] = binned.upper
                    arrays[f"{prefix}/counts"] = binned.counts
    output_path = OUTPUT_DIRECTORY / filename
    np.savez_compressed(output_path, **arrays)
    logger.info("Saved profile data: %s", output_path)


def plot_vertex_distributions(
    method_quantities: dict[str, dict[str, NDArray]],
) -> Figure:
    """Overlay all methods with shared histogram edges for each quantity."""
    figure, axes = plt.subplots(2, 3, figsize=(18.0, 10.0))
    panels = (
        ("x", "x residual"),
        ("y", "y residual"),
        ("z", "z residual"),
        ("r", "r residual"),
        ("error_3d", "3D vertex error"),
    )

    for axis, (key, title) in zip(axes.flat[: len(panels)], panels, strict=True):
        finite_values = {
            name: np.asarray(quantities[key], dtype=float)
            for name, quantities in method_quantities.items()
        }
        finite_values = {
            name: values[np.isfinite(values)] for name, values in finite_values.items()
        }
        all_values = [values for values in finite_values.values() if values.size]
        if not all_values:
            raise ValueError(f"No finite values are available for {title}.")
        edges = np.histogram_bin_edges(
            np.concatenate(all_values),
            bins=HISTOGRAM_BINS,
        )

        for index, (name, values) in enumerate(finite_values.items()):
            axis.hist(
                values,
                bins=edges,
                label=name,
                color=METHOD_COLORS.get(name, f"C{index}"),
                histtype=HISTOGRAM_TYPE,
                density=HISTOGRAM_DENSITY,
                linewidth=HISTOGRAM_LINEWIDTH,
                alpha=PROFILE_ALPHA,
            )

        if key != "error_3d":
            axis.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        axis.set_xlabel(f"{title} [cm]")
        axis.set_ylabel("Density" if HISTOGRAM_DENSITY else "Events")
        axis.set_title(title)
        axis.grid(alpha=0.3)
        axis.legend()

    axes.flat[5].set_visible(False)
    figure.suptitle("Vertex residual and error distributions")
    figure.tight_layout()
    return figure


def plot_value_distributions(
    method_quantities: dict[str, dict[str, NDArray]],
    panels: tuple[tuple[str, str, str], ...],
    *,
    title: str,
    filename: str,
) -> None:
    """Plot overlaid distributions with common edges for each quantity."""
    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(6.0 * columns, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for axis, (key, label, unit) in zip(axes, panels, strict=True):
        finite_values = {
            name: np.asarray(values[key], dtype=float)
            for name, values in method_quantities.items()
        }
        finite_values = {
            name: values[np.isfinite(values)] for name, values in finite_values.items()
        }
        combined = [values for values in finite_values.values() if values.size]
        if not combined:
            raise ValueError(f"No finite values are available for {label}.")
        edges = np.histogram_bin_edges(
            np.concatenate(combined),
            bins=HISTOGRAM_BINS,
        )
        for index, (name, values) in enumerate(finite_values.items()):
            axis.hist(
                values,
                bins=edges,
                label=name,
                color=METHOD_COLORS.get(name, f"C{index}"),
                histtype=HISTOGRAM_TYPE,
                density=HISTOGRAM_DENSITY,
                linewidth=HISTOGRAM_LINEWIDTH,
                alpha=PROFILE_ALPHA,
            )
        axis.set_xlabel(f"{label} [{unit}]")
        axis.set_ylabel("Density" if HISTOGRAM_DENSITY else "Events")
        axis.grid(alpha=0.3)
        axis.legend()

    for axis in axes[len(panels) :]:
        axis.set_visible(False)
    figure.suptitle(title)
    figure.tight_layout()
    _save_figure(figure, filename)


def plot_bootstrap_profiles(
    method_data: dict[str, dict[str, dict[str, NDArray]]],
    *,
    independent_variables: tuple[tuple[str, str, float], ...],
    dependent_variables: tuple[tuple[str, str], ...],
    bias_dependent_variables: tuple[tuple[str, str], ...] | None = None,
    filename_prefix: str,
) -> dict[str, dict[str, dict[str, object]]]:
    """Plot binned resolution and bias with asymmetric bootstrap intervals."""
    results: dict[str, dict[str, dict[str, object]]] = {}
    for independent_key, independent_label, bin_width in independent_variables:
        edges = make_common_bin_edges(
            [data["event_variables"][independent_key] for data in method_data.values()],
            width=bin_width,
        )
        all_quantities = tuple(
            dict.fromkeys(
                quantity
                for quantity, _ in (
                    *dependent_variables,
                    *(bias_dependent_variables or ()),
                )
            )
        )
        results[independent_key] = {}
        for name, data in method_data.items():
            results[independent_key][name] = {
                quantity: binned_bootstrap_resolution_bias(
                    data["event_variables"][independent_key],
                    data["quantities"][quantity],
                    edges,
                    resolution_quantiles=RESOLUTION_QUANTILES,
                    confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
                    n_bootstrap=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                    minimum_events=DEPENDENCE_MINIMUM_EVENTS,
                )
                for quantity in all_quantities
            }
        for statistic in ("resolution", "bias"):
            plotted_variables = (
                dependent_variables
                if statistic == "resolution" or bias_dependent_variables is None
                else bias_dependent_variables
            )
            figure, axes = plt.subplots(
                2,
                len(plotted_variables),
                figsize=(6.0 * len(plotted_variables), 6.2),
                squeeze=False,
                sharex="col",
                gridspec_kw={"height_ratios": (3, 1)},
            )
            for column, (quantity, quantity_label) in enumerate(
                plotted_variables,
            ):
                axis = axes[0, column]
                count_axis = axes[1, column]
                counts_by_method: dict[str, NDArray] = {}
                centers = None
                for index, name in enumerate(method_data):
                    estimate = results[independent_key][name][quantity]
                    binned = (
                        estimate.resolution
                        if statistic == "resolution"
                        else estimate.bias
                    )
                    centers = binned.centers
                    counts_by_method[name] = binned.counts
                    valid = (binned.counts >= DEPENDENCE_MINIMUM_EVENTS) & np.isfinite(
                        binned.estimate
                    )
                    if not np.any(valid):
                        continue
                    color = METHOD_COLORS.get(name, f"C{index}")
                    axis.vlines(
                        binned.centers[valid],
                        binned.lower[valid],
                        binned.upper[valid],
                        color=color,
                        alpha=PROFILE_ALPHA,
                    )
                    axis.plot(
                        binned.centers[valid],
                        binned.estimate[valid],
                        label=(
                            f"{name} (median={np.median(binned.estimate[valid]):.3g})"
                        ),
                        color=color,
                        marker="o",
                        linestyle="-",
                        alpha=PROFILE_ALPHA,
                    )
                axis.set_xlabel(independent_label)
                axis.set_ylabel(quantity_label)
                axis.set_title(quantity_label)
                axis.grid(alpha=0.3)
                if axis.get_legend_handles_labels()[0]:
                    axis.legend(fontsize=8)
                if centers is not None:
                    _plot_event_count_bars(
                        count_axis,
                        centers,
                        counts_by_method,
                        bin_width=bin_width,
                    )
                    count_axis.set_xlabel(independent_label)
            figure.suptitle(f"Vertex/Regression {statistic} vs {independent_label}")
            figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
            _save_figure(
                figure,
                f"{filename_prefix}_{statistic}_vs_{independent_key}.png",
            )
    return results


def _physical_energy_values(values: ArrayLike) -> NDArray[np.float64]:
    values = as_scalar_array(values, name="energy values").astype(float)
    if not ENERGY_OUTPUT_NORMALIZED:
        return values
    normalization_range = ENERGY_NORMALIZATION_RANGES[ENERGY_QUANTITY]
    if normalization_range is None:
        raise ValueError(
            f"Set the normalization range for {ENERGY_QUANTITY} or disable "
            "ENERGY_OUTPUT_NORMALIZED."
        )
    low, high = normalization_range
    if high <= low:
        raise ValueError("Energy normalization maximum must exceed minimum.")
    return values * (high - low) + low


def _fitqun_energy_values(
    result: dict[str, np.ndarray],
    *,
    truth: bool,
) -> NDArray[np.float64]:
    key_map = FITQUN_TRUTH_ENERGY_KEYS if truth else FITQUN_RECO_ENERGY_KEYS
    key = key_map[ENERGY_QUANTITY]
    if key is not None:
        if key not in result:
            raise KeyError(f"fiTQun energy dataset '{key}' was not loaded.")
        return as_scalar_array(result[key], name=key).astype(float)

    if ENERGY_QUANTITY == "total_energy" and not truth:
        momentum_key = FITQUN_RECO_MOMENTUM_KEY
        if momentum_key not in result:
            raise KeyError(f"fiTQun momentum dataset '{momentum_key}' was not loaded.")
        if FITQUN_PARTICLE_MASS_MEV is None:
            raise ValueError(
                "Set FITQUN_PARTICLE_MASS_MEV for fiTQun momentum-to-energy "
                "conversion, or configure a direct total-energy dataset."
            )
        momentum = as_scalar_array(
            result[momentum_key],
            name=momentum_key,
        ).astype(float)
        return np.sqrt(momentum**2 + FITQUN_PARTICLE_MASS_MEV**2)

    raise ValueError(
        f"Configure a fiTQun {'truth' if truth else 'reconstructed'} dataset "
        f"key for {ENERGY_QUANTITY}."
    )


def _energy_residual_quantities(
    predictions: ArrayLike,
    targets: ArrayLike,
) -> dict[str, NDArray]:
    quantities = calculate_energy_quantities(predictions, targets)
    return {
        "absolute": quantities.residuals,
        "relative": quantities.relative_residuals,
    }


def _inverse_direction_normalization(values: ArrayLike) -> NDArray[np.float64]:
    vectors = np.asarray(values, dtype=float)
    if not DIRECTION_OUTPUT_NORMALIZED:
        return vectors
    return inverse_minmax_normalize(
        vectors,
        minimum=DIRECTION_MINIMUM,
        maximum=DIRECTION_MAXIMUM,
    )


def _plot_task_truth_vs_prediction(
    targets: ArrayLike,
    predictions: ArrayLike,
    *,
    name: str,
    label: str,
    unit: str,
) -> Figure:
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    plot_truth_vs_prediction(
        targets,
        predictions,
        ax=axis,
        x_label=f"True {label} [{unit}]",
        y_label=f"Predicted {label} [{unit}]",
        title=label,
        color=METHOD_COLORS.get(name, "tab:blue"),
        marker_size=2.0,
    )
    figure.suptitle(name)
    figure.tight_layout()
    return figure


def _plot_direction_truth_vs_prediction(
    truth: dict[str, NDArray],
    prediction: dict[str, NDArray],
    *,
    name: str,
) -> Figure:
    labels = ("dx", "dy", "dz", "theta", "phi")
    figure, axes = plt.subplots(1, len(labels), figsize=(22.0, 4.5))
    for axis, key in zip(axes, labels, strict=True):
        plot_truth_vs_prediction(
            truth[key],
            prediction[key],
            ax=axis,
            x_label=f"True {key} [rad]" if key in {"theta", "phi"} else f"True {key}",
            y_label=(
                f"Predicted {key} [rad]"
                if key in {"theta", "phi"}
                else f"Predicted {key}"
            ),
            title=key,
            color=METHOD_COLORS.get(name, "tab:blue"),
            marker_size=2.0,
        )
    figure.suptitle(name)
    figure.tight_layout()
    return figure


def _print_regression_summaries(
    methods: dict[str, dict[str, NDArray]],
    quantities: tuple[str, ...],
    *,
    bias_quantities: tuple[str, ...] | None = None,
) -> None:
    bias_quantities = quantities if bias_quantities is None else bias_quantities
    for name, method in methods.items():
        logger.info("%s regression statistics", name)
        for key in quantities:
            values = np.asarray(method[key], dtype=float)
            if key in bias_quantities:
                estimate = bootstrap_resolution_bias(
                    values,
                    resolution_quantiles=RESOLUTION_QUANTILES,
                    confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
                    n_bootstrap=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                    minimum_events=BOOTSTRAP_MINIMUM_EVENTS,
                )
                resolution = estimate.resolution
                bias = estimate.bias
            else:
                resolution = bootstrap_resolution(
                    values,
                    resolution_quantiles=RESOLUTION_QUANTILES,
                    confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
                    n_bootstrap=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                    minimum_events=BOOTSTRAP_MINIMUM_EVENTS,
                )
            message = (
                f"  {key}: resolution={resolution.estimate:.6g} "
                f"[{resolution.lower:.6g}, {resolution.upper:.6g}]"
            )
            if key in bias_quantities:
                message += (
                    f", bias={bias.estimate:.6g} [{bias.lower:.6g}, {bias.upper:.6g}]"
                )
            logger.info("%s", message)


def _decode_ml_predictions(scores: ArrayLike) -> NDArray[np.int64]:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim < 2:
        raise ValueError("ML classification scores must include a class axis.")
    axis = CLASS_SCORE_AXIS
    if not -scores.ndim <= axis < scores.ndim:
        raise ValueError("CLASS_SCORE_AXIS is outside the score-array dimensions.")
    scores = np.moveaxis(scores, axis, -1)
    if scores.ndim > 2 and all(size == 1 for size in scores.shape[1:-1]):
        scores = scores.reshape(scores.shape[0], scores.shape[-1])
    if scores.ndim != 2:
        raise ValueError(
            "After moving the class axis, ML scores must have shape (N, C)."
        )
    if not np.all(np.isfinite(scores)):
        raise ValueError("ML classification scores must contain only finite values.")
    predicted = predicted_labels(scores)
    if CLASS_LABELS is None:
        return predicted
    labels = np.asarray(CLASS_LABELS, dtype=np.int64)
    if len(labels) != scores.shape[1]:
        raise ValueError("CLASS_LABELS length must match the ML score class count.")
    return labels[predicted]


def _ml_score_labels(scores: ArrayLike) -> NDArray[np.int64]:
    scores = np.asarray(scores)
    if scores.ndim < 2:
        raise ValueError("ML classification scores must include a class axis.")
    axis = CLASS_SCORE_AXIS
    if not -scores.ndim <= axis < scores.ndim:
        raise ValueError("CLASS_SCORE_AXIS is outside the score-array dimensions.")
    class_count = np.moveaxis(scores, axis, -1).shape[-1]
    if CLASS_LABELS is None:
        return np.arange(class_count, dtype=np.int64)
    labels = np.asarray(CLASS_LABELS, dtype=np.int64)
    if len(labels) != class_count:
        raise ValueError("CLASS_LABELS length must match the ML score class count.")
    return labels


def _decode_class_targets(targets: ArrayLike) -> NDArray[np.int64]:
    targets = np.asarray(targets)
    if CLASS_TARGET_FORMAT == "one_hot":
        if targets.ndim != 2:
            raise ValueError("One-hot class targets must have shape (N, C).")
        indices = np.argmax(targets, axis=1)
        if CLASS_LABELS is None:
            return indices.astype(np.int64)
        labels = np.asarray(CLASS_LABELS, dtype=np.int64)
        if targets.shape[1] != len(labels):
            raise ValueError("CLASS_LABELS length must match target class count.")
        return labels[indices]
    if CLASS_TARGET_FORMAT != "labels":
        raise ValueError("CLASS_TARGET_FORMAT must be 'labels' or 'one_hot'.")
    targets = as_scalar_array(targets, name="targets")
    if not np.issubdtype(targets.dtype, np.number) or not np.all(np.isfinite(targets)):
        raise ValueError("Class labels must be a finite one-dimensional array.")
    integer_targets = targets.astype(np.int64)
    if not np.array_equal(targets, integer_targets):
        raise ValueError("Class labels must be integer-valued.")
    return integer_targets


def _ratio_with_wilson(
    successes: NDArray[np.int64],
    trials: NDArray[np.int64],
    valid: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ratio = np.full(len(trials), np.nan)
    lower_error = np.full(len(trials), np.nan)
    upper_error = np.full(len(trials), np.nan)
    valid = valid & (trials > 0)
    ratio[valid] = successes[valid] / trials[valid]
    if np.any(valid):
        lower, upper = wilson_interval(
            successes[valid],
            trials[valid],
            confidence_level=CLASSIFICATION_CONFIDENCE_LEVEL,
        )
        lower_error[valid] = np.maximum(ratio[valid] - np.asarray(lower), 0.0)
        upper_error[valid] = np.maximum(np.asarray(upper) - ratio[valid], 0.0)
    return lower_error, upper_error


def _mean_profile_label(values: NDArray, valid: NDArray[np.bool_]) -> str:
    if not np.any(valid):
        return "n/a"
    return f"{np.mean(values[valid]):.2f}"


def _plot_classification_dependencies(
    methods: dict[str, dict[str, NDArray]],
    class_labels: NDArray[np.int64],
) -> None:
    profile_arrays: dict[str, NDArray] = {}
    for independent_key, independent_label, bin_width in DEPENDENCE_VARIABLES:
        edges = make_common_bin_edges(
            [method["event_variables"][independent_key] for method in methods.values()],
            width=bin_width,
        )
        efficiency_figure, efficiency_axes = plt.subplots(
            2,
            len(class_labels),
            figsize=(6.0 * len(class_labels), 6.4),
            squeeze=False,
            sharex="col",
            gridspec_kw={"height_ratios": (3, 1)},
        )
        mispid_figure, mispid_axes = plt.subplots(
            2,
            len(class_labels),
            figsize=(6.0 * len(class_labels), 6.4),
            squeeze=False,
            sharex="col",
            gridspec_kw={"height_ratios": (3, 1)},
        )
        for class_index, class_label in enumerate(class_labels):
            efficiency_axis = efficiency_axes[0, class_index]
            efficiency_count_axis = efficiency_axes[1, class_index]
            mispid_axis = mispid_axes[0, class_index]
            mispid_count_axis = mispid_axes[1, class_index]
            event_counts_by_method: dict[str, NDArray] = {}
            profile_centers = None
            for method_index, (name, method) in enumerate(methods.items()):
                x = method["event_variables"][independent_key]
                predictions = method["predictions"]
                targets = method["targets"]
                (
                    centers,
                    true_positive,
                    true_counts,
                    predicted_counts,
                    event_counts,
                ) = binned_classification_counts(
                    x,
                    predictions,
                    targets,
                    edges,
                    class_label=int(class_label),
                )
                profile_centers = centers
                event_counts_by_method[name] = event_counts
                valid = event_counts >= DEPENDENCE_MINIMUM_EVENTS
                color = METHOD_COLORS.get(name, f"C{method_index}")
                base_key = f"{independent_key}/{name}/truth_{class_label}"
                profile_arrays[f"{base_key}/centers"] = centers
                profile_arrays[f"{base_key}/event_counts"] = event_counts
                profile_arrays[f"{base_key}/true_counts"] = true_counts
                profile_arrays[f"{base_key}/predicted_counts"] = predicted_counts
                profile_arrays[f"{base_key}/true_positive_counts"] = true_positive
                for denominator, label, linestyle in (
                    (true_counts, "efficiency", "-"),
                    (predicted_counts, "purity", "--"),
                ):
                    ratio = np.full(len(centers), np.nan)
                    ratio_valid = valid & (denominator > 0)
                    ratio[ratio_valid] = (
                        true_positive[ratio_valid] / denominator[ratio_valid]
                    )
                    lower_error, upper_error = _ratio_with_wilson(
                        true_positive,
                        denominator,
                        ratio_valid,
                    )
                    profile_arrays[f"{base_key}/{label}/estimate"] = ratio
                    profile_arrays[f"{base_key}/{label}/lower_error"] = lower_error
                    profile_arrays[f"{base_key}/{label}/upper_error"] = upper_error
                    efficiency_axis.errorbar(
                        centers[ratio_valid],
                        ratio[ratio_valid],
                        yerr=np.vstack(
                            (lower_error[ratio_valid], upper_error[ratio_valid])
                        ),
                        color=color,
                        linestyle=linestyle,
                        marker="o",
                        capsize=2.0,
                        label=(
                            f"{name} {label} "
                            f"(mean={_mean_profile_label(ratio, ratio_valid)})"
                        ),
                        alpha=PROFILE_ALPHA,
                    )

                for predicted_label in class_labels:
                    if predicted_label == class_label:
                        continue
                    mispid_counts = np.histogram(
                        x[np.isfinite(x)],
                        bins=edges,
                        weights=(
                            (targets[np.isfinite(x)] == class_label)
                            & (predictions[np.isfinite(x)] == predicted_label)
                        ).astype(np.int64),
                    )[0].astype(np.int64)
                    mispid = np.full(len(centers), np.nan)
                    mispid_valid = valid & (true_counts > 0)
                    mispid[mispid_valid] = (
                        mispid_counts[mispid_valid] / true_counts[mispid_valid]
                    )
                    lower_error, upper_error = _ratio_with_wilson(
                        mispid_counts,
                        true_counts,
                        mispid_valid,
                    )
                    mispid_key = f"{base_key}/predicted_{predicted_label}"
                    profile_arrays[f"{mispid_key}/counts"] = mispid_counts
                    profile_arrays[f"{mispid_key}/estimate"] = mispid
                    profile_arrays[f"{mispid_key}/lower_error"] = lower_error
                    profile_arrays[f"{mispid_key}/upper_error"] = upper_error
                    mispid_axis.errorbar(
                        centers[mispid_valid],
                        mispid[mispid_valid],
                        yerr=np.vstack(
                            (lower_error[mispid_valid], upper_error[mispid_valid])
                        ),
                        color=color,
                        marker="o",
                        linestyle="-",
                        capsize=2.0,
                        label=(
                            f"{name}: {class_label}->{predicted_label} "
                            f"(mean={_mean_profile_label(mispid, mispid_valid)})"
                        ),
                        alpha=PROFILE_ALPHA,
                    )

            if profile_centers is not None:
                _plot_event_count_bars(
                    efficiency_count_axis,
                    profile_centers,
                    event_counts_by_method,
                    bin_width=bin_width,
                )
                _plot_event_count_bars(
                    mispid_count_axis,
                    profile_centers,
                    event_counts_by_method,
                    bin_width=bin_width,
                )
                efficiency_count_axis.set_xlabel(independent_label)
                mispid_count_axis.set_xlabel(independent_label)
            efficiency_axis.set_title(f"Class {class_label}")
            efficiency_axis.set_xlabel(independent_label)
            efficiency_axis.set_ylabel("Efficiency / purity")
            efficiency_axis.set_ylim(0.0, 1.0)
            efficiency_axis.grid(alpha=0.3)
            if efficiency_axis.get_legend_handles_labels()[0]:
                efficiency_axis.legend(fontsize=8)
            mispid_axis.set_title(f"Truth class {class_label}")
            mispid_axis.set_xlabel(independent_label)
            mispid_axis.set_ylabel("Mis-PID fraction")
            mispid_axis.set_ylim(0.0, 1.0)
            mispid_axis.grid(alpha=0.3)
            if mispid_axis.get_legend_handles_labels()[0]:
                mispid_axis.legend(fontsize=8)
        efficiency_figure.suptitle(
            f"Classification efficiency and purity vs {independent_label}"
        )
        mispid_figure.suptitle(f"Classification mis-PID vs {independent_label}")
        efficiency_figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        mispid_figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        _save_figure(
            efficiency_figure,
            f"classification_efficiency_purity_vs_{independent_key}.png",
        )
        _save_figure(
            mispid_figure,
            f"classification_mispid_vs_{independent_key}.png",
        )
    output_path = OUTPUT_DIRECTORY / CLASSIFICATION_PROFILE_DATA_FILENAME
    np.savez_compressed(output_path, **profile_arrays)
    logger.info("Saved classification profile data: %s", output_path)


def run_analysis(
    ml_datasets: list[MLData],
    fitqun_dataset: FitQunData | None,
    analysis_type: str,
) -> None:
    """Run the selected reconstruction analysis."""
    if not ml_datasets and fitqun_dataset is None:
        raise ValueError("Configure at least one ML dataset or fiTQun input.")
    if not ml_datasets:
        logger.info("Skipping ML analysis: no ML datasets are configured.")
    if fitqun_dataset is None:
        logger.info("Skipping fiTQun analysis: no fiTQun input is configured.")
    if analysis_type == "vertex":
        run_vertex_analysis(ml_datasets, fitqun_dataset)
    elif analysis_type == "energy":
        run_energy_analysis(ml_datasets, fitqun_dataset)
    elif analysis_type == "direction":
        run_direction_analysis(ml_datasets, fitqun_dataset)
    elif analysis_type == "classification":
        run_classification_analysis(ml_datasets, fitqun_dataset)
    else:
        raise ValueError(
            "analysis_type must be one of: "
            "'vertex', 'energy', 'direction', or 'classification'; "
            f"got {analysis_type!r}."
        )


def run_vertex_analysis(
    ml_datasets: list[MLData],
    fitqun_data: FitQunData | None,
) -> None:
    """Run vertex statistics, distributions, and dependence analysis."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    minimum, maximum = vertex_normalization_range(DETECTOR_CONFIG)
    method_quantities: dict[str, dict[str, NDArray]] = {}
    method_data: dict[str, dict[str, dict[str, NDArray]]] = {}
    ml_event_variables = {
        ml_data.name: _ml_event_variables(
            ml_data,
            required_keys=("positions", "directions", "true_energy"),
        )
        for ml_data in ml_datasets
    }
    fitqun_event_variables = (
        _fitqun_event_variables(
            fitqun_data,
            required_keys=("positions", "directions", "true_energy"),
        )
        if fitqun_data is not None
        else {}
    )
    event_variables_by_method = dict(ml_event_variables)
    if fitqun_data is not None:
        event_variables_by_method[fitqun_data.name] = fitqun_event_variables
    masks = _shared_selection_for_methods(event_variables_by_method)
    common_indices = _common_source_indices(ml_datasets, fitqun_data)

    for ml_data in ml_datasets:
        event_variables = ml_event_variables[ml_data.name]
        selection = masks[ml_data.name]
        if common_indices is not None:
            selection &= np.isin(ml_data.indices, common_indices)
        full_targets = inverse_minmax_normalize(
            ml_data.targets,
            minimum=minimum,
            maximum=maximum,
        )
        full_predictions = inverse_minmax_normalize(
            ml_data.predictions,
            minimum=minimum,
            maximum=maximum,
        )
        full_quantities = calculate_vertex_residual_quantities(
            full_predictions,
            full_targets,
        )
        for label in ("x", "y", "z", "r"):
            ml_data.set_quantity(
                f"vertex_residual_{label}",
                full_quantities[label],
            )
        ml_data.set_quantity("vertex_error_3d", full_quantities["error_3d"])
        target_positions = inverse_minmax_normalize(
            ml_data.targets,
            minimum=minimum,
            maximum=maximum,
        )
        predicted_positions = inverse_minmax_normalize(
            ml_data.predictions,
            minimum=minimum,
            maximum=maximum,
        )
        target_positions = target_positions[selection]
        predicted_positions = predicted_positions[selection]
        event_variables = {
            key: values[selection] for key, values in event_variables.items()
        }
        quantities = calculate_vertex_residual_quantities(
            predicted_positions,
            target_positions,
        )
        residuals_by_quantity = {
            label: quantities[label] for label in ("x", "y", "z", "r")
        }

        residual_estimates = {
            label: bootstrap_resolution_bias(
                values,
                resolution_quantiles=RESOLUTION_QUANTILES,
                confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
                n_bootstrap=BOOTSTRAP_SAMPLES,
                seed=BOOTSTRAP_SEED,
                minimum_events=BOOTSTRAP_MINIMUM_EVENTS,
            )
            for label, values in residuals_by_quantity.items()
        }
        error_estimate = bootstrap_resolution(
            quantities["error_3d"],
            resolution_quantiles=RESOLUTION_QUANTILES,
            confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
            n_bootstrap=BOOTSTRAP_SAMPLES,
            seed=BOOTSTRAP_SEED,
            minimum_events=BOOTSTRAP_MINIMUM_EVENTS,
        )
        _log_vertex_statistics(ml_data.name, residual_estimates, error_estimate)
        method_quantities[ml_data.name] = quantities
        method_data[ml_data.name] = {
            "event_variables": event_variables,
            "quantities": quantities,
        }

        figure = plot_vertex_truth_vs_prediction(
            target_positions,
            predicted_positions,
            name=ml_data.name,
        )
        _save_figure(figure, f"{ml_data.name}_vertex_truth_vs_prediction.png")

    if fitqun_data is not None:
        assert fitqun_data.result is not None
        fitqun_mask = masks[fitqun_data.name]
        if common_indices is not None:
            fitqun_mask &= np.isin(
                np.arange(len(fitqun_mask)),
                common_indices,
            )
        fitqun_truth = np.asarray(fitqun_data.result[FITQUN_TRUTH_POSITIONS_KEY])[
            fitqun_mask
        ]
        fitqun_predictions = np.asarray(
            fitqun_data.result[FITQUN_RECONSTRUCTED_POSITIONS_KEY]
        )[fitqun_mask]
        fitqun_event_variables = {
            key: values[fitqun_mask] for key, values in fitqun_event_variables.items()
        }
        fitqun_quantities = calculate_vertex_residual_quantities(
            fitqun_predictions,
            fitqun_truth,
        )
        fitqun_figure = plot_vertex_truth_vs_prediction(
            fitqun_truth,
            fitqun_predictions,
            name=fitqun_data.name,
            color=METHOD_COLORS.get(fitqun_data.name, "black"),
        )
        _save_figure(
            fitqun_figure,
            f"{fitqun_data.name}_vertex_truth_vs_prediction.png",
        )
        fitqun_residuals = {
            label: fitqun_quantities[label] for label in ("x", "y", "z", "r")
        }
        fitqun_residual_estimates = {
            label: bootstrap_resolution_bias(
                values,
                resolution_quantiles=RESOLUTION_QUANTILES,
                confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
                n_bootstrap=BOOTSTRAP_SAMPLES,
                seed=BOOTSTRAP_SEED,
                minimum_events=BOOTSTRAP_MINIMUM_EVENTS,
            )
            for label, values in fitqun_residuals.items()
        }
        fitqun_error_estimate = bootstrap_resolution(
            fitqun_quantities["error_3d"],
            resolution_quantiles=RESOLUTION_QUANTILES,
            confidence_quantiles=BOOTSTRAP_CONFIDENCE_QUANTILES,
            n_bootstrap=BOOTSTRAP_SAMPLES,
            seed=BOOTSTRAP_SEED,
            minimum_events=BOOTSTRAP_MINIMUM_EVENTS,
        )
        _log_vertex_statistics(
            fitqun_data.name,
            fitqun_residual_estimates,
            fitqun_error_estimate,
        )
        method_quantities[fitqun_data.name] = fitqun_quantities
        method_data[fitqun_data.name] = {
            "event_variables": fitqun_event_variables,
            "quantities": fitqun_quantities,
        }

    figure = plot_vertex_distributions(method_quantities)
    _save_figure(figure, VERTEX_DISTRIBUTIONS_FILENAME)

    profile_results = plot_bootstrap_profiles(
        method_data,
        independent_variables=DEPENDENCE_VARIABLES,
        dependent_variables=VERTEX_RESOLUTION_VARIABLES,
        bias_dependent_variables=VERTEX_BIAS_VARIABLES,
        filename_prefix="vertex",
    )
    save_binned_profile_results(
        profile_results,
        VERTEX_PROFILE_DATA_FILENAME,
        bias_quantities=tuple(quantity for quantity, _ in VERTEX_BIAS_VARIABLES),
    )

    if SHOW_FIGURES:
        plt.show()


def run_energy_analysis(
    ml_datasets: list[MLData],
    fitqun_data: FitQunData | None,
) -> None:
    """Run selectable energy, momentum, or visible-energy regression."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ml_variables = {
        data.name: _ml_event_variables(
            data,
            required_keys=("positions", "directions", "true_energy"),
        )
        for data in ml_datasets
    }
    fitqun_variables = (
        _fitqun_event_variables(
            fitqun_data,
            required_keys=("positions", "directions", "true_energy"),
        )
        if fitqun_data is not None
        else {}
    )
    variables = dict(ml_variables)
    if fitqun_data is not None:
        variables[fitqun_data.name] = fitqun_variables
    masks = _shared_selection_for_methods(variables)
    common_indices = _common_source_indices(ml_datasets, fitqun_data)
    method_data: dict[str, dict[str, dict[str, NDArray]]] = {}
    method_quantities: dict[str, dict[str, NDArray]] = {}
    quantity_name, unit = ENERGY_QUANTITY_LABELS[ENERGY_QUANTITY]

    for data in ml_datasets:
        selection = masks[data.name].copy()
        if common_indices is not None:
            selection &= np.isin(data.indices, common_indices)
        truth = _physical_energy_values(data.targets)
        prediction = _physical_energy_values(data.predictions)
        truth, prediction = truth[selection], prediction[selection]
        event_variables = {
            key: value[selection] for key, value in ml_variables[data.name].items()
        }
        method_quantities[data.name] = _energy_residual_quantities(
            prediction,
            truth,
        )
        method_data[data.name] = {
            "event_variables": event_variables,
            "quantities": method_quantities[data.name],
        }
        figure = _plot_task_truth_vs_prediction(
            truth,
            prediction,
            name=data.name,
            label=quantity_name,
            unit=unit,
        )
        _save_figure(figure, f"{data.name}_{ENERGY_QUANTITY}_truth_vs_prediction.png")

    if fitqun_data is not None:
        assert fitqun_data.result is not None
        fitqun_selection = masks[fitqun_data.name].copy()
        if common_indices is not None:
            fitqun_selection &= np.isin(
                np.arange(len(fitqun_selection)),
                common_indices,
            )
        truth = _fitqun_energy_values(fitqun_data.result, truth=True)
        prediction = _fitqun_energy_values(fitqun_data.result, truth=False)
        truth, prediction = truth[fitqun_selection], prediction[fitqun_selection]
        fitqun_event_variables = {
            key: value[fitqun_selection] for key, value in fitqun_variables.items()
        }
        method_quantities[fitqun_data.name] = _energy_residual_quantities(
            prediction,
            truth,
        )
        method_data[fitqun_data.name] = {
            "event_variables": fitqun_event_variables,
            "quantities": method_quantities[fitqun_data.name],
        }
        figure = _plot_task_truth_vs_prediction(
            truth,
            prediction,
            name=fitqun_data.name,
            label=quantity_name,
            unit=unit,
        )
        _save_figure(
            figure,
            f"{fitqun_data.name}_{ENERGY_QUANTITY}_truth_vs_prediction.png",
        )

    _print_regression_summaries(method_quantities, ("absolute", "relative"))
    plot_value_distributions(
        method_quantities,
        (
            ("absolute", "Absolute residual", unit),
            ("relative", "Relative residual", "fraction"),
        ),
        title=f"{quantity_name} residual distributions",
        filename=f"{ENERGY_QUANTITY}_residual_distributions.png",
    )
    profile_results = plot_bootstrap_profiles(
        method_data,
        independent_variables=DEPENDENCE_VARIABLES,
        dependent_variables=(
            ("absolute", f"Absolute resolution [{unit}]"),
            ("relative", "Relative resolution [fraction]"),
        ),
        filename_prefix=ENERGY_QUANTITY,
    )
    save_binned_profile_results(
        profile_results,
        ENERGY_PROFILE_DATA_FILENAME,
        bias_quantities=("absolute", "relative"),
    )
    if SHOW_FIGURES:
        plt.show()


def run_direction_analysis(
    ml_datasets: list[MLData],
    fitqun_data: FitQunData | None,
) -> None:
    """Run spherical direction and angular-error analysis."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ml_variables = {
        data.name: _ml_event_variables(
            data,
            required_keys=("positions", "directions", "true_energy"),
        )
        for data in ml_datasets
    }
    fitqun_variables = (
        _fitqun_event_variables(
            fitqun_data,
            required_keys=("positions", "directions", "true_energy"),
        )
        if fitqun_data is not None
        else {}
    )
    variables = dict(ml_variables)
    if fitqun_data is not None:
        variables[fitqun_data.name] = fitqun_variables
    masks = _shared_selection_for_methods(variables)
    common_indices = _common_source_indices(ml_datasets, fitqun_data)
    method_data: dict[str, dict[str, dict[str, NDArray]]] = {}
    method_quantities: dict[str, dict[str, NDArray]] = {}

    for data in ml_datasets:
        selection = masks[data.name].copy()
        if common_indices is not None:
            selection &= np.isin(data.indices, common_indices)
        truth = _inverse_direction_normalization(data.targets)[selection]
        prediction = _inverse_direction_normalization(data.predictions)[selection]
        event_variables = {
            key: value[selection] for key, value in ml_variables[data.name].items()
        }
        truth_quantities, predicted_quantities, residual_quantities = (
            calculate_direction_residuals(
                prediction,
                truth,
            )
        )
        method_quantities[data.name] = residual_quantities
        method_data[data.name] = {
            "event_variables": event_variables,
            "quantities": residual_quantities,
        }
        figure = _plot_direction_truth_vs_prediction(
            truth_quantities,
            predicted_quantities,
            name=data.name,
        )
        _save_figure(figure, f"{data.name}_direction_truth_vs_prediction.png")

    if fitqun_data is not None:
        assert fitqun_data.result is not None
        fitqun_selection = masks[fitqun_data.name].copy()
        if common_indices is not None:
            fitqun_selection &= np.isin(
                np.arange(len(fitqun_selection)),
                common_indices,
            )
        truth = np.asarray(fitqun_data.result[FITQUN_TRUTH_DIRECTIONS_KEY])[
            fitqun_selection
        ]
        prediction = np.asarray(
            fitqun_data.result[FITQUN_RECONSTRUCTED_DIRECTIONS_KEY]
        )[fitqun_selection]
        fitqun_event_variables = {
            key: value[fitqun_selection] for key, value in fitqun_variables.items()
        }
        truth_quantities, predicted_quantities, residual_quantities = (
            calculate_direction_residuals(
                prediction,
                truth,
            )
        )
        method_quantities[fitqun_data.name] = residual_quantities
        method_data[fitqun_data.name] = {
            "event_variables": fitqun_event_variables,
            "quantities": residual_quantities,
        }
        figure = _plot_direction_truth_vs_prediction(
            truth_quantities,
            predicted_quantities,
            name=fitqun_data.name,
        )
        _save_figure(figure, f"{fitqun_data.name}_direction_truth_vs_prediction.png")

    _print_regression_summaries(
        method_quantities,
        ("theta", "phi", "opening_angle"),
        bias_quantities=("theta", "phi"),
    )
    plot_value_distributions(
        method_quantities,
        (
            ("theta", "Theta residual", "rad"),
            ("phi", "Phi residual", "rad"),
            ("opening_angle", "Opening angle", "rad"),
        ),
        title="Direction residual distributions",
        filename="direction_residual_distributions.png",
    )
    profile_results = plot_bootstrap_profiles(
        method_data,
        independent_variables=DEPENDENCE_VARIABLES,
        dependent_variables=(
            ("theta", "Theta resolution [rad]"),
            ("phi", "Phi resolution [rad]"),
            ("opening_angle", "Opening-angle resolution [rad]"),
        ),
        bias_dependent_variables=(
            ("theta", "Theta bias [rad]"),
            ("phi", "Phi bias [rad]"),
        ),
        filename_prefix="direction",
    )
    save_binned_profile_results(
        profile_results,
        DIRECTION_PROFILE_DATA_FILENAME,
        bias_quantities=("theta", "phi"),
    )
    if SHOW_FIGURES:
        plt.show()


def run_classification_analysis(
    ml_datasets: list[MLData],
    fitqun_data: FitQunData | None,
) -> None:
    """Run confusion-matrix, efficiency, purity, and mis-PID analysis."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ml_variables = {
        data.name: _ml_event_variables(
            data,
            required_keys=("positions", "directions", "true_energy"),
        )
        for data in ml_datasets
    }
    fitqun_variables = (
        _fitqun_event_variables(
            fitqun_data,
            required_keys=("positions", "directions", "true_energy", "label"),
        )
        if fitqun_data is not None
        else {}
    )
    variables = dict(ml_variables)
    if fitqun_data is not None:
        variables[fitqun_data.name] = fitqun_variables
    masks = _shared_selection_for_methods(variables)
    common_indices = _common_source_indices(ml_datasets, fitqun_data)
    method_results: dict[str, dict[str, NDArray]] = {}

    for data in ml_datasets:
        selection = masks[data.name].copy()
        if common_indices is not None:
            selection &= np.isin(data.indices, common_indices)
        predictions = _decode_ml_predictions(data.predictions)[selection]
        targets = _decode_class_targets(data.targets)[selection]
        method_results[data.name] = {
            "predictions": predictions,
            "targets": targets,
            "event_variables": {
                key: value[selection] for key, value in ml_variables[data.name].items()
            },
        }

    if fitqun_data is not None:
        assert fitqun_data.result is not None
        fitqun_selection = masks[fitqun_data.name].copy()
        if common_indices is not None:
            fitqun_selection &= np.isin(
                np.arange(len(fitqun_selection)),
                common_indices,
            )
        fitqun_targets = np.asarray(
            fitqun_data.result[FITQUN_TRUTH_LABELS_KEY]
        ).reshape(-1)[fitqun_selection]
        if not np.all(np.isfinite(fitqun_targets)):
            raise ValueError("fiTQun truth labels must contain only finite values.")
        integer_fitqun_targets = fitqun_targets.astype(np.int64)
        if not np.array_equal(fitqun_targets, integer_fitqun_targets):
            raise ValueError("fiTQun truth labels must be integer-valued.")
        fitqun_targets = integer_fitqun_targets
        hypothesis_labels = np.asarray(tuple(FITQUN_CLASSIFICATION_KEYS), dtype=int)
        if len(hypothesis_labels) < 2:
            raise ValueError("Configure at least two fiTQun classification hypotheses.")
        hypothesis_values = np.column_stack(
            [
                np.asarray(fitqun_data.result[key]).reshape(-1)
                for key in FITQUN_CLASSIFICATION_KEYS.values()
            ]
        )[fitqun_selection]
        if not np.all(np.isfinite(hypothesis_values)):
            raise ValueError("fiTQun classification scores must be finite.")
        if FITQUN_CLASSIFICATION_DECIDER is not None:
            decision = np.asarray(FITQUN_CLASSIFICATION_DECIDER(hypothesis_values))
            if (
                decision.ndim != 1
                or not np.issubdtype(decision.dtype, np.number)
                or not np.all(np.isfinite(decision))
            ):
                raise ValueError(
                    "The fiTQun classification decider must return finite "
                    "one-dimensional indices."
                )
            winner_indices = decision.astype(np.int64)
            if not np.array_equal(decision, winner_indices):
                raise ValueError(
                    "The fiTQun classification decider must return integer indices."
                )
        elif FITQUN_SCORE_PREFERENCE == "minimum":
            winner_indices = np.argmin(hypothesis_values, axis=1)
        elif FITQUN_SCORE_PREFERENCE == "maximum":
            winner_indices = np.argmax(hypothesis_values, axis=1)
        else:
            raise ValueError("FITQUN_SCORE_PREFERENCE must be 'minimum' or 'maximum'.")
        if winner_indices.shape != (len(hypothesis_values),):
            raise ValueError(
                "The fiTQun classification decider must return one hypothesis index "
                "per event."
            )
        if np.any((winner_indices < 0) | (winner_indices >= len(hypothesis_labels))):
            raise ValueError(
                "The fiTQun classification decider returned invalid indices."
            )
        fitqun_predictions = hypothesis_labels[winner_indices]
        method_results[fitqun_data.name] = {
            "predictions": fitqun_predictions,
            "targets": fitqun_targets,
            "event_variables": {
                key: value[fitqun_selection] for key, value in fitqun_variables.items()
            },
        }

    if CLASS_LABELS is not None:
        class_labels = np.asarray(CLASS_LABELS, dtype=int)
    elif ml_datasets:
        class_labels = _ml_score_labels(ml_datasets[0].predictions)
    else:
        class_labels = np.asarray(tuple(FITQUN_CLASSIFICATION_KEYS), dtype=int)
    expected_labels = set(class_labels)
    for name, result in method_results.items():
        unexpected = set(result["targets"]) - expected_labels
        unexpected |= set(result["predictions"]) - expected_labels
        if unexpected:
            raise ValueError(
                f"{name} contains labels not represented by CLASS_LABELS: "
                f"{sorted(unexpected)}. Configure CLASS_LABELS to map class IDs."
            )
    for name, result in method_results.items():
        matrix, labels = confusion_matrix(
            result["predictions"],
            result["targets"],
            class_labels=class_labels,
        )
        efficiencies = classification_efficiency(matrix)
        purities = classification_purity(matrix)
        logger.info("%s classification metrics", name)
        for index, label in enumerate(labels):
            logger.info(
                "  class %s: efficiency=%.6g, purity=%.6g",
                label,
                efficiencies[index],
                purities[index],
            )
            truth_count = int(np.sum(matrix[index]))
            if truth_count == 0:
                continue
            for other_index, other_label in enumerate(labels):
                if other_index == index:
                    continue
                logger.info(
                    "    mis-PID %s->%s: %.6g",
                    label,
                    other_label,
                    matrix[index, other_index] / truth_count,
                )
        for normalize, suffix in ((None, "counts"), ("true", "truth_normalized")):
            figure, _ = plot_confusion_matrix(
                matrix,
                labels,
                normalize=normalize,
                xlabel="Predicted label",
                ylabel="Truth label",
                title=f"{name} confusion matrix ({suffix.replace('_', ' ')})",
            )
            _save_figure(figure, f"{name}_confusion_matrix_{suffix}.png")

    _plot_classification_dependencies(method_results, class_labels)
    if SHOW_FIGURES:
        plt.show()


# ============================================================
# Example input and analysis settings
# ============================================================

# Set ml_datasets to [] to run fiTQun only.
ml_data_1 = MLData(
    name="GAT",
    targets_path="path/to/gat/targets.npy",
    predictions_path="path/to/gat/preds.npy",
    indices_path="path/to/gat/indices.npy",
    data_path="path/to/gat/events.hy",
)
ml_data_2 = MLData(
    name="CheRP",
    targets_path="path/to/cherp/targets.npy",
    predictions_path="path/to/cherp/preds.npy",
    indices_path="path/to/cherp/indices.npy",
    data_path="path/to/cherp/events.hy",
)
ml_datasets = [ml_data_1, ml_data_2]

# Set fitqun_data to None to run ML only.
fitqun_data = FitQunData(
    name="fiTQun",
    data_path="path/to/fitqun.hy",
)

ANALYSIS_TYPE = "vertex"
OUTPUT_DIRECTORY = Path("path/to/output/analysis")
DETECTOR_CONFIG = DetectorConfig()
SHOW_FIGURES = True

RESOLUTION_QUANTILES = (0.15865, 0.84135)
BOOTSTRAP_CONFIDENCE_QUANTILES = (0.16, 0.84)
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 4242
BOOTSTRAP_MINIMUM_EVENTS = 100

DEPENDENCE_MINIMUM_EVENTS = 100
DEPENDENCE_VARIABLES = (
    ("wall", "Wall [cm]", 100.0),
    ("towall", "ToWall [cm]", 100.0),
    ("true_energy", "True energy [MeV]", 100.0),
)
EVENT_SELECTIONS: dict[str, dict[str, object]] = {}
USE_COMMON_EVENT_SELECTION = False
USE_FULLY_CONTAINED_SELECTION = False
DETECTOR_AXIS = 2
FULLY_CONTAINED_RANGE_SCALE = 2.0
FULLY_CONTAINED_THRESHOLD_ENERGY_MEV = 160.0

EVENT_VARIABLE_ALIASES = {
    "positions": "positions",
    "directions": "directions",
    "true_energy": "energies",
    "label": "labels",
    "nhit": "nhit",
}
FITQUN_EVENT_VARIABLE_KEYS = {
    "positions": "positions",
    "directions": "directions",
    "true_energy": "energies",
    "label": "labels",
    "nhit": "nhit",
}

VERTEX_RESOLUTION_VARIABLES = (
    ("x", "x resolution [cm]"),
    ("y", "y resolution [cm]"),
    ("z", "z resolution [cm]"),
    ("r", "r resolution [cm]"),
    ("error_3d", "3D error resolution [cm]"),
)
VERTEX_BIAS_VARIABLES = (
    ("x", "x bias [cm]"),
    ("y", "y bias [cm]"),
    ("z", "z bias [cm]"),
    ("r", "r bias [cm]"),
)

HISTOGRAM_BINS = 100
HISTOGRAM_DENSITY = False
HISTOGRAM_TYPE = "step"
HISTOGRAM_LINEWIDTH = 1.5
PROFILE_ALPHA = 0.65
EVENT_COUNT_ALPHA = 0.3
PLOT_DPI = 200
LOG_LEVEL = logging.INFO
METHOD_COLORS = {
    "GAT": "tab:blue",
    "CheRP": "tab:orange",
    "fiTQun": "black",
}

VERTEX_DISTRIBUTIONS_FILENAME = "vertex_residual_distributions.png"
VERTEX_PROFILE_DATA_FILENAME = "vertex_profiles.npz"
ENERGY_PROFILE_DATA_FILENAME = "energy_profiles.npz"
DIRECTION_PROFILE_DATA_FILENAME = "direction_profiles.npz"
CLASSIFICATION_PROFILE_DATA_FILENAME = "classification_profiles.npz"
FITQUN_TRUTH_POSITIONS_KEY = "positions"
FITQUN_RECONSTRUCTED_POSITIONS_KEY = "fitqun/e_1rpos"
FITQUN_TRUTH_DIRECTIONS_KEY = "directions"
FITQUN_RECONSTRUCTED_DIRECTIONS_KEY = "fitqun/e_1rdir"
FITQUN_TRUTH_LABELS_KEY = "labels"

ENERGY_QUANTITY = "total_energy"
ENERGY_QUANTITY_LABELS = {
    "total_energy": ("Total energy", "MeV"),
    "momentum": ("Momentum", "MeV/c"),
    "visible_energy": ("Visible energy", "MeV"),
}
ENERGY_OUTPUT_NORMALIZED = True
# Fill the selected quantity's physical normalization range before energy analysis.
ENERGY_NORMALIZATION_RANGES: dict[str, tuple[float, float] | None] = {
    "total_energy": None,
    "momentum": None,
    "visible_energy": None,
}
FITQUN_TRUTH_ENERGY_KEYS: dict[str, str | None] = {
    "total_energy": "energies",
    "momentum": None,
    "visible_energy": None,
}
FITQUN_RECO_ENERGY_KEYS: dict[str, str | None] = {
    "total_energy": None,
    "momentum": "fitqun/e_1rmom",
    "visible_energy": None,
}
FITQUN_RECO_MOMENTUM_KEY = "fitqun/e_1rmom"
# Set the particle mass for momentum-to-total-energy conversion, if needed.
FITQUN_PARTICLE_MASS_MEV: float | None = None

DIRECTION_OUTPUT_NORMALIZED = True
DIRECTION_MINIMUM = [-1.0, -1.0, -1.0]
DIRECTION_MAXIMUM = [1.0, 1.0, 1.0]

CLASS_SCORE_AXIS = 1
CLASS_TARGET_FORMAT = "labels"
CLASS_LABELS: tuple[int, ...] | None = None
FITQUN_SCORE_PREFERENCE = "minimum"
# Map every class label to its fiTQun score/NLL dataset; add hypotheses here.
FITQUN_CLASSIFICATION_KEYS: dict[int, str] = {}
# Override this when the dataset's fiTQun convention is not a simple min/max rule.
FITQUN_CLASSIFICATION_DECIDER: Callable[[NDArray[np.float64]], ArrayLike] | None = None
CLASSIFICATION_CONFIDENCE_LEVEL = 0.6827

FITQUN_RECONSTRUCTION_KEYS = {
    "vertex": (
        FITQUN_TRUTH_POSITIONS_KEY,
        FITQUN_RECONSTRUCTED_POSITIONS_KEY,
    ),
    "direction": (
        FITQUN_TRUTH_DIRECTIONS_KEY,
        FITQUN_RECONSTRUCTED_DIRECTIONS_KEY,
    ),
    "energy": (),
    "classification": (FITQUN_TRUTH_LABELS_KEY,),
}


def main() -> None:
    """Load configured inputs and run the selected analysis."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if ANALYSIS_TYPE not in FITQUN_RECONSTRUCTION_KEYS:
        raise ValueError(f"Unsupported ANALYSIS_TYPE: {ANALYSIS_TYPE!r}.")
    if not ml_datasets and fitqun_data is None:
        raise ValueError("Configure at least one ML dataset or fiTQun input.")
    logger.info("Starting %s analysis.", ANALYSIS_TYPE)
    for data in ml_datasets:
        data.load()
        logger.info("Loaded ML dataset %s: %d events.", data.name, data.event_count)
    if fitqun_data is not None:
        fitqun_data.load(keys=_fitqun_loaded_keys())
        assert fitqun_data.result is not None
        logger.info(
            "Loaded fiTQun dataset %s: %d events.",
            fitqun_data.name,
            len(fitqun_data.result[FITQUN_TRUTH_POSITIONS_KEY]),
        )
    run_analysis(
        ml_datasets=ml_datasets,
        fitqun_dataset=fitqun_data,
        analysis_type=ANALYSIS_TYPE,
    )


if __name__ == "__main__":
    main()
