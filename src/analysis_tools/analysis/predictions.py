from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from analysis_tools.data import as_integer_array
from analysis_tools.io import (
    FitQunKeys,
    PredictionData,
    load_fitqun,
    load_hdf5,
    load_npz,
    load_prediction_data,
)
from analysis_tools.metrics import (
    class_metrics,
    classification_accuracy,
    confusion_matrix,
    direction_errors,
    energy_residuals,
    fractional_energy_residuals,
    predicted_labels,
    roc_auc,
    softmax,
    vertex_errors,
)
from analysis_tools.plotting import plot_unrolled_cylindrical_event

AnalysisTask = Literal["auto", "classification", "energy", "vertex", "direction"]


@dataclass(frozen=True)
class PredictionAnalysis:
    """Evaluate predictions and align optional event-level HDF5 information."""

    data: PredictionData
    event_data: dict[str, NDArray] | None = None
    raw_event_data: dict[str, NDArray] | None = None
    task_hint: AnalysisTask = "auto"

    @classmethod
    def from_files(
        cls,
        predictions_path: str | Path,
        targets_path: str | Path,
        *,
        indices_path: str | Path | None = None,
        event_path: str | Path | None = None,
        event_keys: tuple[str, ...] = (),
        event_display_keys: tuple[str, ...] = (),
    ) -> "PredictionAnalysis":
        data = load_prediction_data(
            predictions_path,
            targets_path,
            indices_path,
        )
        event_data = None

        if event_path is not None:
            source_indices = data.indices

            if source_indices is None:
                source_indices = np.arange(data.event_count, dtype=np.int64)

            if event_keys:
                event_data = load_hdf5(
                    event_path,
                    keys=event_keys,
                    indices=source_indices,
                )
        raw_event_data = None
        if event_path is not None and event_display_keys:
            raw_event_data = load_hdf5(event_path, keys=event_display_keys)

        return cls(
            data=data,
            event_data=event_data,
            raw_event_data=raw_event_data,
        )

    @classmethod
    def from_fitqun(
        cls,
        path: str | Path,
        *,
        keys: FitQunKeys | None = None,
    ) -> "PredictionAnalysis":
        """Create a binary electron/muon fiTQun baseline from a .hy file."""
        fitqun = load_fitqun(path, keys=keys)
        selected = np.isin(fitqun.labels, [0, 1])
        score = fitqun.electron_muon_score[selected]
        labels = fitqun.labels[selected]
        event_data: dict[str, NDArray] = {
            "labels": labels,
            "truth_positions": fitqun.truth_positions[selected],
            "truth_directions": fitqun.truth_directions[selected],
            "truth_energies": fitqun.truth_energies[selected],
            "electron_muon_score": score,
        }
        for name, values in (
            ("reconstructed_positions", fitqun.reconstructed_positions),
            ("reconstructed_directions", fitqun.reconstructed_directions),
            ("reconstructed_momenta", fitqun.reconstructed_momenta),
        ):
            if values is not None:
                event_data[name] = values[selected]

        return cls(
            data=PredictionData(
                predictions=np.column_stack((-score, score)),
                targets=labels,
            ),
            event_data=event_data,
            task_hint="classification",
        )

    def evaluate(
        self,
        *,
        task: AnalysisTask = "auto",
        class_labels: NDArray | None = None,
        apply_softmax: bool = True,
    ) -> dict[str, object]:
        """Evaluate the task supported by the available prediction/target shapes."""
        predictions = np.asarray(self.data.predictions, dtype=float)
        targets = np.asarray(self.data.targets)
        resolved_task = self._resolve_task(
            self.task_hint if task == "auto" else task,
            predictions,
            targets,
        )

        if resolved_task == "classification":
            return self._evaluate_classification(
                predictions,
                targets,
                class_labels=class_labels,
                apply_softmax=apply_softmax,
            )
        if resolved_task == "vertex":
            return self._evaluate_vector(predictions, targets, kind="vertex")
        if resolved_task == "direction":
            return self._evaluate_vector(predictions, targets, kind="direction")
        if resolved_task == "energy":
            return self._evaluate_energy(predictions, targets)

        return {
            "task": "skipped",
            "reason": (
                "Prediction and target shapes do not identify a supported task; "
                "set task explicitly."
            ),
        }

    def event_summary(self) -> dict[str, dict[str, float | int]]:
        """Summarize numeric event features aligned with the prediction rows."""
        if self.event_data is None:
            return {}

        summary: dict[str, dict[str, float | int]] = {}
        for name, values in self.event_data.items():
            array = np.asarray(values)
            if not np.issubdtype(array.dtype, np.number):
                continue
            finite = np.isfinite(array)
            if array.ndim > 1:
                finite = np.all(finite, axis=tuple(range(1, array.ndim)))
                scalar_values = np.linalg.norm(array, axis=tuple(range(1, array.ndim)))
            else:
                scalar_values = array
            selected = scalar_values[finite]
            if selected.size == 0:
                continue
            summary[name] = {
                "count": int(selected.size),
                "mean": float(np.mean(selected)),
                "std": float(np.std(selected)),
                "minimum": float(np.min(selected)),
                "median": float(np.median(selected)),
                "maximum": float(np.max(selected)),
            }
        return summary

    def select_source_indices(self, source_indices: NDArray) -> "PredictionAnalysis":
        """Select by original IDs, assuming row order when IDs are absent."""
        selected_source_indices = as_integer_array(
            source_indices,
            name="source_indices",
        )
        if np.any(selected_source_indices < 0):
            raise ValueError("source_indices must be non-negative.")

        prediction_source_indices = (
            self.data.indices
            if self.data.indices is not None
            else np.arange(self.data.event_count, dtype=np.int64)
        )
        selection = np.isin(prediction_source_indices, selected_source_indices)
        if not np.any(selection):
            raise ValueError(
                "No prediction events match the requested source-event indices."
            )

        selected_event_data = (
            None
            if self.event_data is None
            else {name: values[selection] for name, values in self.event_data.items()}
        )
        selected_data = self.data.select(selection)
        if self.data.indices is None:
            selected_data = PredictionData(
                predictions=selected_data.predictions,
                targets=selected_data.targets,
                indices=prediction_source_indices[selection],
            )
        return PredictionAnalysis(
            data=selected_data,
            event_data=selected_event_data,
            raw_event_data=self.raw_event_data,
            task_hint=self.task_hint,
        )

    def select_split(
        self,
        split_path: str | Path,
        *,
        split: Literal["train", "validation", "test"] = "test",
    ) -> "PredictionAnalysis":
        """Select predictions using original event IDs from a split/recut NPZ."""
        split_keys = {
            "train": "train_idxs",
            "validation": "val_idxs",
            "test": "test_idxs",
        }
        if split not in split_keys:
            raise ValueError(f"Unsupported split name: {split}")
        arrays = load_npz(split_path, keys=[split_keys[split]])
        return self.select_source_indices(arrays[split_keys[split]])

    def event_correlations(
        self,
        event_errors: NDArray,
    ) -> dict[str, float]:
        """Return Pearson correlations between scalar event features and errors."""
        if self.event_data is None:
            return {}

        errors = np.asarray(event_errors, dtype=float).reshape(-1)
        if len(errors) != self.data.event_count:
            raise ValueError("event_errors must match the prediction event count.")

        result: dict[str, float] = {}
        for name, values in self.event_data.items():
            feature = np.asarray(values)
            if feature.ndim != 1 or not np.issubdtype(feature.dtype, np.number):
                continue
            finite = np.isfinite(feature) & np.isfinite(errors)
            if np.count_nonzero(finite) < 2:
                continue
            if np.std(feature[finite]) == 0.0 or np.std(errors[finite]) == 0.0:
                continue
            result[name] = float(np.corrcoef(feature[finite], errors[finite])[0, 1])
        return result

    def plot_event_display(
        self,
        event_index: int,
        *,
        pmt_positions_key: str,
        hit_pmt_key: str = "hit_pmt",
        event_hits_index_key: str = "event_hits_index",
        hit_values_key: str | None = None,
        radius: float,
        half_height: float,
        axis: int = 2,
    ) -> Figure:
        """Plot a selected event from the aligned original event HDF5 data."""
        if self.raw_event_data is None:
            raise ValueError("Event HDF5 data is not loaded.")
        if not 0 <= event_index < self.data.event_count:
            raise IndexError("event_index is outside the prediction data.")

        required = (pmt_positions_key, hit_pmt_key, event_hits_index_key)
        missing = [key for key in required if key not in self.raw_event_data]
        if missing:
            raise KeyError(f"Event display data is missing keys: {missing}.")

        source_index = (
            int(self.data.indices[event_index])
            if self.data.indices is not None
            else event_index
        )
        starts = as_integer_array(
            self.raw_event_data[event_hits_index_key],
            name=event_hits_index_key,
        )
        all_hit_pmts = as_integer_array(
            self.raw_event_data[hit_pmt_key],
            name=hit_pmt_key,
        )
        if source_index >= len(starts):
            raise IndexError("event_index exceeds the event boundary array.")

        start = int(starts[source_index])
        end = (
            int(starts[source_index + 1])
            if source_index + 1 < len(starts)
            else len(all_hit_pmts)
        )
        hit_pmts = all_hit_pmts[start:end]
        positions = np.asarray(self.raw_event_data[pmt_positions_key], dtype=float)
        if hit_pmts.size and (hit_pmts.min() < 0 or hit_pmts.max() >= len(positions)):
            raise ValueError(
                "hit_pmt contains indices outside the PMT coordinate array."
            )
        values = (
            np.ones(len(hit_pmts), dtype=float)
            if hit_values_key is None
            else np.asarray(self.raw_event_data[hit_values_key])[start:end]
        )
        title = f"Event {source_index} (prediction row {event_index})"
        figure, _ = plot_unrolled_cylindrical_event(
            values,
            positions[hit_pmts],
            radius=radius,
            half_height=half_height,
            all_pmt_coordinates=positions,
            axis=axis,
            title=title,
            color_label=hit_values_key or "Hit count",
        )
        return figure

    @staticmethod
    def _resolve_task(
        task: AnalysisTask,
        predictions: NDArray,
        targets: NDArray,
    ) -> str:
        if task != "auto":
            return task
        if predictions.ndim == 2 and targets.ndim == 1:
            return "classification"
        if predictions.shape == targets.shape and predictions.ndim == 1:
            return "energy"
        return "unknown"

    @staticmethod
    def _evaluate_classification(
        predictions: NDArray,
        targets: NDArray,
        *,
        class_labels: NDArray | None,
        apply_softmax: bool,
    ) -> dict[str, object]:
        if predictions.ndim != 2 or targets.ndim != 1:
            return {"task": "skipped", "reason": "Classification shapes are required."}
        finite = np.all(np.isfinite(predictions), axis=1)
        targets = as_integer_array(targets, name="targets")
        if not np.any(finite):
            return {"task": "skipped", "reason": "No finite classification scores."}
        original_count = len(targets)
        scores = predictions[finite]
        targets = targets[finite]
        labels = (
            np.unique(targets)
            if class_labels is None
            else as_integer_array(class_labels, name="class_labels")
        )
        if len(labels) != scores.shape[1]:
            return {
                "task": "skipped",
                "reason": (
                    "The class label count must match the prediction score columns."
                ),
            }
        probabilities = softmax(scores) if apply_softmax else scores
        predicted = labels[predicted_labels(probabilities)]
        matrix, matrix_labels = confusion_matrix(
            predicted,
            targets,
            class_labels=labels,
        )
        metric_labels, efficiencies, purities = class_metrics(
            predicted,
            targets,
            class_labels=labels,
        )
        aucs = {}
        for column, label in enumerate(labels):
            if len(np.unique(targets == label)) == 2:
                aucs[int(label)] = float(
                    roc_auc(
                        probabilities[:, column],
                        targets,
                        positive_label=int(label),
                    )
                )
        errors = np.full(original_count, np.nan, dtype=float)
        errors[finite] = (predicted != targets).astype(float)
        return {
            "task": "classification",
            "event_count": int(len(targets)),
            "accuracy": float(classification_accuracy(predicted, targets)),
            "errors": errors,
            "labels": labels,
            "confusion_matrix": matrix,
            "confusion_labels": matrix_labels,
            "class_metrics": {
                int(label): {
                    "efficiency": float(efficiency),
                    "purity": float(purity),
                }
                for label, efficiency, purity in zip(
                    metric_labels,
                    efficiencies,
                    purities,
                    strict=True,
                )
            },
            "roc_auc": aucs,
        }

    @staticmethod
    def _evaluate_vector(
        predictions: NDArray,
        targets: NDArray,
        *,
        kind: Literal["vertex", "direction"],
    ) -> dict[str, object]:
        if predictions.shape != targets.shape or predictions.ndim != 2:
            return {"task": "skipped", "reason": f"{kind} vector shapes are required."}
        if predictions.shape[1] != 3:
            return {
                "task": "skipped",
                "reason": f"{kind} vectors need three components.",
            }
        finite = np.all(np.isfinite(predictions), axis=1)
        finite &= np.all(np.isfinite(targets), axis=1)
        original_count = len(predictions)
        predictions = predictions[finite]
        targets = targets[finite]
        if len(predictions) == 0:
            return {"task": "skipped", "reason": f"No finite {kind} events."}
        errors = (
            vertex_errors(predictions, targets)
            if kind == "vertex"
            else direction_errors(predictions, targets, degrees=True)
        )
        event_errors = np.full(original_count, np.nan, dtype=float)
        event_errors[finite] = errors
        return {
            "task": kind,
            "event_count": int(len(errors)),
            "mean_error": float(np.mean(errors)),
            "median_error": float(np.median(errors)),
            "p68_error": float(np.quantile(errors, 0.68)),
            "rms_error": float(np.sqrt(np.mean(errors**2))),
            "errors": event_errors,
        }

    @staticmethod
    def _evaluate_energy(
        predictions: NDArray,
        targets: NDArray,
    ) -> dict[str, object]:
        if predictions.shape != targets.shape or predictions.ndim != 1:
            return {"task": "skipped", "reason": "Scalar energy shapes are required."}
        finite = np.isfinite(predictions) & np.isfinite(targets)
        original_count = len(predictions)
        predictions = predictions[finite]
        targets = targets[finite]
        if len(predictions) == 0:
            return {"task": "skipped", "reason": "No finite energy events."}
        residuals = energy_residuals(predictions, targets)
        event_residuals = np.full(original_count, np.nan, dtype=float)
        event_residuals[finite] = residuals
        fractional = fractional_energy_residuals(predictions, targets)
        finite_fractional = fractional[np.isfinite(fractional)]
        return {
            "task": "energy",
            "event_count": int(len(residuals)),
            "bias": float(np.mean(residuals)),
            "mae": float(np.mean(np.abs(residuals))),
            "median_absolute_error": float(np.median(np.abs(residuals))),
            "rms": float(np.sqrt(np.mean(residuals**2))),
            "p68_absolute_error": float(np.quantile(np.abs(residuals), 0.68)),
            "fractional_bias": (
                float(np.mean(finite_fractional))
                if len(finite_fractional)
                else float("nan")
            ),
            "errors": event_residuals,
        }
