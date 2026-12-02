"""Starter template for an event-reconstruction analysis.

Copy this file into your analysis directory, edit the settings below, and run:

    uv run python path/to/your_analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis_tools.analysis import PredictionAnalysis
from analysis_tools.io import FitQunKeys
from analysis_tools.plotting import save_figure

# ============================================================
# Input
# ============================================================

# Use "npy" for model output arrays or "fitqun" for a fiTQun .hy baseline.
INPUT_FORMAT = "npy"

PREDICTIONS_PATH = Path("path/to/preds.npy")
TARGETS_PATH = Path("path/to/targets.npy")
# Set to None if no indices.npy was saved. In that case prediction row i is
# assumed to correspond to source HDF5 row i.
INDICES_PATH: Path | None = Path("path/to/indices.npy")
FITQUN_PATH = Path("path/to/fitqun.hy")

# Optional original event HDF5 data for event trends or event displays.
EVENT_HDF5_PATH: Path | None = Path("path/to/events.hy")
EVENT_KEYS: tuple[str, ...] = ("labels", "energies")

# Optional split/recut NPZ. Indices in this file must identify original
# HDF5 event rows (e.g. train_idxs, val_idxs, test_idxs).
SPLIT_PATH: Path | None = None
SPLIT_NAME = "test"

# ============================================================
# Task interpretation
# ============================================================

# Choose "vertex" or "direction" explicitly for three-component regression.
# "auto" detects scalar energy and class-score arrays where possible.
TASK = "auto"
CLASS_LABELS: np.ndarray | None = None
APPLY_SOFTMAX = True

# ============================================================
# Optional event display
# ============================================================

# Set an index into the (possibly split-filtered) prediction rows, or None.
DISPLAY_EVENT_INDEX: int | None = None
EVENT_DISPLAY_KEYS: tuple[str, ...] = (
    "event_hits_index",
    "hit_pmt",
    "pmt_positions",
)
PMT_POSITIONS_KEY = "pmt_positions"
HIT_VALUES_KEY: str | None = None
DETECTOR_RADIUS_CM = 1690.0
DETECTOR_HALF_HEIGHT_CM = 1810.0

# ============================================================
# Output
# ============================================================

OUTPUT_DIRECTORY = Path("outputs/my_analysis")
DPI = 200
SHOW_FIGURES = True


def load_analysis() -> PredictionAnalysis:
    """Load predictions and optional source-event information."""
    if INPUT_FORMAT == "fitqun":
        analysis = PredictionAnalysis.from_fitqun(
            FITQUN_PATH,
            keys=FitQunKeys(),
        )
    elif INPUT_FORMAT == "npy":
        display_keys = EVENT_DISPLAY_KEYS if DISPLAY_EVENT_INDEX is not None else ()
        analysis = PredictionAnalysis.from_files(
            PREDICTIONS_PATH,
            TARGETS_PATH,
            indices_path=INDICES_PATH,
            event_path=EVENT_HDF5_PATH,
            event_keys=EVENT_KEYS if EVENT_HDF5_PATH is not None else (),
            event_display_keys=display_keys,
        )
    else:
        raise ValueError("INPUT_FORMAT must be 'npy' or 'fitqun'.")

    if SPLIT_PATH is not None:
        analysis = analysis.select_split(
            SPLIT_PATH,
            split=SPLIT_NAME,
        )

    return analysis


def report_results(analysis: PredictionAnalysis) -> dict[str, object]:
    """Run supported metrics and print a concise summary."""
    result = analysis.evaluate(
        task=TASK,
        class_labels=CLASS_LABELS,
        apply_softmax=APPLY_SOFTMAX,
    )
    print(f"Task: {result['task']}")

    if result["task"] == "skipped":
        print(f"Reason: {result['reason']}")
        return result

    for name, value in result.items():
        if name in {
            "task",
            "errors",
            "confusion_matrix",
            "confusion_labels",
            "labels",
        }:
            continue
        print(f"{name}: {value}")

    if "confusion_matrix" in result:
        print(f"Confusion labels: {result['confusion_labels']}")
        print(result["confusion_matrix"])

    for name, stats in analysis.event_summary().items():
        print(f"Event feature {name}: {stats}")

    errors = result.get("errors")
    if errors is not None:
        for name, correlation in analysis.event_correlations(errors).items():
            print(f"Error correlation with {name}: {correlation:+.4f}")

    return result


def save_event_display(analysis: PredictionAnalysis) -> None:
    """Save an optional event display for one selected prediction row."""
    if DISPLAY_EVENT_INDEX is None:
        return

    figure = analysis.plot_event_display(
        DISPLAY_EVENT_INDEX,
        pmt_positions_key=PMT_POSITIONS_KEY,
        hit_values_key=HIT_VALUES_KEY,
        radius=DETECTOR_RADIUS_CM,
        half_height=DETECTOR_HALF_HEIGHT_CM,
    )
    output_path = OUTPUT_DIRECTORY / f"event_{DISPLAY_EVENT_INDEX:06d}.png"
    save_figure(
        figure,
        output_path,
        dpi=DPI,
        close=not SHOW_FIGURES,
    )
    print(f"Saved event display: {output_path}")


def main() -> None:
    analysis = load_analysis()
    report_results(analysis)
    save_event_display(analysis)

    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()
