"""Evaluate prediction arrays or a fiTQun .hy file and inspect event trends.

Edit the settings below and run:

    uv run python examples/full/analyze_predictions.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis_tools.analysis import PredictionAnalysis
from analysis_tools.io import FitQunKeys
from analysis_tools.plotting import save_figure

# Select "npy" for preds.npy/targets.npy or "fitqun" for a fiTQun .hy file.
INPUT_FORMAT = "npy"

PREDICTIONS_PATH = Path("path/to/outputs/preds.npy")
TARGETS_PATH = Path("path/to/outputs/targets.npy")
INDICES_PATH: Path | None = Path("path/to/outputs/indices.npy")
FITQUN_PATH = Path("path/to/fitqun.hy")

# Explicitly choose "vertex" or "direction" for three-component outputs.
# "auto" detects scalar energy and class-score arrays, but not ambiguous vectors.
TASK = "auto"
CLASS_LABELS: np.ndarray | None = None
APPLY_SOFTMAX = True

# Optional event-source HDF5 datasets aligned by indices.npy.
EVENT_HDF5_PATH: Path | None = None
EVENT_KEYS: tuple[str, ...] = ("labels", "energies")
SPLIT_PATH: Path | None = None
SPLIT_NAME = "test"

# Optional raw datasets for event-display generation. These remain unaligned;
# indices.npy maps the selected event back into event_hits_index.
EVENT_DISPLAY_KEYS: tuple[str, ...] = (
    "event_hits_index",
    "hit_pmt",
    "pmt_positions",
)
PMT_POSITIONS_KEY = "pmt_positions"
HIT_VALUES_KEY: str | None = None
DISPLAY_EVENT_INDEX: int | None = None
DETECTOR_RADIUS_CM = 1690.0
DETECTOR_HALF_HEIGHT_CM = 1810.0

OUTPUT_DIRECTORY = Path("outputs/prediction_analysis")
DPI = 200
SHOW_FIGURES = True


def main() -> None:
    if INPUT_FORMAT == "fitqun":
        analysis = PredictionAnalysis.from_fitqun(
            FITQUN_PATH,
            keys=FitQunKeys(),
        )
    elif INPUT_FORMAT == "npy":
        event_path = EVENT_HDF5_PATH
        display_keys = EVENT_DISPLAY_KEYS if DISPLAY_EVENT_INDEX is not None else ()
        analysis = PredictionAnalysis.from_files(
            PREDICTIONS_PATH,
            TARGETS_PATH,
            indices_path=INDICES_PATH,
            event_path=event_path,
            event_keys=EVENT_KEYS if event_path is not None else (),
            event_display_keys=display_keys,
        )
    else:
        raise ValueError("INPUT_FORMAT must be 'npy' or 'fitqun'.")

    if SPLIT_PATH is not None:
        analysis = analysis.select_split(
            SPLIT_PATH,
            split=SPLIT_NAME,
        )

    result = analysis.evaluate(
        task=TASK,
        class_labels=CLASS_LABELS,
        apply_softmax=APPLY_SOFTMAX,
    )
    print(f"Task: {result['task']}")
    if result["task"] == "skipped":
        print(f"Reason: {result['reason']}")
    else:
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

    if DISPLAY_EVENT_INDEX is not None:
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

    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()
