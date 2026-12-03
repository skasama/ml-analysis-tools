import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from analysis_tools.io import PredictionData

ANALYSIS_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "full" / "analysis.py"
)
ANALYSIS_SPEC = importlib.util.spec_from_file_location(
    "example_analysis",
    ANALYSIS_PATH,
)
assert ANALYSIS_SPEC is not None
assert ANALYSIS_SPEC.loader is not None
analysis = importlib.util.module_from_spec(ANALYSIS_SPEC)
sys.modules[ANALYSIS_SPEC.name] = analysis
ANALYSIS_SPEC.loader.exec_module(analysis)


def test_vertex_analysis_stores_residuals_and_saves_existing_plot(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    caplog.set_level(analysis.logging.INFO)
    event_path = tmp_path / "events.h5"
    with h5py.File(event_path, "w") as event_file:
        event_file["positions"] = np.zeros((3, 3))
        event_file["directions"] = np.tile([0.0, 0.0, 1.0], (3, 1))
        event_file["energies"] = np.array([100.0, 200.0, 300.0])

    targets = np.array(
        [
            [0.5, 0.5, 0.5],
            [0.4, 0.4, 0.4],
            [0.6, 0.3, 0.5],
        ]
    )
    predictions = targets + np.array(
        [
            [0.01, 0.02, 0.0],
            [0.0, -0.01, 0.01],
            [-0.02, 0.0, 0.02],
        ]
    )
    ml_data = analysis.MLData(
        name="test",
        targets_path="unused-targets.npy",
        predictions_path="unused-predictions.npy",
        indices_path="unused-indices.npy",
        data_path=event_path,
    )
    ml_data.result = PredictionData(
        predictions=predictions,
        targets=targets,
        indices=np.arange(len(targets)),
    )

    minimum, maximum = analysis.vertex_normalization_range(analysis.DETECTOR_CONFIG)
    target_positions = analysis.inverse_minmax_normalize(
        targets,
        minimum=minimum,
        maximum=maximum,
    )
    predicted_positions = analysis.inverse_minmax_normalize(
        predictions,
        minimum=minimum,
        maximum=maximum,
    )
    fitqun_data = analysis.FitQunData(
        name="fiTQun",
        data_path="unused-fitqun.h5",
    )
    fitqun_data.result = {
        analysis.FITQUN_TRUTH_POSITIONS_KEY: target_positions,
        analysis.FITQUN_RECONSTRUCTED_POSITIONS_KEY: predicted_positions,
        analysis.FITQUN_EVENT_VARIABLE_KEYS["positions"]: np.zeros((3, 3)),
        analysis.FITQUN_EVENT_VARIABLE_KEYS["directions"]: np.tile(
            [0.0, 0.0, 1.0],
            (3, 1),
        ),
        analysis.FITQUN_EVENT_VARIABLE_KEYS["true_energy"]: np.array(
            [100.0, 200.0, 300.0]
        ),
    }

    monkeypatch.setattr(analysis, "OUTPUT_DIRECTORY", tmp_path)
    monkeypatch.setattr(analysis, "SHOW_FIGURES", False)
    monkeypatch.setattr(analysis, "BOOTSTRAP_SAMPLES", 20)
    monkeypatch.setattr(analysis, "BOOTSTRAP_MINIMUM_EVENTS", 3)

    analysis.run_vertex_analysis([ml_data], fitqun_data)

    residuals = predicted_positions - target_positions
    expected_vertex_quantities = analysis.calculate_vertex_analysis_quantities(
        predicted_positions,
        target_positions,
    )
    expected_radius_residuals = expected_vertex_quantities.residual_r

    for index, label in enumerate(("x", "y", "z")):
        np.testing.assert_allclose(
            ml_data.get_quantity(f"vertex_residual_{label}"),
            residuals[:, index],
        )
    np.testing.assert_allclose(
        ml_data.get_quantity("vertex_residual_r"),
        expected_radius_residuals,
    )
    np.testing.assert_allclose(
        ml_data.get_quantity("vertex_error_3d"),
        np.linalg.norm(residuals, axis=1),
    )
    assert (tmp_path / "test_vertex_truth_vs_prediction.png").is_file()
    assert (tmp_path / "fiTQun_vertex_truth_vs_prediction.png").is_file()
    assert (tmp_path / analysis.VERTEX_DISTRIBUTIONS_FILENAME).is_file()
    profile_file = np.load(tmp_path / analysis.VERTEX_PROFILE_DATA_FILENAME)
    assert "wall/test/x/resolution/counts" in profile_file
    assert "wall/test/error_3d/bias/counts" not in profile_file
    assert "resolution=" in caplog.text


def test_distribution_plots_use_shared_edges_for_overlaid_methods() -> None:
    quantities = {
        "first": {
            "x": np.array([-2.0, -1.0, 0.0]),
            "y": np.array([-2.0, -1.0, 0.0]),
            "z": np.array([-2.0, -1.0, 0.0]),
            "r": np.array([-2.0, -1.0, 0.0]),
            "error_3d": np.array([0.0, 1.0, 2.0]),
        },
        "second": {
            "x": np.array([1.0, 2.0, 3.0]),
            "y": np.array([1.0, 2.0, 3.0]),
            "z": np.array([1.0, 2.0, 3.0]),
            "r": np.array([1.0, 2.0, 3.0]),
            "error_3d": np.array([3.0, 4.0, 5.0]),
        },
    }

    figure = analysis.plot_vertex_distributions(quantities)

    try:
        for axis in figure.axes[:5]:
            assert len(axis.patches) == 2
            first_edges = axis.patches[0].get_xy()[:, 0]
            second_edges = axis.patches[1].get_xy()[:, 0]
            np.testing.assert_allclose(first_edges, second_edges)
    finally:
        analysis.plt.close(figure)


def test_dependency_profiles_include_event_counts_and_summary_labels(
    monkeypatch,
) -> None:
    monkeypatch.setattr(analysis, "BOOTSTRAP_SAMPLES", 5)
    monkeypatch.setattr(analysis, "DEPENDENCE_MINIMUM_EVENTS", 2)
    figures = []
    monkeypatch.setattr(
        analysis,
        "_save_figure",
        lambda figure, filename: figures.append((figure, filename)),
    )
    x_values = np.array([0.1, 0.2, 0.3, 0.4, 1.1, 1.2, 1.3, 1.4])
    method_data = {
        "ML": {
            "event_variables": {"x": x_values},
            "quantities": {"residual": np.array([-2, -1, 0, 1, 0, 1, 2, 3])},
        }
    }

    analysis.plot_bootstrap_profiles(
        method_data,
        independent_variables=(("x", "X", 1.0),),
        dependent_variables=(("residual", "Resolution"),),
        bias_dependent_variables=(("residual", "Bias"),),
        filename_prefix="test",
    )

    assert len(figures) == 2
    for figure, _ in figures:
        assert len(figure.axes) == 2
        assert figure.axes[0].lines[0].get_alpha() == analysis.PROFILE_ALPHA
        count_axis = figure.axes[1]
        assert count_axis.get_ylabel() == "Events / bin"
        assert len(count_axis.patches) == 2
        assert count_axis.get_legend_handles_labels()[1] == ["ML (N=8)"]
        assert "median=" in figure.axes[0].get_legend_handles_labels()[1][0]
        analysis.plt.close(figure)


def test_direction_phi_residual_wraps_at_periodic_boundary() -> None:
    truth = np.array([[np.cos(np.pi - 0.01), np.sin(np.pi - 0.01), 0.0]])
    prediction = np.array([[np.cos(-np.pi + 0.01), np.sin(-np.pi + 0.01), 0.0]])

    _, _, residuals = analysis.calculate_direction_residuals(prediction, truth)

    np.testing.assert_allclose(residuals["phi"], [0.02], atol=1e-12)


def test_ml_class_scores_respect_configured_axis_and_label_map(monkeypatch) -> None:
    monkeypatch.setattr(analysis, "CLASS_SCORE_AXIS", 2)
    monkeypatch.setattr(analysis, "CLASS_LABELS", (10, 20))
    scores = np.array([[[0.1, 0.9]], [[0.8, 0.2]]])

    np.testing.assert_array_equal(
        analysis._decode_ml_predictions(scores),
        [20, 10],
    )


def test_event_selection_supports_ranges_and_categories(monkeypatch) -> None:
    monkeypatch.setattr(
        analysis,
        "EVENT_SELECTIONS",
        {
            "true_energy": {"minimum": 10.0, "maximum": 30.0},
            "label": {"in": [1, 2]},
            "positions": {"component": 0, "minimum": -2.0},
        },
    )

    mask = analysis.apply_event_selections(
        {
            "true_energy": np.array([5.0, 20.0, 40.0, 25.0]),
            "label": np.array([1.0, 2.0, 1.0, 3.0]),
            "positions": np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [-1.0, 0.0]]),
        }
    )

    np.testing.assert_array_equal(mask, [False, True, False, False])


def test_fully_contained_selection_loads_labels_and_applies_src_cut(
    tmp_path,
    monkeypatch,
) -> None:
    event_path = tmp_path / "events.h5"
    positions = np.zeros((2, 3))
    directions = np.tile([1.0, 0.0, 0.0], (2, 1))
    energies = np.array([300.0, 500.0])
    labels = np.array([0, 1])
    with h5py.File(event_path, "w") as event_file:
        event_file["positions"] = positions
        event_file["directions"] = directions
        event_file["energies"] = energies
        event_file["labels"] = labels

    ml_data = analysis.MLData("ML", "t", "p", "i", event_path)
    ml_data.result = PredictionData(
        predictions=np.zeros((2, 3)),
        targets=np.zeros((2, 3)),
        indices=np.array([0, 1]),
    )
    monkeypatch.setattr(analysis, "USE_FULLY_CONTAINED_SELECTION", True)
    monkeypatch.setattr(analysis, "ANALYSIS_TYPE", "vertex")
    assert (
        analysis.FITQUN_EVENT_VARIABLE_KEYS["label"] in analysis._fitqun_loaded_keys()
    )
    received = {}

    def fake_fully_contained_cut(
        actual_positions,
        actual_directions,
        actual_energies,
        actual_labels,
        **kwargs,
    ):
        received.update(kwargs)
        np.testing.assert_array_equal(actual_positions, positions)
        np.testing.assert_array_equal(actual_directions, directions)
        np.testing.assert_array_equal(actual_energies, energies)
        np.testing.assert_array_equal(actual_labels, labels)
        return np.array([True, False])

    monkeypatch.setattr(analysis, "fully_contained_cut", fake_fully_contained_cut)
    event_variables = analysis._ml_event_variables(
        ml_data,
        required_keys=("positions", "directions", "true_energy"),
    )
    selection = analysis.apply_event_selections(event_variables)

    np.testing.assert_array_equal(selection, [True, False])
    assert received == {
        "detector_radius": analysis.DETECTOR_CONFIG.radius_cm,
        "detector_half_height": analysis.DETECTOR_CONFIG.half_height_cm,
        "axis": analysis.DETECTOR_AXIS,
        "range_scale": analysis.FULLY_CONTAINED_RANGE_SCALE,
        "threshold_energy": analysis.FULLY_CONTAINED_THRESHOLD_ENERGY_MEV,
    }


def test_common_event_selection_uses_fitqun_rows_and_ml_indices(monkeypatch) -> None:
    ml_one = analysis.MLData("one", "t", "p", "i", "d")
    ml_one.result = PredictionData(
        predictions=np.zeros((3, 3)),
        targets=np.zeros((3, 3)),
        indices=np.array([0, 2, 4]),
    )
    ml_two = analysis.MLData("two", "t", "p", "i", "d")
    ml_two.result = PredictionData(
        predictions=np.zeros((2, 3)),
        targets=np.zeros((2, 3)),
        indices=np.array([2, 3]),
    )
    fitqun = analysis.FitQunData("fiTQun", "unused.h5")
    fitqun.result = {"positions": np.zeros((5, 3))}
    monkeypatch.setattr(analysis, "USE_COMMON_EVENT_SELECTION", True)

    common = analysis._common_source_indices([ml_one, ml_two], fitqun)

    np.testing.assert_array_equal(common, [2])


def test_main_loads_ml_and_root_fitqun_inputs(tmp_path, monkeypatch, caplog) -> None:
    caplog.set_level(analysis.logging.INFO)
    targets_path = tmp_path / "targets.npy"
    predictions_path = tmp_path / "predictions.npy"
    indices_path = tmp_path / "indices.npy"
    np.save(targets_path, np.zeros((2, 3)))
    np.save(predictions_path, np.ones((2, 3)))
    np.save(indices_path, np.array([1, 0]))

    source_path = tmp_path / "source.h5"
    fitqun_path = tmp_path / "fitqun.h5"
    for path in (source_path, fitqun_path):
        with h5py.File(path, "w") as data_file:
            data_file["positions"] = np.zeros((2, 3))
            data_file["directions"] = np.tile([0.0, 0.0, 1.0], (2, 1))
            data_file["energies"] = np.array([100.0, 200.0])
            data_file["fitqun/e_1rpos"] = np.ones((2, 3))

    ml_data = analysis.MLData(
        "test",
        targets_path,
        predictions_path,
        indices_path,
        source_path,
    )
    fitqun_data = analysis.FitQunData("fiTQun", fitqun_path)
    captured = {}
    monkeypatch.setattr(analysis, "ml_datasets", [ml_data])
    monkeypatch.setattr(analysis, "fitqun_data", fitqun_data)
    monkeypatch.setattr(analysis, "ANALYSIS_TYPE", "vertex")
    monkeypatch.setattr(
        analysis,
        "run_analysis",
        lambda **kwargs: captured.update(kwargs),
    )

    analysis.main()

    np.testing.assert_array_equal(ml_data.indices, [1, 0])
    np.testing.assert_array_equal(ml_data.predictions, np.ones((2, 3)))
    assert "positions" in fitqun_data.result
    assert "Starting vertex analysis" in caplog.text
    assert "Loaded ML dataset test: 2 events" in caplog.text


def test_run_analysis_accepts_ml_only_and_fitqun_only(monkeypatch, caplog) -> None:
    caplog.set_level(analysis.logging.INFO)
    calls = []
    monkeypatch.setattr(
        analysis,
        "run_vertex_analysis",
        lambda ml_datasets, fitqun_data: calls.append((ml_datasets, fitqun_data)),
    )

    ml_datasets = [object()]
    analysis.run_analysis(ml_datasets, None, "vertex")
    fitqun_data = object()
    analysis.run_analysis([], fitqun_data, "vertex")

    assert calls == [(ml_datasets, None), ([], fitqun_data)]
    assert "Skipping fiTQun analysis" in caplog.text
    assert "Skipping ML analysis" in caplog.text


def test_run_analysis_requires_at_least_one_input() -> None:
    with pytest.raises(ValueError, match="at least one ML dataset or fiTQun input"):
        analysis.run_analysis([], None, "vertex")


def _make_method_inputs(tmp_path, predictions, targets):
    event_count = len(targets)
    positions = np.zeros((event_count, 3))
    positions[:, 0] = np.linspace(-500.0, 500.0, event_count)
    directions = np.tile([0.0, 0.0, 1.0], (event_count, 1))
    energies = np.linspace(100.0, 500.0, event_count)
    source_path = tmp_path / "source-events.h5"
    with h5py.File(source_path, "w") as event_file:
        event_file["positions"] = positions
        event_file["directions"] = directions
        event_file["energies"] = energies

    ml_data = analysis.MLData(
        "GAT",
        "unused-targets.npy",
        "unused-predictions.npy",
        "unused-indices.npy",
        source_path,
    )
    ml_data.result = PredictionData(
        predictions=np.asarray(predictions),
        targets=np.asarray(targets),
        indices=np.arange(event_count),
    )
    fitqun_data = analysis.FitQunData("fiTQun", "unused-fitqun.h5")
    fitqun_data.result = {
        "positions": positions,
        "directions": directions,
        "energies": energies,
    }
    return ml_data, fitqun_data, positions, directions, energies


def _configure_small_analysis(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(analysis, "OUTPUT_DIRECTORY", tmp_path)
    monkeypatch.setattr(analysis, "SHOW_FIGURES", False)
    monkeypatch.setattr(analysis, "BOOTSTRAP_SAMPLES", 5)
    monkeypatch.setattr(analysis, "BOOTSTRAP_MINIMUM_EVENTS", 3)
    monkeypatch.setattr(analysis, "DEPENDENCE_MINIMUM_EVENTS", 2)


def test_vertex_analysis_runs_with_either_input_source(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    caplog.set_level(analysis.logging.INFO)
    event_count = 8
    event_path = tmp_path / "events.h5"
    with h5py.File(event_path, "w") as event_file:
        event_file["positions"] = np.zeros((event_count, 3))
        event_file["directions"] = np.tile([0.0, 0.0, 1.0], (event_count, 1))
        event_file["energies"] = np.linspace(100.0, 500.0, event_count)

    targets = np.full((event_count, 3), 0.5)
    predictions = targets + np.linspace(-0.02, 0.02, event_count)[:, None]
    ml_data = analysis.MLData("ML", "unused", "unused", "unused", event_path)
    ml_data.result = PredictionData(
        predictions=predictions,
        targets=targets,
        indices=np.arange(event_count),
    )
    minimum, maximum = analysis.vertex_normalization_range(analysis.DETECTOR_CONFIG)
    truth_positions = analysis.inverse_minmax_normalize(
        targets,
        minimum=minimum,
        maximum=maximum,
    )
    reconstructed_positions = analysis.inverse_minmax_normalize(
        predictions,
        minimum=minimum,
        maximum=maximum,
    )
    fitqun_data = analysis.FitQunData("fiTQun", "unused")
    fitqun_data.result = {
        "positions": truth_positions,
        "fitqun/e_1rpos": reconstructed_positions,
        "directions": np.tile([0.0, 0.0, 1.0], (event_count, 1)),
        "energies": np.linspace(100.0, 500.0, event_count),
    }
    _configure_small_analysis(tmp_path, monkeypatch)

    analysis.run_analysis([ml_data], None, "vertex")
    analysis.run_analysis([], fitqun_data, "vertex")

    assert (tmp_path / "ML_vertex_truth_vs_prediction.png").is_file()
    assert (tmp_path / "fiTQun_vertex_truth_vs_prediction.png").is_file()
    assert "Skipping fiTQun analysis" in caplog.text
    assert "Skipping ML analysis" in caplog.text


def test_energy_analysis_runs_with_configured_total_energy_keys(
    tmp_path,
    monkeypatch,
) -> None:
    targets = np.linspace(100.0, 500.0, 8)
    predictions = targets + np.linspace(-5.0, 5.0, 8)
    ml_data, fitqun_data, positions, directions, energies = _make_method_inputs(
        tmp_path,
        predictions,
        targets,
    )
    fitqun_data.result["fitqun/e_energy"] = targets + 2.0
    monkeypatch.setattr(analysis, "ENERGY_QUANTITY", "total_energy")
    monkeypatch.setattr(analysis, "ENERGY_OUTPUT_NORMALIZED", False)
    monkeypatch.setattr(
        analysis,
        "FITQUN_RECO_ENERGY_KEYS",
        {"total_energy": "fitqun/e_energy"},
    )
    _configure_small_analysis(tmp_path, monkeypatch)

    analysis.run_energy_analysis([ml_data], fitqun_data)

    assert (tmp_path / "total_energy_residual_distributions.png").is_file()
    assert (tmp_path / "total_energy_resolution_vs_true_energy.png").is_file()


def test_fiqun_energy_quantities_are_configurable(monkeypatch) -> None:
    result = {
        "truth_total": np.array([4.0]),
        "reco_total": np.array([5.0]),
        "truth_momentum": np.array([6.0]),
        "reco_momentum": np.array([7.0]),
        "truth_visible": np.array([8.0]),
        "reco_visible": np.array([9.0]),
    }
    truth_keys = {
        "total_energy": "truth_total",
        "momentum": "truth_momentum",
        "visible_energy": "truth_visible",
    }
    reco_keys = {
        "total_energy": "reco_total",
        "momentum": "reco_momentum",
        "visible_energy": "reco_visible",
    }
    monkeypatch.setattr(analysis, "FITQUN_TRUTH_ENERGY_KEYS", truth_keys)
    monkeypatch.setattr(analysis, "FITQUN_RECO_ENERGY_KEYS", reco_keys)

    for quantity, expected_truth, expected_prediction in (
        ("total_energy", 4.0, 5.0),
        ("momentum", 6.0, 7.0),
        ("visible_energy", 8.0, 9.0),
    ):
        monkeypatch.setattr(analysis, "ENERGY_QUANTITY", quantity)
        assert analysis._fitqun_energy_values(result, truth=True)[0] == expected_truth
        assert (
            analysis._fitqun_energy_values(result, truth=False)[0]
            == expected_prediction
        )


def test_direction_analysis_runs_with_root_fiqun_directions(
    tmp_path,
    monkeypatch,
) -> None:
    targets = np.tile([0.0, 0.0, 1.0], (8, 1))
    predictions = np.tile([0.1, 0.0, 0.995], (8, 1))
    ml_data, fitqun_data, _, directions, _ = _make_method_inputs(
        tmp_path,
        predictions,
        targets,
    )
    fitqun_data.result[analysis.FITQUN_TRUTH_DIRECTIONS_KEY] = directions
    fitqun_data.result[analysis.FITQUN_RECONSTRUCTED_DIRECTIONS_KEY] = predictions
    monkeypatch.setattr(analysis, "DIRECTION_OUTPUT_NORMALIZED", False)
    _configure_small_analysis(tmp_path, monkeypatch)

    analysis.run_direction_analysis([ml_data], fitqun_data)

    assert (tmp_path / "direction_residual_distributions.png").is_file()
    assert (tmp_path / "direction_resolution_vs_towall.png").is_file()
    profile_file = np.load(tmp_path / analysis.DIRECTION_PROFILE_DATA_FILENAME)
    assert "wall/GAT/theta/bias/counts" in profile_file
    assert "wall/GAT/opening_angle/bias/counts" not in profile_file


def test_classification_analysis_runs_with_configured_nll_hypotheses(
    tmp_path,
    monkeypatch,
) -> None:
    targets = np.array([0, 1] * 4)
    predictions = np.column_stack((1.0 - targets, targets)).astype(float)
    ml_data, fitqun_data, _, _, _ = _make_method_inputs(
        tmp_path,
        predictions,
        targets,
    )
    fitqun_data.result["labels"] = targets
    fitqun_data.result["fitqun/class0_nll"] = np.where(targets == 0, 0.1, 2.0)
    fitqun_data.result["fitqun/class1_nll"] = np.where(targets == 1, 0.1, 2.0)
    monkeypatch.setattr(analysis, "CLASS_LABELS", (0, 1))
    monkeypatch.setattr(
        analysis,
        "FITQUN_CLASSIFICATION_KEYS",
        {
            0: "fitqun/class0_nll",
            1: "fitqun/class1_nll",
        },
    )
    monkeypatch.setattr(analysis, "FITQUN_SCORE_PREFERENCE", "minimum")
    _configure_small_analysis(tmp_path, monkeypatch)
    saved_figures = []
    save_figure = analysis._save_figure

    def capture_figure(figure, filename):
        save_figure(figure, filename)
        saved_figures.append((filename, figure))

    monkeypatch.setattr(analysis, "_save_figure", capture_figure)

    analysis.run_classification_analysis([ml_data], fitqun_data)

    assert (tmp_path / "GAT_confusion_matrix_counts.png").is_file()
    assert (tmp_path / "classification_efficiency_purity_vs_true_energy.png").is_file()
    assert (tmp_path / "classification_mispid_vs_wall.png").is_file()
    assert (tmp_path / analysis.CLASSIFICATION_PROFILE_DATA_FILENAME).is_file()
    for filename in (
        "classification_efficiency_purity_vs_wall.png",
        "classification_mispid_vs_wall.png",
    ):
        figure = next(
            item for saved_name, item in saved_figures if saved_name == filename
        )
        assert len(figure.axes) == 4
        for count_axis in figure.axes[2:]:
            assert count_axis.get_ylabel() == "Events / bin"
            assert count_axis.patches
        assert "mean=" in figure.axes[0].get_legend_handles_labels()[1][0]
