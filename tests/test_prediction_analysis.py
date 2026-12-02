import h5py
import numpy as np

from analysis_tools.analysis import PredictionAnalysis
from analysis_tools.io import FitQunKeys, PredictionData


def test_auto_evaluation_skips_ambiguous_vector_regression() -> None:
    data = PredictionAnalysis(
        data=PredictionData(
            predictions=np.zeros((2, 3)),
            targets=np.ones((2, 3)),
        )
    )

    assert data.evaluate()["task"] == "skipped"
    result = data.evaluate(task="vertex")
    assert result["task"] == "vertex"
    np.testing.assert_allclose(result["errors"], np.sqrt(3.0))


def test_classification_evaluation_and_event_correlations() -> None:
    analysis = PredictionAnalysis(
        data=PredictionData(
            predictions=np.array([[4.0, 0.0], [0.0, 4.0], [1.0, 0.0]]),
            targets=np.array([0, 1, 1]),
        ),
        event_data={"energy": np.array([1.0, 2.0, 3.0])},
    )

    result = analysis.evaluate(class_labels=np.array([0, 1]))
    assert result["task"] == "classification"
    assert result["accuracy"] == 2 / 3
    assert "energy" in analysis.event_correlations(result["errors"])


def test_from_files_aligns_event_data_by_indices(tmp_path) -> None:
    predictions_path = tmp_path / "preds.npy"
    targets_path = tmp_path / "targets.npy"
    indices_path = tmp_path / "indices.npy"
    event_path = tmp_path / "events.hy"
    np.save(predictions_path, [1.0, 2.0])
    np.save(targets_path, [0.0, 1.0])
    np.save(indices_path, [2, 0])
    with h5py.File(event_path, "w") as file:
        file.create_dataset("energy", data=[10.0, 20.0, 30.0])
        file.create_dataset("event_hits_index", data=[0, 2, 3])
        file.create_dataset("hit_pmt", data=[1, 2, 3, 4])
        file.create_dataset("pmt_positions", data=np.zeros((5, 3)))

    analysis = PredictionAnalysis.from_files(
        predictions_path,
        targets_path,
        indices_path=indices_path,
        event_path=event_path,
        event_keys=("energy",),
        event_display_keys=("event_hits_index", "hit_pmt", "pmt_positions"),
    )

    np.testing.assert_array_equal(analysis.event_data["energy"], [30.0, 10.0])
    np.testing.assert_array_equal(
        analysis.raw_event_data["event_hits_index"],
        [0, 2, 3],
    )


def test_select_split_matches_original_source_indices(tmp_path) -> None:
    source_indices = np.array([5_827_534, 5_827_589, 5_827_632])
    analysis = PredictionAnalysis(
        data=PredictionData(
            predictions=np.array([[1.0], [2.0], [3.0]]),
            targets=np.array([[0.0], [1.0], [2.0]]),
            indices=source_indices,
        ),
        event_data={"energy": np.array([100.0, 200.0, 300.0])},
    )
    split_path = tmp_path / "recut.npz"
    np.savez(
        split_path,
        train_idxs=[5_827_534],
        val_idxs=[5_827_632],
        test_idxs=[5_827_589],
    )

    selected = analysis.select_split(split_path, split="test")

    np.testing.assert_array_equal(selected.data.indices, [5_827_589])
    np.testing.assert_array_equal(selected.data.predictions, [[2.0]])
    np.testing.assert_array_equal(selected.event_data["energy"], [200.0])


def test_select_split_assumes_row_order_without_indices(tmp_path) -> None:
    analysis = PredictionAnalysis(
        data=PredictionData(
            predictions=np.array([[1.0], [2.0], [3.0]]),
            targets=np.array([[0.0], [1.0], [2.0]]),
        ),
    )
    split_path = tmp_path / "split.npz"
    np.savez(
        split_path,
        train_idxs=[0],
        val_idxs=[2],
        test_idxs=[1],
    )

    selected = analysis.select_split(split_path, split="test")

    np.testing.assert_array_equal(selected.data.indices, [1])
    np.testing.assert_array_equal(selected.data.predictions, [[2.0]])


def test_from_fitqun_reads_hy_and_evaluates_binary_baseline(tmp_path) -> None:
    path = tmp_path / "fitqun.hy"
    with h5py.File(path, "w") as file:
        file.create_dataset("multi/labels", data=[0, 1, 2])
        file.create_dataset("multi/positions", data=np.zeros((3, 3)))
        file.create_dataset("multi/directions", data=np.tile([1.0, 0.0, 0.0], (3, 1)))
        file.create_dataset("multi/energies", data=[1.0, 2.0, 3.0])
        file.create_dataset("fitqun/e_1rnll", data=[5.0, 1.0, 2.0])
        file.create_dataset("fitqun/mu_1rnll", data=[1.0, 5.0, 3.0])
        file.create_dataset("fitqun/e_1rmom", data=[1.0, 1.0, 1.0])

    analysis = PredictionAnalysis.from_fitqun(
        path,
        keys=FitQunKeys(),
    )
    result = analysis.evaluate(apply_softmax=False)

    assert result["task"] == "classification"
    assert result["event_count"] == 2
    assert result["accuracy"] == 1.0
