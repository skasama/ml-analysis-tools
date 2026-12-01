import numpy as np
import pytest

import analysis_tools.splitting.cuts as cuts_module
from analysis_tools.physics import (
    Particle,
    momentum_to_energy,
)
from analysis_tools.splitting import (
    combine_cuts,
    energy_cut,
    fully_contained_cut,
    hit_count_cut,
    keep_event_cut,
    label_cut,
    label_dependent_momentum_cut,
    label_dependent_range_cut,
    momentum_cut,
    range_cut,
    towall_cut,
    valid_data_cut,
    wall_cut,
)


def test_valid_data_cut() -> None:
    mask = valid_data_cut(
        [1.0, np.nan, 3.0],
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [np.inf, 0.0, 0.0],
        ],
    )

    np.testing.assert_array_equal(
        mask,
        [True, False, False],
    )


def test_label_cut() -> None:
    mask = label_cut(
        [0, 1, 2, 1],
        allowed_labels=[0, 2],
    )

    np.testing.assert_array_equal(
        mask,
        [True, False, True, False],
    )


def test_hit_count_cut_is_inclusive() -> None:
    mask = hit_count_cut(
        [99, 100, 200, 201],
        minimum=100,
        maximum=200,
    )

    np.testing.assert_array_equal(
        mask,
        [False, True, True, False],
    )


def test_keep_event_cut() -> None:
    mask = keep_event_cut(
        [1, 0, 1],
    )

    np.testing.assert_array_equal(
        mask,
        [True, False, True],
    )


def test_energy_cut() -> None:
    mask = energy_cut(
        [50.0, 100.0, 200.0],
        minimum=100.0,
    )

    np.testing.assert_array_equal(
        mask,
        [False, True, True],
    )


def test_momentum_cut_from_total_energy() -> None:
    labels = np.array(
        [
            Particle.MUON,
            Particle.ELECTRON,
            Particle.CHARGED_PION,
        ]
    )
    momentum = np.array([50.0, 100.0, 150.0])
    energies = momentum_to_energy(
        momentum,
        labels,
    )

    mask = momentum_cut(
        energies,
        labels,
        energy_type="total",
        minimum=100.0,
    )

    np.testing.assert_array_equal(
        mask,
        [False, True, True],
    )


def test_wall_cut() -> None:
    mask = wall_cut(
        [
            [0.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
        ],
        detector_radius=10.0,
        detector_half_height=20.0,
        minimum=5.0,
    )

    np.testing.assert_array_equal(
        mask,
        [True, False],
    )


def test_towall_cut() -> None:
    mask = towall_cut(
        positions=[
            [0.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
        ],
        directions=[
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        detector_radius=10.0,
        detector_half_height=20.0,
        minimum=5.0,
    )

    np.testing.assert_array_equal(
        mask,
        [True, False],
    )


def test_combine_cuts() -> None:
    mask = combine_cuts(
        [True, True, False],
        [True, False, True],
        [True, True, True],
    )

    np.testing.assert_array_equal(
        mask,
        [True, False, False],
    )


def test_range_cut_rejects_invalid_range() -> None:
    with pytest.raises(
        ValueError,
        match="maximum",
    ):
        range_cut(
            [1.0, 2.0],
            minimum=10.0,
            maximum=5.0,
        )


def test_combine_cuts_rejects_length_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="Array lengths do not match",
    ):
        combine_cuts(
            [True, False],
            [True],
        )


def test_wall_cut_with_y_axis() -> None:
    mask = wall_cut(
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 19.0, 0.0],
        ],
        detector_radius=10.0,
        detector_half_height=20.0,
        axis=1,
        minimum=5.0,
    )

    np.testing.assert_array_equal(
        mask,
        [True, False],
    )


def test_towall_cut_with_y_axis() -> None:
    mask = towall_cut(
        positions=[
            [0.0, 5.0, 0.0],
            [0.0, 19.0, 0.0],
        ],
        directions=[
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        detector_radius=10.0,
        detector_half_height=20.0,
        axis=1,
        minimum=5.0,
    )

    np.testing.assert_array_equal(
        mask,
        [True, False],
    )


def test_fully_contained_cut_compares_towall_with_scaled_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )

    energies = np.array(
        [
            500.0,
            500.0,
            500.0,
        ]
    )

    labels = np.array(
        [
            0,
            1,
            2,
        ]
    )

    # At the detector center with a radial direction,
    # ToWall is 100 cm for all three events.
    #
    # With range_scale=2:
    #
    #   100 > 2 * 49  -> True
    #   100 > 2 * 50  -> False
    #   100 > 2 * 51  -> False
    estimated_ranges = np.array(
        [
            49.0,
            50.0,
            51.0,
        ]
    )

    def mock_estimate_particle_range(
        input_energies: np.ndarray,
        input_labels: np.ndarray,
        *,
        threshold_energy: float,
    ) -> np.ndarray:
        np.testing.assert_allclose(
            input_energies,
            energies,
        )
        np.testing.assert_array_equal(
            input_labels,
            labels,
        )
        assert threshold_energy == pytest.approx(160.0)

        return estimated_ranges

    monkeypatch.setattr(
        cuts_module,
        "estimate_particle_range",
        mock_estimate_particle_range,
    )

    actual = fully_contained_cut(
        positions,
        directions,
        energies,
        labels,
        detector_radius=100.0,
        detector_half_height=200.0,
        range_scale=2.0,
        threshold_energy=160.0,
    )

    expected = np.array(
        [
            True,
            False,
            False,
        ]
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_fully_contained_cut_uses_detector_endcap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    positions = np.array(
        [
            [0.0, 0.0, 80.0],
            [0.0, 0.0, 80.0],
        ]
    )

    directions = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )

    energies = np.array(
        [
            500.0,
            500.0,
        ]
    )

    labels = np.array(
        [
            0,
            0,
        ]
    )

    # The upper endcap is at z=100 cm, so ToWall is 20 cm.
    estimated_ranges = np.array(
        [
            9.0,
            11.0,
        ]
    )

    def mock_estimate_particle_range(
        input_energies: np.ndarray,
        input_labels: np.ndarray,
        *,
        threshold_energy: float,
    ) -> np.ndarray:
        return estimated_ranges

    monkeypatch.setattr(
        cuts_module,
        "estimate_particle_range",
        mock_estimate_particle_range,
    )

    actual = fully_contained_cut(
        positions,
        directions,
        energies,
        labels,
        detector_radius=100.0,
        detector_half_height=100.0,
        range_scale=2.0,
    )

    expected = np.array(
        [
            True,
            False,
        ]
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_fully_contained_cut_rejects_negative_range_scale() -> None:
    with pytest.raises(
        ValueError,
        match="range_scale must be non-negative",
    ):
        fully_contained_cut(
            positions=[[0.0, 0.0, 0.0]],
            directions=[[1.0, 0.0, 0.0]],
            energies=[500.0],
            labels=[0],
            detector_radius=100.0,
            detector_half_height=200.0,
            range_scale=-1.0,
        )


def test_fully_contained_cut_rejects_length_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="lengths do not match",
    ):
        fully_contained_cut(
            positions=[
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            directions=[
                [1.0, 0.0, 0.0],
            ],
            energies=[
                500.0,
                600.0,
            ],
            labels=[
                0,
                1,
            ],
            detector_radius=100.0,
            detector_half_height=200.0,
        )


def test_fully_contained_cut_rejects_positions_outside_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [110.0, 0.0, 0.0],
            [0.0, 0.0, 110.0],
        ]
    )

    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    energies = np.array(
        [
            500.0,
            500.0,
            500.0,
        ]
    )

    labels = np.array(
        [
            0,
            0,
            0,
        ]
    )

    def mock_estimate_particle_range(
        input_energies: np.ndarray,
        input_labels: np.ndarray,
        *,
        threshold_energy: float,
    ) -> np.ndarray:
        # Only the first, inside event should reach range estimation.
        np.testing.assert_allclose(
            input_energies,
            [500.0],
        )
        np.testing.assert_array_equal(
            input_labels,
            [0],
        )

        return np.array([10.0])

    monkeypatch.setattr(
        cuts_module,
        "estimate_particle_range",
        mock_estimate_particle_range,
    )

    actual = fully_contained_cut(
        positions,
        directions,
        energies,
        labels,
        detector_radius=100.0,
        detector_half_height=100.0,
        range_scale=2.0,
    )

    expected = np.array(
        [
            True,
            False,
            False,
        ]
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_fully_contained_cut_handles_all_positions_outside_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Range estimation must not run for outside events.")

    monkeypatch.setattr(
        cuts_module,
        "estimate_particle_range",
        fail_if_called,
    )

    actual = fully_contained_cut(
        positions=[
            [110.0, 0.0, 0.0],
            [0.0, 0.0, 110.0],
        ],
        directions=[
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        energies=[
            500.0,
            500.0,
        ],
        labels=[
            0,
            1,
        ],
        detector_radius=100.0,
        detector_half_height=100.0,
    )

    np.testing.assert_array_equal(
        actual,
        [False, False],
    )


def test_label_dependent_range_cut() -> None:
    values = np.array(
        [
            100.0,
            200.0,
            300.0,
            400.0,
            500.0,
            600.0,
        ]
    )

    labels = np.array(
        [
            0,
            0,
            1,
            1,
            2,
            2,
        ]
    )

    cuts_by_label = {
        0: {
            "minimum": 150.0,
            "maximum": None,
        },
        1: {
            "minimum": 250.0,
            "maximum": 450.0,
        },
        2: {
            "minimum": None,
            "maximum": 550.0,
        },
    }

    actual = label_dependent_range_cut(
        values,
        labels,
        cuts_by_label,
        name="momentum",
    )

    expected = np.array(
        [
            False,  # label 0: 100 < 150
            True,  # label 0: 200 >= 150
            True,  # label 1: 250 <= 300 <= 450
            True,  # label 1: 250 <= 400 <= 450
            True,  # label 2: 500 <= 550
            False,  # label 2: 600 > 550
        ]
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_label_dependent_range_cut_is_inclusive() -> None:
    values = np.array(
        [
            100.0,
            200.0,
        ]
    )

    labels = np.array(
        [
            0,
            0,
        ]
    )

    cuts_by_label = {
        0: {
            "minimum": 100.0,
            "maximum": 200.0,
        },
    }

    actual = label_dependent_range_cut(
        values,
        labels,
        cuts_by_label,
        name="momentum",
    )

    np.testing.assert_array_equal(
        actual,
        [
            True,
            True,
        ],
    )


def test_label_dependent_range_cut_with_disabled_limits() -> None:
    values = np.array(
        [
            100.0,
            200.0,
            300.0,
        ]
    )

    labels = np.array(
        [
            0,
            1,
            2,
        ]
    )

    cuts_by_label = {
        0: {
            "minimum": None,
            "maximum": None,
        },
        1: {
            "minimum": None,
            "maximum": None,
        },
        2: {
            "minimum": None,
            "maximum": None,
        },
    }

    actual = label_dependent_range_cut(
        values,
        labels,
        cuts_by_label,
        name="momentum",
    )

    np.testing.assert_array_equal(
        actual,
        [
            True,
            True,
            True,
        ],
    )


def test_label_dependent_range_cut_rejects_length_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="lengths do not match",
    ):
        label_dependent_range_cut(
            values=[100.0, 200.0],
            labels=[0],
            cuts_by_label={
                0: {
                    "minimum": 100.0,
                    "maximum": None,
                },
            },
            name="momentum",
        )


def test_label_dependent_momentum_cut_from_total_energy() -> None:
    labels = np.array(
        [
            Particle.MUON,
            Particle.MUON,
            Particle.ELECTRON,
            Particle.ELECTRON,
            Particle.CHARGED_PION,
            Particle.CHARGED_PION,
        ]
    )

    momenta = np.array(
        [
            100.0,
            300.0,
            100.0,
            300.0,
            100.0,
            300.0,
        ]
    )

    energies = momentum_to_energy(
        momenta,
        labels,
    )

    cuts_by_label = {
        Particle.MUON: {
            "minimum": 200.0,
            "maximum": None,
        },
        Particle.ELECTRON: {
            "minimum": None,
            "maximum": 200.0,
        },
        Particle.CHARGED_PION: {
            "minimum": 50.0,
            "maximum": 350.0,
        },
    }

    actual = label_dependent_momentum_cut(
        energies,
        labels,
        cuts_by_label,
        energy_type="total",
    )

    expected = np.array(
        [
            False,
            True,
            True,
            False,
            True,
            True,
        ]
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )
