import numpy as np
import pytest

from analysis_tools.physics import (
    Particle,
    electron_shower_depth,
    energy_to_momentum,
    estimate_particle_range,
    fit_momentum_to_range,
    momentum_to_energy,
    quadratic_range,
)


def test_quadratic_range() -> None:
    momentum = np.array([0.0, 1.0, 2.0])

    actual = quadratic_range(
        momentum,
        1.0,
        2.0,
        3.0,
    )

    expected = np.array(
        [
            1.0,
            6.0,
            17.0,
        ]
    )

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_fit_momentum_to_range_returns_finite_parameters() -> None:
    muon_parameters, electron_parameters = fit_momentum_to_range()

    assert muon_parameters.shape == (3,)
    assert electron_parameters.shape == (3,)

    assert np.all(np.isfinite(muon_parameters))
    assert np.all(np.isfinite(electron_parameters))


def test_fit_momentum_to_range_is_cached() -> None:
    first_muon, first_electron = fit_momentum_to_range()
    second_muon, second_electron = fit_momentum_to_range()

    assert first_muon is second_muon
    assert first_electron is second_electron


def test_electron_shower_depth() -> None:
    energy = np.array(
        [
            10.0,
            20.0,
            40.0,
        ]
    )

    actual = electron_shower_depth(energy)

    expected = np.array(
        [
            0.0,
            36.0,
            72.0,
        ]
    )

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_estimate_muon_range_uses_muon_fit() -> None:
    threshold_energy = 160.0

    threshold_momentum = energy_to_momentum(
        [threshold_energy],
        [Particle.MUON],
    )[0]

    fitted_momentum = 300.0
    original_momentum = fitted_momentum + threshold_momentum

    energy = momentum_to_energy(
        [original_momentum],
        [Particle.MUON],
    )

    actual = estimate_particle_range(
        energy,
        [Particle.MUON],
        threshold_energy=threshold_energy,
    )

    muon_parameters, _ = fit_momentum_to_range()

    expected = quadratic_range(
        [fitted_momentum],
        *muon_parameters,
    )

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_estimate_charged_pion_range_uses_muon_fit() -> None:
    threshold_energy = 160.0

    threshold_momentum = energy_to_momentum(
        [threshold_energy],
        [Particle.MUON],
    )[0]

    fitted_momentum = 300.0
    original_momentum = fitted_momentum + threshold_momentum

    energy = momentum_to_energy(
        [original_momentum],
        [Particle.CHARGED_PION],
    )

    actual = estimate_particle_range(
        energy,
        [Particle.CHARGED_PION],
        threshold_energy=threshold_energy,
    )

    muon_parameters, _ = fit_momentum_to_range()

    expected = quadratic_range(
        [fitted_momentum],
        *muon_parameters,
    )

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_estimate_electron_range_uses_larger_value() -> None:
    threshold_energy = 160.0

    threshold_momentum = energy_to_momentum(
        [threshold_energy],
        [Particle.MUON],
    )[0]

    fitted_momentum = np.array(
        [
            50.0,
            500.0,
        ]
    )

    original_momentum = fitted_momentum + threshold_momentum

    energy = momentum_to_energy(
        original_momentum,
        [
            Particle.ELECTRON,
            Particle.ELECTRON,
        ],
    )

    actual = estimate_particle_range(
        energy,
        [
            Particle.ELECTRON,
            Particle.ELECTRON,
        ],
        threshold_energy=threshold_energy,
    )

    _, electron_parameters = fit_momentum_to_range()

    fitted_range = quadratic_range(
        fitted_momentum,
        *electron_parameters,
    )

    shower_depth = electron_shower_depth(energy)

    expected = np.maximum(
        fitted_range,
        shower_depth,
    )

    np.testing.assert_allclose(
        actual,
        expected,
    )


def test_estimate_particle_range_handles_mixed_labels() -> None:
    labels = np.array(
        [
            Particle.MUON,
            Particle.ELECTRON,
            Particle.CHARGED_PION,
        ]
    )

    momenta = np.array(
        [
            500.0,
            500.0,
            500.0,
        ]
    )

    energies = momentum_to_energy(
        momenta,
        labels,
    )

    actual = estimate_particle_range(
        energies,
        labels,
    )

    assert actual.shape == (3,)
    assert np.all(np.isfinite(actual))


def test_estimate_particle_range_rejects_unsupported_label() -> None:
    with pytest.raises(
        ValueError,
        match="labels 0, 1, and 2",
    ):
        estimate_particle_range(
            energies=[1000.0],
            labels=[3],
        )


def test_estimate_particle_range_rejects_length_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="lengths do not match",
    ):
        estimate_particle_range(
            energies=[500.0, 600.0],
            labels=[Particle.MUON],
        )
