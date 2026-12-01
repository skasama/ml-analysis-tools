from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import curve_fit

from analysis_tools.data import (
    as_integer_array,
    as_scalar_array,
    validate_same_length,
)
from analysis_tools.physics import energy_to_momentum


def quadratic_range(
    momentum: ArrayLike,
    a: float,
    b: float,
    c: float,
) -> NDArray[np.float64]:
    """Evaluate a quadratic momentum-to-range relation."""
    momentum = np.asarray(momentum, dtype=float)

    return a + b * momentum + c * momentum**2


@lru_cache(maxsize=1)
def fit_momentum_to_range() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Fit the momentum-to-range relations from runner_util.py.

    Returns
    -------
    muon_parameters
        Parameters of the muon quadratic fit.
    electron_parameters
        Parameters of the electron quadratic fit.
    """
    # Copy from
    # "https://github.com/felix-cormier/t2k_ml_training/blob/main/runner_util.py"
    # by felix-cormier.
    # Copy the muon momentum values from runner_util.py verbatim.
    muon_momentum = np.array(
        [
            47.04,
            56.16,
            68.02,
            85.09,
            100.3,
            152.7,
            176.4,
            221.8,
            286.8,
            391.7,
            494.5,
            899.5,
            1101.0,
            1502.0,
            2103.0,
        ],
        dtype=float,
    )

    # Copy the muon range values from runner_util.py verbatim.
    muon_range = np.array(
        [
            0.6998,
            1.279,
            2.392,
            4.782,
            7.696,
            22.61,
            31.24,
            49.68,
            78.94,
            129.1,
            179.6,
            377.1,
            473.2,
            661.1,
            935.3,
        ],
        dtype=float,
    )

    # Copy the electron momentum values from runner_util.py verbatim.
    electron_momentum = np.array(
        [
            1.00e01,
            1.25e01,
            1.50e01,
            1.75e01,
            2.00e01,
            2.50e01,
            3.00e01,
            3.50e01,
            4.00e01,
            4.50e01,
            5.00e01,
            5.50e01,
            6.00e01,
            7.00e01,
            8.00e01,
            9.00e01,
            1.00e02,
            1.25e02,
            1.50e02,
            1.75e02,
            2.00e02,
            2.50e02,
            3.00e02,
            3.50e02,
            4.00e02,
            4.50e02,
            5.00e02,
            5.50e02,
            6.00e02,
            7.00e02,
            8.00e02,
            9.00e02,
            1.00e03,
        ],
        dtype=float,
    )

    # Copy the electron range values from runner_util.py verbatim.
    electron_range = np.array(
        [
            4.98e00,
            6.12e00,
            7.22e00,
            8.29e00,
            9.32e00,
            1.13e01,
            1.32e01,
            1.50e01,
            1.67e01,
            1.83e01,
            1.98e01,
            2.13e01,
            2.28e01,
            2.55e01,
            2.80e01,
            3.04e01,
            3.26e01,
            3.76e01,
            4.20e01,
            4.60e01,
            4.96e01,
            5.58e01,
            6.12e01,
            6.58e01,
            7.00e01,
            7.37e01,
            7.71e01,
            8.01e01,
            8.30e01,
            8.81e01,
            9.26e01,
            9.66e01,
            1.00e02,
        ],
        dtype=float,
    )

    initial_parameters = [0.05, 0.05, 0.05]

    muon_parameters, _ = curve_fit(
        quadratic_range,
        muon_momentum,
        muon_range,
        p0=initial_parameters,
    )

    electron_parameters, _ = curve_fit(
        quadratic_range,
        electron_momentum,
        electron_range,
        p0=initial_parameters,
    )

    return muon_parameters, electron_parameters


def electron_shower_depth(
    energy: ArrayLike,
) -> NDArray[np.float64]:
    """
    Calculate the electron shower depth used in runner_util.py.

    Energy must be given in MeV. The returned distance is in cm.
    """
    energy = np.asarray(energy, dtype=float)

    return 36.0 * np.log2(energy / 10.0)


def estimate_particle_range(
    energies: ArrayLike,
    labels: ArrayLike,
    *,
    threshold_energy: float = 160.0,
) -> NDArray[np.float64]:
    """
    Estimate particle ranges using the runner_util.py procedure.

    Particle labels:
        0: muon
        1: electron
        2: charged pion

    Notes
    -----
    This intentionally reproduces the original implementation:

    - energies are interpreted as total energy in MeV;
    - the momentum of a 160 MeV muon is subtracted from all momenta;
    - the muon range fit is also used for charged pions;
    - electron range is the larger of the fitted range and shower depth.
    """
    energies = as_scalar_array(
        energies,
        name="energies",
    ).astype(float)

    labels = as_integer_array(
        labels,
        name="labels",
    )

    validate_same_length(energies, labels)

    supported_labels = np.isin(labels, [0, 1, 2])

    if not np.all(supported_labels):
        unsupported_labels = np.unique(labels[~supported_labels])

        raise ValueError(
            "Particle-range estimation supports only labels "
            f"0, 1, and 2. Found {unsupported_labels.tolist()}."
        )

    # Use the repository's existing total-energy-to-momentum conversion.
    momenta = energy_to_momentum(
        energies,
        labels,
    )

    # Reproduce the original subtraction of the momentum corresponding
    # to a 160 MeV muon.
    threshold_momentum = energy_to_momentum(
        np.array([threshold_energy]),
        np.array([0]),
    )[0]

    momenta = momenta - threshold_momentum

    muon_parameters, electron_parameters = fit_momentum_to_range()

    ranges = np.zeros(len(labels), dtype=float)

    muon_or_pion_mask = (labels == 0) | (labels == 2)
    electron_mask = labels == 1

    ranges[muon_or_pion_mask] = quadratic_range(
        momenta[muon_or_pion_mask],
        *muon_parameters,
    )

    fitted_electron_range = quadratic_range(
        momenta[electron_mask],
        *electron_parameters,
    )

    shower_depth = electron_shower_depth(
        energies[electron_mask],
    )

    ranges[electron_mask] = np.maximum(
        fitted_electron_range,
        shower_depth,
    )

    return ranges
