"""Independent checks for the sampling and integration primitives."""
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core import (  # noqa: E402
    DETERMINISTIC_METHODS,
    RANDOM_METHODS,
    effective_dimensions,
    evaluate,
    first_primes,
    halton,
    radical_inverse,
    seed_for,
    truth,
    variance,
    points,
)


@pytest.mark.parametrize(
    ("base", "indices", "expected"),
    [
        (2, np.arange(10), [0, .5, .25, .75, .125, .625, .375, .875, .0625, .5625]),
        (3, np.arange(10), [0, 1/3, 2/3, 1/9, 4/9, 7/9, 2/9, 5/9, 8/9, 1/27]),
        (5, np.array([0, 1, 4, 5, 24, 25]), [0, .2, .8, .04, .96, .008]),
    ],
)
def test_radical_inverse_known_values(base, indices, expected):
    np.testing.assert_allclose(radical_inverse(indices, base), expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("dimension", "count", "start"),
    [(1, 9, 0), (2, 13, 4), (5, 17, 7), (8, 6, 19)],
)
def test_hand_halton_matches_scipy_unscrambled(dimension, count, start):
    reference = qmc.Halton(dimension, scramble=False)
    if start:
        reference.fast_forward(start)
    expected = reference.random(count)
    actual = halton(count, dimension, start=start)
    assert actual.shape == (count, dimension)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


def _unit_cube_gauss_legendre(dimension, order=3):
    nodes, node_weights = np.polynomial.legendre.leggauss(order)
    nodes = (nodes + 1.0) / 2.0
    node_weights = node_weights / 2.0
    coordinate_mesh = np.meshgrid(*([nodes] * dimension), indexing="ij")
    weight_mesh = np.meshgrid(*([node_weights] * dimension), indexing="ij")
    coordinates = np.column_stack([axis.ravel() for axis in coordinate_mesh])
    tensor_weights = np.prod(np.stack(weight_mesh, axis=0), axis=0).ravel()
    return coordinates, tensor_weights


@pytest.mark.parametrize("kind", ["decay", "equal"])
def test_gauss_legendre_tensor_integrals_match_smooth_truth_and_variance(kind):
    dimension = 4
    coordinates, quadrature_weights = _unit_cube_gauss_legendre(dimension)
    values = evaluate(kind, coordinates)
    integral = float(np.dot(quadrature_weights, values))
    second_moment_variance = float(np.dot(quadrature_weights, (values - integral) ** 2))

    assert integral == pytest.approx(1.0, abs=1e-13)
    assert truth(kind) == pytest.approx(integral, abs=1e-13)
    assert variance(kind, dimension) == pytest.approx(second_moment_variance, abs=1e-13)


def test_first_primes_are_the_expected_initial_primes():
    assert first_primes(8) == [2, 3, 5, 7, 11, 13, 17, 19]


def test_step_indicator_is_complementary_away_from_boundary_and_excludes_boundary():
    points_above = np.array([[.75, .75], [.2, .4], [.25, .5], [.9, .2]])
    points_below = 1.0 - points_above
    above_values = evaluate("step", points_above)
    below_values = evaluate("step", points_below)

    np.testing.assert_array_equal(above_values + below_values, np.ones(len(points_above)))

    boundary = np.array([[.25, .75], [.5, .5], [.1, .9]])
    np.testing.assert_array_equal(evaluate("step", boundary), np.zeros(len(boundary)))


def test_shift_indicator_excludes_exact_boundary_and_matches_triangle_area():
    threshold = .8
    test_points = np.array(
        [
            [threshold, 0.0],
            [np.nextafter(threshold, 0.0), 0.0],
            [np.nextafter(threshold, 1.0), 0.0],
            [.5, .5],
        ]
    )
    np.testing.assert_array_equal(evaluate("shift", test_points), [0.0, 0.0, 1.0, 1.0])

    # The omitted region is the right triangle with legs 0.8, so the integral is 1 - 0.8^2/2.
    geometric_area = 1.0 - threshold**2 / 2.0
    assert truth("shift") == pytest.approx(geometric_area, abs=1e-15)

    # A midpoint tensor rule gives an independent numerical integral for this discontinuous region.
    side = 512
    midpoints = (np.arange(side) + 0.5) / side
    grid_x, grid_y = np.meshgrid(midpoints, midpoints, indexing="ij")
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    midpoint_integral = float(evaluate("shift", grid).mean())
    assert midpoint_integral == pytest.approx(geometric_area, abs=1.0 / side)


def test_sobol_dyadic_projection_has_one_point_per_elementary_rectangle():
    m = 5
    sample = points("Sobol", m, 3)
    assert sample.shape == (2**m, 3)

    # A (0,m,2)-net has one point in each 2^-2 by 2^-3 box in its first two coordinates.
    bins_x = np.floor(sample[:, 0] * 4).astype(int)
    bins_y = np.floor(sample[:, 1] * 8).astype(int)
    occupied = np.bincount(bins_x * 8 + bins_y, minlength=4 * 8)
    np.testing.assert_array_equal(occupied, np.ones(4 * 8, dtype=int))

    for column in range(sample.shape[1]):
        marginal_bins = np.floor(sample[:, column] * (2**m)).astype(int)
        np.testing.assert_array_equal(
            np.bincount(marginal_bins, minlength=2**m),
            np.ones(2**m, dtype=int),
        )


def test_randomized_sobol_is_reproducible_and_changes_with_seed():
    first = points("RSobol", 6, 4, seed=731)
    repeat = points("RSobol", 6, 4, seed=731)
    different_seed = points("RSobol", 6, 4, seed=732)

    np.testing.assert_array_equal(first, repeat)
    assert not np.array_equal(first, different_seed)


def test_seed_for_is_unique_over_experiment_design_combinations():
    methods = RANDOM_METHODS + DETERMINISTIC_METHODS
    cases = [
        (20261117, dimension, method, replicate)
        for dimension in (2, 10, 50)
        for method in methods
        for replicate in range(4)
    ]
    generated = [seed_for(*case) for case in cases]

    assert len(set(generated)) == len(cases)
    assert [seed_for(*case) for case in cases] == generated


def _enumerated_effective_dimensions(kind, dimension, fraction):
    if kind == "decay":
        factor_weights = [1.0 / (i + 1) ** 2 for i in range(dimension)]
    elif kind == "equal":
        factor_weights = [1.0 / math.sqrt(dimension)] * dimension
    else:
        raise AssertionError(f"unexpected kind: {kind}")
    component_variances = [w * w / 12.0 for w in factor_weights]
    total_variance = math.prod(1.0 + z for z in component_variances) - 1.0

    truncation = next(
        s
        for s in range(1, dimension + 1)
        if (math.prod(1.0 + z for z in component_variances[:s]) - 1.0)
        / total_variance
        >= fraction
    )

    accumulated = 0.0
    superposition = None
    for order in range(1, dimension + 1):
        for subset in combinations(range(dimension), order):
            accumulated += math.prod(component_variances[i] for i in subset)
        if accumulated / total_variance >= fraction:
            superposition = order
            break
    assert superposition is not None
    return truncation, superposition


@pytest.mark.parametrize("kind", ["decay", "equal"])
@pytest.mark.parametrize("dimension", [3, 5])
@pytest.mark.parametrize("fraction", [.75, .99])
def test_effective_dimensions_match_independent_subset_enumeration(kind, dimension, fraction):
    assert effective_dimensions(kind, dimension, fraction) == _enumerated_effective_dimensions(
        kind, dimension, fraction
    )
