"""Scientific invariants of the corrected, count-specific simulation design."""

import numpy as np
import pytest
from scipy.special import expit

from evaluate.simulated_data import (
    CALIBRATION_SEED, CALIBRATION_SIZE, LEGACY_DESIGN, LOGMEAN_DESIGN,
    cure_linear_predictor, cure_probability, latent_linear_predictor,
    simulate_pcm, simulation_parameters,
)


COUNT_LAWS = [("poisson", None), ("negative_binomial", 0.25), ("negative_binomial", 1.0)]


def coordinates(n, method, seed=119):
    return np.random.default_rng(seed).uniform(-1, 1, (n, 2 if method <= 3 else 4))


def evaluate(function, X, method, **kwargs):
    return function(X[:, 0], X[:, 1], method, *X[:, 2:].T, **kwargs)


@pytest.mark.parametrize("distribution,phi", COUNT_LAWS)
@pytest.mark.parametrize("method", range(1, 6))
def test_improper_survival_and_latent_mean_have_the_same_cure(distribution, phi, method):
    from evaluate.cross_validation import _true_pcm_survival

    data = simulate_pcm(n=40, method=method, distribution=distribution,
                        phi=phi, design=LOGMEAN_DESIGN, seed=71)
    names = [f"x{i}" for i in range(1, 3 if method <= 3 else 5)]
    X = data[names].to_numpy()
    eta = data["eta_true"].to_numpy()
    theta = data["theta"].to_numpy()
    np.testing.assert_allclose(np.log(theta), eta, atol=1e-14)
    expected = np.exp(-theta) if phi is None else (1 + phi * theta) ** (-1 / phi)
    np.testing.assert_allclose(data["p_cure"], expected, rtol=1e-13)
    survival = _true_pcm_survival(
        X, np.array([0., .5, 2., 1e12]), method=method,
        generating_distribution=distribution, generating_phi=phi,
        simulation_design=LOGMEAN_DESIGN,
    )
    np.testing.assert_allclose(survival[:, 0], 1.)
    np.testing.assert_allclose(survival[:, -1], expected, rtol=1e-13)
    assert np.all(np.diff(survival, axis=1) <= 0)
    np.testing.assert_allclose(evaluate(
        cure_probability, X, method, design=LOGMEAN_DESIGN,
        distribution=distribution, phi=phi,
    ), expected, rtol=1e-13)
    assert set(data.simulation_design) == {LOGMEAN_DESIGN}


@pytest.mark.parametrize("distribution,phi", COUNT_LAWS)
@pytest.mark.parametrize("method", [1, 2, 4])
def test_declared_linear_and_quadratic_families_contain_the_truth(distribution, phi, method):
    # Fit the claimed finite feature family on one set of points and verify its
    # representation on independent points. This fails under the old Poisson link.
    train = coordinates(100, method)
    test = coordinates(60, method, seed=120)

    def features(X):
        columns = [np.ones(len(X)), *X.T]
        if method in {2, 4}:
            columns.extend(X[:, i] * X[:, j]
                           for i in range(X.shape[1]) for j in range(i, X.shape[1]))
        return np.column_stack(columns)

    eta = evaluate(latent_linear_predictor, train, method, distribution=distribution, phi=phi)
    beta = np.linalg.lstsq(features(train), eta, rcond=None)[0]
    truth = evaluate(latent_linear_predictor, test, method, distribution=distribution, phi=phi)
    np.testing.assert_allclose(features(test) @ beta, truth, atol=1e-12)


@pytest.mark.parametrize("distribution,phi", COUNT_LAWS)
def test_periodic_logmean_is_additive_and_radial_logmean_is_rotation_invariant(distribution, phi):
    settings = dict(distribution=distribution, phi=phi)
    x1 = np.array([-.6, .2]); x2 = np.array([-.3, .8])
    a = latent_linear_predictor(x1[0], x2[0], 3, **settings)
    b = latent_linear_predictor(x1[1], x2[1], 3, **settings)
    c = latent_linear_predictor(x1[0], x2[1], 3, **settings)
    d = latent_linear_predictor(x1[1], x2[0], 3, **settings)
    assert a + b - c - d == pytest.approx(0, abs=1e-13)
    # Equal squared radius, different allocation across the four covariates.
    X = np.array([[.8, 0, 0, 0], [.4, .4, .4, .4]])
    eta = evaluate(latent_linear_predictor, X, 5, **settings)
    assert eta[0] == pytest.approx(eta[1], abs=1e-13)


@pytest.mark.parametrize("method", range(1, 6))
def test_calibration_is_fixed_and_controls_mean_cure_under_each_count_law(method):
    # Independent integration points validate mean cure, not the root solver's
    # self-reported error. Scrambled Sobol points cover the bounded domain well.
    from scipy.stats import qmc

    X = 2 * qmc.Sobol(d=2 if method <= 3 else 4, scramble=True, seed=871).random_base2(15) - 1
    target = None
    for distribution, phi in COUNT_LAWS:
        p = simulation_parameters(method, distribution, phi)
        assert p["calibration_seed"] == CALIBRATION_SEED
        assert p["calibration_size"] == CALIBRATION_SIZE
        if target is None:
            target = p["target_mean_cure"]
        assert p["target_mean_cure"] == target
        mean = evaluate(cure_probability, X, method, design=LOGMEAN_DESIGN,
                        distribution=distribution, phi=phi).mean()
        assert mean == pytest.approx(target, abs=.003)


def test_legacy_default_retains_the_robustness_study_target_and_nb_limit_is_poisson():
    X = coordinates(120, 3)
    expected = expit(evaluate(cure_linear_predictor, X, 3))
    np.testing.assert_array_equal(evaluate(cure_probability, X, 3), expected)
    assert set(simulate_pcm(n=10, seed=1).simulation_design) == {LEGACY_DESIGN}
    poisson = evaluate(cure_probability, X, 3, design=LOGMEAN_DESIGN, distribution="poisson")
    nb = evaluate(cure_probability, X, 3, design=LOGMEAN_DESIGN,
                  distribution="negative_binomial", phi=1e-8)
    np.testing.assert_allclose(nb, poisson, atol=1e-8)


def test_repeated_generation_uses_identical_data_and_does_not_calibrate_on_sample_rows():
    import pandas as pd

    first = simulate_pcm(n=30, method=4, distribution="nb", phi=.25,
                         design=LOGMEAN_DESIGN, seed=51)
    second = simulate_pcm(n=30, method=4, distribution="nb", phi=.25,
                          design=LOGMEAN_DESIGN, seed=51)
    pd.testing.assert_frame_equal(first, second)
    bigger = simulate_pcm(n=60, method=4, distribution="nb", phi=.25,
                          design=LOGMEAN_DESIGN, seed=52)
    for data in [first, bigger]:
        X = data[["x1", "x2", "x3", "x4"]].to_numpy()
        shift = -data.eta_true.to_numpy() - evaluate(cure_linear_predictor, X, 4)
        np.testing.assert_allclose(shift, simulation_parameters(4, "nb", .25)["intercept_shift"])


@pytest.mark.parametrize("design", ["unknown", LOGMEAN_DESIGN])
def test_invalid_or_unsupported_designs_fail_before_generation(design):
    with pytest.raises(ValueError):
        simulate_pcm(n=10, distribution="binomial", design=design)
