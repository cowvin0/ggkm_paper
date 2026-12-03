import numpy as np
import pandas as pd

from functools import lru_cache
import hashlib
import json
from pathlib import Path

from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import gengamma


LEGACY_DESIGN = "logit_v1"
LOGMEAN_DESIGN = "logmean_v2"
CALIBRATION_SEED = 20260901
CALIBRATION_SIZE = 200_000
REFERENCE_INTERCEPTS = {
    1: 0.15, 2: 0.60, 3: 0.10,
    4: -0.232065875712158, 5: -1.356859019137574,
}


def simulation_protocol():
    """Identify the new generator independently of any fitted model or sample."""
    protocol = {
        "simulation_design": LOGMEAN_DESIGN,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "calibration_seed": CALIBRATION_SEED,
        "calibration_size": CALIBRATION_SIZE,
        "calibration_target": (
            "legacy-logistic mean on fixed calibration covariates for methods 1-3; "
            "0.45 for methods 4-5"
        ),
        "reference_intercepts": {str(key): value for key, value in REFERENCE_INTERCEPTS.items()},
        "predictor": "log(theta) = -historical_score - calibrated_intercept_shift",
    }
    encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    return {**protocol, "protocol_id": hashlib.sha256(encoded.encode()).hexdigest()}


def _count_parameters(distribution, phi):
    distribution = str(distribution).strip().lower()
    if distribution in {"nb", "negative-binomial", "negative binomial"}:
        distribution = "negative_binomial"
    if distribution == "poisson":
        return distribution, None
    if distribution != "negative_binomial":
        raise ValueError("logmean_v2 requires Poisson or negative-binomial counts.")
    if phi is None or not np.isfinite(phi) or phi <= 0:
        raise ValueError("phi must be finite and > 0.")
    return distribution, float(phi)


def _cure_from_eta(eta, distribution, phi):
    eta = np.asarray(eta, dtype=float)
    if distribution == "poisson":
        return np.exp(-np.exp(eta))
    return np.exp(-np.logaddexp(0.0, np.log(phi) + eta) / phi)


@lru_cache(maxsize=None)
def _calibration(method, distribution, phi):
    # This sample is fixed, independent of every pilot/final replication, and
    # identical across count laws. Never calibrate on the generated study rows.
    rng = np.random.default_rng(CALIBRATION_SEED)
    dimension = 2 if method in {1, 2, 3} else 4
    coordinates = [rng.uniform(-1.0, 1.0, CALIBRATION_SIZE) for _ in range(dimension)]
    score = cure_linear_predictor(*coordinates[:2], method, *coordinates[2:])
    target = float(np.mean(expit(score))) if method in {1, 2, 3} else 0.45

    def difference(shift):
        return float(np.mean(_cure_from_eta(-score - shift, distribution, phi))) - target

    shift = float(brentq(difference, -40.0, 40.0, xtol=1e-12))
    return {
        "simulation_design": LOGMEAN_DESIGN,
        "method": method,
        "distribution": distribution,
        "phi": phi,
        "calibration_seed": CALIBRATION_SEED,
        "calibration_size": CALIBRATION_SIZE,
        "target_mean_cure": target,
        "calibrated_mean_cure": difference(shift) + target,
        "intercept_shift": shift,
        "score_intercept": REFERENCE_INTERCEPTS[method] + shift,
        "eta_intercept": -REFERENCE_INTERCEPTS[method] - shift,
    }


def simulation_parameters(method, distribution="poisson", phi=0.25):
    """Return the fixed, count-specific intercept calibration for a scenario."""
    if method not in REFERENCE_INTERCEPTS:
        raise ValueError("method must be 1, 2, 3, 4, or 5")
    distribution, phi = _count_parameters(distribution, phi)
    return dict(_calibration(method, distribution, phi))


def latent_linear_predictor(x1, x2, method, x3=None, x4=None, *,
                            distribution="poisson", phi=0.25):
    """The true log latent-count mean in the logmean_v2 design."""
    settings = simulation_parameters(method, distribution, phi)
    return -cure_linear_predictor(x1, x2, method, x3, x4) - settings["intercept_shift"]


def cure_linear_predictor(
    x1,
    x2,
    method,
    x3=None,
    x4=None,
):
    """Historical geometric score, originally used as logit(cure), not log(theta)."""

    if method == 1:
        return 0.15 - 1.00 * x1 + 0.75 * x2

    elif method == 2:
        return 0.60 - 1.45 * x1**2 - 1.05 * x2**2 + 0.55 * x1 * x2

    elif method == 3:
        return 0.10 + 1.15 * np.sin(np.pi * x1) + 0.80 * np.cos(np.pi * x2)

    elif method == 4:
        if x3 is None or x4 is None:
            raise ValueError("method 4 requires x3 and x4.")

        C_int = -0.232065875712158

        return C_int + 1.60 * x1 * x2 - 1.30 * x3 * x4 + 0.70 * x1 - 0.50 * x4

    elif method == 5:
        if x3 is None or x4 is None:
            raise ValueError("method 5 requires x3 and x4.")

        C_rad = -1.356859019137574

        return C_rad + 3.00 * np.exp(-0.80 * (x1**2 + x2**2 + x3**2 + x4**2))

    raise ValueError("method must be 1, 2, 3, 4, or 5")


def cure_probability(
    x1,
    x2,
    method,
    x3=None,
    x4=None,
    *,
    design=LEGACY_DESIGN,
    distribution="poisson",
    phi=0.25,
):
    """Evaluate cure under a declared design; preserve historical callers by default."""
    if design == LOGMEAN_DESIGN:
        distribution, phi = _count_parameters(distribution, phi)
        eta = latent_linear_predictor(
            x1, x2, method, x3, x4, distribution=distribution, phi=phi,
        )
        return _cure_from_eta(eta, distribution, phi)
    if design != LEGACY_DESIGN:
        raise ValueError(f"Unknown simulation design: {design!r}.")

    eta = cure_linear_predictor(
        x1=x1,
        x2=x2,
        method=method,
        x3=x3,
        x4=x4,
    )

    return expit(eta)


def gg_inverse(
    q,
    a,
    d,
    p,
):

    q = np.clip(
        q,
        1e-12,
        1.0 - 1e-12,
    )

    return gengamma.ppf(
        q,
        a=d / p,
        c=p,
        scale=a,
    )


def simulate_pcm(
    n=300,
    method=1,
    distribution="poisson",
    a=1.6,
    d=1.3,
    p=1.1,
    phi=0.25,
    K_bin=2,
    censor_mean=3.5,
    seed=None,
    *,
    design=LEGACY_DESIGN,
):
    """Simulate an improper promotion-time distribution under the declared design.

    In logmean_v2, eta_true is log(theta). Historical logit_v1 callers retain
    their original data and eta_true convention, including robustness workflows.
    """

    if (
        not isinstance(
            n,
            (int, np.integer),
        )
        or n < 1
    ):
        raise ValueError("n must be a positive integer.")

    if method not in {
        1,
        2,
        3,
        4,
        5,
    }:
        raise ValueError("method must be 1, 2, 3, 4, or 5")

    for value, name in (
        (a, "a"),
        (d, "d"),
        (p, "p"),
        (censor_mean, "censor_mean"),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and > 0.")

    rng = np.random.default_rng(seed)

    distribution = str(distribution).strip().lower()

    aliases = {
        "nb": "negative_binomial",
        "negative-binomial": "negative_binomial",
        "negative binomial": "negative_binomial",
    }

    distribution = aliases.get(
        distribution,
        distribution,
    )

    valid_distributions = {
        "poisson",
        "negative_binomial",
        "binomial",
        "bernoulli",
    }

    if distribution not in valid_distributions:
        raise ValueError(
            "distribution must be one of "
            "'poisson', 'negative_binomial', "
            "'binomial', or 'bernoulli'."
        )

    if distribution == "negative_binomial":
        if not np.isfinite(phi) or phi <= 0.0:
            raise ValueError("phi must be finite and > 0.")

    if distribution == "binomial":
        if (
            not isinstance(
                K_bin,
                (int, np.integer),
            )
            or K_bin < 1
        ):
            raise ValueError("K_bin must be a positive integer.")

        K_bin = int(K_bin)

    if distribution == "bernoulli":
        K_bin = 1

    if method in {
        1,
        2,
        3,
    }:
        x1 = rng.uniform(
            -1.0,
            1.0,
            size=n,
        )

        x2 = rng.uniform(
            -1.0,
            1.0,
            size=n,
        )

        x3 = None
        x4 = None

    else:
        x1 = rng.uniform(
            -1.0,
            1.0,
            size=n,
        )

        x2 = rng.uniform(
            -1.0,
            1.0,
            size=n,
        )

        x3 = rng.uniform(
            -1.0,
            1.0,
            size=n,
        )

        x4 = rng.uniform(
            -1.0,
            1.0,
            size=n,
        )

    eta_true = cure_linear_predictor(
        x1=x1,
        x2=x2,
        method=method,
        x3=x3,
        x4=x4,
    )

    if design == LOGMEAN_DESIGN:
        eta_true = latent_linear_predictor(
            x1, x2, method, x3, x4, distribution=distribution, phi=phi,
        )

    p_cure = cure_probability(
        x1=x1,
        x2=x2,
        method=method,
        x3=x3,
        x4=x4,
        design=design,
        distribution=distribution,
        phi=phi,
    )

    if design == LEGACY_DESIGN:
        p_cure = np.clip(p_cure, 1e-12, 1.0 - 1e-12)

    pi_x = 1.0 - p_cure

    theta = None
    theta_star = None

    if distribution == "poisson":
        theta = np.exp(eta_true) if design == LOGMEAN_DESIGN else -np.log(p_cure)

    elif distribution == "negative_binomial":
        theta = np.exp(eta_true) if design == LOGMEAN_DESIGN else (p_cure ** (-phi) - 1.0) / phi

    elif distribution in {
        "binomial",
        "bernoulli",
    }:
        theta_star = 1.0 - p_cure ** (1.0 / K_bin)

    T = np.full(
        n,
        np.inf,
        dtype=float,
    )

    C = np.empty(
        n,
        dtype=float,
    )

    time = np.empty(
        n,
        dtype=float,
    )

    event = np.zeros(
        n,
        dtype=int,
    )

    cured = np.zeros(
        n,
        dtype=int,
    )

    q_values = np.full(
        n,
        np.nan,
        dtype=float,
    )

    for i in range(n):

        U = rng.uniform(
            0.0,
            1.0,
        )

        if U >= 1.0 - p_cure[i]:
            T[i] = np.inf
            cured[i] = 1

        else:

            if distribution == "poisson":
                q = -np.log1p(-U) / theta[i]

            elif distribution == "negative_binomial":
                q = ((1.0 - U) ** (-phi) - 1.0) / (phi * theta[i])

            elif distribution in {
                "binomial",
                "bernoulli",
            }:
                q = (1.0 - (1.0 - U) ** (1.0 / K_bin)) / theta_star[i]

            else:
                raise AssertionError("Unexpected distribution.")

            q = np.clip(
                q,
                1e-12,
                1.0 - 1e-12,
            )

            q_values[i] = q

            T[i] = gg_inverse(
                q=q,
                a=a,
                d=d,
                p=p,
            )

        C[i] = rng.exponential(scale=censor_mean)

        time[i] = min(
            T[i],
            C[i],
        )

        event[i] = int(T[i] <= C[i])

    data = {
        "time": time,
        "event": event,
        "x1": x1,
        "x2": x2,
        "eta_true": eta_true,
        "p_cure": p_cure,
        "pi_x": pi_x,
        "cured": cured,
        "T_true": T,
        "C": C,
        "q": q_values,
        "distribution": distribution,
        "method": method,
        "seed": seed,
        "simulation_design": design,
    }

    if method in {
        4,
        5,
    }:
        data["x3"] = x3
        data["x4"] = x4

    if theta is not None:
        data["theta"] = theta
        data["log_theta_true"] = np.log(theta)
    if theta_star is not None:
        data["theta_star"] = theta_star
    if distribution == "negative_binomial":
        data["phi"] = phi
    if distribution in {
        "binomial",
        "bernoulli",
    }:
        data["K_bin"] = K_bin

    data["gg_a"] = a
    data["gg_d"] = d
    data["gg_p"] = p

    return pd.DataFrame(data)
