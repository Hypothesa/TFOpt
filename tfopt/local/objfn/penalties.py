"""Optional penalties of the objective (KinOpt #22, step 4, in TFOpt's terms): towards uniform α, towards uniform β,
on the time derivative of the prediction.

Each is off unless its strength is set, and none has a default strength. With all three off the objective is the loss
alone, as before. Terms, with ``s`` TFOpt's ``penalty_scale`` (the mean over the targets of the variance over time of
the observed mRNA, the scale of the penalties of losses 5 and 6):

- uniform α (``alpha_uniform_strength`` λ_α): ``λ_α s Σ (α_i,TF − 1/|TF(i)|)² / n_targets``, over the TFs of each
  target. Not with ``baseline_share`` (the uniform shares would include the baseline).
- uniform β (``beta_uniform_strength`` λ_β): ``λ_β s Σ (β_TF,j − 1/|S(TF)|)² / n``, over the n TFs with several series
  (the TF-level series and its sites); a TF with one series has β = 1 by its constraint.
- time derivative (``derivative_strength`` λ_d): ``λ_d s mean((ṁ − m̂̇)²) / v``, the slopes of the observed (ṁ) and
  predicted (m̂̇, after the prediction transform) mRNA between successive RNA times, with time as a fraction of the
  time span (so λ_d has no unit), and ``v`` the mean over the targets of the variance of their observed slopes.

Every term changes with the size of the changes in the data as the squared error does, so with the squared-error
losses (0, 5, 6) the same strength gives the same weights whatever that size is. The robust losses (2, 3, 4) follow
the squared error only while the residuals are small. The JAX gradient of each term is exact.
"""
import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

#: The settings of the penalties, as named in RunConfig, config.toml and the study's tfopt.toml (KinOpt's names).
PENALTY_SETTINGS = ("alpha_uniform_strength", "beta_uniform_strength", "derivative_strength")
#: Optimization Results label of each term.
SUMMARY_LABELS = {"alpha_uniform": "Uniform alpha penalty (in the objective)",
                  "beta_uniform": "Uniform beta penalty (in the objective)",
                  "derivative": "Derivative penalty (in the objective)"}
#: At or below this mean variance of the observed slopes the derivative term is not defined.
MIN_SLOPE_VARIANCE = 1e-12


def check_strength(name, value):
    """Return ``value`` as a float, or None; raise ValueError unless it is None or a finite number above 0."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number above 0 (leave it out for no penalty), got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Penalties:
    """The penalties of one fit, with every index and constant fixed before the fit (picklable for the workers)."""
    scale: float
    alpha_strength: float | None = None
    alpha_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    alpha_target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_targets: int = 1
    beta_strength: float | None = None
    beta_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    beta_target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_tfs: int = 0
    derivative_strength: float | None = None
    dtau: np.ndarray = field(default_factory=lambda: np.zeros(0))
    observed_slopes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    slope_variance: float = 1.0

    def terms(self, x, pred=None) -> dict:
        """``{name: value}`` of the terms that are on (JAX scalars); ``pred``: the prediction, (targets, times)."""
        x = jnp.asarray(x, dtype=jnp.float64)
        out = {}
        if self.alpha_strength is not None:
            d = x[self.alpha_idx] - jnp.asarray(self.alpha_target)
            out["alpha_uniform"] = self.alpha_strength * self.scale * jnp.sum(d * d) / self.n_targets
        if self.beta_strength is not None:  # 0 if no TF has several series (the run warns)
            d = x[self.beta_idx] - jnp.asarray(self.beta_target)
            out["beta_uniform"] = self.beta_strength * self.scale * jnp.sum(d * d) / max(self.n_tfs, 1)
        if self.derivative_strength is not None:
            pred = jnp.asarray(pred, dtype=jnp.float64)
            slopes = (pred[:, 1:] - pred[:, :-1]) / jnp.asarray(self.dtau)[None, :]
            d = jnp.asarray(self.observed_slopes) - slopes
            out["derivative"] = self.derivative_strength * self.scale * jnp.mean(d * d) / self.slope_variance
        return out

    def total(self, x, pred=None):
        """Sum of the terms that are on."""
        return sum(self.terms(x, pred).values(), jnp.asarray(0.0, dtype=jnp.float64))

    def record(self) -> dict:
        """The record of the penalties for run_config.json, diagnostics.json and the bundle."""
        out = {"scale": self.scale, "scale_rule": "penalty_scale: the mean over the targets of the variance over "
                                                  "time of the observed mRNA",
               "alpha_uniform": None, "beta_uniform": None, "derivative": None}
        if self.alpha_strength is not None:
            out["alpha_uniform"] = {"strength": self.alpha_strength, "values": int(len(self.alpha_idx)),
                                    "formula": "strength * scale * sum((alpha - 1/|TF(i)|)^2) / n_targets",
                                    "n_targets": self.n_targets}
        if self.beta_strength is not None:
            out["beta_uniform"] = {"strength": self.beta_strength, "tfs": self.n_tfs,
                                   "formula": "strength * scale * sum((beta - 1/|S(TF)|)^2) / tfs, over the TFs "
                                              "with several series"}
        if self.derivative_strength is not None:
            out["derivative"] = {"strength": self.derivative_strength, "slope_variance": self.slope_variance,
                                 "formula": "strength * scale * mean((observed slope - predicted slope)^2) / "
                                            "slope_variance; slopes between successive RNA times, time as a "
                                            "fraction of the time span"}
        return out


def strengths_record(alpha_uniform_strength=None, beta_uniform_strength=None, derivative_strength=None) -> dict:
    """The three strengths by setting name (None: off), for the loss record of every run."""
    return dict(zip(PENALTY_SETTINGS, (alpha_uniform_strength, beta_uniform_strength, derivative_strength)))


def build_penalties(alpha_uniform_strength, beta_uniform_strength, derivative_strength, *, expression_matrix,
                    time_points, regulators, n_reg, n_genes, beta_start_indices, num_psites, T_use=None):
    """Return the ``Penalties`` of a fit, or None if no strength is set.

    Args:
        alpha_uniform_strength, beta_uniform_strength, derivative_strength (float | None): The strengths; None is off.
        expression_matrix (ndarray): Observed mRNA, (targets, times).
        time_points (array): The RNA times of its columns (any unit).
        regulators (ndarray): (targets, n_reg) TF indices, -1 for padding.
        n_reg, n_genes (int): Regulator slots per target and number of targets (α has n_genes * n_reg values).
        beta_start_indices, num_psites (array of int): First β offset and number of sites of each TF.
        T_use (int | None): The times fitted (all by default).

    Raises:
        ValueError: A strength is not a number above 0, the times do not match the data, or the observed slopes do
            not change (derivative_strength).
    """
    from tfopt.local.objfn.minfn import penalty_scale
    strengths = [check_strength(n, v) for n, v in zip(PENALTY_SETTINGS, (alpha_uniform_strength, beta_uniform_strength,
                                                                          derivative_strength))]
    if all(s is None for s in strengths):
        return None
    a_strength, b_strength, d_strength = strengths
    observed = np.asarray(expression_matrix, dtype=np.float64)[:, :T_use]
    out = {"scale": float(penalty_scale(observed)), "n_targets": int(n_genes)}
    if a_strength is not None:
        idx, target = [], []
        for i, row in enumerate(np.asarray(regulators)):
            count = int(np.sum(row >= 0))
            idx += [i * int(n_reg) + j for j in range(count)]
            target += [1.0 / count] * count
        out.update(alpha_strength=a_strength, alpha_idx=np.asarray(idx, dtype=np.int64),
                   alpha_target=np.asarray(target, dtype=np.float64))
    if b_strength is not None:
        idx, target, n, n_alpha = [], [], 0, int(n_genes) * int(n_reg)
        for start, sites in zip(np.asarray(beta_start_indices, int), np.asarray(num_psites, int)):
            count = 1 + int(sites)
            if count > 1:
                idx += range(n_alpha + start, n_alpha + start + count)
                target += [1.0 / count] * count
                n += 1
        out.update(beta_strength=b_strength, beta_idx=np.asarray(idx, dtype=np.int64),
                   beta_target=np.asarray(target, dtype=np.float64), n_tfs=n)
    if d_strength is not None:
        t = np.asarray(time_points, dtype=np.float64)[:observed.shape[1]]
        if t.shape != (observed.shape[1],):
            raise ValueError(f"{len(t)} time points for {observed.shape[1]} columns of observed mRNA")
        if len(t) < 3:
            raise ValueError("derivative_strength needs at least three RNA time points")
        dtau = np.diff((t - t[0]) / (t[-1] - t[0]))
        slopes = np.diff(observed, axis=1) / dtau[None, :]
        variance = float(np.mean(np.var(slopes, axis=1)))
        if not variance > MIN_SLOPE_VARIANCE:
            raise ValueError("derivative_strength needs observed slopes that change over time (targets that do not "
                             "change at a constant rate)")
        out.update(derivative_strength=d_strength, dtau=dtau, observed_slopes=slopes, slope_variance=variance)
    return Penalties(**out)
