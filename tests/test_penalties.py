"""The optional penalties (KinOpt #22 step 4): uniform α, uniform β, time derivative. Off unless a strength is set.

Invented data only (the example study).
"""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.examples import write_example_study
from tfopt.local.objfn.penalties import PENALTY_SETTINGS, SUMMARY_LABELS, build_penalties, check_strength

FAST = {"plots": False, "fit_analysis": False, "report": False, "n_jobs": 1}


def _run(study, results, **settings):
    return api.run(api.load_study(study, **{**FAST, "results_dir": results, **settings}), quiet=True)


def _weights(result):
    alpha = pd.read_excel(result.workbook, sheet_name="Alpha Values")
    beta = pd.read_excel(result.workbook, sheet_name="Beta Values")
    return alpha["Value"].to_numpy(), beta["Value"].to_numpy()


def _times(frame):
    return [c for c in frame.columns if isinstance(c, (int, float)) or str(c).replace(".", "").isdigit()]


def _noisy_and_scaled(study, factor=1.0):
    """The example with 5 % noise on the targets (fixed seed: no exact fit, so every penalty moves the weights), and
    every series times ``factor``: TFOpt's model is linear, so the fit without penalties is the same."""
    book = pd.read_excel(study / "data.xlsx", sheet_name=None)
    mrna = book["mrna"]
    targets = mrna["gene"].astype(str).str.startswith("G")
    noise = 1 + 0.05 * np.random.default_rng(11).standard_normal((int(targets.sum()), len(_times(mrna))))
    mrna.loc[targets, _times(mrna)] = mrna.loc[targets, _times(mrna)].to_numpy(dtype=float) * noise
    for name in ("mrna", "protein", "phospho"):
        frame = book[name]
        frame[_times(frame)] = frame[_times(frame)].to_numpy(dtype=float) * factor
    with pd.ExcelWriter(study / "data.xlsx") as out:
        for name, frame in book.items():
            frame.to_excel(out, sheet_name=name, index=False)
    return study


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    return write_example_study(tmp_path_factory.mktemp("p") / "s")


def _problem():
    regulators = np.array([[0, 1, -1], [1, -1, -1]])
    return dict(expression_matrix=np.array([[1.0, 2.0, 1.5, 3.0], [0.5, 0.7, 0.2, 0.9]]),
                time_points=np.array([0.0, 1.0, 3.0, 4.0]), regulators=regulators, n_reg=3, n_genes=2,
                beta_start_indices=np.array([0, 3]), num_psites=np.array([2, 0]))


def test_no_strength_means_no_penalty():
    assert build_penalties(None, None, None, **_problem()) is None


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "1"])
def test_a_strength_is_a_number_above_zero(value):
    with pytest.raises(ValueError, match="alpha_uniform_strength"):
        check_strength("alpha_uniform_strength", value)
    with pytest.raises(ValueError, match="beta_uniform_strength"):
        api.RunConfig(study="x", beta_uniform_strength=value)


def test_the_terms_and_their_exact_gradients():
    p = _problem()
    pen = build_penalties(2.0, 3.0, None, **p)
    s = float(np.mean(np.var(p["expression_matrix"], axis=1)))
    assert pen.scale == pytest.approx(s)
    x = np.r_[[0.2, 0.8, 0.0], [1.0, 0.0, 0.0], [0.5, 0.3, 0.2], [1.0]]
    terms = {k: float(v) for k, v in pen.terms(x).items()}
    # α: targets with 2 and 1 TFs (uniform 1/2 and 1); β: only TF 0 has several series (3)
    assert terms["alpha_uniform"] == pytest.approx(2.0 * s * ((0.2 - .5) ** 2 + (0.8 - .5) ** 2 + 0.0) / 2)
    assert terms["beta_uniform"] == pytest.approx(3.0 * s * sum((b - 1 / 3) ** 2 for b in (0.5, 0.3, 0.2)) / 1)
    grad = np.asarray(jax.grad(lambda z: pen.total(z))(jnp.asarray(x)))
    expected = np.zeros_like(x)
    expected[[0, 1]] = 2.0 * s * 2 * (x[[0, 1]] - 0.5) / 2
    expected[3] = 2.0 * s * 2 * (x[3] - 1.0) / 2
    expected[6:9] = 3.0 * s * 2 * (x[6:9] - 1 / 3)
    assert np.allclose(grad, expected, rtol=1e-12, atol=1e-14)


def test_the_derivative_term_compares_slopes_on_a_unitless_time():
    p = _problem()
    pen = build_penalties(None, None, 1.0, **p)
    assert np.allclose(pen.dtau, [0.25, 0.5, 0.25])
    assert float(pen.terms(np.zeros(10), p["expression_matrix"])["derivative"]) == 0.0
    flat = np.ones_like(p["expression_matrix"])
    value = float(pen.terms(np.zeros(10), flat)["derivative"])
    assert value == pytest.approx(pen.scale * np.mean(pen.observed_slopes ** 2) / pen.slope_variance)
    with pytest.raises(ValueError, match="slopes that change"):
        build_penalties(None, None, 1.0, **{**p, "expression_matrix": np.array([[1., 2., 4., 5.]] * 2)})


def test_defaults_record_every_strength_as_off(study, tmp_path):
    r = _run(study, tmp_path / "r")
    rc = json.loads((r.results_dir / "run_config.json").read_text())
    assert {k: rc["loss"][k] for k in PENALTY_SETTINGS} == dict.fromkeys(PENALTY_SETTINGS)
    assert rc["loss"]["penalties"] is None
    metrics = pd.read_excel(r.workbook, sheet_name="Optimization Results")["Metric"]
    assert not set(SUMMARY_LABELS.values()) & set(metrics)


def test_a_strong_uniform_alpha_penalty_pulls_alpha_to_uniform(study, tmp_path):
    plain, _ = _weights(_run(study, tmp_path / "a"))
    r = _run(study, tmp_path / "b", alpha_uniform_strength=1e4)
    alpha = pd.read_excel(r.workbook, sheet_name="Alpha Values")
    uniform = 1.0 / alpha.groupby("mRNA")["TF"].transform("count")
    assert np.abs(alpha["Value"] - uniform).max() < 0.05 < np.abs(plain - uniform.to_numpy()).max()
    rc = json.loads((r.results_dir / "run_config.json").read_text())
    rec = rc["loss"]["penalties"]
    assert rc["loss"]["alpha_uniform_strength"] == 1e4 and rec["alpha_uniform"]["strength"] == 1e4
    assert rec["scale"] > 0 and rec["beta_uniform"] is None and rec["derivative"] is None
    diag = json.loads((r.results_dir / "diagnostics.json").read_text())
    metrics = pd.read_excel(r.workbook, sheet_name="Optimization Results").set_index("Metric")["Value"]
    assert float(metrics[SUMMARY_LABELS["alpha_uniform"]]) == pytest.approx(diag["penalty_term_alpha_uniform"])
    assert diag["data_fitting_loss"] + diag["penalty_term_alpha_uniform"] == pytest.approx(r.best_objective, rel=1e-9)
    assert r.kkt is not None


@pytest.mark.parametrize("settings", [{"alpha_uniform_strength": 0.5}, {"beta_uniform_strength": 0.5},
                                      {"derivative_strength": 0.5}])
def test_the_same_strength_gives_the_same_weights_whatever_the_size_of_the_data(tmp_path, settings):
    # SLSQP's tolerance is absolute and the objective of the small data is 100 times smaller: a tight tol for both
    settings = {**settings, "tol": 1e-12}
    noisy = _noisy_and_scaled(write_example_study(tmp_path / "s1"))
    plain = np.concatenate(_weights(_run(noisy, tmp_path / "r0", tol=1e-12)))
    base = np.concatenate(_weights(_run(noisy, tmp_path / "r1", **settings)))
    small = np.concatenate(_weights(_run(_noisy_and_scaled(write_example_study(tmp_path / "s2"), 0.1),
                                         tmp_path / "r2", **settings)))
    assert np.abs(base - plain).max() > 5e-3, settings      # the penalty moves the weights
    assert np.allclose(base, small, atol=1e-4), (settings, base, small)


def test_uniform_alpha_is_refused_with_a_baseline_share():
    with pytest.raises(ValueError, match="baseline_share"):
        api.RunConfig(study="x", baseline_share=True, alpha_uniform_strength=1.0)


def test_the_workers_fit_with_the_penalties(study, tmp_path):
    one = _run(study, tmp_path / "one", derivative_strength=0.5, beta_uniform_strength=0.5)
    two = _run(study, tmp_path / "two", derivative_strength=0.5, beta_uniform_strength=0.5, n_jobs=2)
    for a, b in zip(_weights(one), _weights(two)):
        assert np.allclose(a, b, atol=1e-8)
    assert two.best_objective == pytest.approx(one.best_objective, rel=1e-9)


def test_a_custom_optimizer_cannot_drop_the_penalties():
    from tfopt.local.opt.optrun import MultiStartConfig, run_optimizer_multistart
    pen = build_penalties(1.0, None, None, **_problem())
    with pytest.raises(ValueError, match="penalties"):
        run_optimizer_multistart(*([None] * 13), run_optimizer_func=lambda *a: None,
                                 cfg=MultiStartConfig(penalties=pen))
