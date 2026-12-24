"""The optional baseline share b of each target (setting baseline_share; KinOpt #22 step 3). Invented data only."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.examples import ACCESSIONS, TRUE_ALPHA, write_example_study

FAST = {"plots": False, "fit_analysis": False, "report": False, "n_jobs": 1}
TARGETS = [ACCESSIONS[g] for g in ("G1", "G2", "G3", "G4")]
B = {TARGETS[0]: 0.3, TARGETS[1]: 0.5, TARGETS[2]: 0.0, TARGETS[3]: 0.2}


def _run(study, **settings):
    return api.run(api.load_study(study, **{**FAST, **settings}), quiet=True)


def _with_baseline(study):
    """The example's targets made with a baseline: b + (1 - b) * (the TFs' sum), b per target from B."""
    book = pd.read_excel(study / "data.xlsx", sheet_name=None)
    mrna = book["mrna"]
    times = [c for c in mrna.columns if c not in ("protein", "gene")]
    for target, b in B.items():
        rows = mrna["protein"] == target
        mrna.loc[rows, times] = b + (1 - b) * mrna.loc[rows, times].to_numpy(dtype=float)
    with pd.ExcelWriter(study / "data.xlsx") as out:
        for name, frame in book.items():
            frame.to_excel(out, sheet_name=name, index=False)
    return study


def _table(bundle, name):
    with zipfile.ZipFile(bundle) as z:
        path = next(n for n in z.namelist() if n.endswith(f"/tables/{name}.parquet"))
        return pd.read_parquet(io.BytesIO(z.read(path)))


@pytest.fixture(scope="module")
def made_with_baseline(tmp_path_factory):
    return _run(_with_baseline(write_example_study(tmp_path_factory.mktemp("b") / "s")), baseline_share=True)


def test_the_baseline_and_the_alpha_are_recovered(made_with_baseline):
    alpha = pd.read_excel(made_with_baseline.workbook, sheet_name="Alpha Values")
    shares = alpha.groupby("mRNA")["Baseline Share"].first()
    for target, b in B.items():
        assert shares[target] == pytest.approx(b, abs=1e-4)
    for r in alpha.itertuples():
        assert r.Value == pytest.approx(TRUE_ALPHA[r.mRNA].get(r.TF, 0.0), abs=1e-4)
    assert np.allclose(alpha.groupby("mRNA")["Value"].sum(), 1.0, atol=1e-8)   # the TFs' shares sum to 1
    assert "(baseline)" not in set(alpha["TF"]) and not alpha["Baseline High"].any()
    beta = pd.read_excel(made_with_baseline.workbook, sheet_name="Beta Values")
    assert "(baseline)" not in set(beta["TF"])


def test_the_reconstruction_includes_the_baseline(made_with_baseline):
    recon = _table(made_with_baseline.bundle, "reconstruction")
    assert recon["reproduced"].all(), recon
    edges = _table(made_with_baseline.bundle, "edge_weights")
    assert edges.groupby("mrna")["baseline_share"].first().to_dict() == pytest.approx(B, abs=1e-4)
    from tfopt.analysis import network_readout
    tables = network_readout(made_with_baseline.results_dir)
    assert not [w for w in tables["warnings"]["warning"] if "differs from Estimated" in w]
    assert tables["target_dominant_regulators"]["complete"].all()
    assert tables["target_dominant_regulators"]["reconstruction_max_error"].max() < 1e-6


def test_the_records_say_what_b_is(made_with_baseline):
    rc = json.loads((made_with_baseline.results_dir / "run_config.json").read_text())
    assert rc["baseline_share"]["enabled"] and rc["baseline_share"]["shares"] == pytest.approx(B, abs=1e-4)
    npz = np.load(made_with_baseline.results_dir / "multistart_params.npz")
    alpha = pd.read_excel(made_with_baseline.workbook, sheet_name="Alpha Values")
    beta = pd.read_excel(made_with_baseline.workbook, sheet_name="Beta Values")
    assert npz["params"].shape[1] == len(alpha) + len(beta) and npz["baseline_share"].shape[1] == len(TARGETS)
    with zipfile.ZipFile(made_with_baseline.bundle) as z:
        model = json.loads(z.read(next(n for n in z.namelist() if n.endswith("resim/model.json"))))
    assert model["equation"].startswith("prediction_i(t) = transform(b_i + (1 - b_i)")


def test_data_without_a_baseline_give_b_near_zero_and_the_same_alpha(tmp_path):
    study = write_example_study(tmp_path / "s")
    plain = pd.read_excel(_run(study).workbook, sheet_name="Alpha Values")
    assert "Baseline Share" not in plain.columns
    with_b = pd.read_excel(_run(study, baseline_share=True, results_dir=tmp_path / "b").workbook,
                           sheet_name="Alpha Values")
    assert with_b["Baseline Share"].max() < 1e-4
    assert np.allclose(with_b["Value"], plain["Value"], atol=1e-4)


def test_split_rescales_alpha_and_removes_the_baseline_beta():
    from tfopt.local.optcon.baseline import Split
    regulators = np.array([[0, 2, -1], [0, 1, 2]])            # TF 2 is the baseline
    x = np.r_[[0.2, 0.6, 0.0], [0.1, 0.3, 0.6], [0.4, 0.6], [1.0], [1.0]]  # alpha (2 x 3), beta: TF0 2, TF1 1, base 1
    split = Split(regulators, 3, np.array([0, 2, 3]), np.array([1, 0, 0]))
    reported, b = split(x)
    assert b.tolist() == pytest.approx([0.6, 0.6])
    assert reported.tolist() == pytest.approx([1.0, 0.0, 0.25, 0.75, 0.4, 0.6, 1.0])
    regs, n_reg, starts, sites = split.reported_layout(np.array([1, 0, 0]))
    assert regs.tolist() == [[0, -1], [0, 1]] and n_reg == 2 and starts.tolist() == [0, 2] and sites.tolist() == [1, 0]


def test_the_setting_is_checked():
    with pytest.raises(ValueError, match="baseline_share"):
        api.RunConfig(study="x", baseline_share="yes")


def test_the_baseline_is_not_counted_among_the_tf_sources(made_with_baseline, tmp_path):
    rc = json.loads((made_with_baseline.results_dir / "run_config.json").read_text())
    plain = json.loads((_run(write_example_study(tmp_path / "s")).results_dir / "run_config.json").read_text())
    assert rc["tf_sources"] == plain["tf_sources"]


def test_a_tf_named_like_the_baseline_is_refused():
    from tfopt.local.optcon.baseline import BASELINE, add_baseline
    with pytest.raises(ValueError, match="baseline"):
        add_baseline([BASELINE], {}, {}, {}, {}, {}, [], 3)
