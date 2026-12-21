"""input1/input3 time columns named by their time read identically to positional columns (TFOpt)."""
import numpy as np
import pandas as pd
import pytest

from tfopt.local.utils.iodata import load_expression_data
from tfopt.processing.cleanup import validate_timeseries
from tfopt.processing.timecols import time_columns
from tfopt.processing.tfseries import build_tf_series

MS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
RNA = [1.0, 2.0, 4.0, 8.0]


def _tables(named):
    rng = np.random.default_rng(1)
    ms_names = ["0", "0.5", "1", "2", "4", "8"] if named else [f"x{i}" for i in range(1, 7)]
    rna_names = ["1", "2", "4", "8"] if named else [f"x{i}" for i in range(1, 5)]
    rows = [("TF1", ""), ("TF1", "S_10"), ("TF2", "T_5"), ("TF2", "")]
    in1 = pd.DataFrame(rng.uniform(0.5, 2, (4, 6)), columns=ms_names)
    in1.insert(0, "Psite", [p for _, p in rows])
    in1.insert(0, "GeneID", [g for g, _ in rows])
    in3 = pd.DataFrame(rng.uniform(0.5, 2, (3, 4)), columns=rna_names)
    in3.insert(0, "GeneID", ["TF1", "TF2", "G9"])
    return in1, in3


def test_series_identical():
    a = build_tf_series(*_tables(False), ms_time_points=MS, rna_time_points=RNA)
    b = build_tf_series(*_tables(True), ms_time_points=MS, rna_time_points=RNA)
    assert a.tf_ids == b.tf_ids and a.sites.keys() == b.sites.keys() and a.labels == b.labels
    for k in a.protein:
        np.testing.assert_array_equal(a.protein[k], b.protein[k])
        for x, y in zip(a.sites[k], b.sites[k]):
            np.testing.assert_array_equal(x, y)


def test_expression_identical(tmp_path):
    out = []
    for named in (False, True):
        p = tmp_path / f"in3_{named}.csv"
        _tables(named)[1].to_csv(p, index=False)
        out.append(load_expression_data(str(p)))
    assert out[0][0] == out[1][0]
    np.testing.assert_array_equal(out[0][1], out[1][1])


def test_validate_timeseries_identical():
    a, b = _tables(False)[0], _tables(True)[0]
    assert len(validate_timeseries(a, ["GeneID", "Psite"])) == len(validate_timeseries(b, ["GeneID", "Psite"])) == 6


def test_positional_warns(caplog):
    with caplog.at_level("WARNING"):
        assert time_columns(["GeneID", "x1", "x2"], ("GeneID",)) == ["x1", "x2"]
    assert "by position" in caplog.text


def test_grid_mismatch_refused():
    in1, in3 = _tables(True)
    with pytest.raises(ValueError, match="configured time points"):
        build_tf_series(in1, in3, ms_time_points=[t + 1 for t in MS], rna_time_points=RNA)


@pytest.mark.parametrize("cols, msg", [
    (["GeneID", "0", "x2", "4"], "mix"),
    (["GeneID", "4", "2", "8"], "not sorted"),
    (["GeneID", "2", "2.0", "8"], "two columns of time"),
])
def test_refused(cols, msg):
    with pytest.raises(ValueError, match=msg):
        time_columns(cols, ("GeneID",))


def test_wrong_count():
    with pytest.raises(ValueError, match="expected 4"):
        time_columns(["GeneID", "1", "2"], ("GeneID",), n=4)
