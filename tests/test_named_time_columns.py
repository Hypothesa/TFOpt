"""input1/input3 time columns are named by their time; the positional x1..xN is refused."""
import numpy as np
import pandas as pd
import pytest

from tfopt.local.utils.iodata import load_expression_data
from tfopt.processing.cleanup import validate_timeseries
from tfopt.processing.timecols import format_time, time_columns, to_minutes, unit_name
from tfopt.processing.tfseries import build_tf_series

MS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
RNA = [1.0, 2.0, 4.0, 8.0]


def _tables():
    rng = np.random.default_rng(1)
    ms_names = ["0", "0.5", "1", "2", "4", "8"]
    rna_names = ["1", "2", "4", "8"]
    rows = [("TF1", ""), ("TF1", "S_10"), ("TF2", "T_5"), ("TF2", "")]
    in1 = pd.DataFrame(rng.uniform(0.5, 2, (4, 6)), columns=ms_names)
    in1.insert(0, "Psite", [p for _, p in rows])
    in1.insert(0, "GeneID", [g for g, _ in rows])
    in3 = pd.DataFrame(rng.uniform(0.5, 2, (3, 4)), columns=rna_names)
    in3.insert(0, "GeneID", ["TF1", "TF2", "G9"])
    return in1, in3


def test_series_are_taken_by_time():
    in1, in3 = _tables()
    s = build_tf_series(in1, in3, ms_time_points=MS, rna_time_points=RNA)
    np.testing.assert_array_equal(s.protein["TF1"], in1.loc[0, ["1", "2", "4", "8"]].to_numpy(float))
    np.testing.assert_array_equal(s.sites["TF1"][0], in1.loc[1, ["1", "2", "4", "8"]].to_numpy(float))
    assert len(validate_timeseries(in1, ["GeneID", "Psite"])) == 6


def test_expression_values_are_read_exactly(tmp_path):
    in3 = _tables()[1]
    in3.to_csv(tmp_path / "in3.csv", index=False)
    genes, values, columns = load_expression_data(str(tmp_path / "in3.csv"))
    assert list(genes) == ["TF1", "TF2", "G9"] and list(columns) == ["1", "2", "4", "8"]
    np.testing.assert_array_equal(values, in3[["1", "2", "4", "8"]].to_numpy())


@pytest.mark.parametrize("cols", [["GeneID", "x1", "x2"], ["GeneID", "0", "x2", "4"], ["GeneID", "X1_mean", "4"]])
def test_positional_columns_are_refused_with_the_converter(cols):
    with pytest.raises(ValueError, match="phoskintime convert-times"):
        time_columns(cols, ("GeneID",))


@pytest.mark.parametrize("t, text", [(0, "0"), (4.0, "4"), (0.5, "0.5"), (0.1, "0.1"), (1 / 3, "0.3333333333333333")])
def test_format_time(t, text):
    assert format_time(t) == text and float(text) == t


def test_units():
    assert to_minutes(240, "s") == 4 and to_minutes(2, "hours") == 120 and unit_name("Minutes") == "min"
    for unknown in (None, "", "days"):
        with pytest.raises(ValueError, match="no unit is assumed"):
            unit_name(unknown)


def test_grid_mismatch_refused():
    in1, in3 = _tables()
    with pytest.raises(ValueError, match="configured time points"):
        build_tf_series(in1, in3, ms_time_points=[t + 1 for t in MS], rna_time_points=RNA)


@pytest.mark.parametrize("cols, msg", [
    (["GeneID", "0", "mean", "4"], "neither an identifier nor a time"),
    (["GeneID", "4", "2", "8"], "not sorted"),
    (["GeneID", "2", "2.0", "8"], "two columns of time"),
])
def test_refused(cols, msg):
    with pytest.raises(ValueError, match=msg):
        time_columns(cols, ("GeneID",))


def test_wrong_count():
    with pytest.raises(ValueError, match="expected 4"):
        time_columns(["GeneID", "1", "2"], ("GeneID",), n=4)
