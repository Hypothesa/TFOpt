"""Prediction check (KinOpt 0.11.0 parity, TF form): every run flags the targets whose summed prediction
sum_k alpha_ik * activity_k(t) is negative at any RNA time point, before the prediction transform. With the default
"clip", Estimated shows such points as 0; an mRNA level cannot be negative, so a flagged target should be inspected."""
import logging

import numpy as np
import pytest


def test_table_flags_negative_targets_and_warns():
    from tfopt.local.utils.params import prediction_check
    raw = np.array([[0.5, 1.0, 2.0], [0.2, -0.1, -0.3], [0.0, 0.0, 0.0]])
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger('test_prediction_check')
    logger.addHandler(handler)
    table = prediction_check(['G1', 'G2', 'G3'], raw, logger=logger)
    assert list(table.columns) == ['mRNA', 'min_prediction', 'negative_points', 'negative']
    assert table['negative'].tolist() == [False, True, False]       # 0 is not negative
    assert table['negative_points'].tolist() == [0, 2, 0]
    assert table['min_prediction'].tolist() == pytest.approx([0.5, -0.3, 0.0])
    assert len(records) == 1 and 'G2' in records[0].getMessage() and 'Prediction Check' in records[0].getMessage()
    assert not prediction_check(['G1'], raw[:1], logger=None)['negative'].any()


def test_run_reports_the_check(tmp_path):
    from tfopt import api
    from tfopt.examples import write_example
    c = api.load_config(write_example(tmp_path / 'ex', n_starts=1), results_dir=tmp_path / 'r', plots=False,
                        fit_analysis=False, report=False, bundle=True)
    api.run(c, quiet=True)
    res = api.read_results(c.results_dir)
    check = res.sheets['Prediction Check']
    assert list(check.columns) == ['mRNA', 'min_prediction', 'negative_points', 'negative']
    assert sorted(check['mRNA']) == ['Z9ZZG1', 'Z9ZZG2', 'Z9ZZG3', 'Z9ZZG4']
    metrics = res.sheets['Optimization Results'].set_index('Metric').Value
    flagged = int(check['negative'].sum())
    assert int(metrics['Targets with a negative prediction']) == flagged
    assert res.run_config['negative_predictions'] == {'targets': flagged,
                                                      'time_points': int(check['negative_points'].sum())}
    assert res.diagnostics['negative_prediction_targets'] == flagged
