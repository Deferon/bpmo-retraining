import json
import numpy as np
import pandas as pd
import pytest
from cohorts import describe
from analysis import eligible
from app import create_app, variant
from dataflow import encode, windows, psi, FEATURES


def test_windows():
    windows_ = windows()
    assert sum(map(len, windows_)) == len(set().union(*(s.index for s in windows_)))
    assert not set(FEATURES).intersection(['Revenue', 'PageValues', 'Month'])
    assert len(windows_[-1]) == 1200


def test_drift():
    r, n = windows()[:2]
    assert psi(r.TrafficType, r.TrafficType)[0] == 0
    assert psi(r.TrafficType, n.TrafficType)[0] > .2
    assert np.isfinite(psi(pd.Series([1, 1]), pd.Series([2, 2]))[0])


def test_boundary(monkeypatch, tmp_path):
    import dataflow
    monkeypatch.setattr(dataflow, 'OUT', tmp_path)
    monkeypatch.setattr(dataflow, 'psi', lambda a, b: (.2, []))
    monkeypatch.setattr(dataflow, 'CUTOFF', .2)
    assert not dataflow.check_drift()


def test_traffic(tmp_path):
    class Fixed:
        def predict_proba(self, x):
            return np.array([[.25, .75]])

    models = {'A': ('1', Fixed()), 'B': ('2', Fixed())}
    path = tmp_path / 'traffic.jsonl'
    http = create_app(models, path).test_client()
    item = {'user_id': 'test', 'features': encode(windows()[-1].head(1)).iloc[0].to_dict()}
    for share, arm in [(0, 'A'), (1, 'B')]:
        assert http.post('/traffic', json={'b_share': share}).status_code == 200
        assert http.post('/predict', json=item).json['arm'] == arm
    assert http.post('/traffic', json={'b_share': 2}).status_code == 400
    assert http.post('/predict', json={'user_id': 'bad'}).status_code == 400
    assert len([json.loads(r) for r in path.read_text().splitlines()]) == 6
    stable = [variant(str(i), .3) for i in range(5000)]
    assert .27 < stable.count('B') / len(stable) < .33
    assert stable == [variant(str(i), .3) for i in range(5000)]


def test_decision():
    a = dict(n=300, mean_value=.5, f1=.4, recall=.5, accuracy=.6)
    b = dict(n=300, mean_value=.7, f1=.5, recall=.6, accuracy=.59)
    assert eligible(a, b, .04)
    assert not eligible(a, b, .05)
    assert not eligible(a, dict(b, recall=.3), .01)
    assert not eligible(a, dict(b, n=20), .01)


def test_cohort_audit():
    ids = {arm: next(str(i) for i in range(100) if variant(str(i), .5) == arm) for arm in 'AB'}
    rows = [dict(user_id=ids[k], arm=k, version=str(j), prediction='1', b_share='0.5')
            for j, k in enumerate('AB', 1)]
    calls = [dict(row, prediction=1, path='/predict', status=200, b_share=.5,
                  features={'ProductRelated': views}) for row, views in zip(rows, [4, 7])]
    result = describe(rows, [{'path': '/traffic'}, *reversed(calls)])
    assert result['verified'] == 2 and result['split_p'] == 1
    assert result['A']['mean_product_pages'] == 4 and result['B']['median_product_pages'] == 7
    for bad in [calls[:1], calls + calls[:1], [dict(calls[0], arm='B'), calls[1]],
                [dict(calls[0], b_share=.3), calls[1]]]:
        with pytest.raises(ValueError):
            describe(rows, bad)
