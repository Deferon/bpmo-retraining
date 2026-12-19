"""Предварительно заданное правило решения и оценка по журналу API."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

from dataflow import MODEL, ROOT, OUT, read, save


def evaluate(arm):
    y, pred = arm.actual, arm.prediction
    if y.nunique() != 2:
        raise ValueError('Нужны оба класса в каждой группе')
    return dict(n=len(arm), accuracy=accuracy_score(y, pred), recall=recall_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), f1=f1_score(y, pred),
                auc=roc_auc_score(y, arm.probability), cm=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
                conversion=float(y.mean()), contact_rate=float(pred.mean()),
                mean_value=float(arm.value.mean()), version=int(arm.version.iloc[0]))


def eligible(a, b, p):
    return bool(min(a['n'], b['n']) >= 200 and b['mean_value'] > a['mean_value'] and p < .05
                and b['f1'] > a['f1'] and b['recall'] >= a['recall']
                and b['accuracy'] >= a['accuracy'] - .02)


def compare(df):
    if df.user_id.duplicated().any() or set(df.arm) != {'A', 'B'} or df.groupby('arm').version.nunique().max() != 1:
        raise ValueError('Проверить идентификаторы, группы и версии')
    # Учебная функция ценности: правильное попадание +9, лишний контакт −1, пропуск 0.
    df = df.assign(value=df.prediction * (10 * df.actual - 1))
    left, right = df[df.arm == 'A'], df[df.arm == 'B']
    a, b = evaluate(left), evaluate(right)
    stat = ttest_ind(right.value, left.value, equal_var=False)
    ci = stat.confidence_interval(.95)
    truth = pd.crosstab(df.arm, df.actual == df.prediction)
    p_accuracy = float(chi2_contingency(truth, correction=False).pvalue) if truth.shape == (2, 2) else 1.
    welch = float(stat.pvalue) if np.isfinite(stat.pvalue) else 1.
    return dict(A=a, B=b, delta_value=b['mean_value'] - a['mean_value'], p_value=welch,
                ci95=[float(ci.low), float(ci.high)], p_accuracy=p_accuracy, promote=eligible(a, b, welch))


def decide():
    import mlflow
    from training import setup_tracking, EXPERIMENT
    df = pd.read_csv(ROOT / 'logs/outcomes.csv')
    result = compare(df)
    versions = read('registry.json')
    client = setup_tracking()
    for arm in ['A', 'B']:
        assert str(result[arm]['version']) == versions[arm]['version']
        run_id = versions[arm]['run']
        for key, val in result[arm].items():
            if isinstance(val, (float, int)):
                client.log_metric(run_id, 'ab_' + key, float(val))
    if result['promote']:
        client.transition_model_version_stage(MODEL, versions['B']['version'], 'Production',
                                              archive_existing_versions=True)
    for arm in ['A', 'B']:
        result[arm]['final_stage'] = client.get_model_version(MODEL, versions[arm]['version']).current_stage
    save('analysis.json', result)
    with mlflow.start_run(run_name='ab-replay'):
        mlflow.log_params({'A': versions['A']['version'], 'B': versions['B']['version'],
                           'b_share': float(df.b_share.iloc[0])})
        mlflow.log_metrics({k: result[k] for k in ['delta_value', 'p_value', 'p_accuracy']})
        mlflow.log_artifact(str(OUT / 'analysis.json'))
        mlflow.log_artifact(str(ROOT / 'logs/outcomes.csv'))
    history = mlflow.search_runs(experiment_names=[EXPERIMENT], output_format='list')
    rows = [dict(id=r.info.run_id, name=r.info.run_name, status=r.info.status,
                 params=r.data.params, metrics={k: float(v) for k, v in r.data.metrics.items() if np.isfinite(v)})
            for r in history]
    save('mlflow_runs.json', rows)
    save('status.json', {'state': 'complete'})
    print(result)
    return result['promote']
