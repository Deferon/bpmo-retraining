"""PyCaret, проверка кандидата и регистрация неизменяемых версий моделей."""
import os
import joblib
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataflow import MODEL, SEED, MIN_F1, OUT, STATE, windows, encode, save, read

EXPERIMENT = 'shopper-automl'
BEST = STATE / 'models' / 'best_model'


def setup_tracking():
    STATE.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', 'sqlite:///' + str(STATE / 'mlflow.db')))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STATE / 'artifacts').as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


def validation(model, valid):
    x, y = encode(valid), valid.Revenue.astype(int)
    pred = model.predict(x)
    return {'f1': float(f1_score(y, pred)), 'accuracy': float(accuracy_score(y, pred)),
            'recall': float(recall_score(y, pred)), 'auc': float(roc_auc_score(y, model.predict_proba(x)[:, 1]))}


def register(model, label, stage, scores):
    client = setup_tracking()
    with mlflow.start_run(run_name=label) as run:
        mlflow.log_params({'estimator': type(model.steps[-1][1]).__name__, 'seed': SEED})
        mlflow.log_params({'est_' + k: str(v)[:450] for k, v in model.steps[-1][1].get_params().items()})
        mlflow.log_metrics({'validation_' + k: v for k, v in scores.items()})
        mlflow.log_artifact(str(OUT / 'drift.json'))
        if label == 'candidate':
            mlflow.log_artifact(str(OUT / 'leaderboard.csv'))
        mlflow.sklearn.log_model(model, 'model', pip_requirements=str(Path(__file__).with_name('requirements.txt')))
        mv = mlflow.register_model(f'runs:/{run.info.run_id}/model', MODEL)
        client.transition_model_version_stage(MODEL, mv.version, stage, archive_existing_versions=True)
    return dict(version=str(mv.version), run=mv.run_id, stage=stage, scores=scores)


def train():
    from pycaret.classification import ClassificationExperiment
    from imblearn.over_sampling import RandomOverSampler
    setup_tracking()
    _, new, _, _ = windows()
    data = encode(new).assign(Revenue=new.Revenue.astype(int)).reset_index(drop=True)
    experiment = ClassificationExperiment()
    experiment.setup(data=data, target='Revenue', session_id=SEED, n_jobs=1, fold=5,
                     train_size=.8, fix_imbalance=True, fix_imbalance_method=RandomOverSampler(random_state=SEED),
                     log_experiment=True, experiment_name=EXPERIMENT,
                     system_log=False, log_plots=False, html=False, verbose=False)
    winner = experiment.compare_models(include=['lr', 'rf', 'et', 'lightgbm'], sort='F1',
                                       fold=5, errors='raise', verbose=False)
    results = experiment.pull()
    results.to_csv(OUT / 'leaderboard.csv', index=False)
    print(results.to_string())
    # Переобучение победителя на всех новых строках, кроме валидации и A/B.
    best_model = experiment.finalize_model(winner)
    BEST.parent.mkdir(exist_ok=True, parents=True)
    experiment.save_model(best_model, str(BEST), verbose=False)
    while mlflow.active_run():
        mlflow.end_run()
    save('automl.json', {'winner': type(winner).__name__, 'ranking': results.to_dict('records')})
    return type(winner).__name__


def stage_models():
    client = setup_tracking()
    ref, _, valid, _ = windows()
    production = [v for v in client.search_model_versions(f"name='{MODEL}'")
                  if v.current_stage == 'Production']
    if production:
        version = production[0]
        baseline = mlflow.sklearn.load_model(f'models:/{MODEL}/{version.version}')
        a = dict(version=str(version.version), run=version.run_id, stage='Production',
                 scores=validation(baseline, valid))
    else:
        baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced',
                                                                        random_state=SEED))
        baseline.fit(encode(ref), ref.Revenue.astype(int))
        a = register(baseline, 'baseline', 'Production', validation(baseline, valid))
    # Читаем только локальный результат предыдущей задачи этого DAG.
    candidate = joblib.load(BEST.with_suffix('.pkl'))
    scores = validation(candidate, valid)
    if scores['f1'] < MIN_F1:
        save('registry.json', dict(A=a, rejected=scores, min_f1=MIN_F1))
        return False
    b = register(candidate, 'candidate', 'Staging', scores)
    save('registry.json', dict(A=a, B=b, min_f1=MIN_F1))
    print('Registry', a, b)
    return True

