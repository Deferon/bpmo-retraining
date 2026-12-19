"""HTTP-роутер. Версии фиксируются на время эксперимента."""
import hashlib
import json
import math
from datetime import datetime, timezone
from threading import Lock

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from dataflow import B_SHARE, FEATURES, MODEL, OUT, ROOT, STATE, read


def variant(user_id, share):
    digest = hashlib.sha256(('nov-01:' + user_id).encode()).digest()
    bucket = int.from_bytes(digest[:8], 'big') / (1 << 64)
    return 'B' if bucket < share else 'A'


def load_versions():
    import mlflow.sklearn
    from training import setup_tracking
    client = setup_tracking()
    versions = read('registry.json')
    if 'B' not in versions:
        raise ValueError('Кандидат не допущен к A/B')
    result = {}
    for arm in ('A', 'B'):
        v = versions[arm]['version']
        if client.get_model_version(MODEL, v).run_id != versions[arm]['run']:
            raise ValueError('Неверная версия в Registry')
        result[arm] = (v, mlflow.sklearn.load_model(f'models:/{MODEL}/{v}'))
    return result


def create_app(models, log_path, share=B_SHARE):
    if not 0 <= share <= 1:
        raise ValueError('Доля B вне диапазона [0,1]')
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 65536
    log_path.parent.mkdir(exist_ok=True, parents=True)
    lock = Lock()

    def log(row):
        row['time'] = datetime.now(timezone.utc).isoformat()
        with lock, log_path.open('a', encoding='utf8') as file:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

    def invalid(reason):
        log({'path': request.path, 'status': 400, 'error': reason})
        return jsonify(error=reason), 400

    @app.get('/')
    def dashboard():
        return send_from_directory(OUT, 'index.html')

    @app.route('/traffic', methods=['GET', 'POST'])
    def traffic():
        nonlocal share
        if request.method == 'POST':
            body = request.get_json(silent=True)
            value = body.get('b_share') if isinstance(body, dict) else None
            if type(value) not in (int, float) or not 0 <= value <= 1:
                return invalid('Expected b_share in [0, 1]')
            share = float(value)
        result = dict(b_share=share, versions={k: v[0] for k, v in models.items()})
        log(dict(path='/traffic', status=200, **result))
        return result

    @app.post('/predict')
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return invalid('Expected a JSON object')
        uid, features = body.get('user_id'), body.get('features')
        if not isinstance(uid, str) or not uid.strip() or len(uid) > 80:
            return invalid('Expected a non-empty user_id')
        if not isinstance(features, dict) or set(features) != set(FEATURES):
            return invalid('Feature schema mismatch')
        if not all(type(v) in (float, int) and abs(v) < 1e12 and math.isfinite(v) for v in features.values()):
            return invalid('Expected finite numeric features')
        fraction = share
        arm = variant(uid, fraction)
        version, model = models[arm]
        frame = pd.DataFrame([features], columns=FEATURES, dtype=float)
        probability = float(model.predict_proba(frame)[0, 1])
        result = dict(user_id=uid, arm=arm, version=version, probability=probability,
                      prediction=int(probability >= .5), b_share=fraction)
        log(dict(path='/predict', status=200, features=features, **result))
        return result

    return app


if __name__ == '__main__':
    status = read('status.json')
    if status['state'] != 'complete':
        print('A/B не запускался. Состояние:', status['state'])
    else:
        # После завершения теста интерфейс служит для демонстрации зафиксированных версий.
        create_app(load_versions(), STATE / 'live.jsonl', 1.0 if read('analysis.json')['promote'] else B_SHARE
                   ).run(host='0.0.0.0', port=5000, threaded=False)
