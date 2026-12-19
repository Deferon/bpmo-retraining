"""Отправка реальных HTTP-запросов к Flask без передачи правильного ответа."""
import json
import logging
from threading import Thread

import pandas as pd
import requests
from werkzeug.serving import make_server

from app import create_app, load_versions
from dataflow import ROOT, B_SHARE, windows, encode, save


def replay():
    if not 0 < B_SHARE < 1:
        raise ValueError('Для A/B обе ветви должны получать трафик')
    log_path = ROOT / 'logs' / 'requests.jsonl'
    log_path.parent.mkdir(exist_ok=True)
    log_path.write_text('', encoding='utf8')
    server = make_server('127.0.0.1', 0, create_app(load_versions(), log_path))
    url = f'http://127.0.0.1:{server.server_port}'
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    sample = windows()[-1]
    truth = {f'session-{i}': int(row) for i, row in sample.Revenue.items()}
    try:
        with requests.Session() as http:
            for fraction in (.3, B_SHARE):
                resp = http.post(url + '/traffic', json={'b_share': fraction}, timeout=15)
                resp.raise_for_status()
                assert resp.json()['b_share'] == fraction
            for n, (idx, features) in enumerate(encode(sample).iterrows(), 1):
                payload = {'user_id': f'session-{idx}', 'features': features.to_dict()}
                if n == 1:
                    save('example.json', payload)
                response = http.post(url + '/predict', json=payload, timeout=30)
                response.raise_for_status()
                if n % 300 == 0:
                    print(f'HTTP 200: {n} / {len(sample)}')
    finally:
        server.shutdown()
        worker.join()
        server.server_close()
    requests_log = [json.loads(row) for row in log_path.read_text(encoding='utf8').splitlines()]
    df = pd.DataFrame([r for r in requests_log if r['path'] == '/predict'])
    assert df.user_id.is_unique and set(df.user_id) == set(truth)
    df['actual'] = df.user_id.map(truth)
    df.drop(columns=['features']).to_csv(ROOT / 'logs' / 'outcomes.csv', index=False)
    return df.arm.value_counts().to_dict()
