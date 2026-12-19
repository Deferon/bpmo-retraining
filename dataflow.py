"""Фиксированное разделение по времени и PSI по источникам трафика."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
STATE = Path(os.getenv('STATE_DIR', ROOT / 'state')).resolve()
OUT = ROOT / 'reports'
MODEL = 'shopper-intent'
SEED = 42
CUTOFF = float(os.getenv('DRIFT_THRESHOLD', '0.20'))
MIN_F1 = float(os.getenv('MIN_F1', '0.35'))
B_SHARE = float(os.getenv('B_SHARE', '0.50'))
NUM = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
       'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'SpecialDay']
FEATURES = NUM + ['Weekend', 'NewVisitor'] + [f'traffic_{i}' for i in range(1, 21)]


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf8'))


def windows():
    data = pd.read_csv(ROOT / 'data/online_shoppers_intention.csv')
    ref = data[~data.Month.isin(['Nov', 'Dec'])].copy()
    nov = data[data.Month == 'Nov']
    pool, replay = train_test_split(nov, test_size=1200, random_state=SEED)
    train, valid = train_test_split(pool, test_size=300, stratify=pool.Revenue, random_state=SEED)
    return ref, train, valid, replay


def encode(data):
    # Фиксированный словарь кодов. PageValues исключён как возможный прокси покупки.
    result = data[NUM].astype('float64').copy()
    result['Weekend'] = data.Weekend.astype(float)
    result['NewVisitor'] = (data.VisitorType == 'New_Visitor').astype(float)
    for code in range(1, 21):
        result[f'traffic_{code}'] = (data.TrafficType == code).astype(float)
    return result[FEATURES]


def psi(left, right):
    if not len(left) or not len(right):
        raise ValueError('Оба окна должны содержать наблюдения')
    counts = pd.concat([left.value_counts(), right.value_counts()], axis=1).fillna(0).sort_index()
    counts.columns = ['ref', 'now']
    # Добавляем по половине наблюдения, чтобы учесть отсутствующие категории.
    shares = (counts + .5) / (counts.sum() + .5 * len(counts))
    parts = (shares.now - shares.ref) * np.log(shares.now / shares.ref)
    return float(parts.sum()), [{'source': int(i), 'reference': float(shares.ref[i]),
                                'current': float(shares.now[i]), 'psi': float(parts[i])}
                               for i in parts.sort_values(ascending=False).index]


def check_drift():
    ref, train, valid, replay = windows()
    score, parts = psi(ref.TrafficType, train.TrafficType)
    result = dict(psi=score, threshold=CUTOFF, detected=score > CUTOFF, feature='TrafficType',
                  n_reference=len(ref), n_train=len(train), n_valid=len(valid), n_ab=len(replay),
                  contributions=parts)
    save('drift.json', result)
    print(f'TrafficType PSI={score:.4f}, threshold={CUTOFF}, retrain={score > CUTOFF}')
    return result['detected']
