"""Проверки распределения сессий и описательная статистика вовлечённости."""
import json
from statistics import mean, median

from scipy.stats import binomtest

from app import variant


def describe(outcomes, requests):
    """Сверяем журнал до присоединения меток с итогами по тем же сессиям."""
    events = [r for r in requests if r['path'] == '/predict']
    by_id = {r['user_id']: r for r in events}
    ids = {row['user_id'] for row in outcomes}
    if not ids or len(by_id) != len(events) or len(ids) != len(outcomes) or ids != set(by_id):
        raise ValueError('Пропуски или дубли идентификаторов сессий')
    fractions = {r['b_share'] for r in events}
    if len(fractions) != 1:
        raise ValueError('Доля трафика B менялась во время оценки')
    share = fractions.pop()
    if not 0 < share < 1:
        raise ValueError('Обеим моделям нужна ненулевая доля трафика')

    views = {'A': [], 'B': []}
    for row in outcomes:
        uid = row['user_id']
        record = by_id[uid]
        arm = variant(uid, share)
        if (record['status'] != 200 or record['arm'] != arm or row['arm'] != arm
                or float(row['b_share']) != share or str(record['version']) != str(row['version'])
                or int(row['prediction']) != record['prediction']):
            raise ValueError(f'Некорректная запись для {uid}')
        views[arm].append(record['features']['ProductRelated'])

    # Тест проверяет долю трафика при гипотезе независимых назначений.
    # Воспроизведение фиксированной истории не даёт нового эксперимента.
    result = {'b_share': share, 'verified': len(ids),
              'split_p': float(binomtest(len(views['B']), len(ids), p=share).pvalue)}
    for arm, counts in views.items():
        if not counts:
            raise ValueError('В обеих группах должны быть сессии')
        result[arm] = {'n': len(counts), 'mean_product_pages': mean(counts),
                       'median_product_pages': median(counts)}
    return result


def from_log(outcomes, path):
    with path.open(encoding='utf8') as file:
        return describe(outcomes, (json.loads(line) for line in file))
