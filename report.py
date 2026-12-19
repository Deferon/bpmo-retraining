"""Формирование автономного HTML-отчёта по результатам запуска DAG."""
import csv
import json
from pathlib import Path
from cohorts import from_log
from view import n, pct, page, table, scale, export

ROOT = Path(__file__).parent
OUT = ROOT / 'reports'


def read(name):
    return json.loads((OUT / (name + '.json')).read_text(encoding='utf8'))


def render():
    dag, drift = read('airflow'), read('drift')
    captions = ['Сравнение источников трафика', 'Выбор модели по F1', 'Проверка и регистрация',
                'Повтор запросов через Flask', 'Проверка условий перехода']
    steps = [[task, label, vals['state']] for (task, vals), label in zip(dag['tasks'].items(), captions)]
    first = page('Прогноз покупки в интернет-магазине',
                 'Airflow выполняет пять задач по требованию. Эксперимент воспроизводит ноябрьские сессии из набора UCI.',
                 table(['Задача Airflow', 'Назначение', 'Статус'], steps),
                 f'Запуск {dag["dag"]} от {dag["run"][8:27].replace("T", " ")} UTC. '
                 'Целевая переменная Revenue показывает, завершилась ли сессия покупкой.')
    if read('status')['state'] != 'complete':
        reason = ('PSI не превысил порог, поэтому обучение не запускалось.'
                  if not drift['detected'] else 'Кандидат не прошёл проверку F1. A/B-тест не запускался.')
        export(OUT / 'index.html', 'Airflow', 'Переобучение модели',
               [('dag', 'Запуск', first)], reason)
        return
    second = page(f'Сдвиг трафика запустил обучение при PSI {n(drift["psi"])}',
                  f'Порог равен {n(drift["threshold"],2)}. Эталон содержит {drift["n_reference"]} сессий до ноября, '
                  f'для обучения доступны {drift["n_train"]} ноябрьских сессий.',
                  table(['Код источника', 'До ноября', 'Ноябрь', 'Вклад в PSI'],
                        [[c['source'], pct(c['reference']), pct(c['current']), n(c['psi'])]
                         for c in drift['contributions'][:4]], 0),
                  'Показаны четыре наибольших вклада. Для каждого источника учтено по половине дополнительного '
                  'наблюдения в обоих окнах. Изменение состава трафика само по себе не доказывает падения качества.')
    automl, reg, ab = read('automl'), read('registry'), read('analysis')
    ranking = automl['ranking']
    third = page('PyCaret сравнил четыре алгоритма',
                 'Средние метрики по пяти блокам кросс-валидации. Балансировка классов проводится на обучающей части каждого блока.',
                 table(['Алгоритм', 'Accuracy', 'ROC-AUC', 'Recall', 'F1'],
                       [[r['Model'], n(r['Accuracy']), n(r['AUC']), n(r['Recall']), scale(r['F1'])]
                        for r in ranking], 0),
                 f'По F1 победила модель {ranking[0]["Model"]}. После выбора PyCaret заново обучил её на всех '
                 f'{drift["n_train"]} сессиях обучающего окна. Метрики и параметры сохранены в MLflow.')
    registry = page('Версии моделей перед A/B-тестом',
                    f'На {drift["n_valid"]} отдельных сессиях проверяется допуск в Staging. Минимальный F1 кандидата равен {n(reg["min_f1"],2)}.',
                    table(['Вариант', 'Версия', 'Стадия', 'F1', 'Recall', 'ROC-AUC'],
                          [[arm, 'v' + reg[arm]['version'], reg[arm]['stage']] +
                           [n(reg[arm]['scores'][k]) for k in ['f1', 'recall', 'auc']] for arm in 'AB'], 1) +
                    '<pre>' + '\n'.join(f'{arm}   MLflow run   {reg[arm]["run"]}' for arm in 'AB') + '</pre>',
                    'Модель A обучалась на более ранних сессиях. Модель B прошла проверку F1. '
                    'На время эксперимента роутер закрепляет обе версии.')
    with (ROOT / 'logs/outcomes.csv').open(encoding='utf8') as f:
        outcomes = list(csv.DictReader(f))
    a, b = ab['A'], ab['B']
    count = len(outcomes)
    audit = from_log(outcomes, ROOT / 'logs/requests.jsonl')
    if any(audit[arm]['n'] != ab[arm]['n'] for arm in 'AB'):
        raise ValueError('Размеры групп не совпадают с отчётом A/B')
    (OUT / 'cohorts.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf8')
    warning = ('Отклонение от заданного распределения требует проверки на новой выборке.'
               if audit['split_p'] < .05 else 'Значимого отклонения от заданных долей не обнаружено.')
    cohorts = page('Распределение сессий и вовлечённость',
                   f'Для всех {count} сессий группа совпала с правилом роутера. '
                   'Вовлечённость измеряем числом просмотренных страниц товаров за сессию (ProductRelated).',
                   table(['Группа', 'План', 'Фактически', 'Сессии', 'Среднее число страниц', 'Медиана'],
                         [[arm, pct(target), pct(audit[arm]['n'] / count), audit[arm]['n'],
                           n(audit[arm]['mean_product_pages'], 2), n(audit[arm]['median_product_pages'], 1)]
                          for arm, target in [('A', 1 - audit['b_share']), ('B', audit['b_share'])]]),
                   f'Двусторонний биномиальный тест для доли B дал p = {n(audit["split_p"], 4)}. '
                   + warning + ' Покупки и просмотры состоялись до запуска моделей. '
                   'Эти показатели описывают состав групп и не измеряют эффект от внедрения.')
    router = page(f'Flask обработал {count:,} запросов'.replace(',', ' '),
                  f'Хеш идентификатора сессии определяет вариант. Группа A получила {a["n"]} запросов, '
                  f'группа B получила {b["n"]} ({pct(b["n"]/count)}).',
                  table(['Сессия', 'Версия', 'Группа', 'P(покупки)', 'Прогноз', 'Факт'],
                        [[r['user_id'], 'v' + r['version'], r['arm'], n(float(r['probability'])),
                          r['prediction'], r['actual']] for r in outcomes[:5]]),
                  f'Первые пять строк журнала. Перед запуском долю B переключили с 30 % на {pct(float(outcomes[0]["b_share"]))}. '
                  'Фактические покупки присоединены по идентификатору после получения прогнозов.')
    scores = page('Сравнение на отложенных сессиях',
                  'Порог вероятности покупки равен 0,5 для обеих моделей. Положительный прогноз означает предложение контакта.',
                  table(['Вариант', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'],
                        [[arm] + [n(ab[arm][k], 4) for k in ['accuracy', 'precision', 'recall', 'f1', 'auc']]
                         for arm in 'AB']) + '<br>' +
                  table(['Матрица ошибок', 'TN', 'FP', 'FN', 'TP'],
                        [[arm] + ab[arm]['cm'][0] + ab[arm]['cm'][1] for arm in 'AB']),
                  f'По критерию χ² для доли верных ответов p = {n(ab["p_accuracy"],4)}. '
                  f'Разница в Recall между B и A составляет {n(100*(b["recall"]-a["recall"]),1)} п. п. '
                  'При близких F1 модели пропускают разную долю покупателей.')
    decision = page('Модель B переходит в Production' if ab['promote'] else 'Модель A остаётся в Production',
                    'Условная ценность контакта с покупателем равна +9, с остальными −1. Без контакта начисляется 0. '
                    'Это учебная оценка без измерения фактической выручки.',
                    table(['Вариант', 'Доля покупок', 'Доля контактов', 'Ценность на сессию', 'Итоговая стадия'],
                          [[arm, pct(ab[arm]['conversion']), pct(ab[arm]['contact_rate']),
                            n(ab[arm]['mean_value']), ab[arm]['final_stage']] for arm in 'AB'], int(ab['promote'])) +
                    f'<pre>B − A    {n(ab["delta_value"])} у. е. на сессию\n95 % ДИ  [{n(ab["ci95"][0])}, {n(ab["ci95"][1])}]'
                    f'     Тест Уэлча    p = {n(ab["p_value"])}</pre>',
                    'Кандидат прошёл все заданные проверки.' if ab['promote'] else
                    'Для замены модели нужны значимый рост ценности и улучшение F1 без снижения Recall. '
                    'До следующей проверки стоит подобрать порог B на валидации и собрать новую тестовую выборку.')
    export(OUT / 'index.html', 'Итоговая работа', 'Переобучение модели покупок',
           [('dag', 'Airflow', first), ('psi', 'Дрифт', second), ('automl', 'PyCaret', third),
            ('registry', 'MLflow', registry), ('flask', 'Роутер', router),
            ('cohorts', 'Группы', cohorts), ('ab', 'A/B-тест', scores), ('decision', 'Решение', decision)],
           'C. Sakar, Y. Kastro, <a href="https://doi.org/10.24432/C5F88Q">Online Shoppers Purchasing Intention</a>, UCI, 2018.')


if __name__ == '__main__':
    render()
