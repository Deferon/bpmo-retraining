"""Локальный интеграционный запуск настоящих задач DAG в одном процессе."""
from pathlib import Path
import subprocess
import os

if __name__ == '__main__':
    Path(os.environ['AIRFLOW_HOME']).mkdir(exist_ok=True, parents=True)
    subprocess.run(['airflow', 'db', 'migrate'], check=True)
    from dags.shopper import dag
    from dataflow import save, read
    run = dag.test()
    tasks = {item.task_id: {'state': str(item.state)}
             for item in run.get_task_instances()}
    record = dict(dag=dag.dag_id, run=run.run_id, status=str(run.state),
                  tasks={k: tasks[k] for k in dag.task_ids})
    print(record)
    save('airflow.json', record)
    if run.state != 'success':
        raise RuntimeError('Ошибка в DAG')
    from report import render
    render()
    print(read('status.json'))


