"""Airflow 2.10.5. Один снимок данных запускается по требованию."""
import pendulum
from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor


def detect():
    from dataflow import check_drift, save
    save('status.json', {'state': 'checking'})
    if not check_drift():
        save('status.json', {'state': 'no_drift'})
        raise AirflowSkipException('PSI не превышает порог')
    return True


def train():
    from training import train as fit
    return fit()


def register():
    from training import stage_models
    from dataflow import save
    if not stage_models():
        save('status.json', {'state': 'validation_rejected'})
        raise AirflowSkipException('F1 кандидата ниже порога')
    return True


def simulate():
    from replay import replay
    return replay()


def result():
    from analysis import decide
    return decide()


with DAG('shopper_retraining', schedule=None, start_date=pendulum.datetime(2025, 1, 1, tz='UTC'),
         catchup=False, max_active_runs=1, tags=['ml', 'retail']) as dag:
    sensor = PythonSensor(task_id='check_drift', python_callable=detect, poke_interval=15, timeout=120)
    automl = PythonOperator(task_id='pycaret_automl', python_callable=train)
    registry = PythonOperator(task_id='mlflow_registry', python_callable=register)
    router = PythonOperator(task_id='flask_ab', python_callable=simulate)
    decision = PythonOperator(task_id='evaluate_ab', python_callable=result)
    sensor >> automl >> registry >> router >> decision
