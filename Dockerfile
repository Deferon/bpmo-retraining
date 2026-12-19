FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    AIRFLOW_HOME=/state/airflow AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__CORE__DAGS_FOLDER=/project/dags PYTHONPATH=/project \
    MLFLOW_TRACKING_URI=sqlite:////state/mlflow.db STATE_DIR=/state
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.8.22
WORKDIR /project
COPY requirements.txt requirements.lock ./
RUN uv pip install --system --no-cache -r requirements.txt -c requirements.lock
ENV GIT_PYTHON_REFRESH=quiet
COPY . .
CMD ["python", "run.py"]


