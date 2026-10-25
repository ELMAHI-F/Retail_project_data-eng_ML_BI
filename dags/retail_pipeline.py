from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

DBT = "/home/airflow/dbt_venv/bin/dbt"
FLAGS = "--target-path /tmp/dbt_target --log-path /tmp/dbt_logs"
PROJECT = "cd /opt/airflow/dbt_project"

with DAG(
    dag_id="retail_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
    tags=["retail"],
) as dag:
    ingest = BashOperator(
        task_id="ingest_raw",
        bash_command="python /opt/airflow/scripts/ingest.py",
    )
    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command=f"{PROJECT} && {DBT} run {FLAGS}",
    )
    dbt_test = BashOperator(
        task_id="dbt_test",
        bash_command=f"{PROJECT} && {DBT} test {FLAGS}",
    )

    ingest >> dbt_run >> dbt_test