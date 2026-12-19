from datetime import timedelta

import pendulum # type: ignore

from airflow.sdk import DAG, Param # type: ignore
from airflow.providers.standard.operators.bash import BashOperator # type: ignore


PROJECT_DIR = "/opt/project"
ML_PYTHON = "/home/airflow/ml-venv/bin/python"


default_args = {
    "owner": "ml-team",
    "retries": 1,
    "retry_delay": timedelta(seconds=30),
}


with DAG(
    dag_id="madrid_ml_pipeline",
    description="Madrid real estate ML lifecycle pipeline",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["ml", "real-estate", "mlflow"],
    params={
            "strict_quality_gate": Param(
                default=False,
                type="boolean",
                description="Enable strict quality gate for failure demonstration",
            ),
    },
) as dag:
    prepare = BashOperator(
        task_id="prepare",
        bash_command=f"{ML_PYTHON} -m src.data.prepare",
        cwd=PROJECT_DIR,
    )

    train = BashOperator(
        task_id="train",
        bash_command=f"{ML_PYTHON} -m src.models.train",
        cwd=PROJECT_DIR,
        retries=0,
    )

    register = BashOperator(
        task_id="register",
        bash_command=f"{ML_PYTHON} -m src.models.register",
        cwd=PROJECT_DIR,
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=f"{ML_PYTHON} -m src.evaluation.evaluate",
        cwd=PROJECT_DIR,
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=f"{ML_PYTHON} -m src.evaluation.validate",
        cwd=PROJECT_DIR,
        retries=0,
        env={
            "STRICT_QUALITY_GATE": (
                "{{ '1' if params.strict_quality_gate else '0' }}"
            ),
        },
        append_env=True,
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=f"{ML_PYTHON} -m src.models.publish",
        cwd=PROJECT_DIR,
        retries=0,
    )

    prepare >> train >> register >> evaluate >> validate >> publish # type: ignore
