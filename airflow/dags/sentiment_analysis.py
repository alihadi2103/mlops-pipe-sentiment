from airflow import DAG
from airflow.operators.python import PythonOperator
from pipelines.training_pipeline import training_pipeline
import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta


def run_zenml_pipeline():
    
    from zenml.pipelines.training_pipeline import training_pipeline

    training_pipeline(
        data_url="s3://ml-data-bucket/datasets/sentiment/train.csv"
    )

with DAG(
    dag_id="daily_sentiment_training",
    start_date=datetime.now(),
    schedule_interval="@daily",
    catchup=False,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=10),
    },
    tags=["ml", "zenml", "training"],
) as dag:

    run_pipeline = PythonOperator(
        task_id="run_training_pipeline",
        python_callable=run_zenml_pipeline,
    )
