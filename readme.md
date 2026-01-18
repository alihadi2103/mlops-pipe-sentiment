# MLOps Training Pipeline – Full Architecture & Code Structure 

This repository implements a **production-grade, cloud-native MLOps Training-deployement for sentiment analysis model ** built on **Airflow, ZenML, MLflow, Docker, Kubernetes (EKS), and AWS managed services** using **Airflow CeleryExecutor** for task orchestration.

The design follows **strict separation of concerns**, **stateless compute**, and **externalized state**, making it scalable, reproducible, and audit-ready.

---

## 1. High-Level Architecture Overview

```
┌────────────────────────────┐
│        GitHub Repo         │
│ (DAGs, pipelines, images) │
└────────────┬──────────────┘
             │ CI/CD (GitHub Actions)
             ▼
┌────────────────────────────┐
│     Docker Image Registry  │
│ (Airflow base / worker /   │
│  scheduler / MLflow)       │
└────────────┬──────────────┘
             │
             ▼
┌──────────────────────────────────────────────┐
│                AWS EKS Cluster                │
│                                              │
│  ┌───────────────┐   ┌──────────────────┐   │
│  │ Airflow       │   │ Airflow Workers  │   │
│  │ Scheduler &   │◀──▶│ (CeleryExecutor)│   │
│  │ Webserver     │   └──────────────────┘   │
│  └──────┬────────┘            │               │
│         │                     ▼               │
│         │           ZenML Pipelines            │
│         │                     │               │
│         ▼                     ▼               │
│   Airflow Metadata DB     ZenML Metadata DB    │
│        (RDS)                   (RDS)          │
│                                              │
│                  MLflow Server                │
│                     │                        │
│                     ▼                        │
│              MLflow Backend DB (RDS)          │
│                                              │
└───────────────────┬──────────────────────────┘
                    ▼
               AWS S3 Buckets
         (Artifacts, Models, Datasets)
```

---

## 2. Core Design Principles

* **Stateless containers** – no local persistence
* **Externalized state** – all state in AWS managed services
* **Strict dependency isolation** – base vs worker images
* **Lazy imports** – scheduler never imports ML code
* **Single responsibility per system**

---

## 3. Repository Structure

```
repo/
├── .github/workflows/ci-cd.yaml   # CI/CD: build, test, push, deploy
├── docker/
│   ├── Dockerfile.airflow-base     # Airflow + providers + ZenML
│   ├── Dockerfile.scheduler        # FROM airflow-base
│   ├── Dockerfile.worker           # FROM airflow-base + ML deps
│   └── Dockerfile.mlflow           # Standalone MLflow server
├── requirements/
│   ├── airflow-base.txt            # Airflow core deps
│   ├── airflow-worker.txt          # ML-only deps
│   └── mlflow.txt                  # MLflow server deps
├── dags/training_dag.py            # Airflow DAG using PythonOperator
├── zenml/pipelines/training_pipeline.py
├── zenml/steps/ingest.py
├── zenml/steps/preprocess.py
├── zenml/steps/train.py
├── zenml/steps/evaluate.py
├── k8s/deployments/airflow-*.yaml
├── k8s/deployments/mlflow.yaml
├── k8s/configmaps/airflow-config.yaml
└── k8s/secrets/*.yaml
```

---

## 4. Airflow Execution Model (CeleryExecutor)

* Scheduler parses DAGs
* Tasks are sent to **Celery queue**
* Workers pick up tasks from Redis broker
* Workers run ML pipelines using ZenML
* Task results stored in Airflow metadata DB (RDS)
* Airflow webserver shows DAG state

**Requires**:

* Airflow metadata DB (Postgres RDS)
* Celery broker (Redis ElastiCache)
* Worker pods (EKS)

---

## 5. ZenML + MLflow Integration

* ZenML pipeline steps run inside worker pods
* ZenML tracks **pipeline metadata and lineage** in its DB
* MLflow tracks experiments, metrics, and model artifacts
* Artifacts stored in S3

DAG example:

```python
def run_pipeline():
    from zenml.pipelines.training_pipeline import training_pipeline
    training_pipeline(data_url="s3://bucket/data.csv")
```

---

## 6. Environment Variables

### Airflow

```
AIRFLOW__CORE__EXECUTOR=CeleryExecutor
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:PASS@rds-airflow.amazonaws.com:5432/airflow
AIRFLOW__CELERY__BROKER_URL=redis://elasticache-redis.amazonaws.com:6379/0
AIRFLOW__CELERY__RESULT_BACKEND=db+postgresql://airflow:PASS@rds-airflow.amazonaws.com:5432/airflow
```

### ZenML

```
ZENML_STORE_URL=postgresql://zenml:PASS@rds-zenml.amazonaws.com:5432/zenml
ZENML_ARTIFACT_STORE=s3://ml-artifacts-bucket/zenml
```

### MLflow

```
MLFLOW_BACKEND_STORE_URI=postgresql://mlflow:PASS@rds-mlflow.amazonaws.com:5432/mlflow
MLFLOW_ARTIFACT_ROOT=s3://ml-artifacts-bucket/mlflow
```

### AWS

```
AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY
AWS_DEFAULT_REGION
```

Injected via Kubernetes secrets.

---

## 7. CI/CD Flow

1. Run tests on pushed code
2. Build Docker images
3. Push to Docker registry
4. Apply Kubernetes manifests for scheduler, webserver, workers, MLflow
5. Airflow scheduler parses DAGs and enqueues tasks
6. Workers execute tasks only if tests pass

---

## 8. Database Responsibilities

| System  | Database Purpose                             |
| ------- | -------------------------------------------- |
| Airflow | Scheduling, retries, task state              |
| ZenML   | Pipeline lineage, step metadata, caching     |
| MLflow  | Experiment tracking, metrics, model registry |

---

## 9. Production Guarantees

* Stateless containers
* Externalized state in AWS managed services
* Reproducible pipelines
* Clear lineage and audit trail
* Scalable workers via Kubernetes
* Fault-tolerant execution

---

## 10. Mental Model

> **Airflow decides WHEN**
> **ZenML defines WHAT**
> **MLflow measures HOW WELL**

This separation ensures maintainability, reproducibility, and production readiness.
