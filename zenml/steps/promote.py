from zenml import step
import mlflow

@step
def promote_model(model, evaluation: dict):
    if not evaluation["is_promotable"]:
       
        return
    
    run_id = mlflow.active_run().info.run_id

    

    mlflow.register_model(
            model_uri=f"runs:/{run_id}/model",
            name="sentiment-lgbm"
            )
    


    client = mlflow.tracking.MlflowClient()
    latest_version = client.get_latest_versions(
    "sentiment-lgbm", stages=["None"]
    )[0].version

    client.transition_model_version_stage(
        name="sentiment-lgbm",
        version=latest_version,
        stage="Production",
        archive_existing_versions=True
        )

