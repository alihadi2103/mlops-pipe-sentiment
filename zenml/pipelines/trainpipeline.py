from zenml import pipeline
from zenml.steps.ingest import ingest_data
from zenml.steps.clean import clean_data
from zenml.steps.treat import treat
from zenml.steps.train import train_model
from zenml.steps.evaluate import evaluate_model
from zenml.steps.promote import promote_model

@pipeline
def training_pipeline(path:str):
    raw = ingest_data(path)
    cleaned = clean_data(raw)
    train_data, test_data = treat(cleaned)

    model = train_model(train_data)

    evaluation = evaluate_model(
        model=model,
        test_data=test_data
    )

    promote_model(
        model=model,
        evaluation=evaluation
    )
