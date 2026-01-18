from zenml import step
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
import os 

def apply_tfidf(train_data: pd.DataFrame, max_features: int, ngram_range: tuple) -> tuple:
    """Apply TF-IDF with ngrams to the data."""
    try:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)

        X_train = train_data['clean_comment'].values
        y_train = train_data['category'].values

        # Perform TF-IDF transformation
        X_train_tfidf = vectorizer.fit_transform(X_train)

        

        

       
        return X_train_tfidf, y_train
    except Exception as e:
        logger.error('Error during TF-IDF transformation: %s', e)
        raise


from zenml import step
from sklearn.metrics import f1_score, accuracy_score
import mlflow

@step
def evaluate_model(model, test_data: pd.DataFrame) -> dict:
    X_test, y_test = apply_tfidf_test(test_data)

    y_pred = model.predict(X_test)

    f1 = f1_score(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("accuracy", accuracy)

    PROMOTION_THRESHOLD = 0.85

    return {
        "f1_score": f1,
        "accuracy": accuracy,
        "is_promotable": f1 >= PROMOTION_THRESHOLD
    }
