
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .data_prep import load_data, get_feature_target, build_preprocessor
from .config import BEST_MODEL_PATH, METRICS_PATH, RANDOM_STATE, TEST_SIZE
from .utils import save_json


def train_and_select_model():
    df = load_data()
    X, y = get_feature_target(df)
    preprocessor, _, _ = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Logistic Regression pipeline + grid
    log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    pipe_log = Pipeline(
        steps=[("preprocess", preprocessor), ("clf", log_reg)]
    )

    param_grid_log = {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs"],
    }

    grid_log = GridSearchCV(
        pipe_log,
        param_grid_log,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_log.fit(X_train, y_train)
    best_log = grid_log.best_estimator_
    y_pred_log = best_log.predict(X_test)
    acc_log = accuracy_score(y_test, y_pred_log)

    # Random Forest pipeline + grid
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    pipe_rf = Pipeline(
        steps=[("preprocess", preprocessor), ("clf", rf)]
    )

    param_grid_rf = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5],
    }

    grid_rf = GridSearchCV(
        pipe_rf,
        param_grid_rf,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_rf.fit(X_train, y_train)
    best_rf = grid_rf.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)

    if acc_rf >= acc_log:
        best_model = best_rf
        model_name = "RandomForest"
        y_pred_best = y_pred_rf
        best_acc = acc_rf
    else:
        best_model = best_log
        model_name = "LogisticRegression"
        y_pred_best = y_pred_log
        best_acc = acc_log

    print(f"Best model: {model_name}, Accuracy: {best_acc:.4f}")

    # Save model
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"Saved best model to {BEST_MODEL_PATH}")

    # Save metrics
    report = classification_report(y_test, y_pred_best, output_dict=True)
    cm = confusion_matrix(y_test, y_pred_best).tolist()

    metrics = {
        "best_model": model_name,
        "accuracy": best_acc,
        "classification_report": report,
        "confusion_matrix": cm,
    }
    save_json(metrics, METRICS_PATH)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    train_and_select_model()
