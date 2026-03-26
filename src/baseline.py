import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

LABEL_NAMES = ["depression", "anxiety", "bipolar", "ptsd"]


def run_baseline(
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
) -> dict:
    """
    Train and evaluate a TF-IDF + Logistic Regression baseline.

    Returns:
        dict with keys: weighted_f1, per_class_f1, classification_report_str
    """
    print("\n" + "=" * 60)
    print("BASELINE: TF-IDF + Logistic Regression")
    print("=" * 60)

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    strip_accents="unicode",
                    analyzer="word",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    multi_class="multinomial",
                    random_state=42,
                ),
            ),
        ]
    )

    print("Training TF-IDF + LogReg pipeline...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    report_str = classification_report(
        y_test,
        y_pred,
        target_names=LABEL_NAMES,
        digits=4,
    )

    print(f"\nWeighted F1: {weighted_f1:.4f} ({weighted_f1 * 100:.2f}%)")
    print("\nClassification Report:")
    print(report_str)

    per_class_f1 = f1_score(y_test, y_pred, average=None)
    per_class_dict = {LABEL_NAMES[i]: float(per_class_f1[i]) for i in range(len(LABEL_NAMES))}

    return {
        "weighted_f1": float(weighted_f1),
        "per_class_f1": per_class_dict,
        "classification_report": report_str,
        "model": pipeline,
    }
