import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABEL_NAMES = ["depression", "anxiety", "bipolar", "ptsd"]


def _predict(model, tokenizer, texts: list[str], batch_size: int = 32) -> np.ndarray:
    device = next(model.parameters()).device
    all_preds = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)

    return np.array(all_preds)


def evaluate_model(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    output_dir: str = ".",
) -> dict:
    """
    Run evaluation on test set and produce metrics + confusion matrix plot.

    Args:
        model: fine-tuned DistilBERT model
        tokenizer: matching tokenizer
        test_df: DataFrame with 'text' and 'label' columns
        output_dir: directory to save confusion_matrix.png

    Returns:
        dict with weighted_f1, per_class metrics, classification_report_str
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    print(f"\n{'=' * 60}")
    print("EVALUATION: DistilBERT on Test Set")
    print("=" * 60)

    texts = test_df["text"].tolist()
    true_labels = test_df["label"].values

    print(f"Running inference on {len(texts)} test samples...")
    predictions = _predict(model, tokenizer, texts)

    weighted_f1 = f1_score(true_labels, predictions, average="weighted")
    macro_f1 = f1_score(true_labels, predictions, average="macro")
    weighted_precision = precision_score(true_labels, predictions, average="weighted")
    weighted_recall = recall_score(true_labels, predictions, average="weighted")

    per_class_f1 = f1_score(true_labels, predictions, average=None, labels=list(range(len(LABEL_NAMES))))
    per_class_precision = precision_score(true_labels, predictions, average=None, labels=list(range(len(LABEL_NAMES))))
    per_class_recall = recall_score(true_labels, predictions, average=None, labels=list(range(len(LABEL_NAMES))))

    report_str = classification_report(
        true_labels,
        predictions,
        target_names=LABEL_NAMES,
        digits=4,
    )

    print(f"\nWeighted F1:        {weighted_f1:.4f} ({weighted_f1 * 100:.2f}%)")
    print(f"Macro F1:           {macro_f1:.4f} ({macro_f1 * 100:.2f}%)")
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall:    {weighted_recall:.4f}")
    print("\nPer-class Precision (target: >68% for all):")
    for name, p in zip(LABEL_NAMES, per_class_precision):
        status = "✓" if p >= 0.68 else "✗"
        print(f"  {status} {name}: {p * 100:.2f}%")
    print("\nClassification Report:")
    print(report_str)

    # Save confusion matrix
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(true_labels, predictions)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("DistilBERT Confusion Matrix — Mental Health Classification", fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\nConfusion matrix saved to: {cm_path}")

    return {
        "weighted_f1": float(weighted_f1),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "per_class_f1": {LABEL_NAMES[i]: float(per_class_f1[i]) for i in range(len(LABEL_NAMES))},
        "per_class_precision": {LABEL_NAMES[i]: float(per_class_precision[i]) for i in range(len(LABEL_NAMES))},
        "per_class_recall": {LABEL_NAMES[i]: float(per_class_recall[i]) for i in range(len(LABEL_NAMES))},
        "classification_report": report_str,
        "predictions": predictions,
        "true_labels": true_labels,
    }


def load_and_evaluate(
    model_dir: str,
    test_df: pd.DataFrame,
    output_dir: str = ".",
) -> dict:
    """Load a saved model and evaluate it."""
    print(f"Loading model from {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return evaluate_model(model, tokenizer, test_df, output_dir=output_dir)
