import os
import numpy as np
import torch
import pandas as pd
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

LABEL_NAMES = ["depression", "anxiety", "bipolar", "ptsd"]
MODEL_NAME = "distilbert-base-uncased"


class MentalHealthDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    """Custom Trainer that uses class-weighted CrossEntropyLoss."""

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weights = self.class_weights.to(logits.device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    weighted_f1 = f1_score(labels, predictions, average="weighted")
    macro_f1 = f1_score(labels, predictions, average="macro")
    per_class = f1_score(labels, predictions, average=None, labels=list(range(len(LABEL_NAMES))))
    metrics = {
        "eval_f1": weighted_f1,
        "eval_macro_f1": macro_f1,
    }
    for i, name in enumerate(LABEL_NAMES):
        metrics[f"eval_f1_{name}"] = float(per_class[i])
    return metrics


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_labels: int = 4,
    epochs: int = 4,
    batch_size: int = 16,
    output_dir: str = "./model_output",
    save_dir: str = "./saved_model",
) -> tuple:
    """
    Fine-tune DistilBERT on the mental health classification task.

    Args:
        train_df: DataFrame with 'text' and 'label' columns
        val_df:   DataFrame with 'text' and 'label' columns
        num_labels: number of output classes
        epochs: number of training epochs
        batch_size: per-device batch size
        output_dir: HuggingFace Trainer checkpoint dir
        save_dir: final model save directory

    Returns:
        (model, tokenizer) tuple
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'=' * 60}")
    print(f"FINE-TUNING: {MODEL_NAME}")
    print(f"Device: {device.upper()} | Epochs: {epochs} | Batch: {batch_size}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label={i: name for i, name in enumerate(LABEL_NAMES)},
        label2id={name: i for i, name in enumerate(LABEL_NAMES)},
    )

    # Compute class weights for imbalanced data
    labels_array = train_df["label"].values
    class_weights_np = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(labels_array),
        y=labels_array,
    )
    class_weights = torch.tensor(class_weights_np, dtype=torch.float)
    print(f"Class weights: {dict(zip(LABEL_NAMES, class_weights_np.round(3)))}")

    # Build datasets
    train_dataset = MentalHealthDataset(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        tokenizer,
    )
    val_dataset = MentalHealthDataset(
        val_df["text"].tolist(),
        val_df["label"].tolist(),
        tokenizer,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
        dataloader_num_workers=0,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\nStarting training...")
    trainer.train()

    print(f"\nSaving model to {save_dir} ...")
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print("Model saved.")

    return model, tokenizer
