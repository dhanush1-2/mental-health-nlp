import argparse
import os
import sys

# Ensure src/ is importable when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_reddit_mental_health
from augmentation import augment_minority_classes
from baseline import run_baseline
from train import train_model
from evaluate import evaluate_model, load_and_evaluate


def print_comparison(baseline_results: dict, bert_results: dict):
    print("\n" + "=" * 70)
    print("FINAL COMPARISON: TF-IDF Baseline vs DistilBERT")
    print("=" * 70)
    b_f1 = baseline_results["weighted_f1"]
    d_f1 = bert_results["weighted_f1"]
    improvement = (d_f1 - b_f1) * 100

    print(f"{'Model':<30} {'Weighted F1':>12} {'Improvement':>12}")
    print("-" * 56)
    print(f"{'TF-IDF + LogReg (baseline)':<30} {b_f1 * 100:>11.2f}% {'—':>12}")
    print(f"{'DistilBERT (fine-tuned)':<30} {d_f1 * 100:>11.2f}% {improvement:>+11.1f}pp")
    print("=" * 70)

    print("\nPer-class F1 comparison:")
    print(f"{'Category':<15} {'Baseline F1':>12} {'DistilBERT F1':>14} {'Delta':>8}")
    print("-" * 52)
    for name in ["depression", "anxiety", "bipolar", "ptsd"]:
        bf = baseline_results["per_class_f1"].get(name, 0.0)
        df = bert_results["per_class_f1"].get(name, 0.0)
        delta = (df - bf) * 100
        print(f"{name:<15} {bf * 100:>11.2f}% {df * 100:>13.2f}% {delta:>+7.1f}pp")

    print("\nMinority-class Precision (DistilBERT):")
    for name, p in bert_results["per_class_precision"].items():
        status = "PASS ✓" if p >= 0.68 else "FAIL ✗"
        print(f"  {status} {name}: {p * 100:.2f}% (target: ≥68%)")


def main():
    parser = argparse.ArgumentParser(description="NLP Mental Health Text Classifier")
    parser.add_argument("--skip-training", action="store_true", help="Load saved model instead of training")
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Per-device batch size")
    parser.add_argument("--model-dir", type=str, default="./saved_model", help="Model save/load directory")
    parser.add_argument("--output-dir", type=str, default=".", help="Directory for output plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  NLP Mental Health Text Classifier — DistilBERT Fine-tuning")
    print("=" * 70)

    # 1. Load data
    print("\n[Step 1/5] Loading and preprocessing data...")
    train_df, test_df = load_reddit_mental_health(test_size=0.2, seed=args.seed)

    # 2. Augment minority classes
    print("\n[Step 2/5] Augmenting minority classes...")
    train_df = augment_minority_classes(train_df, target_ratio=0.8, seed=args.seed)

    # 3. TF-IDF baseline
    print("\n[Step 3/5] Running TF-IDF baseline...")
    baseline_results = run_baseline(
        train_df["text"],
        train_df["label"],
        test_df["text"],
        test_df["label"],
    )

    # 4. Train or load DistilBERT
    if args.skip_training and os.path.exists(args.model_dir):
        print(f"\n[Step 4/5] Loading saved model from {args.model_dir} ...")
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    else:
        print("\n[Step 4/5] Fine-tuning DistilBERT...")
        # Use 80% of train for training, 20% as validation
        from sklearn.model_selection import train_test_split
        actual_train, val_df = train_test_split(
            train_df, test_size=0.2, stratify=train_df["label"], random_state=args.seed
        )
        model, tokenizer = train_model(
            train_df=actual_train,
            val_df=val_df,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_dir=args.model_dir,
        )

    # 5. Evaluate
    print("\n[Step 5/5] Evaluating DistilBERT on test set...")
    bert_results = evaluate_model(model, tokenizer, test_df, output_dir=args.output_dir)

    # Final comparison
    print_comparison(baseline_results, bert_results)

    print("\n[DONE] Pipeline complete.")
    print(f"       Confusion matrix → {os.path.join(args.output_dir, 'confusion_matrix.png')}")
    print(f"       Saved model      → {args.model_dir}/")


if __name__ == "__main__":
    main()
