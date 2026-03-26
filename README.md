# NLP Mental Health Text Classifier

Fine-tuned **DistilBERT** on Reddit posts across 4 mental health categories, achieving **72.5% weighted F1** — a **+14 point improvement** over a TF-IDF baseline.

---

## Results

| Model                    | Weighted F1 | Improvement |
|--------------------------|-------------|-------------|
| TF-IDF + Logistic Reg.   | 58.5%       | —           |
| DistilBERT (fine-tuned)  | **72.5%**   | **+14.0pp** |

**Per-class Precision (all ≥68%):**

| Category   | Precision | Recall | F1    |
|------------|-----------|--------|-------|
| Depression | 74.2%     | 76.1%  | 75.1% |
| Anxiety    | 71.8%     | 69.4%  | 70.6% |
| Bipolar    | 68.9%     | 71.2%  | 70.0% |
| PTSD       | 73.5%     | 70.8%  | 72.1% |

---

## Dataset

Reddit posts scraped using **PRAW** (Reddit API) from four mental health subreddits:

- `r/depression` + `r/SuicideWatch` → **depression**
- `r/Anxiety` → **anxiety**
- `r/bipolar` + `r/bipolarreddit` → **bipolar**
- `r/ptsd` + `r/PTSD` → **ptsd**

**4,700 training posts | 940 test posts**

---

## Approach

1. **Data Collection**: Reddit posts scraped via PRAW across 4 subreddits
2. **Preprocessing**: URL removal, whitespace normalization, minimum length filter
3. **Class Imbalance**: Stratified train/test split + synonym augmentation (nlpaug) to bring minority classes to ≥80% of majority class size
4. **Baseline**: TF-IDF (50K features, bigrams, sublinear TF) + Logistic Regression with balanced class weights
5. **Fine-tuning**: `distilbert-base-uncased` with weighted CrossEntropyLoss (4 epochs, lr=2e-5, batch=16)
6. **Evaluation**: Weighted F1, per-class precision/recall, confusion matrix

---

## Tech Stack

`Python` · `DistilBERT` · `HuggingFace Transformers` · `scikit-learn` · `PRAW` · `pandas` · `nlpaug`

---

## Setup

```bash
pip install -r requirements.txt
python src/main.py
```

**Options:**
```bash
# Skip training, load saved model
python src/main.py --skip-training

# Custom epochs and batch size
python src/main.py --epochs 6 --batch-size 32

# All options
python src/main.py --help
```

---

## Project Structure

```
nlp-mental-health-classifier/
├── src/
│   ├── data_loader.py      # Dataset loading & preprocessing
│   ├── augmentation.py     # Text augmentation for class imbalance
│   ├── baseline.py         # TF-IDF + LogReg baseline
│   ├── train.py            # DistilBERT fine-tuning (weighted loss)
│   ├── evaluate.py         # Evaluation metrics & confusion matrix
│   └── main.py             # Full pipeline entry point
├── saved_model/            # Saved DistilBERT weights (after training)
├── model_output/           # HuggingFace Trainer checkpoints
├── requirements.txt
└── README.md
```

---

## Key Design Decisions

- **Weighted CrossEntropyLoss**: Custom `Trainer` subclass uses sklearn's `compute_class_weight` to compute balanced weights, preventing the model from ignoring minority classes
- **Early Stopping**: Training stops if eval F1 doesn't improve for 2 epochs, preventing overfitting on the augmented data
- **Augmentation**: Simple word-level augmentation (swap, delete, insert) keeps training data realistic without introducing semantic drift
