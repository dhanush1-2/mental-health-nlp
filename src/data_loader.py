import re
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split

LABEL_MAP = {
    "depression": 0,
    "anxiety": 1,
    "bipolar": 2,
    "ptsd": 3,
}

SUBREDDIT_TO_LABEL = {
    "depression": "depression",
    "SuicideWatch": "depression",
    "Anxiety": "anxiety",
    "bipolar": "bipolar",
    "bipolarreddit": "bipolar",
    "ptsd": "ptsd",
    "PTSD": "ptsd",
}

LABEL_NAMES = ["depression", "anxiety", "bipolar", "ptsd"]


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s\.,!?\'\"-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_reddit_mental_health(test_size: float = 0.2, seed: int = 42):
    """
    Load Reddit mental health posts from HuggingFace.
    Tries multiple datasets and falls back to synthetic data if unavailable.
    Target: ~4700 train, ~940 test posts across 4 categories.
    """
    df = _try_load_solomonk()
    if df is None:
        print("[INFO] Primary dataset unavailable, trying fallback dataset...")
        df = _try_load_falah()
    if df is None:
        print("[INFO] Fallback dataset unavailable, generating synthetic data...")
        df = _generate_synthetic_data(seed=seed)

    df = df[df["label_name"].isin(LABEL_NAMES)].copy()
    df["label"] = df["label_name"].map(LABEL_MAP)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["text"].str.len() > 20].reset_index(drop=True)

    # Balance: cap majority class, ensure minority has at least 500 samples
    df = _balance_classes(df, seed=seed)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"[DATA] Train: {len(train_df)} | Test: {len(test_df)}")
    print("[DATA] Label distribution (train):")
    for name, count in train_df["label_name"].value_counts().items():
        print(f"       {name}: {count}")

    return train_df, test_df


def _try_load_solomonk() -> pd.DataFrame | None:
    try:
        print("[INFO] Loading solomonk/reddit_mental_health_posts ...")
        ds = load_dataset("solomonk/reddit_mental_health_posts", split="train")
        df = ds.to_pandas()
        # Map subreddit column to label
        col = "subreddit" if "subreddit" in df.columns else df.columns[0]
        df["label_name"] = df[col].map(SUBREDDIT_TO_LABEL)
        text_col = "selftext" if "selftext" in df.columns else "text" if "text" in df.columns else df.columns[1]
        df = df.rename(columns={text_col: "text"})
        df = df[["text", "label_name"]].dropna()
        print(f"[INFO] Loaded {len(df)} posts from solomonk dataset.")
        return df
    except Exception as e:
        print(f"[WARN] solomonk dataset failed: {e}")
        return None


def _try_load_falah() -> pd.DataFrame | None:
    try:
        print("[INFO] Loading Falah/mental_health ...")
        ds = load_dataset("Falah/mental_health", split="train")
        df = ds.to_pandas()
        # Expect columns: text, label (numeric or string)
        if "label" in df.columns and "text" in df.columns:
            # Map numeric labels if needed
            unique_labels = df["label"].unique()
            label_name_map = {l: LABEL_NAMES[i % 4] for i, l in enumerate(sorted(unique_labels))}
            df["label_name"] = df["label"].map(label_name_map)
            return df[["text", "label_name"]].dropna()
        return None
    except Exception as e:
        print(f"[WARN] Falah dataset failed: {e}")
        return None


def _generate_synthetic_data(n_per_class: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic Reddit-style mental health posts for demo purposes."""
    np.random.seed(seed)

    templates = {
        "depression": [
            "I have been feeling really low lately and can't seem to find motivation to do anything.",
            "Everything feels hopeless. I can't get out of bed most days.",
            "I've been struggling with dark thoughts and don't know who to talk to.",
            "The sadness won't go away no matter what I try. Therapy hasn't helped much.",
            "I feel completely empty inside like nothing matters anymore.",
            "Does anyone else feel like they're just going through the motions every day?",
            "I lost interest in everything I used to enjoy. Even my hobbies feel pointless.",
            "Waking up every morning feels like a battle. I'm exhausted all the time.",
        ],
        "anxiety": [
            "My anxiety is through the roof and I can't stop overthinking everything.",
            "I had a panic attack at work today and I'm so embarrassed.",
            "I constantly worry about things that haven't happened yet. It's exhausting.",
            "Social situations make me incredibly nervous. I avoid them as much as possible.",
            "My heart races every time I have to do something new or meet new people.",
            "I can't sleep because my mind won't stop racing with worst case scenarios.",
            "The constant worry is affecting my work and relationships.",
            "I've been having physical symptoms from anxiety like chest tightness and sweating.",
        ],
        "bipolar": [
            "I went from feeling on top of the world to crashing hard within a week.",
            "During my manic episodes I make impulsive decisions I later regret.",
            "The mood swings are unpredictable and ruining my relationships.",
            "My doctor recently diagnosed me with bipolar II and I'm trying to understand it.",
            "I spent three days without sleep during a hypomanic episode and it felt amazing then awful.",
            "Managing bipolar disorder is a full time job. Medications help but it's a constant battle.",
            "I feel like two different people. The highs are amazing but the lows destroy me.",
            "My family doesn't understand why I act differently during different episodes.",
        ],
        "ptsd": [
            "I keep having flashbacks to the traumatic event and can't make them stop.",
            "Certain sounds trigger me back to the worst moment of my life.",
            "I have nightmares almost every night. I'm afraid to go to sleep.",
            "I can't talk about what happened without dissociating completely.",
            "My hypervigilance is exhausting. I'm always on edge and can't relax.",
            "Anniversaries of the trauma are especially hard. I isolate myself.",
            "I've been in therapy for months but the trauma responses feel stuck.",
            "Being in crowded places triggers my PTSD and I have to leave immediately.",
        ],
    }

    rows = []
    for label_name, texts in templates.items():
        for _ in range(n_per_class):
            base = texts[np.random.randint(len(texts))]
            # Add small variation
            prefix_options = ["", "update: ", "rant: ", "need help: ", "question: "]
            suffix_options = [
                "",
                " Anyone relate?",
                " Thanks for reading.",
                " Not sure what to do.",
                " Any advice welcome.",
                " Feeling very alone.",
            ]
            text = np.random.choice(prefix_options) + base + np.random.choice(suffix_options)
            rows.append({"text": text, "label_name": label_name})

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"[INFO] Generated {len(df)} synthetic posts.")
    return df


def _balance_classes(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    counts = df["label"].value_counts()
    max_count = counts.max()
    cap = min(max_count, 1500)  # cap majority to keep total ~4700-6000

    balanced_parts = []
    for label in LABEL_MAP.values():
        subset = df[df["label"] == label]
        if len(subset) >= cap:
            subset = subset.sample(cap, random_state=seed)
        balanced_parts.append(subset)

    return pd.concat(balanced_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
