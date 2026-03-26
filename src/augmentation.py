import random
import numpy as np
import pandas as pd

LABEL_NAMES = ["depression", "anxiety", "bipolar", "ptsd"]


def _random_swap(words: list[str], n: int = 1) -> list[str]:
    words = words.copy()
    for _ in range(n):
        if len(words) < 2:
            break
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return words


def _random_delete(words: list[str], p: float = 0.1) -> list[str]:
    if len(words) == 1:
        return words
    return [w for w in words if random.random() > p]


def _random_insert(words: list[str], n: int = 1) -> list[str]:
    words = words.copy()
    for _ in range(n):
        if not words:
            break
        insert_word = random.choice(words)
        insert_pos = random.randint(0, len(words))
        words.insert(insert_pos, insert_word)
    return words


def _augment_text(text: str, method: str = "swap") -> str:
    words = text.split()
    if not words:
        return text

    if method == "swap":
        n_swaps = max(1, len(words) // 10)
        words = _random_swap(words, n=n_swaps)
    elif method == "delete":
        words = _random_delete(words, p=0.1)
    elif method == "insert":
        n_inserts = max(1, len(words) // 10)
        words = _random_insert(words, n=n_inserts)
    elif method == "combined":
        words = _random_swap(words, n=max(1, len(words) // 15))
        words = _random_delete(words, p=0.05)

    return " ".join(words)


def _try_nlpaug(text: str) -> str | None:
    """Try synonym augmentation via nlpaug (optional dependency)."""
    try:
        import nlpaug.augmenter.word as naw
        aug = naw.SynonymAug(aug_src="wordnet", aug_max=3)
        result = aug.augment(text)
        if isinstance(result, list):
            return result[0]
        return result
    except Exception:
        return None


def augment_minority_classes(
    df: pd.DataFrame,
    target_ratio: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Upsample minority classes via text augmentation.
    All classes are brought to at least `target_ratio` of the majority class size.

    Args:
        df: DataFrame with columns `text`, `label`, `label_name`
        target_ratio: minimum ratio vs majority class (0.8 = 80%)
        seed: random seed

    Returns:
        Augmented DataFrame (majority class unchanged, minorities upsampled)
    """
    random.seed(seed)
    np.random.seed(seed)

    counts = df["label"].value_counts()
    majority_count = counts.max()
    target_count = int(majority_count * target_ratio)

    methods = ["swap", "delete", "insert", "combined"]
    augmented_parts = [df.copy()]

    for label_id, count in counts.items():
        if count >= target_count:
            continue

        label_name = df[df["label"] == label_id]["label_name"].iloc[0]
        n_needed = target_count - count
        subset = df[df["label"] == label_id].reset_index(drop=True)

        print(
            f"[AUG] Augmenting '{label_name}': {count} → {target_count} "
            f"(adding {n_needed} samples)"
        )

        new_rows = []
        for i in range(n_needed):
            row = subset.iloc[i % len(subset)].copy()
            method = methods[i % len(methods)]

            # Try nlpaug first, fall back to simple methods
            aug_text = _try_nlpaug(row["text"])
            if aug_text is None:
                aug_text = _augment_text(row["text"], method=method)

            row["text"] = aug_text
            new_rows.append(row)

        if new_rows:
            augmented_parts.append(pd.DataFrame(new_rows))

    result = pd.concat(augmented_parts, ignore_index=True)
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)

    print("[AUG] Augmentation complete. New label distribution:")
    for name, count in result["label_name"].value_counts().items():
        print(f"       {name}: {count}")

    return result
