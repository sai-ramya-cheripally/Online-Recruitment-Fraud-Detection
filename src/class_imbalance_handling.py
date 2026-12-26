
"""
File: class_imbalance_handling.py

Purpose:
Handle class imbalance in the processed recruitment fraud dataset.

Why this is needed:
The EMSCAD dataset contains significantly more genuine job postings
than fraudulent postings. A model trained directly on this data may
be biased toward predicting genuine postings.

Method:
Calculate class weights using scikit-learn. These weights can be
used during model training to give more importance to fraudulent
job postings.

Input:
dataset/processed/emscad_cleaned.csv

Output:
results/class_weights.json
"""

import numpy as np
import json
import pandas as pd

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight


# Define input and output locations.
INPUT_PATH = Path("dataset/processed/emscad_cleaned.csv")
OUTPUT_PATH = Path("results/class_weights.json")


def load_dataset():
    """Load the preprocessed dataset."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {INPUT_PATH}"
        )

    return pd.read_csv(INPUT_PATH)


def calculate_class_weights(df):
    """Calculate balanced weights for genuine and fraudulent classes."""

    if "fraudulent" not in df.columns:
        raise ValueError("Target column 'fraudulent' not found.")

    # Extract the target labels.
    labels = df["fraudulent"].values

    # Calculate weights inversely proportional to class frequency.
    classes = np.array(sorted(df["fraudulent"].unique()))
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    # Store weights in a dictionary for model training.
    class_weights = {
        str(int(label)): float(weight)
        for label, weight in zip(classes, weights)
    }

    return class_weights


def save_class_weights(class_weights):
    """Save calculated weights for later model training."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(class_weights, file, indent=4)

    print(f"Class weights saved at: {OUTPUT_PATH}")


def handle_class_imbalance():
    """Execute the class imbalance handling workflow."""

    print("\n========== CLASS IMBALANCE HANDLING ==========")

    df = load_dataset()

    print("\nOriginal class distribution:")
    print(df["fraudulent"].value_counts())

    class_weights = calculate_class_weights(df)

    print("\nCalculated class weights:")
    print(class_weights)

    save_class_weights(class_weights)

    print("\n========== PROCESS COMPLETED ==========")


if __name__ == "__main__":
    handle_class_imbalance()
