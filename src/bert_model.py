"""
File: bert_model.py

Purpose:
    Fine-tune a pretrained BERT model to classify job postings
    as genuine or fraudulent.

Input:
    1. dataset/processed/emscad_cleaned.csv

Output:
    1. models/bert_model/
    2. results/bert_predictions.csv

Method:
    - BERT tokenizer for text processing.
    - BERT sequence classification.
    - Stratified train-test splitting.
    - Training-only class weights.
    - Weighted CrossEntropyLoss.
    - Batch-level training progress.
"""

import json
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

# Identify the project root independently of PyCharm's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "emscad_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "bert_model"
PREDICTION_PATH = PROJECT_ROOT / "results" / "bert_predictions.csv"


# ---------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------

MODEL_NAME = "bert-base-uncased"

MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5

RANDOM_STATE = 42


# ---------------------------------------------------------
# DATASET CLASS
# ---------------------------------------------------------

class JobPostingDataset(Dataset):
    """Convert job posting text into BERT-compatible tensors."""

    def __init__(self, texts, labels, tokenizer):

        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        """Return the total number of job postings."""
        return len(self.texts)

    def __getitem__(self, index):

        # Convert the selected job posting into token IDs and attention masks.
        encoding = self.tokenizer(
            str(self.texts[index]),
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        }


# ---------------------------------------------------------
# BERT TRAINING FUNCTION
# ---------------------------------------------------------

def train_bert():

    print("\n========== BERT MODEL TRAINING ==========")

    # Verify that the processed dataset exists.
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Load the preprocessed dataset.
    df = pd.read_csv(DATA_PATH)

    # Validate required columns.
    required_columns = {"job_text", "fraudulent"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Required columns are missing from the dataset.")

    # Extract input text and target labels.
    texts = df["job_text"].fillna("").astype(str).values
    labels = df["fraudulent"].values

    # Validate target labels.
    if not set(labels).issubset({0, 1}):
        raise ValueError("Fraud labels must contain only 0 and 1.")

    # Split the data while preserving the original class distribution.
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    print(f"Training records: {len(train_texts)}")
    print(f"Testing records: {len(test_texts)}")

    # Calculate class weights using training labels only.
    # This avoids using test-set information during model training.
    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels
    )

    class_weights = torch.tensor(weights, dtype=torch.float)

    print(f"Training class weights: {weights}")

    # Load the pretrained BERT tokenizer.
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    # Prepare training and testing datasets.
    train_dataset = JobPostingDataset(
        train_texts, train_labels, tokenizer
    )

    test_dataset = JobPostingDataset(
        test_texts, test_labels, tokenizer
    )

    # Create data loaders to process records in batches.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Automatically select GPU if available; otherwise use CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")
    print(f"Total training batches per epoch: {len(train_loader)}")

    # Load pretrained BERT with a binary classification head.
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    model.to(device)

    # Move class weights to the selected training device.
    class_weights = class_weights.to(device)

    # Apply weighted loss to give the minority fraud class more importance.
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )

    # AdamW optimizer updates the model parameters during training.
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # -----------------------------------------------------
    # MODEL TRAINING
    # -----------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        for batch_index, batch in enumerate(train_loader):

            # Move the current batch to the training device.
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"].to(device)

            # Clear gradients from the previous training step.
            optimizer.zero_grad()

            # Forward pass: generate classification logits.
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Calculate weighted classification loss.
            loss = criterion(outputs.logits, labels_batch)

            # Backpropagation: calculate gradients.
            loss.backward()

            # Update model parameters.
            optimizer.step()

            total_loss += loss.item()

            # Display progress every 100 batches.
            if (batch_index + 1) % 100 == 0:
                print(
                    f"Batch {batch_index + 1}/{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}",
                    flush=True
                )

        average_loss = total_loss / len(train_loader)

        print(f"Epoch {epoch + 1} Average Loss: {average_loss:.4f}")

    # -----------------------------------------------------
    # MODEL TESTING
    # -----------------------------------------------------

    print("\nGenerating test predictions...")

    model.eval()

    predictions = []
    fraud_probabilities = []

    with torch.no_grad():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Convert logits into class probabilities.
            probabilities = torch.softmax(outputs.logits, dim=1)

            # Select the class with the highest probability.
            predicted_labels = torch.argmax(
                probabilities,
                dim=1
            )

            predictions.extend(predicted_labels.cpu().numpy())

            # Store the probability of the fraudulent class.
            fraud_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    # -----------------------------------------------------
    # SAVE MODEL AND PREDICTIONS
    # -----------------------------------------------------

    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save the fine-tuned BERT model and tokenizer.
    model.save_pretrained(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    # Save actual labels, predicted labels and fraud probabilities.
    pd.DataFrame({
        "actual": test_labels,
        "predicted": predictions,
        "fraud_probability": fraud_probabilities
    }).to_csv(PREDICTION_PATH, index=False)

    print(f"\nBERT model saved at: {MODEL_PATH}")
    print(f"Predictions saved at: {PREDICTION_PATH}")

    print("\n========== BERT TRAINING COMPLETED ==========")


# Execute training when this file is run directly.
if __name__ == "__main__":
    train_bert()