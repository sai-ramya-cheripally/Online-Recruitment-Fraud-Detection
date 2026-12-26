"""
File: roberta_model.py

Purpose:
Train a RoBERTa deep learning model to classify job postings
as genuine or fraudulent.

Input:
- dataset/processed/emscad_cleaned.csv
- results/class_weights.json

Output:
- models/roberta_model/
- results/roberta_predictions.csv

Workflow:
1. Load the processed dataset.
2. Split data into training and testing sets.
3. Tokenize job posting text using RoBERTa.
4. Train the model using class weights.
5. Generate and save predictions.
"""

import json  # Reads the saved class weights.
import torch  # Provides deep learning operations and CPU/GPU support.
import pandas as pd  # Loads and processes the dataset.

from pathlib import Path  # Handles file and directory paths.
from torch.utils.data import Dataset, DataLoader  # Organizes text data into training batches.
from sklearn.model_selection import train_test_split  # Splits data into training and testing sets.
from transformers import RobertaTokenizer, RobertaForSequenceClassification  # Loads pretrained RoBERTa for text classification.
from torch.optim import AdamW  # Updates model parameters during training.


# Define input and output file locations.
DATA_PATH = Path("dataset/processed/emscad_cleaned.csv")
WEIGHTS_PATH = Path("results/class_weights.json")
MODEL_PATH = Path("models/roberta_model")
PREDICTION_PATH = Path("results/roberta_predictions.csv")

# Define model training configuration.
MODEL_NAME = "roberta-base"
MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5


class JobPostingDataset(Dataset):
    """Prepare job posting text for RoBERTa model training."""

    def __init__(self, texts, labels, tokenizer):
        # Store the text, labels and tokenizer for dataset preparation.
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        # Return the total number of job postings.
        return len(self.texts)

    def __getitem__(self, index):
        # Convert one job posting into RoBERTa-compatible tokens.
        encoding = self.tokenizer(
            str(self.texts[index]),
            truncation=True,  # Truncate text that exceeds the maximum length.
            padding="max_length",  # Make all input sequences the same length.
            max_length=MAX_LENGTH,
            return_tensors="pt"  # Return token data as PyTorch tensors.
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        }


def train_roberta():
    """Train RoBERTa and generate predictions for testing data."""

    print("\n========== ROBERTA MODEL TRAINING ==========")

    # Verify that all required input files are available.
    if not DATA_PATH.exists() or not WEIGHTS_PATH.exists():
        raise FileNotFoundError("Required input files not found.")

    # Load the preprocessed job posting dataset.
    df = pd.read_csv(DATA_PATH)

    # Separate the combined job text and fraud classification labels.
    texts = df["job_text"].fillna("").values
    labels = df["fraudulent"].values

    # Use the same split settings as BERT for fair model comparison.
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    print(f"Training records: {len(train_texts)}")
    print(f"Testing records: {len(test_texts)}")

    # Load the pretrained RoBERTa tokenizer.
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)

    # Prepare training and testing datasets.
    train_dataset = JobPostingDataset(
        train_texts, train_labels, tokenizer
    )

    test_dataset = JobPostingDataset(
        test_texts, test_labels, tokenizer
    )

    # Load data in batches to support model training.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True  # Randomize training order to improve learning.
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False  # Keep testing order consistent.
    )

    # Select GPU when available; otherwise use CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    # Load pretrained RoBERTa with two classification outputs.
    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    model.to(device)  # Move the model to the selected device.

    # Load class weights to give greater importance to fraudulent postings.
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as file:
        weight_data = json.load(file)

    class_weights = torch.tensor(
        [weight_data["0"], weight_data["1"]],
        dtype=torch.float
    ).to(device)

    # Apply weighted loss to address the class imbalance.
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Initialize AdamW optimizer to update model parameters.
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Start the model training process.
    for epoch in range(EPOCHS):

        model.train()  # Enable training mode.
        total_loss = 0

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        for batch in train_loader:

            # Move the current batch to the selected device.
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"].to(device)

            optimizer.zero_grad()  # Clear gradients from the previous batch.

            # Generate classification scores for the current batch.
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Calculate the weighted classification loss.
            loss = criterion(outputs.logits, labels_batch)

            loss.backward()  # Calculate gradients for model learning.
            optimizer.step()  # Update model parameters using gradients.

            total_loss += loss.item()

        # Display average training loss for the current epoch.
        print(
            f"Training Loss: {total_loss / len(train_loader):.4f}"
        )

    # Switch to evaluation mode before generating predictions.
    model.eval()
    predictions = []

    # Disable gradient calculation during testing.
    with torch.no_grad():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Generate model predictions for testing records.
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Select the class with the highest prediction score.
            predicted_labels = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(predicted_labels.cpu().numpy())

    # Save the trained model and tokenizer for future use.
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    # Store actual and predicted labels for model evaluation.
    PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "actual": test_labels,
        "predicted": predictions
    }).to_csv(PREDICTION_PATH, index=False)

    print(f"\nRoBERTa model saved: {MODEL_PATH}")
    print(f"Predictions saved: {PREDICTION_PATH}")
    print("\n========== ROBERTA TRAINING COMPLETED ==========")


if __name__ == "__main__":
    train_roberta()