"""
Online Recruitment Fraud Detection
----------------------------------

Purpose:
    Load trained BERT, RoBERTa and DistilBERT models
    from Hugging Face and predict job posting authenticity.

Workflow:
    1. Download the selected model from Hugging Face.
    2. Load its tokenizer and trained weights.
    3. Accept job posting text.
    4. Tokenize the input.
    5. Generate predictions.
    6. Calculate class probabilities.
    7. Return prediction results.
"""

import torch

from pathlib import Path
from functools import lru_cache
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

# Hugging Face repository containing trained models.
HF_REPO_ID = "sairamya2006/online-recruitment-fraud-detection"

# Folder containing the three model directories.
HF_MODEL_ROOT = "online-fraud-detection"

# Maximum number of tokens processed by the models.
MAX_LENGTH = 256

# Select GPU if available; otherwise use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Local directory used to store downloaded models.
MODEL_CACHE_DIR = (
    Path.home() / ".cache" / "recruitment-fraud-models"
)


# --------------------------------------------------
# 2. AVAILABLE MODELS
# --------------------------------------------------

MODEL_NAMES = ["BERT", "RoBERTa", "DistilBERT"]


# --------------------------------------------------
# 3. LOAD TRAINED MODEL AND TOKENIZER
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model(model_name):
    """
    Download and load the selected model from Hugging Face.

    Args:
        model_name (str): BERT, RoBERTa or DistilBERT.

    Returns:
        tuple: Loaded tokenizer and trained model.
    """

    # Validate the requested model.
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Choose from {MODEL_NAMES}."
        )

    # Download only the selected model directory.
    model_repository_path = snapshot_download(
        repo_id=HF_REPO_ID,
        allow_patterns=[
            f"{HF_MODEL_ROOT}/{model_name}/*"
        ],
        local_dir=str(MODEL_CACHE_DIR)
    )

    # Construct the downloaded model directory path.
    model_path = (
        Path(model_repository_path)
        / HF_MODEL_ROOT
        / model_name
    )

    # Load tokenizer from the downloaded directory.
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True
    )
    # Load the trained classification model.
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    # Move model to the available computing device.
    model.to(DEVICE)

    # Set model to evaluation mode.
    model.eval()

    return tokenizer, model


# --------------------------------------------------
# 4. JOB POSTING PREDICTION
# --------------------------------------------------

def predict_job_posting(job_text, model_name="DistilBERT"):

    # Validate input text.
    if not isinstance(job_text, str) or not job_text.strip():
        raise ValueError("Please provide valid job posting text.")

    # Load selected model and tokenizer.
    tokenizer, model = load_model(model_name)

    # Tokenize job posting text.
    encoding = tokenizer(
        job_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    # Move input tensors to the selected device.
    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    # Generate predictions.
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(outputs.logits, dim=1)

        predicted_label = torch.argmax(
            probabilities,
            dim=1
        ).item()

    # Convert numerical label into prediction.
    prediction = (
        "Fraudulent" if predicted_label == 1 else "Genuine"
    )

    # Calculate class probabilities.
    genuine_probability = probabilities[0][0].item() * 100
    fraud_probability = probabilities[0][1].item() * 100

    return {
        "model": model_name,
        "prediction": prediction,
        "genuine_probability": round(genuine_probability, 2),
        "fraud_probability": round(fraud_probability, 2)
    }


# --------------------------------------------------
# 5. BASIC EXECUTION TEST
# --------------------------------------------------

if __name__ == "__main__":

    sample_job = """
    We are hiring a Python Developer.
    Candidates should have experience in Python,
    SQL, data processing and database management.
    """

    for model_name in MODEL_NAMES:

        print(f"\nTesting {model_name}")
        print("-" * 40)

        result = predict_job_posting(
            sample_job,
            model_name=model_name
        )

        print(result)