"""
Online Recruitment Fraud Detection
----------------------------------
Purpose:
    Load the locally trained BERT, RoBERTa and DistilBERT models
    and predict whether a job posting is Genuine or Fraudulent.

Workflow:
    1. Load the selected trained model and tokenizer.
    2. Accept job posting text.
    3. Tokenize the input.
    4. Generate model predictions.
    5. Calculate class probabilities.
    6. Return the predicted label and fraud probability.
"""

import torch

from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

# Find the root directory of the project.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directory containing all three trained models.
MODEL_ROOT = PROJECT_ROOT / "models"

# Maximum number of tokens processed by the models.
MAX_LENGTH = 256

# Select GPU if available; otherwise use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. MODEL PATHS
# --------------------------------------------------

MODEL_PATHS = {
    "BERT": MODEL_ROOT / "BERT",
    "RoBERTa": MODEL_ROOT / "RoBERTa",
    "DistilBERT": MODEL_ROOT / "DistilBERT"
}


# --------------------------------------------------
# 3. LOAD TRAINED MODEL AND TOKENIZER
# --------------------------------------------------

@lru_cache(maxsize=3)
def load_model(model_name):
    """
    Load a trained model and its tokenizer.

    Args:
        model_name (str): BERT, RoBERTa or DistilBERT.

    Returns:
        tuple: Loaded tokenizer and trained model.
    """

    # Validate the requested model.
    if model_name not in MODEL_PATHS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Choose from {list(MODEL_PATHS.keys())}."
        )

    model_path = MODEL_PATHS[model_name]

    # Check whether the model directory exists.
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_path}"
        )

    # Load the tokenizer from the local model directory.
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    # Load the trained sequence classification model.
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    # Move the model to the selected device.
    model.to(DEVICE)

    # Set the model to evaluation mode.
    model.eval()

    return tokenizer, model


# --------------------------------------------------
# 4. JOB POSTING PREDICTION
# --------------------------------------------------

def predict_job_posting(job_text, model_name="DistilBERT"):
    """
    Predict whether a job posting is Genuine or Fraudulent.

    Args:
        job_text (str): Complete job posting text.
        model_name (str): Model to use for prediction.

    Returns:
        dict: Prediction label and class probabilities.
    """

    # Validate the input text.
    if not isinstance(job_text, str) or not job_text.strip():
        raise ValueError("Please provide valid job posting text.")

    # Load the selected model and tokenizer.
    tokenizer, model = load_model(model_name)

    # Convert job posting text into model-compatible tokens.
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

    # Generate predictions without calculating gradients.
    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Convert raw model outputs into probabilities.
        probabilities = torch.softmax(outputs.logits, dim=1)

        # Identify the predicted class.
        predicted_label = torch.argmax(
            probabilities,
            dim=1
        ).item()

    # Map numerical labels to meaningful categories.
    prediction = (
        "Fraudulent" if predicted_label == 1 else "Genuine"
    )

    # Extract probabilities for both classes.
    genuine_probability = probabilities[0][0].item() * 100
    fraud_probability = probabilities[0][1].item() * 100

    # Return prediction results.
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

    # Test all three trained models.
    for model_name in ["BERT", "RoBERTa", "DistilBERT"]:

        print(f"\nTesting {model_name}")
        print("-" * 40)

        result = predict_job_posting(
            sample_job,
            model_name=model_name
        )

        print(result)