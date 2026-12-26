"""
File: data_preprocessing.py

Purpose:
Prepare the EMSCAD Fake Job Posting dataset for NLP and
deep learning model development.

Operations:
1. Load the original EMSCAD dataset.
2. Remove duplicate records.
3. Handle missing values in textual columns.
4. Combine relevant job-posting information into one text field.
5. Validate the fraud classification labels.
6. Save the processed dataset for subsequent model development.

Input:
dataset/EMSCAD/fake_job_postings.csv

Output:
dataset/processed/emscad_cleaned.csv

The original dataset is never modified.
"""

import pandas as pd
from pathlib import Path


# Define input and output locations.
# Path makes file and folder handling easier across operating systems.
INPUT_PATH = Path("dataset/EMSCAD/fake_job_postings.csv")
OUTPUT_PATH = Path("dataset/processed/emscad_cleaned.csv")


# These fields contain textual information useful for fraud detection.
TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]


def load_dataset():
    """Load the original EMSCAD dataset."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    # Read the CSV file into a Pandas DataFrame.
    df = pd.read_csv(INPUT_PATH)

    print(f"Original dataset shape: {df.shape}")

    return df


def remove_duplicates(df):
    """Remove completely duplicated job postings."""

    initial_count = len(df)

    # Remove records that are identical across all columns.
    df = df.drop_duplicates().copy()

    removed_count = initial_count - len(df)

    print(f"Duplicate records removed: {removed_count}")

    return df


def handle_missing_values(df):
    """Handle missing values in the selected text columns."""

    # Verify that all expected text columns exist.
    missing_columns = [
        column for column in TEXT_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    # Replace missing textual information with empty strings.
    # This prevents missing values from becoming the word 'nan'.
    df[TEXT_COLUMNS] = df[TEXT_COLUMNS].fillna("")

    return df


def combine_job_text(df):
    """Combine important job-posting fields into one text column."""

    # Combine title, company profile, description,
    # requirements and benefits for NLP processing.
    df["job_text"] = (
        "Job Title: " + df["title"].astype(str) + " "
        + "Company Profile: " + df["company_profile"].astype(str) + " "
        + "Job Description: " + df["description"].astype(str) + " "
        + "Requirements: " + df["requirements"].astype(str) + " "
        + "Benefits: " + df["benefits"].astype(str)
    )

    # Remove unnecessary leading and trailing spaces.
    df["job_text"] = df["job_text"].str.strip()

    return df


def validate_target_column(df):
    """Validate the target column used for fraud classification."""

    if "fraudulent" not in df.columns:
        raise ValueError(
            "Target column 'fraudulent' is missing."
        )

    # Ensure the target column contains only valid binary labels.
    valid_labels = {0, 1}

    actual_labels = set(df["fraudulent"].dropna().unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"Unexpected fraud labels found: {actual_labels}"
        )

    if df["fraudulent"].isnull().any():
        raise ValueError(
            "Missing values found in the fraud target column."
        )

    return df


def save_processed_dataset(df):
    """Save the processed dataset without modifying the original."""

    # Create the output directory if it does not already exist.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the processed DataFrame as a new CSV file.
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nProcessed dataset saved at: {OUTPUT_PATH}")


def preprocess_dataset():
    """Execute the complete preprocessing workflow."""

    print("\n========== DATA PREPROCESSING STARTED ==========")

    # Step 1: Load original data.
    df = load_dataset()

    # Step 2: Remove duplicate records.
    df = remove_duplicates(df)

    # Step 3: Handle missing textual values.
    df = handle_missing_values(df)

    # Step 4: Combine job-posting text fields.
    df = combine_job_text(df)

    # Step 5: Validate classification labels.
    df = validate_target_column(df)

    # Step 6: Save the processed dataset.
    save_processed_dataset(df)

    print("\n========== PREPROCESSING SUMMARY ==========")
    print(f"Final dataset shape: {df.shape}")

    print("\nFraud label distribution:")
    print(df["fraudulent"].value_counts())

    print("\nSample processed job text:")
    print(df["job_text"].iloc[0][:500])

    print("\n========== PREPROCESSING COMPLETED ==========")


if __name__ == "__main__":
    preprocess_dataset()