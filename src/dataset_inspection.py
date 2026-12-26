"""
File: dataset_inspection.py

Purpose:
Inspect the EMSCAD Fake Job Posting dataset before model development.

Operations:
1. Load the original CSV dataset.
2. Display dataset dimensions and column names.
3. Inspect sample records and data types.
4. Identify missing values and duplicate records.
5. Examine genuine and fraudulent job posting distribution.

This file performs read-only analysis. It does not modify the dataset.
"""
from pathlib import Path

# Identify the project root directory automatically.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Construct the absolute path to the EMSCAD dataset.
DATASET_PATH = PROJECT_ROOT / "dataset" / "EMSCAD" / "fake_job_postings.csv"
import pandas as pd
from pathlib import Path
# Automatically identify the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define the absolute path to the original EMSCAD dataset.
DATASET_PATH = PROJECT_ROOT / "dataset" / "EMSCAD" / "fake_job_postings.csv"

def inspect_dataset():
    """Load and examine the dataset."""

    # Check whether the dataset file exists before loading it.
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    # Load the CSV file into a Pandas DataFrame.
    # A DataFrame stores tabular data in rows and columns.
    df = pd.read_csv(DATASET_PATH)

    print("\n========== DATASET INSPECTION ==========")

    # Display the total number of records and columns.
    print("\n1. Dataset Dimensions")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # Display column names to understand the available information.
    print("\n2. Column Names")
    for column in df.columns:
        print(column)

    # Display the first five records to understand the data format.
    print("\n3. Sample Records")
    print(df.head().to_string())

    # Display data types and non-null record counts.
    print("\n4. Dataset Information")
    df.info()

    # Count missing values in each column.
    print("\n5. Missing Values")
    print(df.isnull().sum())

    # Count duplicate records to identify repeated job postings.
    print("\n6. Duplicate Records")
    print(f"Total duplicates: {df.duplicated().sum()}")

    # Check whether the expected classification column exists.
    if "fraudulent" in df.columns:

        # Display genuine and fraudulent posting counts.
        print("\n7. Fraud Label Distribution")
        print(df["fraudulent"].value_counts())

        # Display the percentage of each class.
        print("\n8. Fraud Label Percentages")
        print(
            df["fraudulent"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

    else:
        print("\nWarning: 'fraudulent' column not found.")

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    inspect_dataset()