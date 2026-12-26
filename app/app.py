"""
Online Recruitment Fraud Detection
----------------------------------
Interactive dashboard for detecting fraudulent job postings
using BERT, RoBERTa and DistilBERT.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_job_posting


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Recruitment Fraud Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563EB, #0D9488);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px;
    font-weight: 650;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #38BDF8;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

div[data-testid="stMetricValue"] {
    color: #38BDF8;
}

textarea {
    background-color: #111827 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🔍 Fraud Intelligence")

    st.caption("AI-Powered Job Posting Analysis")

    st.divider()

    st.subheader("Model Configuration")

    selected_model = st.selectbox(
        "Select Detection Model",
        ["DistilBERT", "BERT", "RoBERTa"]
    )

    model_information = {
        "BERT": "Bidirectional language representation model.",
        "RoBERTa": "Robustly optimized BERT architecture.",
        "DistilBERT": "Lightweight and efficient distilled BERT model."
    }

    st.info(model_information[selected_model])

    st.divider()

    st.subheader("Available Models")

    st.success("✓ BERT")
    st.success("✓ RoBERTa")
    st.success("✓ DistilBERT")

    st.divider()

    st.caption("Deep Learning Detection System")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("🔍 Online Recruitment Fraud Detection")

st.markdown(
    "Analyze online job postings and identify potentially "
    "fraudulent recruitment opportunities using transformer models."
)

st.divider()


# --------------------------------------------------
# NAVIGATION TABS
# --------------------------------------------------

analysis_tab, performance_tab = st.tabs([
    "🔎 Job Analysis",
    "📊 Model Performance"
])


# ==================================================
# TAB 1: JOB ANALYSIS
# ==================================================

with analysis_tab:

    st.header("Job Posting Analysis")

    st.markdown(
        "Enter the job posting details below to analyze "
        "whether the opportunity appears genuine or fraudulent."
    )

    job_text = st.text_area(
        "Job Description",
        height=250,
        placeholder=(
            "Paste the complete job posting here...\n\n"
            "Include job title, company information, "
            "description, requirements and other details."
        )
    )

    st.caption(
        "Providing more complete job posting information "
        "gives the model additional context for classification."
    )

    analyze_button = st.button(
        "🔍 Analyze Job Posting",
        type="primary"
    )

    if analyze_button:

        if not job_text.strip():

            st.warning("Please enter a job description.")

        else:

            with st.spinner(
                f"Analyzing using {selected_model}..."
            ):

                try:

                    result = predict_job_posting(
                        job_text,
                        model_name=selected_model
                    )

                    st.divider()

                    st.header("Prediction Results")

                    if result["prediction"] == "Fraudulent":

                        st.error(
                            "⚠️ Potentially Fraudulent Job Posting"
                        )

                    else:

                        st.success(
                            "✓ Classified as Genuine"
                        )

                    # Display prediction metrics.
                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Selected Model",
                            result["model"]
                        )

                    with col2:

                        st.metric(
                            "Genuine Probability",
                            f'{result["genuine_probability"]:.2f}%'
                        )

                    with col3:

                        st.metric(
                            "Fraud Probability",
                            f'{result["fraud_probability"]:.2f}%'
                        )

                    # Display probability chart.
                    st.subheader("Probability Distribution")

                    probability_data = pd.DataFrame(
                        {
                            "Classification": [
                                "Genuine",
                                "Fraudulent"
                            ],
                            "Probability": [
                                result["genuine_probability"],
                                result["fraud_probability"]
                            ]
                        }
                    )

                    st.bar_chart(
                        probability_data.set_index(
                            "Classification"
                        )
                    )

                    st.info(
                        "This result is an automated model prediction. "
                        "It does not independently verify an employer "
                        "or guarantee the authenticity of a job posting."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )


# ==================================================
# TAB 2: MODEL PERFORMANCE
# ==================================================

with performance_tab:

    st.header("Model Performance Analysis")

    st.markdown(
        "Compare the experimental performance of our "
        "three trained transformer models."
    )

    comparison_path = (
        PROJECT_ROOT / "results" / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison_df = pd.read_csv(comparison_path)

        # Identify evaluation metrics.
        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "f1_score"
        ]

        # Convert decimal metrics into percentages if required.
        for column in metric_columns:

            if comparison_df[column].max() <= 1:

                comparison_df[column] *= 100

        comparison_df[metric_columns] = (
            comparison_df[metric_columns].round(2)
        )

        # ------------------------------------------
        # BEST MODEL METRICS
        # ------------------------------------------

        st.subheader("Best Model Performance")

        best_accuracy = comparison_df.loc[
            comparison_df["accuracy"].idxmax()
        ]

        best_f1 = comparison_df.loc[
            comparison_df["f1_score"].idxmax()
        ]

        best_recall = comparison_df.loc[
            comparison_df["recall"].idxmax()
        ]

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Highest Accuracy",
                f'{best_accuracy["accuracy"]:.2f}%',
                best_accuracy["model"]
            )

        with col2:

            st.metric(
                "Highest F1-Score",
                f'{best_f1["f1_score"]:.2f}%',
                best_f1["model"]
            )

        with col3:

            st.metric(
                "Highest Recall",
                f'{best_recall["recall"]:.2f}%',
                best_recall["model"]
            )

        st.divider()

        # ------------------------------------------
        # MODEL COMPARISON TABLE
        # ------------------------------------------

        st.subheader("Model Comparison")

        display_df = comparison_df.rename(
            columns={
                "model": "Model",
                "accuracy": "Accuracy (%)",
                "precision": "Precision (%)",
                "recall": "Recall (%)",
                "f1_score": "F1-Score (%)"
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ------------------------------------------
        # PERFORMANCE CHART
        # ------------------------------------------

        st.subheader("Performance Visualization")

        selected_metric = st.selectbox(
            "Choose Evaluation Metric",
            metric_columns,
            format_func=lambda value: {
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score"
            }[value]
        )

        chart_data = comparison_df.set_index("model")[
            [selected_metric]
        ]

        st.bar_chart(chart_data)

        st.caption(
            "Evaluation metrics are calculated on the held-out "
            "test dataset. Recall is particularly important for "
            "identifying fraudulent job postings."
        )

    else:

        st.warning(
            "Model comparison file not found. "
            "Please check the results folder."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Online Recruitment Fraud Detection | "
    "Powered by BERT, RoBERTa and DistilBERT"
)