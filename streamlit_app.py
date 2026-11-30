"""IT 371 interactive bank transaction classifier (Streamlit)."""
import io
import hashlib
import pandas as pd
import streamlit as st
from model_utils import classify_dataframe, predict_one, safe_csv_bytes
from bart_api import predict_bart

def hf_token_from_secrets():
    try:
        return st.secrets.get("HF_TOKEN", "")
    except FileNotFoundError:
        return ""


st.set_page_config(page_title="Transaction Categorizer | IT 371", page_icon="💳", layout="wide")

st.title("💳 AI Transaction Categorizer")
st.caption("Bank transaction categorization • TF-IDF and supervised classification • IT 371")

with st.sidebar:
    st.header("Model settings")
    selected_model = st.selectbox("Classification model", ["Linear SVM", "Naive Bayes", "BART (zero-shot)"], index=0)
    if selected_model == "Linear SVM":
        st.metric("Synthetic test accuracy", "99.72%")
        st.caption("Best performer in the four-model comparison; selected by cross-validation.")
    elif selected_model == "Naive Bayes":
        st.metric("Synthetic test accuracy", "97.11%")
        st.caption("Original Phase 2 baseline classifier.")
    else:
        st.caption("BART zero-shot • facebook/bart-large-mnli")
        st.caption("Not fine-tuned on our banking dataset. Accuracy has not been verified here.")
        st.info("Hosted by Hugging Face. Requires an HF_TOKEN in Streamlit secrets. API usage may incur charges.")
    st.divider()
    st.write("**17 categories**")
    st.caption("Predictions use the full transaction text, including debit/credit tags when provided.")
    st.warning("This is a class project trained on synthetic data. Do not upload private banking information to a public demo.", icon="⚠️")

single_tab, batch_tab, info_tab = st.tabs(["Single transaction", "Categorize CSV", "How it works"])

with single_tab:
    st.subheader("Predict a transaction category")
    st.write("Type a description from a bank statement, or try one of the examples.")
    examples = {
        "Custom description": "",
        "Walmart purchase": "WALMART SUPERCENTER",
        "Netflix subscription": "NETFLIX MONTHLY",
        "Shell gas station": "SHELL GAS STATION",
        "Payroll deposit": "PAYROLL DIRECT DEPOSIT",
        "Restaurant purchase": "CHIPOTLE RESTAURANT",
    }
    chosen_example = st.selectbox("Example (optional)", list(examples))
    with st.form("single_predict_form"):
        left, right = st.columns([3, 1])
        with left:
            description = st.text_area("Transaction description", value=examples[chosen_example], height=110, placeholder="WALMART SUPERCENTER")
        with right:
            tx_type = st.selectbox("Transaction type", ["As written", "Debit", "Credit"])
            st.caption("If your text already includes [debit] or [credit], choose 'As written'.")
        submitted = st.form_submit_button("Predict category", type="primary", use_container_width=True)
    if submitted:
        try:
            if selected_model == "BART (zero-shot)":
                with st.spinner("BART is comparing the 17 transaction categories..."):
                    result = predict_bart(description, tx_type, hf_token_from_secrets())
            else:
                result = predict_one(description, tx_type, selected_model)
            st.success(f"Predicted category: **{result['predicted_category']}**")
            if selected_model == "BART (zero-shot)":
                st.caption("Zero-shot relative label scores, not calibrated confidence probabilities.")
                st.dataframe(pd.DataFrame(result["top_scores"]), hide_index=True, use_container_width=True)
            with st.expander("View the text provided to the model"):
                st.code(result["processed_description"], language=None)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        except Exception as error:
            st.error("The model could not make a prediction. Check the app logs.")
            st.caption(f"Technical details: {error}")

with batch_tab:
    st.subheader("Categorize a CSV file")
    st.write("Upload a CSV with a `description` column. A `transaction_type` column (debit/credit) is optional.")
    st.download_button(
        "Download example CSV",
        data=("description,transaction_type\nWALMART SUPERCENTER,debit\nNETFLIX MONTHLY,debit\nPAYROLL DIRECT DEPOSIT,credit\nSHELL GAS STATION,debit\n"),
        file_name="sample_transactions.csv", mime="text/csv",
    )
    csv_file = st.file_uploader("Upload transactions", type=["csv"], max_upload_size=5)
    default_type = st.selectbox("Type for descriptions without a separate transaction type", ["As written", "Debit", "Credit"])
    if selected_model == "BART (zero-shot)":
        st.info("BART is available for single transactions only. Choose SVM or Naive Bayes for CSV uploads.")
    if csv_file is not None:
        try:
            data = pd.read_csv(io.BytesIO(csv_file.getvalue()), dtype=str, keep_default_na=False)
            if not 1 <= len(data) <= 10_000:
                st.warning("Upload a CSV containing between 1 and 10,000 transactions.")
            else:
                st.caption(f"Loaded {len(data):,} rows")
                st.dataframe(data.head(8), use_container_width=True, hide_index=True)
                # Cache the result in the session so download clicks do not lose it.
                if st.button("Categorize uploaded transactions", type="primary", disabled=(selected_model == "BART (zero-shot)")):
                    try:
                        st.session_state["bulk_results"] = classify_dataframe(data, default_type, selected_model)
                        st.session_state["bulk_signature"] = (hashlib.sha256(csv_file.getvalue()).hexdigest(), selected_model, default_type)
                    except ValueError as error:
                        st.error(str(error))
                signature = (hashlib.sha256(csv_file.getvalue()).hexdigest(), selected_model, default_type)
                if st.session_state.get("bulk_signature") == signature and "bulk_results" in st.session_state:
                    results = st.session_state["bulk_results"]
                    st.success(f"Categorized {(results['predicted_category'] != '').sum():,} transactions")
                    st.dataframe(results.head(200), use_container_width=True, hide_index=True)
                    counts = results.loc[results["predicted_category"].ne(""), "predicted_category"].value_counts()
                    if not counts.empty:
                        st.subheader("Category summary")
                        st.bar_chart(counts)
                    st.download_button(
                        "Download categorized CSV",
                        data=safe_csv_bytes(results),
                        file_name="categorized_transactions.csv", mime="text/csv",
                        type="primary",
                    )
        except (pd.errors.ParserError, UnicodeError, ValueError) as error:
            st.error(f"Unable to read the CSV: {error}")

with info_tab:
    st.subheader("How the model works")
    st.markdown("""
    1. **Preprocessing:** Text is lowercased, selected reference IDs are removed, and spacing is normalized.
    2. **TF-IDF:** Converts transaction words and word pairs into numerical features.
    3. **Classifier:** Predicts the most likely category from 17 labels.
    4. **Output:** Displays the predicted category or exports a CSV of predictions.

    The default **Linear SVM** model was chosen using five-fold cross-validation on the project's training set.
    It achieved **99.72%** on an independent holdout from the *same synthetic dataset*.
    The alternate **Naive Bayes** model achieved **97.11%** on that holdout.

    **Limits:** Synthetic performance does not establish accuracy on real-world financial transactions.
    No transaction amount, timestamp, merchant code, or banking account information is required.
    The SVM does not provide calibrated probability/confidence scores.

    **BART zero-shot:** Uses facebook/bart-large-mnli through Hugging Face Inference Providers.
    It compares each description against the same 17 category names, without training on
    our transaction dataset. Its displayed label scores are not calibrated confidence
    probabilities, and BART has not been evaluated here against our test dataset.
    The BART API may be slow or require inference credits. Batch CSV mode remains limited
    to the local TF-IDF models to avoid unexpected API costs.
    """)
    st.caption("Source: DoDataThings/us-bank-transaction-categories-v2 on Hugging Face • This is an educational prototype, not a banking service.")
