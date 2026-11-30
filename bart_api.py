"""Optional BART zero-shot predictions through Hugging Face's inference API.

BART is not trained on our 17 banking classes. It compares the transaction
against each class label using the publicly hosted facebook/bart-large-mnli.
No large PyTorch model is loaded into Streamlit's limited RAM.
"""

import requests
from model_utils import load_model, prepare_description

BART_MODEL = "facebook/bart-large-mnli"
BART_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-mnli"


def predict_bart(description: str, transaction_type: str, hf_token: str) -> dict:
    """Classify one transaction using the same 17 labels as the SVM model."""
    if not hf_token or not str(hf_token).strip():
        raise ValueError("Add HF_TOKEN in your Streamlit Cloud app secrets to enable BART.")
    prepared = prepare_description(description, transaction_type)
    if not prepared:
        raise ValueError("Enter a transaction description (not only a debit/credit tag).")

    categories = [str(label) for label in load_model("Linear SVM").classes_]
    readable_labels = [label.replace("_", " ").replace("&", "and").lower() for label in categories]
    label_map = dict(zip(readable_labels, categories))
    if len(label_map) != len(categories):
        raise RuntimeError("Two category names become identical after formatting them for BART.")

    payload = {
        "inputs": prepared,
        "parameters": {
            "candidate_labels": readable_labels,
            "hypothesis_template": "This bank transaction is for {}.",
            "multi_label": False,
        },
    }
    try:
        response = requests.post(
            BART_URL,
            headers={"Authorization": f"Bearer {str(hf_token).strip()}"},
            json=payload,
            timeout=90,
        )
    except requests.RequestException as exc:
        raise RuntimeError("BART service could not be reached. Try again shortly.") from exc

    if response.status_code in (401, 403):
        raise RuntimeError("Hugging Face rejected your token. Check the HF_TOKEN secret and its Inference Providers permission.")
    if response.status_code == 402:
        raise RuntimeError("Hugging Face inference credit or billing is required for this request.")
    if response.status_code == 429:
        raise RuntimeError("Hugging Face rate limit reached. Try again later.")
    if response.status_code in (404, 503):
        raise RuntimeError("The hosted BART model is not available right now. The SVM and Naive Bayes still work.")
    if not response.ok:
        raise RuntimeError(f"BART service returned HTTP {response.status_code}. Please check your Hugging Face account and app logs.")

    try:
        output = response.json()
        if isinstance(output, dict) and "labels" in output and "scores" in output:
            # Also accept the older zero-shot pipeline response format.
            pairs = list(zip(output["labels"], output["scores"]))
        elif isinstance(output, list):
            pairs = [(item["label"], item["score"]) for item in output]
        else:
            raise ValueError("Unrecognized response format")
        scored = sorted(
            [(label_map[str(label).strip().lower()], float(score)) for label, score in pairs
             if str(label).strip().lower() in label_map],
            key=lambda item: item[1], reverse=True,
        )
        if not scored:
            raise ValueError("No class scores were returned")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("BART returned an unexpected response. See the app logs and try again.") from exc

    return {
        "predicted_category": scored[0][0],
        "processed_description": prepared,
        "top_scores": [{"Category": name, "Relative score": round(score, 4)}
                       for name, score in scored[:5]],
    }
