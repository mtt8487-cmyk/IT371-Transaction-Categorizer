# IT 371 Streamlit Deployment

This folder is ready to upload to a GitHub repository.

## Publish to Streamlit Community Cloud
1. Create a new GitHub repository (for example, `IT371-Transaction-Categorizer`).
2. Extract `IT371_Streamlit_Deploy_Ready.zip`.
3. Upload the **contents** of the extracted folder to the repository root, keeping `models` as a folder. Do not upload the ZIP itself.
4. Open https://share.streamlit.io/, sign in with GitHub, and select **Create app** > **Yup, I have an app**.
5. Select the repository, `main` branch, and `streamlit_app.py` as the main file, then deploy.
6. Test individual description prediction and a batch upload using `sample_transactions.csv`.

## Run locally
Open a terminal in this folder, then run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

If `python` is unavailable on Windows, substitute `py`. Open http://localhost:8501.

## About model
Linear SVM is the default; the app also supports the Multinomial Naive Bayes baseline. Models are bundled, so no training or dataset download is needed at runtime. Performance figures reflect a synthetic dataset and do not prove real-world financial accuracy. Use only fictional transactions for public demos.

## Add BART zero-shot (optional)

This version includes a third single-transaction option: **BART (zero-shot)**.
It calls the hosted `facebook/bart-large-mnli` via Hugging Face Inference
Providers rather than downloading a large model into Streamlit Cloud.

1. Create a Hugging Face account and a personal access token with **Inference Providers** permission at https://huggingface.co/settings/tokens.
2. In Streamlit Community Cloud, select your app > **Manage app** > **Settings** > **Secrets**.
3. Add the following setting (use your own token), then save:

   ```toml
   HF_TOKEN = "hf_your_real_token_here"
   ```

4. Reload your app, choose **BART (zero-shot)**, and predict one transaction.

**Important:** BART scores are relative label scores, not calibrated probability.
The hosted service can be slow, rate-limited, unavailable, or incur billing.
The Naive Bayes and SVM models remain local, fully functional, and do not
require the Hugging Face token. BART batch CSV prediction is disabled.
Never add your token to the GitHub repository or share a screenshot of it.

This is **zero-shot BART**, not your separately fine-tuned bart-base checkpoint.
To deploy a fine-tuned model, first run the fine-tuning cell successfully,
export both the model and tokenizer with `save_pretrained`, and host the checkpoint
with sufficient resources for inference.
