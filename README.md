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
