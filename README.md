# Real Estate Price Prediction (Bengaluru)

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=for-the-badge)](https://real-estate-house-price-prediction.streamlit.app/)

This repository contains a small Streamlit app and a training notebook for predicting house prices in Bengaluru.

**What’s included**
- `app.py` — Streamlit application to load a trained model and predict prices.
- `RealEstatePridiction.ipynb` — Jupyter notebook used for data cleaning, training, and saving model artifacts.
- `banglore_home_prices_model.pkl` — Saved LinearRegression model (pickle).
- `location_encoder.pkl` — Saved OneHotEncoder for locations.
- `column_transformer.pkl` — Saved ColumnTransformer used for input transformation.
- `columns.json` — Column names used by the app.
- `d8_dataset.csv`, `Bengaluru_House_Data.csv` — data and preprocessed dataset used in the notebook.

## Prerequisites
- macOS / Linux / Windows with Python 3.8+ (project used Python 3.13 in the local venv).
- `git` if you plan to push this repository to a remote.

## Setup (recommended)
1. Create and activate a virtual environment in the project root (zsh / bash example):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Notes:
- The repository pins `scikit-learn==1.7.1` to match the saved model. If you change scikit-learn you may see pickle compatibility warnings.

## Run the Streamlit app
Run Streamlit with the project venv Python so it uses the installed packages:

```bash
./.venv/bin/python -m streamlit run app.py
```

The app serves by default at `http://localhost:8502`.

## If you want to re-train or update artifacts
Open and run the `RealEstatePridiction.ipynb` notebook. The notebook contains cells to train the model and save the artifacts used by `app.py`:

- `banglore_home_prices_model.pkl` — model
- `location_encoder.pkl` — encoder
- `column_transformer.pkl` — transformer
- `columns.json` — column list

After re-fitting, re-run the cells that `pickle.dump()` these artifacts to overwrite them.

## Link:- https://real-estate-house-price-prediction.streamlit.app

## Troubleshooting
- If `app.py` shows a missing dependency error, ensure you're running Streamlit with the same Python that has the packages installed (use `./.venv/bin/python` as shown above).
- You may see this warning when the app runs: "X has feature names, but OneHotEncoder was fitted without feature names". This occurs because the encoder was fitted on NumPy arrays; to remove it, re-fit the encoder/transformer using DataFrame inputs in the notebook and re-save the pickles.

## License
This project is provided under the terms of the `LICENSE` file in this repository.

---
If you'd like, I can also add a short CONTRIBUTING.md or help you commit and push these changes.
