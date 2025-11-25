import streamlit as st
import pickle
try:
    import sklearn
except ImportError:
    st.error(
        "Missing dependency: `scikit-learn` is not installed in this Python environment.\n"
        "Install it with: `python -m pip install scikit-learn` or run Streamlit using the project's virtualenv Python.`"
    )
    raise SystemExit("scikit-learn not installed")
import json
import numpy as np
import pandas as pd
import os

# Load model
model_path = "banglore_home_prices_model.pkl"
if not os.path.exists(model_path):
    st.error(f"Required model file not found: `{model_path}`. Make sure it exists in the project folder.")
    raise SystemExit("model file missing")
try:
    with open(model_path, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    st.error(f"Failed to load model `{model_path}`: {type(e).__name__}: {e}")
    raise

# Load encoder
encoder_path = "location_encoder.pkl"
if not os.path.exists(encoder_path):
    st.error(f"Required encoder file not found: `{encoder_path}`. Make sure it exists in the project folder.")
    raise SystemExit("encoder file missing")
try:
    with open(encoder_path, "rb") as f:
        location_encoder = pickle.load(f)
except Exception as e:
    st.error(f"Failed to load encoder `{encoder_path}`: {type(e).__name__}: {e}")
    raise

# Get all unique locations from OneHotEncoder
locations = sorted(location_encoder.categories_[0])  # Correct for OneHotEncoder


# Load columns
columns_path = "columns.json"
if not os.path.exists(columns_path):
    st.error(f"Required file not found: `{columns_path}`. Make sure it exists in the project folder.")
    raise SystemExit("columns.json missing")
try:
    with open(columns_path, "r") as f:
        columns = json.load(f)["data_columns"]
except Exception as e:
    st.error(f"Failed to load `{columns_path}`: {type(e).__name__}: {e}")
    raise

locations = sorted(location_encoder.categories_[0])  # categories_ returns [array([...])]

# Load transformer
ct_path = "column_transformer.pkl"
if not os.path.exists(ct_path):
    st.error(f"Required transformer file not found: `{ct_path}`. Make sure it exists in the project folder.")
    raise SystemExit("column_transformer.pkl missing")
try:
    with open(ct_path, "rb") as f:
        ct = pickle.load(f)
except Exception as e:
    st.error(f"Failed to load transformer `{ct_path}`: {type(e).__name__}: {e}")
    raise


# Streamlit UI
st.title("🏠 Bengaluru House Price Prediction")

st.write("Enter the details below to predict house price:")

location = st.selectbox("Select Location", locations)
sqft = st.number_input("Total Square Feet", min_value=300, max_value=10000, step=50)
bath = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1)
bhk = st.number_input("Number of BHK", min_value=1, max_value=10, step=1)

# if st.button("Predict Price"):
#     # One-hot encode the location
#     loc_encoded = location_encoder.transform([[location]]).toarray()

#     # Combine sqft, bath, bhk with location vector
#     input_data = np.array([np.concatenate(([sqft, bath, bhk], loc_encoded[0]))])

#     # Prediction
#     prediction = model.predict(input_data)[0]
#     st.success(f"Estimated Price: ₹ {prediction:.2f} Lakhs")


# import pandas as pd

if st.button("Predict Price"):
    # Create dataframe like training
    new_data = pd.DataFrame([[location, sqft, bath, bhk]], columns=columns[:4])

    # Transform with ColumnTransformer
    transformed_data = ct.transform(new_data)

    # Predict
    prediction = model.predict(transformed_data)[0]
    st.success(f"Estimated Price: ₹ {prediction:.2f} Lakhs")
