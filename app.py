import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="centered")

st.title("🍷 Wine Quality Predictor")
st.write(
    "Predicts whether a wine is **good** or **bad** quality from its "
    "chemical properties, using a Random Forest model."
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return model, scaler, feature_columns, label_encoder


model, scaler, feature_columns, label_encoder = load_artifacts()

tab1, tab2 = st.tabs(["📄 Upload CSV", "✍️ Enter values manually"])

# ---------- Tab 1: CSV upload ----------
with tab1:
    st.write(f"CSV must contain these columns: `{', '.join(feature_columns)}`")
    uploaded_file = st.file_uploader("Upload a CSV file", type="csv")

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        missing = [c for c in feature_columns if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            X = data[feature_columns]
            X_scaled = scaler.transform(X)
            preds = model.predict(X_scaled)
            probs = model.predict_proba(X_scaled)[:, 1]

            result = data.copy()
            result["predicted_quality"] = label_encoder.inverse_transform(preds)
            result["good_probability"] = probs.round(3)

            st.success(f"Predicted {len(result)} rows.")
            st.dataframe(result)

            csv_out = result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download predictions as CSV",
                csv_out,
                "wine_predictions.csv",
                "text/csv",
            )

# ---------- Tab 2: manual entry ----------
with tab2:
    st.write("Enter a single wine's properties:")
    cols = st.columns(2)
    values = {}
    defaults = {
        "fixed acidity": 7.4, "volatile acidity": 0.70, "citric acid": 0.0,
        "residual sugar": 1.9, "chlorides": 0.076, "free sulfur dioxide": 11.0,
        "total sulfur dioxide": 34.0, "density": 0.9978, "pH": 3.51,
        "sulphates": 0.56, "alcohol": 9.4,
    }
    for i, col_name in enumerate(feature_columns):
        with cols[i % 2]:
            values[col_name] = st.number_input(
                col_name, value=float(defaults.get(col_name, 0.0)), format="%.4f"
            )

    if st.button("Predict"):
        X = pd.DataFrame([values])[feature_columns]
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0, 1]
        label = label_encoder.inverse_transform([pred])[0]

        if label == "good":
            st.success(f"Predicted quality: **{label.upper()}** (probability: {prob:.1%})")
        else:
            st.warning(f"Predicted quality: **{label.upper()}** (probability of good: {prob:.1%})")
