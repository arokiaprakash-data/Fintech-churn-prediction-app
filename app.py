import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", layout="wide")

# ---------- Loaders (cached so they run once) ----------
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load("model_lr.joblib"),
        "Random Forest": joblib.load("model_rf.joblib"),
    }

@st.cache_data
def load_schema():
    with open("schema.json") as f:
        return json.load(f)

models = load_models()
schema = load_schema()

# ---------- Metrics from your Colab table ----------
metrics = pd.DataFrame(
    {
        "Metric": ["Accuracy", "Churn Recall", "Churn Precision",
                   "Churn F1", "ROC-AUC", "PR-AUC"],
        "LR (Train)": [0.6938, 0.6418, 0.1002, 0.1733, 0.7355, 0.1735],
        "LR (Test)":  [0.6933, 0.6620, 0.1025, 0.1775, 0.7378, 0.1806],
        "RF (Train)": [0.7738, 0.5373, 0.1168, 0.1919, 0.7315, 0.1531],
        "RF (Test)":  [0.7674, 0.5170, 0.1104, 0.1819, 0.7177, 0.1541],
    }
).set_index("Metric")

# ---------- Sidebar ----------
st.sidebar.header("Settings")
model_name = st.sidebar.selectbox("Model", list(models.keys()))
threshold = st.sidebar.slider(
    "Churn decision threshold", 0.05, 0.95, 0.50, 0.05,
    help="Lower = catch more churners (higher recall) but more false alarms.",
)
model = models[model_name]

st.title("Customer Churn Predictor")
tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch (CSV)", "Model performance"])

# ---------- Tab 1: single customer ----------
with tab1:
    st.subheader("Enter customer details")
    values = {}
    cols = st.columns(3)
    for i, col in enumerate(schema["columns"]):
        with cols[i % 3]:
            if col in schema["numeric"]:
                info = schema["numeric"][col]
                if info["is_int"]:
                    values[col] = st.number_input(
                        col, value=int(info["median"]), step=1
                    )
                else:
                    values[col] = st.number_input(
                        col, value=float(info["median"])
                    )
            else:
                values[col] = st.selectbox(col, schema["categorical"][col])

    if st.button("Predict churn", type="primary"):
        row = pd.DataFrame([values])[schema["columns"]]
        proba = model.predict_proba(row)[0, 1]
        is_churn = proba >= threshold

        c1, c2 = st.columns(2)
        c1.metric("Churn probability", f"{proba:.1%}")
        c2.metric("Decision", "CHURN RISK" if is_churn else "Likely to stay")
        st.progress(float(proba))
        if is_churn:
            st.error("Flag for retention outreach.")
        else:
            st.success("Below the threshold.")

# ---------- Tab 2: batch scoring ----------
with tab2:
    st.subheader("Score a CSV file")
    up = st.file_uploader("Upload CSV with the same columns as training", type="csv")
    if up:
        df = pd.read_csv(up)
        missing = set(schema["columns"]) - set(df.columns)
        if missing:
            st.error(f"Missing columns: {sorted(missing)}")
        else:
            probs = model.predict_proba(df[schema["columns"]])[:, 1]
            out = df.copy()
            out["churn_probability"] = probs
            out["churn_flag"] = (probs >= threshold).astype(int)
            st.dataframe(out.sort_values("churn_probability", ascending=False))
            st.download_button(
                "Download results", out.to_csv(index=False), "churn_scored.csv"
            )

# ---------- Tab 3: performance ----------
with tab3:
    st.subheader("Train vs Test metrics")
    st.dataframe(metrics.style.format("{:.4f}"))
    st.caption(
        "Churn precision is about 0.10 because churners are a small minority "
        "(about 5% of test rows). Recall and PR-AUC matter more than accuracy here."
    )
    cm = pd.DataFrame(
        {"Logistic Regression": [662, 338, 13203, 5797],
         "Random Forest": [517, 483, 14832, 4168]},
        index=["TP", "FN", "TN", "FP"],
    )
    st.write("Test confusion counts")
    st.dataframe(cm)