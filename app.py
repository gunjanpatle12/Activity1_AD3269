from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

TARGET = "MedHouseVal"
st.set_page_config(page_title="California House Price Predictor", layout="wide")


@st.cache_data(show_spinner="Downloading dataset...")
def load_data():
    return fetch_california_housing(as_frame=True).frame


@st.cache_resource
def train(df):
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_tr, y_tr)
    single = LinearRegression().fit(X_tr[["MedInc"]], y_tr)
    return model, single, X_te, y_te


st.title("California House Price Predictor")
try:
    df = load_data()
except Exception as e:
    st.warning(f"Automatic download failed: {e}")
    up = st.file_uploader("Upload the FULL California Housing CSV", type="csv")
    if up is None:
        st.stop()
    df = pd.read_csv(up)
    if len(df) < 100 or TARGET not in df:
        st.error("Need the full dataset (at least 100 rows) with a MedHouseVal column.")
        st.stop()

model, single, X_te, y_te = train(df)
features = list(X_te.columns)
pred = model.predict(X_te)

tab_predict, tab_batch, tab_perf, tab_data = st.tabs(
    ["Predict", "Batch predict", "Model performance", "Data"])

with tab_predict:
    defaults = dict(MedInc=5.0, HouseAge=20.0, AveRooms=5.0, AveBedrms=1.0,
                    Population=1000.0, AveOccup=3.0, Latitude=34.0, Longitude=-118.0)
    st.caption("MedInc is median income in units of $10,000. Values describe a district.")
    cols = st.columns(2)
    values = {f: cols[i % 2].number_input(f, value=defaults[f]) for i, f in enumerate(features)}
    value = model.predict(pd.DataFrame([values])[features])[0]
    st.metric("Predicted median house value", f"${value * 100000:,.0f}")

with tab_batch:
    up = st.file_uploader("CSV with the same feature columns", type="csv", key="batch")
    sample = Path(__file__).parent / "California_Housing_sample.csv"
    batch = pd.read_csv(up if up else sample)
    if not up:
        st.caption("Showing the bundled sample file.")
    missing = [f for f in features if f not in batch]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    elif batch[features].isna().any().any():
        st.error("The feature columns contain empty values.")
    else:
        out = batch.assign(Predicted=model.predict(batch[features]))
        st.dataframe(out)
        st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")

with tab_perf:
    r2 = r2_score(y_te, pred)
    n, p = X_te.shape
    m = st.columns(4)
    m[0].metric("MAE", f"{mean_absolute_error(y_te, pred):.3f}")
    m[1].metric("RMSE", f"{np.sqrt(mean_squared_error(y_te, pred)):.3f}")
    m[2].metric("R²", f"{r2:.3f}")
    m[3].metric("Adjusted R²", f"{1 - (1 - r2) * (n - 1) / (n - p - 1):.3f}")
    st.write(f"R² using only MedInc: {r2_score(y_te, single.predict(X_te[['MedInc']])):.3f}")

    st.subheader("Coefficients")
    st.write(f"Intercept: {model.intercept_:.4f}")
    st.dataframe(pd.DataFrame({"Feature": features, "Coefficient": model.coef_}))

    st.subheader("Residual plot")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred, y_te - pred, s=8, alpha=0.4)
    ax.axhline(0, color="red")
    ax.set(xlabel="Predicted values", ylabel="Residuals")
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

with tab_data:
    st.write(f"{len(df):,} rows")
    st.dataframe(df.head(10))
    st.dataframe(df.describe())
    st.write("Missing values", df.isnull().sum())
