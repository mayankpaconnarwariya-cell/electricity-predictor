import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RATE = 7  # Rs per unit: teaching figure, not a real tariff
FEATURES = ["temperature_c", "household_size", "ac_hours",
            "fans_on", "weekend", "appliance_score"]


def make_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(10, 45, n)
    size = rng.integers(1, 9, n)
    fans = rng.integers(0, 7, n)
    weekend = rng.integers(0, 2, n)
    appl = rng.integers(1, 11, n)
    ac = np.clip((temp - 25) * 0.7 + rng.normal(0, 1.5, n), 0, 14)

    base = 2.0 + 0.04 * (np.minimum(temp, 30) - 10)
    ac_use = ac * (0.6 + 0.12 * np.maximum(temp - 30, 0))
    kwh = (base + ac_use + 0.8 * size + 0.5 * appl
           + 0.15 * fans + 1.0 * weekend + rng.normal(0, 1.0, n))
    return pd.DataFrame({"temperature_c": temp, "household_size": size,
                         "ac_hours": ac, "fans_on": fans, "weekend": weekend,
                         "appliance_score": appl, "daily_kwh": kwh})


def build_net():
    return keras.Sequential([
        keras.layers.Input(shape=(6,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(1),
    ])


def loss_plot(history, title):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history["loss"], label="training loss")
    ax.plot(history["val_loss"], label="validation loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title(title)
    ax.legend()
    return fig


@st.cache_resource(show_spinner="Training models...")
def train_all():
    tf.random.set_seed(42)
    df = make_data()
    X, y = df[FEATURES].values, df["daily_kwh"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler().fit(X_tr)
    Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)

    base = DummyRegressor().fit(Xs_tr, y_tr)
    lin = LinearRegression().fit(Xs_tr, y_tr)

    net = build_net()
    net.compile(optimizer="adam", loss="mse")
    early = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    hist = net.fit(Xs_tr, y_tr, validation_split=0.2, epochs=100,
                   callbacks=[early], verbose=0)

    preds = {"Baseline (mean)": base.predict(Xs_te),
             "Linear regression": lin.predict(Xs_te),
             "Neural network": net.predict(Xs_te, verbose=0).ravel()}
    results = pd.DataFrame({
        name: {"MAE (kWh)": mean_absolute_error(y_te, p), "R2": r2_score(y_te, p)}
        for name, p in preds.items()}).T.round(3)

    return {"df": df, "scaler": scaler, "net": net, "hist": hist.history,
            "results": results, "epochs": len(hist.history["loss"]),
            "Xs_tr": Xs_tr, "y_tr": y_tr}


@st.cache_resource(show_spinner="Training 500 epochs...")
def train_long(_Xs_tr, _y_tr):
    tf.random.set_seed(42)
    net = build_net()
    net.compile(optimizer="adam", loss="mse")
    h = net.fit(_Xs_tr, _y_tr, validation_split=0.2, epochs=500, verbose=0)
    return h.history


st.set_page_config(page_title="Electricity predictor", layout="centered")
st.title("Household electricity use")
M = train_all()

tab1, tab2, tab3, tab4 = st.tabs(["Predict", "Compare models", "Data", "Stretch"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        temperature_c = st.slider("Temperature (C)", 10, 45, 35)
        household_size = st.slider("Household size", 1, 8, 4)
        ac_hours = st.slider("AC hours", 0.0, 14.0, 6.0, step=0.5)
    with c2:
        fans_on = st.slider("Fans on", 0, 6, 3)
        appliance_score = st.slider("Appliance score", 1, 10, 5)
        weekend = st.checkbox("Weekend")

    if st.button("Estimate"):
        row = M["scaler"].transform([[temperature_c, household_size, ac_hours,
                                      fans_on, int(weekend), appliance_score]])
        units = max(float(M["net"].predict(row, verbose=0)[0, 0]), 0)
        st.success(f"About {units:.1f} units today, about Rs {units * RATE:.0f}")
        st.caption(f"Teaching tariff of Rs {RATE} per unit, not a real tariff.")

with tab2:
    st.subheader("Test-set results (same rows for every model)")
    st.dataframe(M["results"])
    st.pyplot(loss_plot(M["hist"], f"Loss curve (stopped after {M['epochs']} epochs)"))
    st.markdown(
        "**Reading the curve:** training loss falling means the network is "
        "learning. While validation loss falls too, it is learning patterns "
        "that generalise. If validation loss flattens or rises while training "
        "loss keeps falling, it is memorising the training rows, and early "
        "stopping halts training before that.")
    st.info("Compare honestly: if linear regression is close to the network, "
            "say so. On easy data the simpler model can win.")

with tab3:
    st.subheader("Generated data (2,000 rows)")
    st.dataframe(M["df"].head(50))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter(M["df"]["temperature_c"], M["df"]["daily_kwh"], s=6, alpha=0.5)
    ax.set_xlabel("temperature (C)")
    ax.set_ylabel("daily kWh")
    ax.set_title("Use rises sharply above 30 C")
    st.pyplot(fig)
    st.download_button("Download CSV", M["df"].to_csv(index=False),
                       "energy_data.csv", "text/csv")

with tab4:
    st.subheader("Stretch: 500 epochs, no early stopping")
    if st.button("Run 500-epoch training"):
        long_hist = train_long(M["Xs_tr"], M["y_tr"])
        st.pyplot(loss_plot(long_hist, "500 epochs, no early stopping"))
        best = int(np.argmin(long_hist["val_loss"]))
        st.write(f"Validation loss was lowest at epoch {best + 1}. "
                 "Any later rise means overfitting.")
