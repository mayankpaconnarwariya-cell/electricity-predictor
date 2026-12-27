import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow import keras
import streamlit as st

st.markdown("<style>.stApp{background-image:radial-gradient(rgba(128,128,128,0.25) 1.5px,transparent 1.5px);background-size:22px 22px}</style>", unsafe_allow_html=True)

df = pd.read_csv("energy_data_v2.csv")
X = df.drop(columns="daily_kwh")
y = df["daily_kwh"]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
scaler = StandardScaler().fit(Xtr)
Xtr_s = scaler.transform(Xtr)
Xte_s = scaler.transform(Xte)

base = [ytr.mean()] * len(yte)
print("Baseline", mean_absolute_error(yte, base), r2_score(yte, base))

lin = LinearRegression().fit(Xtr_s, ytr)
p_lin = lin.predict(Xte_s)
print("Linear", mean_absolute_error(yte, p_lin), r2_score(yte, p_lin))

model = keras.Sequential([
    keras.layers.Input(shape=(11,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

stop = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
hist = model.fit(Xtr_s, ytr, validation_split=0.2, epochs=100,
                 callbacks=[stop], verbose=0)

p_nn = model.predict(Xte_s).ravel()
print("Neural net", mean_absolute_error(yte, p_nn), r2_score(yte, p_nn))

plt.plot(hist.history["loss"], label="train")
plt.plot(hist.history["val_loss"], label="validation")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.legend()
plt.show()

long_model = keras.models.clone_model(model)
long_model.compile(optimizer="adam", loss="mse")
long_hist = long_model.fit(Xtr_s, ytr, validation_split=0.2, epochs=500, verbose=0)

plt.plot(long_hist.history["loss"], label="train")
plt.plot(long_hist.history["val_loss"], label="validation")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.legend()
plt.show()

def predict_today(values):
    row = pd.DataFrame([values], columns=X.columns)
    kwh = float(model.predict(scaler.transform(row), verbose=0)[0][0])
    return f"About {kwh:.0f} units today, about Rs {kwh * 7:.0f}"
