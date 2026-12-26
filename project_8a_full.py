import base64
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def add_design():
    doodle = """<svg xmlns='http://www.w3.org/2000/svg' width='240' height='240'>
<g fill='none' stroke='#6B7B3A' stroke-width='2' stroke-linejoin='round' opacity='0.2'>
<path d='M50 20L30 62H47L37 98L75 47H55L67 20Z'/>
<path d='M130 175Q145 125 200 130Q190 185 130 175ZM130 175L175 150'/>
<path d='M170 55C154 43 158 15 180 15S206 43 190 55V65H170ZM172 73H188'/>
<path d='M20 190q15-15 30 0t30 0'/>
</g></svg>"""
    image = base64.b64encode(doodle.encode()).decode()
    st.markdown(f"""<style>
.stApp {{background: #F3EBDD url("data:image/svg+xml;base64,{image}");}}
header {{background: transparent !important;}}
.stApp h1, .stApp h3, .stApp p, .stApp label,
.stApp [data-testid="stMetricValue"] {{color: #33381F !important;}}
.stApp [data-testid="stMetric"] {{background: #FBF7EE; padding: 12px;
  border-radius: 12px; border: 1px solid #6B7B3A;}}
</style>""", unsafe_allow_html=True)

ITEMS = {
    "ac": ("❄️ AC (घंटे)", 12, 4, 1.2),
    "cooler": ("💨 Cooler (घंटे)", 12, 2, 0.2),
    "fan": ("🌀 पंखे के कुल घंटे", 48, 16, 0.07),
    "geyser": ("🚿 Geyser (घंटे)", 3, 1, 1.5),
    "tv": ("📺 TV (घंटे)", 10, 3, 0.1),
    "pump": ("💧 Water pump (घंटे)", 3, 1, 0.75),
}

@st.cache_resource
def train_model():
    random = np.random.default_rng(0)
    X = pd.DataFrame({key: random.integers(0, item[1] + 1, 500)
                      for key, item in ITEMS.items()})
    weights = [item[3] for item in ITEMS.values()]
    y = X.values @ weights + 2 + random.normal(0, 0.8, 500)
    return LinearRegression().fit(X, y)

add_design()
model = train_model()

st.title("🌿 घर की बिजली का अंदाज़ा")
st.caption("Demo: sample data पर आधारित, असली बिल नहीं")

left, right = st.columns(2)
values = {}
for number, (key, (label, maximum, start, _)) in enumerate(ITEMS.items()):
    column = left if number % 2 == 0 else right
    values[key] = column.slider(label, 0, maximum, start)
rate = st.number_input("₹ प्रति unit", 1.0, 20.0, 7.0)

units = model.predict(pd.DataFrame([values]))[0]
a, b, c = st.columns(3)
a.metric("आज की units", f"{units:.1f}")
b.metric("आज का खर्च", f"₹{units * rate:.0f}")
c.metric("महीने का खर्च", f"₹{units * rate * 30:.0f}")

st.subheader("बिजली कहाँ जा रही है?")
usage = model.coef_ * np.array(list(values.values()))
fig, ax = plt.subplots(figsize=(7, 4))
fig.patch.set_facecolor("#E8DFC9")
ax.set_facecolor("#FBF7EE")
bars = ax.barh(list(values.keys()), usage, color="#6B7B3A")
ax.bar_label(bars, fmt="%.1f", padding=3)
ax.set_xlabel("Units per day")
ax.spines[["top", "right"]].set_visible(False)
ax.margins(x=0.12)
st.pyplot(fig)
