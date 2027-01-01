import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Flood Risk Detector", page_icon="🌧️", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(180deg, #075985, #0891b2) fixed;}
.stApp::before {
  content: ""; position: fixed; left: 0; right: 0; bottom: 0; height: 120px;
  pointer-events: none;
  background-image:
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='120'%3E%3Cpath fill='%23164e63' fill-opacity='1' d='M0 85q75-30 150 0t150 0t150 0t150 0V120H0Z'/%3E%3C/svg%3E"),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='120'%3E%3Cpath fill='%230e7490' fill-opacity='1' d='M0 62q75-30 150 0t150 0t150 0t150 0V120H0Z'/%3E%3C/svg%3E"),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='120'%3E%3Cpath fill='%2322d3ee' fill-opacity='0.5' d='M0 42q75-30 150 0t150 0t150 0t150 0V120H0Z'/%3E%3C/svg%3E");
  background-repeat: repeat-x;
  animation: waves 12s linear infinite;
}
@keyframes waves { to { background-position: -600px 0, 1200px 0, -1200px 0; } }
header[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {background: #0c4a6e;}
.block-container {padding-bottom: 140px;}
.banner {padding: 28px; border-radius: 18px; text-align: center; color: white;
         background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.2);
         backdrop-filter: blur(8px);}
.card {padding: 22px; border-radius: 16px; text-align: center; color: white;
       font-size: 28px; font-weight: bold;}
</style>
<div class="banner"><h1>🌧️ AI Urban Flood Risk Detector</h1>
<p>Machine learning for six Indian cities</p></div>
""", unsafe_allow_html=True)

FEATURES = ["rain_1day", "rain_3day", "rain_7day",
            "elevation", "built_up", "density"]
COORDS = {"Mumbai": (19.076, 72.877), "Delhi": (28.614, 77.209),
          "Chennai": (13.083, 80.270), "Pune": (18.520, 73.857),
          "Bengaluru": (12.972, 77.595), "Jabalpur": (23.181, 79.987)}


@st.cache_resource
def load():
    data = pd.read_csv("flood.csv", parse_dates=["date"])
    train = data[data["date"].dt.year <= 2021]
    model = RandomForestClassifier(n_estimators=200, max_depth=5,
                                   min_samples_leaf=20,
                                   class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["flood"])
    return data, model


data, model = load()
info = data.groupby("city")[["elevation", "built_up", "density"]].first()


def risk_score(city, d1, d3, d7):
    row = pd.DataFrame([[d1, d3, d7, *info.loc[city]]], columns=FEATURES)
    return model.predict_proba(row)[0, 1] * 100


def level(score):
    if score >= 70:
        return "High", "#dc2626"
    if score >= 40:
        return "Medium", "#d97706"
    return "Low", "#16a34a"


st.sidebar.header("🌦️ Set the rainfall")
city = st.sidebar.selectbox("City", list(COORDS))
d1 = st.sidebar.slider("Rain today (mm)", 0, 500, 20)
before2 = st.sidebar.slider("Rain in the 2 days before (mm)", 0, 800, 30)
before4 = st.sidebar.slider("Rain in the 4 days before that (mm)", 0, 1000, 50)
d3 = d1 + before2
d7 = d3 + before4

predict, compare, history, about = st.tabs(
    ["🔍 Predict", "🗺️ Compare cities", "📊 History", "ℹ️ About"])

with predict:
    score = risk_score(city, d1, d3, d7)
    name, colour = level(score)
    st.markdown(f'<div class="card" style="background:{colour}">'
                f'{city}: {name} risk</div>', unsafe_allow_html=True)
    st.progress(int(score), text=f"Model risk score: {score:.0f} out of 100")
    a, b, c = st.columns(3)
    a.metric("Today", f"{d1} mm")
    b.metric("3 days", f"{d3} mm")
    c.metric("7 days", f"{d7} mm")
    tips = {"Low": "Normal conditions. Keep drains free of litter.",
            "Medium": "Check weather updates and avoid low-lying roads.",
            "High": "Follow official alerts, move valuables up and avoid flooded roads."}
    st.info(tips[name])
    if city in ["Delhi", "Jabalpur"]:
        st.warning("Very few flood records for this city, so this is less reliable.")

with compare:
    st.write("The same rainfall applied to all six cities:")
    rows = []
    for name_, (lat, lon) in COORDS.items():
        s = risk_score(name_, d1, d3, d7)
        rows.append({"city": name_, "lat": lat, "lon": lon,
                     "score": round(s), "risk": level(s)[0], "color": level(s)[1]})
    table = pd.DataFrame(rows)
    st.map(table, latitude="lat", longitude="lon", color="color", size=30000)
    st.bar_chart(table.set_index("city")["score"])
    st.dataframe(table[["city", "score", "risk"]], hide_index=True)

with history:
    past = data[data["city"] == city]
    st.subheader(f"Recorded flood days in {city}")
    st.bar_chart(past.groupby(past["date"].dt.year)["flood"].sum())
    st.subheader("Average daily rainfall by month (mm)")
    st.line_chart(past.groupby(past["date"].dt.month)["rain_1day"].mean())

with about:
    st.write("**Model:** Random Forest, trained on 2015-2021 and tested on 2022-2023.")
    st.write("**Test result:** caught 31 of 44 flood days, but with many false alarms.")
    st.write("**Data:** Open-Meteo (rainfall), India Flood Inventory (flood records).")
    st.subheader("What the model relies on")
    st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES))
    st.caption("School project, not an official flood warning.")
