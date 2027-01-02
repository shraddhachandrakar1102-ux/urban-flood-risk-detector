import pandas as pd
import plotly.graph_objects as go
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
.topbar {display: flex; align-items: center; gap: 12px; padding: 14px 22px;
         background: #0f2f3d; border-radius: 14px; color: white;
         font-weight: 800; letter-spacing: 1px; margin-bottom: 16px;}
.hero {padding: 38px; border-radius: 22px; color: white;
       background: linear-gradient(120deg, #0f2f3d, #14586a, #168a8a);
       box-shadow: 0 10px 30px rgba(0,0,0,0.25);}
.hero small {color: #99f6e4; letter-spacing: 3px; font-weight: 700;}
.hero h1 {color: white; font-size: 2.6rem; padding: 12px 0;}
.pill {display: inline-block; padding: 7px 14px; margin: 4px 6px 0 0;
       border: 1px solid rgba(255,255,255,0.3); border-radius: 30px; font-size: 14px;}
.stats {display: flex; flex-wrap: wrap; gap: 14px; margin: 18px 0;}
.stat {flex: 1; min-width: 150px; padding: 18px; border-radius: 16px;
       background: #ccfbf1; color: #0f2f3d; box-shadow: 0 6px 18px rgba(0,0,0,0.2);}
.stat b {display: block; font-size: 30px;}
.card {padding: 22px; border-radius: 16px; text-align: center; color: white;
       font-size: 28px; font-weight: bold;}
button[data-baseweb="tab"] {padding: 6px 16px; border-radius: 20px;}
</style>
<div class="topbar">🌊 AQUASHIELD AI</div>
<div class="hero"><small>AQUA SHIELD</small>
<h1>Urban Flood Risk Detector</h1>
<p>A machine learning prototype that screens six Indian cities for flood risk
using rainfall, soil moisture, season and city features.</p>
<span class="pill">📍 Six Indian cities</span><span class="pill">🤖 Random Forest</span>
<span class="pill">📊 Historical data</span><span class="pill">🎓 Educational prototype</span></div>
<div class="stats">
<div class="stat">🏙️<b>6</b>Cities</div>
<div class="stat">🧩<b>8</b>Model inputs</div>
<div class="stat">📅<b>9</b>Years of data</div>
<div class="stat">🌊<b>244</b>Flood days recorded</div></div>
""", unsafe_allow_html=True)

FEATURES = ["rain_1day", "rain_3day", "rain_7day", "elevation", "density",
            "peak_hour_rain", "soil_moisture", "month"]
COORDS = {"Mumbai": (19.076, 72.877), "Delhi": (28.614, 77.209),
          "Chennai": (13.083, 80.270), "Pune": (18.520, 73.857),
          "Bengaluru": (12.972, 77.595), "Jabalpur": (23.181, 79.987)}


@st.cache_resource
def load():
    data = pd.read_csv("flood_v2.csv", parse_dates=["date"])
    train = data[data["date"].dt.year <= 2021]
    model = RandomForestClassifier(n_estimators=200, max_depth=5,
                                   min_samples_leaf=20,
                                   class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["flood"])
    return data, model


data, model = load()
info = data.groupby("city")[["elevation", "density"]].first()


def risk_score(city, d1, d3, d7):
    row = pd.DataFrame([[d1, d3, d7, *info.loc[city], peak, soil, month]],
                       columns=FEATURES)
    return model.predict_proba(row)[0, 1] * 100


LEVELS = [(10, "Very low", "#22c55e"), (25, "Low", "#a3e635"),
          (40, "Moderate", "#facc15"), (55, "High", "#f97316"),
          (70, "Very high", "#ef4444"), (101, "Extreme", "#991b1b")]


def level(score):
    for limit, name, colour in LEVELS:
        if score < limit:
            return name, colour


st.sidebar.header("🌦️ Set the rainfall")
city = st.sidebar.selectbox("City", list(COORDS))
d1 = st.sidebar.slider("Rain today (mm)", 0, 500, 20)
before2 = st.sidebar.slider("Rain in the 2 days before (mm)", 0, 800, 30)
before4 = st.sidebar.slider("Rain in the 4 days before that (mm)", 0, 1000, 50)
peak = st.sidebar.slider("Heaviest one-hour rain today (mm)", 0, 150, 5)
soil = st.sidebar.slider("Soil moisture (0.05 dry, 0.50 soaked)", 0.05, 0.50, 0.30)
month = st.sidebar.slider("Month (1 = January)", 1, 12, 7)
if peak > d1:
    st.sidebar.warning("One hour cannot exceed today's total, so today's total is used.")
    peak = d1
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
    calm = "Normal conditions. Keep drains free of litter."
    care = "Check weather updates and avoid low-lying roads."
    danger = "Follow official alerts, move valuables up and avoid flooded roads."
    tips = {"Very low": calm, "Low": calm, "Moderate": care,
            "High": care, "Very high": danger, "Extreme": danger}
    st.info(tips[name])
    if score >= 70:
        st.error("🚨 WARNING: act now and follow official alerts.")
    elif score >= 40:
        st.warning("👀 WATCH: stay alert. Many watches do not end in a flood.")
    else:
        st.success("No alert.")

    st.subheader("📱 Demo alert message")
    if score < 40:
        st.write("Raise the rainfall sliders to reach Watch or Warning level.")
    elif st.button("Send demo alert"):
        kind = "WARNING" if score >= 70 else "WATCH"
        message = (f"[DEMO ONLY] Flood {kind} for {city}. "
                   f"Rain today: {d1} mm. {tips[name]}")
        st.toast(message, icon="🚨")
        st.session_state.setdefault("alerts", []).insert(0, message)
    if st.session_state.get("alerts"):
        st.caption("Demo messages in this session (nothing is really sent):")
        for m in st.session_state["alerts"][:5]:
            st.info("💬 " + m)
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
    fig = go.Figure()
    hover = table["city"] + ": " + table["risk"] + " (" + table["score"].astype(str) + ")"
    states = {"Rajasthan": (26.6, 73.8), "Gujarat": (22.7, 71.6),
              "Madhya Pradesh": (24.2, 77.8), "Maharashtra": (20.2, 76.2),
              "Uttar Pradesh": (27.1, 80.6), "Bihar": (25.8, 85.6),
              "West Bengal": (23.4, 87.9), "Odisha": (20.5, 84.4),
              "Telangana": (17.9, 79.2), "Andhra Pradesh": (15.4, 78.8),
              "Karnataka": (14.9, 75.8), "Tamil Nadu": (11.0, 78.4),
              "Kerala": (10.0, 76.6), "Punjab": (30.9, 75.4), "Assam": (26.3, 92.8)}
    fig.add_trace(go.Scattermapbox(
        lat=[p[0] for p in states.values()], lon=[p[1] for p in states.values()],
        mode="text", text=list(states), hoverinfo="skip",
        textfont=dict(size=11, color="white")))
    for size, opacity in [(46, 0.3), (28, 0.5), (12, 1.0)]:  # glow effect
        fig.add_trace(go.Scattermapbox(
            lat=table["lat"], lon=table["lon"], mode="markers",
            marker=dict(size=size, color=table["color"], opacity=opacity),
            text=hover, hoverinfo="text"))
    positions = {"Mumbai": "middle left", "Delhi": "top center",
                 "Chennai": "middle right", "Pune": "middle right",
                 "Bengaluru": "middle left", "Jabalpur": "top center"}
    for r in table.itertuples():  # one label position per layer
        fig.add_trace(go.Scattermapbox(
            lat=[r.lat], lon=[r.lon], mode="text", hoverinfo="skip",
            text=[f"{r.city} {r.score}"], textposition=positions[r.city],
            textfont=dict(size=14, color="yellow")))
    tiles = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
             "World_Imagery/MapServer/tile/{z}/{y}/{x}")
    fig.update_layout(
        mapbox=dict(style="carto-darkmatter", center=dict(lat=21, lon=79), zoom=3.8,
                    layers=[dict(below="traces", sourcetype="raster", source=[tiles],
                                 sourceattribution="Imagery: Esri")]),
        height=600, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(" ".join(
        f'<span style="background:{c};color:black;padding:4px 10px;'
        f'border-radius:8px;display:inline-block;margin:3px">{n}</span>'
        for _, n, c in LEVELS), unsafe_allow_html=True)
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
    st.write("**Test result, 44 flood days:** Watch (40+) caught 32 with 622 false alarms. "
             "Warning (70+) caught 20 with 187 false alarms.")
    st.write("**Data:** Open-Meteo (rainfall), India Flood Inventory (flood records).")
    st.subheader("What the model relies on")
    st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES))
    st.caption("School project, not an official flood warning.")
