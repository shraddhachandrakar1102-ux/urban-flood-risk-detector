import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

FEATURES = ["rain_1day", "rain_3day", "rain_7day",
            "elevation", "built_up", "density"]


@st.cache_resource
def load():
    data = pd.read_csv("flood.csv", parse_dates=["date"])
    train = data[data["date"].dt.year <= 2021]  # same model you tested
    model = RandomForestClassifier(n_estimators=200, max_depth=5,
                                   min_samples_leaf=20,
                                   class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["flood"])
    return data, model


data, model = load()

st.title("AI Urban Flood Risk Detector")
st.write("Enter recent rainfall to estimate the flood risk for a city.")

city = st.selectbox("City", sorted(data["city"].unique()))
day1 = st.number_input("Rain today (mm)", 0.0, 1000.0, 20.0)
day3 = st.number_input("Total rain, last 3 days including today (mm)", 0.0, 2000.0, 50.0)
day7 = st.number_input("Total rain, last 7 days including today (mm)", 0.0, 3000.0, 100.0)

if st.button("Check risk"):
    if not day1 <= day3 <= day7:
        st.error("The 3-day total cannot be less than today's rain, "
                 "and the 7-day total cannot be less than the 3-day total.")
    else:
        info = data[data["city"] == city].iloc[0]
        row = pd.DataFrame([[day1, day3, day7, info["elevation"],
                             info["built_up"], info["density"]]],
                           columns=FEATURES)
        score = model.predict_proba(row)[0, 1]

        if score >= 0.7:
            st.error("High risk: avoid low-lying roads and follow official alerts.")
        elif score >= 0.4:
            st.warning("Medium risk: stay alert and check weather updates.")
        else:
            st.success("Low risk.")
        st.write(f"Model risk score: {score * 100:.0f} out of 100")

        if city in ["Delhi", "Jabalpur"]:
            st.info("This city has very few flood records, so the result is less reliable.")

st.subheader("What the model relies on")
st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES))
st.caption("School project, not an official flood warning.")
