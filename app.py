import joblib
import pandas as pd
import streamlit as st

from donors import CATEGORICAL, MODEL_PATH, NUMERIC, SKEWED, load_people, split

LABELS = {
    "age": "Age", "education-num": "Years of education", "hours-per-week": "Hours worked per week",
    "capital-gain": "Capital gain ($)", "capital-loss": "Capital loss ($)", "workclass": "Employer type",
    "education_level": "Education level", "marital-status": "Marital status", "occupation": "Occupation",
    "relationship": "Role in the household", "native-country": "Country of birth",
}

st.set_page_config(page_title="Charity Donor Prediction", page_icon="💌", layout="wide")


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def ranked_people():
    """People the model has not seen, with the most likely donors first."""
    _, people, _, donor = split(*load_people())
    ranking = people.assign(donor=donor, score=get_model().decision_function(people))
    return ranking.sort_values("score", ascending=False, ignore_index=True)


st.title("💌 Charity Donor Prediction")
st.write("People who earn over $50,000 are the most likely donors. The model picks who to write to first.")

campaign, person = st.tabs(["Plan a campaign", "Check one person"])

with campaign:
    ranking = ranked_people()
    letters = st.slider("Letters to send", 100, len(ranking), 1000, 100)
    chosen = ranking.head(letters)
    reached, total = int(chosen["donor"].sum()), int(ranking["donor"].sum())
    cells = st.columns(3)
    cells[0].metric("Letters that reach a likely donor", f"{reached / letters:.0%}")
    cells[1].metric("Same number sent at random", f"{ranking['donor'].mean():.0%}")
    cells[2].metric("Likely donors reached", f"{reached:,} of {total:,}")
    curve = pd.DataFrame({
        "letters": range(1, len(ranking) + 1),
        "Chosen by the model": ranking["donor"].cumsum(),
        "Chosen at random": [n * ranking["donor"].mean() for n in range(1, len(ranking) + 1)],
    }).iloc[::50]
    st.line_chart(curve, x="letters", y=["Chosen by the model", "Chosen at random"],
                  x_label="Letters sent", y_label="Likely donors reached", color=["#2563eb", "#94a3b8"])
    st.caption(f"Tested on {len(ranking):,} people the model did not train on.")

with person:
    people, _ = load_people()
    left, right = st.columns(2)
    values = {}
    for name in NUMERIC + SKEWED:
        column = people[name]
        values[name] = left.number_input(LABELS[name], int(column.min()), int(column.max()), int(column.median()))
    for name in CATEGORICAL:
        options = people[name].value_counts().index.tolist()
        values[name] = right.selectbox(LABELS[name], options)
    likely = bool(get_model().predict(pd.DataFrame([values]))[0])
    (st.success if likely else st.info)("Likely donor: send a letter" if likely else "Unlikely donor: do not send a letter")
