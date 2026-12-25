import sys
from pathlib import Path

import joblib
import pytest
from sklearn.metrics import fbeta_score
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from donors import FEATURES, MODEL_PATH, load_people, split  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return split(*load_people())


def test_data_is_complete():
    features, target = load_people()
    assert len(features) == 45222
    assert not features.isna().any().any()
    assert round(target.mean(), 3) == 0.248


def test_race_and_sex_are_not_used():
    assert not {"race", "sex"} & set(FEATURES)


def test_saved_model_beats_contacting_everyone(data):
    _, X_test, _, y_test = data
    model = joblib.load(MODEL_PATH)
    everyone = fbeta_score(y_test, [True] * len(y_test), beta=0.5)
    assert fbeta_score(y_test, model.predict(X_test), beta=0.5) > 0.7 > 2 * everyone


def test_dashboard_plans_a_campaign():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception
    few = int(app.metric[0].value.rstrip("%"))
    app.slider[0].set_value(5000).run()
    assert not app.exception
    many = int(app.metric[0].value.rstrip("%"))
    assert few > many > int(app.metric[1].value.rstrip("%"))
