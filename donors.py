"""Census data and models for finding people who are likely to donate."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "census.csv"
MODEL_PATH = ROOT / "models" / "donor_model.joblib"

SKEWED = ["capital-gain", "capital-loss"]
NUMERIC = ["age", "education-num", "hours-per-week"]
CATEGORICAL = [
    "workclass", "education_level", "marital-status", "occupation", "relationship", "native-country",
]
FEATURES = SKEWED + NUMERIC + CATEGORICAL
# The data also has "race" and "sex". A charity should not use them to choose who to contact.


def load_people():
    """Return the features and the target: True for people who earn more than $50,000."""
    people = pd.read_csv(DATA_PATH, skipinitialspace=True)
    return people[FEATURES], people["income"] == ">50K"


def split(features, target):
    return train_test_split(features, target, test_size=0.2, random_state=0, stratify=target)


def build_pipeline(classifier):
    """Fit the preprocessing on training data only, so nothing leaks from the test set."""
    preprocess = ColumnTransformer([
        ("skewed", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), MinMaxScaler()), SKEWED),
        ("numeric", MinMaxScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def candidate_models():
    return {
        "Random forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Support vector machine": SVC(random_state=42),
    }
