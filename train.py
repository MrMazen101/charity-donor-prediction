"""Compare three models, tune AdaBoost, and save it: python train.py"""
import json
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, fbeta_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV

from donors import FEATURES, MODEL_PATH, ROOT, build_pipeline, candidate_models, load_people, split

# F0.5 counts precision more than recall: every letter to a non-donor costs money.
BETA = 0.5
GRID = {"classifier__n_estimators": [100, 300, 500], "classifier__learning_rate": [0.5, 1.0, 1.5]}


def score(target, predicted):
    return {
        "accuracy": round(accuracy_score(target, predicted), 4),
        "f0.5": round(fbeta_score(target, predicted, beta=BETA), 4),
        "precision": round(precision_score(target, predicted), 4),
        "recall": round(recall_score(target, predicted), 4),
    }


def plot_comparison(results, path):
    names = list(results)[::-1]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    colors = ["#94a3b8" if name == "Contact everyone" else "#2563eb" for name in names]
    bars = axis.barh(names, [results[name]["f0.5"] for name in names], color=colors)
    axis.bar_label(bars, fmt="%.3f", padding=4)
    axis.set(xlabel="F0.5 on the test set", xlim=(0, 0.9))
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_importance(importance, path):
    order = importance.importances_mean.argsort()
    figure, axis = plt.subplots(figsize=(8, 4.2))
    axis.barh([FEATURES[i] for i in order], importance.importances_mean[order], color="#2563eb")
    axis.set_xlabel("Drop in F0.5 when the feature is shuffled")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    X_train, X_test, y_train, y_test = split(*load_people())
    results = {"Contact everyone": score(y_test, [True] * len(y_test))}

    for name, classifier in candidate_models().items():
        start = perf_counter()
        model = build_pipeline(classifier).fit(X_train, y_train)
        results[name] = score(y_test, model.predict(X_test))
        print(f"{name}: {results[name]} ({perf_counter() - start:.0f} s)", flush=True)

    search = GridSearchCV(
        build_pipeline(AdaBoostClassifier(random_state=42)), GRID,
        scoring=make_scorer(fbeta_score, beta=BETA), cv=3, n_jobs=-1,
    ).fit(X_train, y_train)
    results["AdaBoost, tuned"] = score(y_test, search.predict(X_test))
    print(f"AdaBoost, tuned: {results['AdaBoost, tuned']} {search.best_params_}", flush=True)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_comparison(results, docs / "model_comparison.png")

    sample = X_test.sample(3000, random_state=0)
    importance = permutation_importance(
        search.best_estimator_, sample, y_test[sample.index],
        scoring=make_scorer(fbeta_score, beta=BETA), n_repeats=5, random_state=0,
    )
    plot_importance(importance, docs / "feature_importance.png")
    print(f"Saved the model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
