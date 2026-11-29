"""Compare exploratory classifiers and save a validation-selected pipeline."""

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from stock_news.features import (
    EXPLORATORY_SESSION_CHECK_VERSION, FEATURE_COLUMNS, OUTPUT_COLUMNS, SESSION_CHECK_VERSION,
    add_price_features,
)
from stock_news.sentiment import SENTIMENT_COLUMNS, load_splits, read_json, sha256

LABELS = ("Down", "Neutral", "Up")
SPLITS = ("train", "validation", "test")
SEED = 42


def load_dataset(dataset: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    sentiment_manifest = read_json(dataset / "manifest.json")
    if sentiment_manifest.get("status") != "complete":
        raise ValueError("Sentiment dataset manifest must be complete.")
    feature_dir = Path(sentiment_manifest["source_price_features"])
    hashes = sentiment_manifest["input_sha256"]
    if sha256(feature_dir / "manifest.json") != hashes["price_manifest"]:
        raise ValueError("Price feature manifest does not match the sentiment dataset.")
    feature_manifest = read_json(feature_dir / "manifest.json")
    if feature_manifest.get("status") != "complete":
        raise ValueError("Price feature manifest must be complete.")
    if feature_manifest.get("session_check") not in (SESSION_CHECK_VERSION, EXPLORATORY_SESSION_CHECK_VERSION):
        raise ValueError("Price features lack the current session and volume checks; rebuild from a corrected snapshot.")
    for name in SPLITS:
        if sha256(feature_dir / f"{name}.csv") != hashes[f"prices:{name}"]:
            raise ValueError(f"{name}: price features do not match the sentiment dataset.")
    price_splits = load_splits(feature_dir, feature_manifest)
    splits = {}
    for name in SPLITS:
        frame = pd.read_csv(dataset / f"{name}.csv", dtype={"ticker": str, "date": str, "target_date": str})
        if not set(OUTPUT_COLUMNS + SENTIMENT_COLUMNS) <= set(frame.columns):
            raise ValueError(f"{name}: missing required columns.")
        if len(frame) != sentiment_manifest["coverage"][name]["rows"]:
            raise ValueError(f"{name}: row count does not match the sentiment manifest.")
        try:
            pd.testing.assert_frame_equal(
                frame.loc[:, list(OUTPUT_COLUMNS)], price_splits[name].loc[:, list(OUTPUT_COLUMNS)],
                check_exact=False, rtol=1e-12, atol=1e-12,
            )
        except AssertionError as exc:
            raise ValueError(f"{name}: merged price rows do not match their source.") from exc
        if not frame["label"].isin(LABELS).all() or frame["ticker"].isna().any():
            raise ValueError(f"{name}: invalid labels or tickers.")
        for column in FEATURE_COLUMNS + SENTIMENT_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame.loc[:, list(FEATURE_COLUMNS)].to_numpy()).all():
            raise ValueError(f"{name}: price features must be finite.")
        count = frame["headline_count"]
        if count.isna().any() or not np.isfinite(count).all() or (count < 0).any() or (count % 1 != 0).any():
            raise ValueError(f"{name}: invalid headline counts.")
        sentiment = frame.loc[:, list(SENTIMENT_COLUMNS[1:])]
        has_news = count > 0
        if sentiment.loc[~has_news].notna().any().any() or sentiment.loc[has_news].isna().any().any():
            raise ValueError(f"{name}: sentiment and headline counts are inconsistent.")
        values = sentiment.loc[has_news].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: sentiment features must be finite.")
        if ((values[:, :3] < 0) | (values[:, :3] > 1)).any() or not np.allclose(
            values[:, :3].sum(axis=1), 1, atol=1e-5, rtol=0
        ):
            raise ValueError(f"{name}: invalid sentiment probabilities.")
        if not np.allclose(values[:, 3], values[:, 0] - values[:, 1], atol=1e-5, rtol=0) or (
            (values[:, 4] < 0) | (values[:, 4] > 1)
        ).any():
            raise ValueError(f"{name}: invalid sentiment polarity statistics.")
        if int(has_news.sum()) != sentiment_manifest["coverage"][name]["rows_with_headlines"]:
            raise ValueError(f"{name}: headline coverage does not match the sentiment manifest.")
        splits[name] = frame
    return splits, feature_manifest


def partition_tickers(splits: dict[str, pd.DataFrame]) -> tuple[list[str], list[str]]:
    tickers = sorted(splits["train"]["ticker"].unique())
    if len(tickers) < 3:
        raise ValueError("At least three training tickers are required for a company holdout.")
    ranked = sorted(tickers, key=lambda ticker: hashlib.sha256(f"{SEED}:{ticker}".encode()).hexdigest())
    held_out = sorted(ranked[:max(1, len(tickers) // 5)])
    seen = sorted(set(tickers) - set(held_out))
    for name in ("validation", "test"):
        observed = set(splits[name]["ticker"])
        if not observed <= set(tickers):
            raise ValueError(f"{name}: ticker absent from the training period; review the universe.")
        if not observed.intersection(seen) or not observed.intersection(held_out):
            raise ValueError(f"{name}: both seen and held-out companies must have rows.")
    return seen, held_out


def make_model(columns: tuple[str, ...], kind: str = "logistic", engineer: bool = False) -> Pipeline:
    steps = []
    if engineer:
        steps.append(("engineer", FunctionTransformer(add_price_features, validate=False)))
    steps.extend([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    preprocessing = Pipeline(steps)
    if kind == "majority":
        classifier = DummyClassifier(strategy="most_frequent")
    elif kind == "logistic":
        classifier = LogisticRegression(max_iter=1000, random_state=SEED)
    elif kind == "extra_trees":
        classifier = ExtraTreesClassifier(
            n_estimators=150, min_samples_leaf=20, max_features=0.8, n_jobs=1, random_state=SEED,
        )
    elif kind == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=0.05,
            early_stopping=False, random_state=SEED,
        )
    else:
        raise ValueError(f"Unknown classifier: {kind}")
    return Pipeline([
        ("preprocess", ColumnTransformer([("features", preprocessing, list(columns))])),
        ("classifier", classifier),
    ])


def metrics(frame: pd.DataFrame, predictions: np.ndarray) -> dict:
    actual = frame["label"]
    return {
        "rows": len(frame),
        "tickers": int(frame["ticker"].nunique()),
        "rows_with_headlines": int((frame["headline_count"] > 0).sum()),
        "accuracy": float(accuracy_score(actual, predictions)),
        "macro_f1": float(f1_score(actual, predictions, labels=list(LABELS), average="macro", zero_division=0)),
        "classification_report": classification_report(
            actual, predictions, labels=list(LABELS), output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(actual, predictions, labels=list(LABELS)).tolist(),
    }


def evaluate(model: Pipeline, frame: pd.DataFrame, held_out: list[str]) -> dict:
    mask = frame["ticker"].isin(held_out)
    return {
        name: metrics(subset, model.predict(subset)) if not subset.empty else None
        for name, subset in (
            ("overall", frame),
            ("seen_companies", frame.loc[~mask]),
            ("held_out_companies", frame.loc[mask]),
            ("with_headlines", frame.loc[frame["headline_count"] > 0]),
            ("without_headlines", frame.loc[frame["headline_count"] == 0]),
        )
    }


def train(dataset: Path, output: Path) -> Path:
    dataset = dataset.resolve()
    splits, feature_manifest = load_dataset(dataset)
    sentiment_manifest = read_json(dataset / "manifest.json")
    seen, held_out = partition_tickers(splits)
    training = splits["train"].loc[splits["train"]["ticker"].isin(seen)]
    if set(training["label"]) != set(LABELS):
        raise ValueError("Seen-company training data must contain all three movement labels.")
    if not (training["headline_count"] > 0).any():
        raise ValueError("No training headlines for seen companies; cannot fit the combined model.")

    models = {
        "majority": make_model(FEATURE_COLUMNS, kind="majority"),
        "price_logistic": make_model(FEATURE_COLUMNS),
        "combined_logistic": make_model(FEATURE_COLUMNS + SENTIMENT_COLUMNS),
        "price_extra_trees": make_model(FEATURE_COLUMNS, kind="extra_trees", engineer=True),
        "combined_extra_trees": make_model(FEATURE_COLUMNS + SENTIMENT_COLUMNS, kind="extra_trees", engineer=True),
        "price_boosted": make_model(FEATURE_COLUMNS, kind="hist_gradient_boosting", engineer=True),
        "combined_boosted": make_model(
            FEATURE_COLUMNS + SENTIMENT_COLUMNS, kind="hist_gradient_boosting", engineer=True,
        ),
    }
    validation = {}
    for name, model in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(training, training["label"])
        validation[name] = evaluate(model, splits["validation"], held_out)
    scores = {name: result["overall"]["accuracy"] for name, result in validation.items()}
    selected = max(scores, key=scores.get)
    test = {name: evaluate(model, splits["test"], held_out) for name, model in models.items()}

    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    model_path = run / "model.joblib"
    joblib.dump(models[selected], model_path)
    report = {
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sentiment_dataset": str(dataset),
        "sentiment_model": {
            "id": sentiment_manifest["model"],
            "revision": sentiment_manifest["model_revision"],
            "license": sentiment_manifest["model_license"],
            "limitations": sentiment_manifest.get("limitations", []),
        },
        "input_sha256": {
            "manifest.json": sha256(dataset / "manifest.json"),
            **{f"{name}.csv": sha256(dataset / f"{name}.csv") for name in SPLITS},
        },
        "split_boundaries": {
            key: feature_manifest["splits"][key] for key in ("validation_start", "test_start")
        },
        "seed": SEED,
        "seen_tickers": seen,
        "held_out_tickers": held_out,
        "training_rows": len(training),
        "training_rows_with_headlines": int((training["headline_count"] > 0).sum()),
        "labels": list(LABELS),
        "selection_rule": "highest overall validation accuracy; ties use candidate order",
        "selection_scores": scores,
        "selected_model": selected,
        "selected_features": list(FEATURE_COLUMNS + SENTIMENT_COLUMNS if selected.startswith("combined_") else FEATURE_COLUMNS),
        "validation": validation,
        "test": test,
        "model_sha256": sha256(model_path),
        "versions": {
            "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "joblib": joblib.__version__,
        },
        "limitations": [
            "Exploratory only: historical news availability and point-in-time prices are unverified.",
            "The test split has already been inspected in prior experiments and is no longer an untouched holdout.",
            "Sparse and changing news coverage makes sentiment-model comparison unreliable.",
            "News missingness may reflect the retrieval date rather than historical absence of news.",
            "Fixed current constituents introduce historical selection and survivorship bias.",
            "The complete calendar and corporate actions remain unverified.",
        ] + feature_manifest.get("limitations", []),
    }
    with (run / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Completed merged sentiment dataset.")
    parser.add_argument("--output", type=Path, default=Path("data") / "models")
    args = parser.parse_args()
    try:
        run = train(args.dataset, args.output)
    except (OSError, ValueError, KeyError, ConvergenceWarning) as exc:
        print(f"Training failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    report = read_json(run / "report.json")
    print(f"Model: {run}")
    print(f"Selected: {report['selected_model']}; validation scores: {report['selection_scores']}")
    print(f"Seen-company training rows with headlines: {report['training_rows_with_headlines']} / {report['training_rows']}")
    print("WARNING: exploratory results only; news coverage and point-in-time validity are unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
