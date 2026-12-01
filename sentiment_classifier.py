"""
Movie & Product Review Sentiment Classification (NLP project)
==============================================================

Pipeline:  raw review -> cleaning -> TF-IDF (unigrams + bigrams) -> classifier
           -> evaluation (accuracy, precision, recall, F1, confusion matrix)

Models compared: Logistic Regression, Multinomial Naive Bayes, Linear SVM.

Usage
-----
1. Quick demo with the built-in sample data (no downloads needed):
       python sentiment_classifier.py

2. With a real dataset (IMDB movie reviews, Amazon product reviews, etc.).
   Provide a CSV with two columns: `text` and `label` (label = positive/negative
   or 1/0):
       python sentiment_classifier.py --data reviews.csv

3. Classify your own sentence with the saved best model:
       python sentiment_classifier.py --predict "The movie was a total waste of time"

Requirements: python 3.8+, scikit-learn, pandas, numpy, matplotlib, joblib
"""

import argparse
import random
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
OUT_DIR = Path("outputs")
MODEL_PATH = OUT_DIR / "best_sentiment_model.joblib"

# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------

# Small hand-written phrase bank used to build a sample dataset so the project
# runs out of the box. Replace with a real dataset for meaningful results.
MOVIE_POS = [
    "a brilliant film with stunning performances",
    "the story was gripping from start to finish",
    "I loved the acting and the soundtrack was beautiful",
    "an emotional and unforgettable masterpiece",
    "great direction and a very satisfying ending",
    "hilarious, heartwarming and worth watching twice",
    "the cast was fantastic and the plot kept me hooked",
]
MOVIE_NEG = [
    "a boring film with weak performances",
    "the story was predictable and painfully slow",
    "I hated the acting and the soundtrack was annoying",
    "a complete waste of time and money",
    "terrible direction and a disappointing ending",
    "not funny, not engaging, and far too long",
    "the cast was wooden and the plot made no sense",
]
PROD_POS = [
    "excellent quality and works perfectly",
    "fast delivery and great value for money",
    "I am very happy with this purchase, highly recommend",
    "the battery lasts long and the build feels premium",
    "easy to use and exactly as described",
    "amazing product, it exceeded my expectations",
    "sturdy, reliable and looks great",
]
PROD_NEG = [
    "poor quality and stopped working after a week",
    "slow delivery and not worth the price",
    "I am very disappointed with this purchase, do not buy",
    "the battery drains fast and the build feels cheap",
    "difficult to use and nothing like the description",
    "awful product, it broke on the first day",
    "flimsy, unreliable and looks ugly",
]
OPENERS = ["", "Honestly, ", "Overall, ", "In my opinion, ", "To be fair, ", "Well, "]
CLOSERS = ["", ".", "!", " Would not change a thing.", " That is my review."]


def build_sample_dataset(n_per_class_per_domain=150, seed=SEED):
    """Create a small synthetic labelled dataset of movie + product reviews."""
    rng = random.Random(seed)
    rows = []
    banks = {
        ("movie", 1): MOVIE_POS,
        ("movie", 0): MOVIE_NEG,
        ("product", 1): PROD_POS,
        ("product", 0): PROD_NEG,
    }
    for (domain, label), bank in banks.items():
        for _ in range(n_per_class_per_domain):
            text = rng.choice(OPENERS) + rng.choice(bank) + rng.choice(CLOSERS)
            # Add some noise: occasionally append a mixed-sentiment phrase.
            if rng.random() < 0.25:
                other = banks[(domain, 1 - label)]
                text += ", although " + rng.choice(other).split(",")[0]
            rows.append({"text": text, "label": label, "domain": domain})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def load_data(path=None):
    """Load a CSV with `text` and `label` columns, or build the sample set."""
    if path is None:
        print("[data] No CSV given -> using built-in sample dataset.")
        return build_sample_dataset()
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns.")
    # Accept 'positive'/'negative' strings or 1/0 numbers.
    if df["label"].dtype == object:
        mapping = {"positive": 1, "pos": 1, "negative": 0, "neg": 0}
        df["label"] = df["label"].str.lower().map(mapping)
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    print(f"[data] Loaded {len(df)} rows from {path}")
    return df


# --------------------------------------------------------------------------
# 2. Text preprocessing
# --------------------------------------------------------------------------

NEGATIONS = {"not", "no", "never", "n't", "cannot", "cant", "dont", "didnt", "wont"}


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs/punctuation, and mark negated words.

    Negation handling: the word right after a negation gets a `NOT_` prefix, so
    "not good" becomes "not NOT_good" and the model can learn it differs from
    "good".
    """
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)            # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"n't\b", " not", text)           # don't -> do not
    text = re.sub(r"[^a-z\s]", " ", text)           # keep letters only
    tokens = text.split()
    out, negate = [], False
    for tok in tokens:
        if tok in NEGATIONS:
            negate = True
            out.append(tok)
        elif negate:
            out.append("NOT_" + tok)
            negate = False
        else:
            out.append(tok)
    return " ".join(out)


# --------------------------------------------------------------------------
# 3. Models
# --------------------------------------------------------------------------

def make_pipeline(classifier):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=None,
                    lowercase=False,       # already lowercased in clean_text
                    ngram_range=(1, 2),    # unigrams + bigrams
                    min_df=2,
                    sublinear_tf=True,
                    stop_words=None,       # keep words like "not"
                ),
            ),
            ("clf", classifier),
        ]
    )


def get_models():
    return {
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000)),
        "Naive Bayes": make_pipeline(MultinomialNB()),
        "Linear SVM": make_pipeline(LinearSVC()),
    }


# --------------------------------------------------------------------------
# 4. Training and evaluation
# --------------------------------------------------------------------------

def evaluate_models(X_train, X_test, y_train, y_test):
    results, fitted = [], {}
    for name, pipe in get_models().items():
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append(
            {
                "model": name,
                "cv_f1_mean": cv.mean(),
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "f1": f1_score(y_test, pred),
            }
        )
        fitted[name] = pipe
    res = pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True)
    return res, fitted


def plot_confusion(pipe, X_test, y_test, name):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X_test, y_test, display_labels=["Negative", "Positive"],
        cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout()
    path = OUT_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(results):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(results))
    width = 0.2
    for i, metric in enumerate(["accuracy", "precision", "recall", "f1"]):
        ax.bar(x + i * width, results[metric], width, label=metric)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(results["model"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison (test set)")
    ax.legend(ncol=4, fontsize=8, loc="lower center")
    fig.tight_layout()
    path = OUT_DIR / "model_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def top_features(pipe, n=10):
    """Most positive / negative words for a linear model."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0] if hasattr(clf, "coef_") and clf.coef_.ndim > 1 else (
        clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        if hasattr(clf, "feature_log_prob_") else clf.coef_
    )
    order = np.argsort(coefs)
    return list(names[order[:n]]), list(names[order[-n:]][::-1])


# --------------------------------------------------------------------------
# 5. Prediction helper
# --------------------------------------------------------------------------

def predict_sentiment(text, model_path=MODEL_PATH):
    pipe = joblib.load(model_path)
    cleaned = clean_text(text)
    label = int(pipe.predict([cleaned])[0])
    score = None
    if hasattr(pipe, "predict_proba"):
        score = float(pipe.predict_proba([cleaned])[0][label])
    elif hasattr(pipe, "decision_function"):
        score = float(abs(pipe.decision_function([cleaned])[0]))
    return ("Positive" if label == 1 else "Negative"), score


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Review sentiment classifier")
    parser.add_argument("--data", help="CSV with 'text' and 'label' columns")
    parser.add_argument("--predict", help="Classify a single review with the saved model")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    if args.predict:
        label, score = predict_sentiment(args.predict)
        print(f"Review : {args.predict}\nResult : {label} (score={score})")
        return

    df = load_data(args.data)
    df["clean"] = df["text"].apply(clean_text)
    print(f"[data] Class balance:\n{df['label'].value_counts().to_string()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED
    )

    results, fitted = evaluate_models(X_train, X_test, y_train, y_test)
    print("=== Model comparison ===")
    print(results.round(4).to_string(index=False))

    best_name = results.loc[0, "model"]
    best = fitted[best_name]
    print(f"\nBest model: {best_name}\n")
    print(classification_report(y_test, best.predict(X_test),
                                target_names=["Negative", "Positive"]))

    # Per-domain accuracy (only when the sample dataset has a domain column).
    if "domain" in df.columns:
        test_df = df.loc[X_test.index]
        for dom, grp in test_df.groupby("domain"):
            acc = accuracy_score(grp["label"], best.predict(grp["clean"]))
            print(f"Accuracy on {dom} reviews: {acc:.3f}")

    neg_words, pos_words = top_features(fitted.get("Logistic Regression", best))
    print("\nTop negative features:", neg_words)
    print("Top positive features:", pos_words)

    print("\nSaved:", plot_confusion(best, X_test, y_test, best_name))
    print("Saved:", plot_model_comparison(results))
    results.to_csv(OUT_DIR / "results.csv", index=False)
    joblib.dump(best, MODEL_PATH)
    print("Saved:", MODEL_PATH)

    print("\n=== Try some new reviews ===")
    samples = [
        "An amazing movie, the acting was superb",
        "Worst product ever, it broke after two days",
        "The plot was not good and the ending was boring",
        "Great value for money, I would buy it again",
    ]
    for s in samples:
        label, score = predict_sentiment(s)
        print(f"{label:9s} | {s}")


if __name__ == "__main__":
    main()
