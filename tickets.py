
import sys
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# 1. Clean ticket text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = " ".join(text.split())
    return text


# 2. Build the NLP model
def build_text_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2)
            )
        ),
        (
            "nb",
            MultinomialNB(alpha=0.1)
        )
    ])


# 3. Train and evaluate the model
def train_and_evaluate(df):
    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = build_text_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"),
            3
        )
    }

    return model, metrics, X_test, y_test


# 4. Get top words for a category
def top_words(model, category, n=5):
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    feature_names = tfidf.get_feature_names_out()

    class_index = list(nb.classes_).index(category)
    log_probabilities = nb.feature_log_prob_[class_index]

    ranked_words = sorted(
        zip(feature_names, log_probabilities),
        key=lambda item: (-item[1], item[0])
    )

    return [word for word, score in ranked_words[:n]]


# 5. Predict a new support ticket
def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()
    probability = probabilities[best_index]

    category = model.classes_[best_index]

    if probability < min_confidence:
        category = "needs_human"

    return category, round(float(probability), 2)


# 6. Main command-line function
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    data_path = Path("data/tickets.csv")

    if not data_path.exists():
        print("Error: data/tickets.csv not found.", file=sys.stderr)
        return 1

    df = pd.read_csv(data_path)

    df = df.dropna(subset=["text", "category"]).copy()
    df["category"] = df["category"].str.strip().str.lower()

    df = df[df["category"].isin(CATEGORIES)]

    if df.empty:
        print("Error: No valid ticket data found.", file=sys.stderr)
        return 1

    model = build_text_model()
    model.fit(df["text"], df["category"])

    ticket_text = " ".join(argv)

    category, probability = predict_ticket(model, ticket_text)

    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) - send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
