import argparse
import os
import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")

# Small synthetic seed examples only so the app can be run immediately.
# Replace with a labelled dataset for any meaningful experiment.
SEED = [
    ("The city council published its meeting agenda and approved the annual road repair budget.", "REAL"),
    ("The health department released its monthly report with vaccination and clinic statistics.", "REAL"),
    ("The university announced examination dates on its official website on Monday.", "REAL"),
    ("The central bank issued a public notice explaining the updated lending rules.", "REAL"),
    ("Local officials said the bridge will remain closed while engineers complete a safety inspection.", "REAL"),
    ("The weather office forecast heavy rain for coastal districts and advised residents to follow alerts.", "REAL"),
    ("The election commission published polling dates and voter information in an official statement.", "REAL"),
    ("The company filing reported quarterly revenue and operating expenses for the period.", "REAL"),
    ("Police said the investigation is ongoing and asked witnesses to contact the local station.", "REAL"),
    ("The hospital opened a new outpatient unit according to a statement from its administration.", "REAL"),
    ("SHOCKING secret cure hidden by every doctor will make you immortal overnight share now", "FAKE"),
    ("Breaking miracle drink instantly removes all disease and scientists do not want you to know", "FAKE"),
    ("Government secretly confirms that the moon is made of cheese according to anonymous posts", "FAKE"),
    ("Forward this message to everyone or your bank account will be deleted tonight", "FAKE"),
    ("A celebrity has reportedly discovered a magic coin that prints unlimited money at home", "FAKE"),
    ("This unbelievable trick guarantees lottery winnings every single time with no evidence needed", "FAKE"),
    ("Secret insiders claim all schools are closing forever tomorrow but no official source is named", "FAKE"),
    ("Scientists allegedly prove people can live without water for months in a viral post", "FAKE"),
    ("A viral post claims a hidden button on your phone gives free cash instantly", "FAKE"),
    ("Unverified message says every food item is poisoned and urges people to panic immediately", "FAKE"),
]

def normalize_label(value):
    s = str(value).strip().lower()
    if s in {"fake", "false", "1", "f", "unreliable"}:
        return "FAKE"
    if s in {"real", "true", "0", "r", "reliable"}:
        return "REAL"
    raise ValueError(f"Unrecognized label {value!r}. Edit normalize_label() for your dataset.")

def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2),
            max_features=50000, sublinear_tf=True
        )),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Optional CSV with text and label columns")
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("CSV must contain 'text' and 'label' columns.")
        df = df[["text", "label"]].dropna()
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].map(normalize_label)
        if df["label"].nunique() < 2 or df["label"].value_counts().min() < 2:
            raise ValueError("Need at least two examples for each class.")
    else:
        df = pd.DataFrame(SEED, columns=["text", "label"])
        print("NOTICE: using tiny synthetic seed data. This is for app smoke-testing only, not valid performance claims.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )
    model = build_pipeline()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\nHeld-out evaluation (interpret only in light of dataset quality and size):")
    print(f"Accuracy:  {accuracy_score(y_test, pred):.3f}")
    print(f"Precision: {precision_score(y_test, pred, pos_label='FAKE', zero_division=0):.3f} (FAKE class)")
    print(f"Recall:    {recall_score(y_test, pred, pos_label='FAKE', zero_division=0):.3f} (FAKE class)")
    print(f"F1:        {f1_score(y_test, pred, pos_label='FAKE', zero_division=0):.3f} (FAKE class)")
    print("Confusion matrix (labels REAL, FAKE):")
    print(confusion_matrix(y_test, pred, labels=["REAL", "FAKE"]))
    print("\nClassification report:")
    print(classification_report(y_test, pred, zero_division=0))
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
