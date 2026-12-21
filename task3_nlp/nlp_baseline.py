import re
import random
import time
import gzip
import shutil
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

random.seed(42)

base_dir = Path(__file__).resolve().parents[1]

data_dir = base_dir / "data"
models_dir = base_dir / "models"
outputs_dir = base_dir / "outputs"

for folder in [data_dir, models_dir, outputs_dir]:
    folder.mkdir(exist_ok=True)

templates = {
    "Billing": [
        "I was charged twice for my subscription",
        "I need a refund for my payment",
        "My invoice shows an incorrect amount",
        "My credit card payment failed",
        "I want to cancel my paid subscription",
        "There is an unexpected charge on my bill",
        "Please update my payment method",
        "My discount was not applied",
        "I have not received my refund",
        "The monthly fee is incorrect"
    ],
    "Technical": [
        "The application keeps crashing",
        "The website is not loading",
        "I am getting a server error",
        "The software update failed",
        "The application is running slowly",
        "My files are not uploading",
        "The network connection is unstable",
        "The screen freezes when I open the app",
        "The download is not working",
        "I found a bug in the application"
    ],
    "Account": [
        "I forgot my account password",
        "I cannot log into my account",
        "Please change my registered email",
        "My account has been locked",
        "I want to delete my profile",
        "I cannot verify my email address",
        "Please reset my password",
        "I need to update my username",
        "My account verification failed",
        "I want to change my profile details"
    ]
}

prefixes = [
    "",
    "Hello, ",
    "Please help, ",
    "I need assistance because ",
    "Dear support team, "
]

suffixes = [
    "",
    " Please resolve this.",
    " This happened today.",
    " I need your help.",
    " Kindly check this issue."
]

records = []

for label, sentences in templates.items():

    combinations = [
        prefix + sentence + suffix
        for sentence in sentences
        for prefix in prefixes
        for suffix in suffixes
    ]

    selected = random.sample(combinations, 150)

    for text in selected:
        records.append({
            "text": text,
            "label": label
        })

df = pd.DataFrame(records)

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z0-9\s]", "", text)

    return " ".join(text.split())


df["clean_text"] = df["text"].apply(clean_text)

df.to_csv(
    data_dir / "customer_tickets.csv",
    index=False
)

print("Dataset shape:", df.shape)

print("\nClass Distribution:")
print(df["label"].value_counts())

print("\nCleaned Text:")
print(df[["text", "clean_text"]].head())

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_df.to_csv(
    data_dir / "train_tickets.csv",
    index=False
)

test_df.to_csv(
    data_dir / "test_tickets.csv",
    index=False
)

X_train = train_df["clean_text"]
X_test = test_df["clean_text"]

y_train = train_df["label"]
y_test = test_df["label"]

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

start = time.perf_counter()

pipeline.fit(X_train, y_train)

training_time = time.perf_counter() - start

start = time.perf_counter()

predictions = pipeline.predict(X_test)

inference_time = time.perf_counter() - start

tfidf_accuracy = accuracy_score(
    y_test, predictions
)

tfidf_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nTF-IDF Baseline")

print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1:", round(tfidf_f1, 4))
print("Training Time:", training_time)
print("Inference Time:", inference_time)

labels = pipeline.named_steps["classifier"].classes_

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(cmap="Blues")

plt.title("TF-IDF Confusion Matrix")
plt.tight_layout()

plt.savefig(
    outputs_dir / "task3_confusion_matrix.png"
)

plt.close()

vectorizer = pipeline.named_steps["tfidf"]
classifier = pipeline.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

print("\nTop 10 Important Words:")

for i, label in enumerate(classifier.classes_):

    indices = np.argsort(
        classifier.coef_[i]
    )[-10:][::-1]

    print(label, ":", feature_names[indices])

joblib.dump(
    pipeline,
    models_dir / "task3_tfidf_model.pkl"
)

baseline = pd.DataFrame([{
    "Model": "TF-IDF + Logistic Regression",
    "Accuracy": tfidf_accuracy,
    "Macro F1": tfidf_f1,
    "Training Time": training_time,
    "Inference Time": inference_time
}])

baseline.to_csv(
    outputs_dir / "task3_baseline_metrics.csv",
    index=False
)

glove_file = data_dir / "glove50.txt"
gzip_file = data_dir / "glove50.gz"

url = (
    "https://github.com/RaRe-Technologies/"
    "gensim-data/releases/download/"
    "glove-wiki-gigaword-50/"
    "glove-wiki-gigaword-50.gz"
)

if not glove_file.exists():

    print("\nDownloading GloVe embeddings...")

    with requests.get(
        url,
        stream=True,
        timeout=120
    ) as response:

        response.raise_for_status()

        with open(gzip_file, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):
                file.write(chunk)

    print("Extracting GloVe file...")

    with gzip.open(gzip_file, "rb") as source:

        with open(glove_file, "wb") as target:

            shutil.copyfileobj(source, target)

    gzip_file.unlink()

print("\nLoading GloVe vectors...")

embeddings = {}

with open(
    glove_file,
    encoding="utf-8"
) as file:

    for line in file:

        parts = line.strip().split()

        if len(parts) != 51:
            continue

        word = parts[0]

        vector = np.array(
            parts[1:],
            dtype=np.float32
        )

        embeddings[word] = vector

print("Vocabulary size:", len(embeddings))

words = list(embeddings.keys())

matrix = np.array(
    list(embeddings.values()),
    dtype=np.float32
)

norms = np.linalg.norm(
    matrix,
    axis=1,
    keepdims=True
)

normalized_matrix = matrix / np.maximum(
    norms, 1e-10
)


def nearest_words(vector, excluded, topn=5):

    vector = vector / max(
        np.linalg.norm(vector),
        1e-10
    )

    scores = normalized_matrix @ vector

    indices = np.argsort(scores)[::-1]

    results = []

    for index in indices:

        word = words[index]

        if word not in excluded:

            results.append(
                (word, float(scores[index]))
            )

        if len(results) == topn:
            break

    return results


for word in ["computer", "money"]:

    print(f"\nNearest words to '{word}':")

    results = nearest_words(
        embeddings[word],
        excluded={word}
    )

    for similar_word, score in results:

        print(similar_word, round(score, 4))

analogy_vector = (
    embeddings["king"]
    - embeddings["man"]
    + embeddings["woman"]
)

print("\nKing - Man + Woman:")

analogy_results = nearest_words(
    analogy_vector,
    excluded={"king", "man", "woman"}
)

for word, score in analogy_results:

    print(word, round(score, 4))


def sentence_vector(text):

    vectors = [
        embeddings[word]
        for word in text.split()
        if word in embeddings
    ]

    if vectors:

        return np.mean(vectors, axis=0)

    return np.zeros(50, dtype=np.float32)


X_train_glove = np.array([
    sentence_vector(text)
    for text in X_train
])

X_test_glove = np.array([
    sentence_vector(text)
    for text in X_test
])

glove_classifier = LogisticRegression(
    max_iter=1000
)

glove_classifier.fit(
    X_train_glove,
    y_train
)

glove_predictions = glove_classifier.predict(
    X_test_glove
)

glove_accuracy = accuracy_score(
    y_test,
    glove_predictions
)

glove_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro"
)

results = pd.DataFrame({
    "Model": ["TF-IDF", "GloVe"],
    "Accuracy": [
        tfidf_accuracy,
        glove_accuracy
    ],
    "Macro F1": [
        tfidf_f1,
        glove_f1
    ]
})

print("\nFinal Model Comparison:")

print(results.to_string(index=False))

results.to_csv(
    outputs_dir / "task3_comparison.csv",
    index=False
)

results.set_index("Model")[
    ["Accuracy", "Macro F1"]
].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("TF-IDF vs GloVe")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    outputs_dir / "task3_model_comparison.png"
)

plt.close()

print("\nTask 3 completed successfully.")
