import time
import torch
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

base_dir = Path(__file__).resolve().parents[1]

data_dir = base_dir / "data"
models_dir = base_dir / "models"
outputs_dir = base_dir / "outputs"

models_dir.mkdir(exist_ok=True)
outputs_dir.mkdir(exist_ok=True)

torch.manual_seed(42)

train_df = pd.read_csv(data_dir / "train_tickets.csv")
test_df = pd.read_csv(data_dir / "test_tickets.csv")

train_df = pd.concat([
    group.sample(n=50, random_state=42)
    for _, group in train_df.groupby("label")
]).sample(frac=1, random_state=42).reset_index(drop=True)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))

labels = sorted(train_df["label"].unique())

label2id = {
    label: i for i, label in enumerate(labels)
}

id2label = {
    i: label for label, i in label2id.items()
}

print("Label mapping:", label2id)

baseline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

start = time.perf_counter()

baseline.fit(
    train_df["clean_text"],
    train_df["label"]
)

baseline_training_time = time.perf_counter() - start

start = time.perf_counter()

baseline_predictions = baseline.predict(
    test_df["clean_text"]
)

baseline_inference_time = time.perf_counter() - start

baseline_accuracy = accuracy_score(
    test_df["label"],
    baseline_predictions
)

baseline_f1 = f1_score(
    test_df["label"],
    baseline_predictions,
    average="macro"
)

joblib.dump(
    baseline,
    models_dir / "task4_tfidf_model.pkl"
)

train_data = pd.DataFrame({
    "text": train_df["clean_text"],
    "labels": train_df["label"].map(label2id)
})

test_data = pd.DataFrame({
    "text": test_df["clean_text"],
    "labels": test_df["label"].map(label2id)
})

train_dataset = Dataset.from_pandas(
    train_data,
    preserve_index=False
)

test_dataset = Dataset.from_pandas(
    test_data,
    preserve_index=False
)

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)


def tokenize(batch):

    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=64
    )


train_dataset = train_dataset.map(
    tokenize,
    batched=True
)

test_dataset = test_dataset.map(
    tokenize,
    batched=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    label2id=label2id,
    id2label=id2label
)


def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }


training_args = TrainingArguments(
    output_dir=str(models_dir / "checkpoints"),
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=5,
    save_strategy="no",
    eval_strategy="no",
    use_cpu=True,
    report_to="none",
    seed=42
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    compute_metrics=compute_metrics
)

print("\nStarting DistilBERT training...")

start = time.perf_counter()

trainer.train()

training_time = time.perf_counter() - start

print("\nEvaluating DistilBERT...")

start = time.perf_counter()

prediction_output = trainer.predict(test_dataset)

inference_time = time.perf_counter() - start

predictions = np.argmax(
    prediction_output.predictions,
    axis=-1
)

actual_labels = test_data["labels"].to_numpy()

accuracy = accuracy_score(
    actual_labels,
    predictions
)

macro_f1 = f1_score(
    actual_labels,
    predictions,
    average="macro"
)

print("\nDistilBERT Results")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Training Time:", round(training_time, 4))
print("Inference Time:", round(inference_time, 4))

save_path = models_dir / "distilbert_ticket_model"

trainer.save_model(str(save_path))

tokenizer.save_pretrained(str(save_path))

results = pd.DataFrame([
    {
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy": baseline_accuracy,
        "Macro F1": baseline_f1,
        "Training Time (s)": baseline_training_time,
        "Inference Time (s)": baseline_inference_time
    },
    {
        "Model": "DistilBERT",
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Training Time (s)": training_time,
        "Inference Time (s)": inference_time
    }
])

results.to_csv(
    outputs_dir / "task4_model_comparison.csv",
    index=False
)

print("\nFinal Model Comparison:")

print(results.to_string(index=False))

print("\nModel saved successfully.")
print("Fine-tuning completed successfully.")
