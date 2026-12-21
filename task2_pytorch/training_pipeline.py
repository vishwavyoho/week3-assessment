import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.manual_seed(42)
np.random.seed(42)

base_dir = Path(__file__).resolve().parents[1]

models_dir = base_dir / "models"
outputs_dir = base_dir / "outputs"

models_dir.mkdir(exist_ok=True)
outputs_dir.mkdir(exist_ok=True)

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset shape:", X.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


class CsvDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Parameter count:", params)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in loader:

            outputs = model(features)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return correct / total


epochs = 40
patience = 7

best_accuracy = -1
best_epoch = 0
counter = 0

train_losses = []
val_accuracies = []

model_path = models_dir / "task2_mlp.pth"

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for features, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    avg_loss = total_loss / len(train_dataset)

    val_accuracy = evaluate(model, val_loader)

    train_losses.append(avg_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_epoch = epoch + 1

        torch.save(model.state_dict(), model_path)

        counter = 0

    else:

        counter += 1

        if counter >= patience:

            print("Early stopping activated")
            break


print("\nBest validation accuracy:", best_accuracy)
print("Best epoch:", best_epoch)

model.load_state_dict(
    torch.load(model_path, weights_only=True)
)

original_accuracy = evaluate(model, val_loader)

reloaded_model = MLP()

reloaded_model.load_state_dict(
    torch.load(model_path, weights_only=True)
)

reloaded_model.eval()

reloaded_accuracy = evaluate(
    reloaded_model, val_loader
)

print("\nOriginal model accuracy:", original_accuracy)
print("Reloaded model accuracy:", reloaded_accuracy)

print(
    "Accuracy identical:",
    original_accuracy == reloaded_accuracy
)

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_val)

lr_accuracy = accuracy_score(y_val, lr_predictions)

results = pd.DataFrame({
    "Model": [
        "PyTorch MLP",
        "Reloaded MLP",
        "Logistic Regression"
    ],
    "Validation Accuracy": [
        original_accuracy,
        reloaded_accuracy,
        lr_accuracy
    ]
})

print("\nModel Comparison:")
print(results.to_string(index=False))

results.to_csv(
    outputs_dir / "task2_comparison.csv",
    index=False
)

history = pd.DataFrame({
    "Epoch": range(1, len(train_losses) + 1),
    "Training Loss": train_losses,
    "Validation Accuracy": val_accuracies
})

history.to_csv(
    outputs_dir / "task2_training_history.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.plot(history["Epoch"], train_losses)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("MLP Training Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig(outputs_dir / "task2_training_loss.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history["Epoch"], val_accuracies)
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("MLP Validation Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig(outputs_dir / "task2_validation_accuracy.png")
plt.close()

print("\nModel and results saved successfully.")
