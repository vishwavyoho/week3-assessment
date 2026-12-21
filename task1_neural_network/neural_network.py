import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path

output_dir = Path(__file__).resolve().parents[1] / "outputs"
output_dir.mkdir(exist_ok=True)


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


def mse(y, pred):
    return np.mean((y - pred) ** 2)


def cross_entropy(y, pred):
    pred = np.clip(pred, 1e-10, 1 - 1e-10)
    return -np.mean(
        y * np.log(pred) +
        (1 - y) * np.log(1 - pred)
    )


print("Softmax:", np.round(
    softmax(np.array([2.0, 1.0, 0.1])), 3
))

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([[0], [1], [1], [0]], dtype=float)


def train_network(lr, epochs=5000):

    np.random.seed(42)

    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        Z1 = X @ W1 + b1
        A1 = relu(Z1)

        Z2 = A1 @ W2 + b2
        A2 = sigmoid(Z2)

        loss = cross_entropy(y, A2)
        losses.append(loss)

        dZ2 = (A2 - y) / len(X)

        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dZ1 = (dZ2 @ W2.T) * (Z1 > 0)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        W1 -= lr * dW1
        b1 -= lr * db1

        W2 -= lr * dW2
        b2 -= lr * db2

    predictions = sigmoid(
        relu(X @ W1 + b1) @ W2 + b2
    )

    return predictions, losses


learning_rates = [0.01, 0.5, 5]

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    predictions, losses = train_network(lr)

    print(f"\nLearning Rate: {lr}")
    print("Final Loss:", round(losses[-1], 6))
    print("Predictions:", predictions.flatten().round(3))
    print("Classes:", (predictions.flatten() >= 0.5).astype(int))
    print("MSE:", round(mse(y, predictions), 6))

    plt.plot(losses, label=f"Learning Rate = {lr}")

plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("XOR Neural Network - Learning Rate Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(output_dir / "task1_loss_curve.png")
plt.show()


w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = 2
t = 10

loss = (w * x + b - t) ** 2

loss.backward()

print("\nPyTorch Autograd")
print("Loss:", loss.item())
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())
