
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import time
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parent.parent
F = BASE / "data/features"

data = np.load(F / "classifier_features.npz")

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

# Feed-forward neural network from scratch
class NeuralNetwork:

    def __init__(self, inputs, hidden=16):
        rng = np.random.default_rng(42)

        self.W1 = rng.normal(0, 0.1, (inputs, hidden))
        self.b1 = np.zeros(hidden)

        self.W2 = rng.normal(0, 0.1, (hidden, 1))
        self.b2 = np.zeros(1)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)

        z2 = a1 @ self.W2 + self.b2
        p = 1 / (1 + np.exp(-np.clip(z2, -50, 50)))

        return z1, a1, p

    def predict_proba(self, X):
        return self.forward(X)[2].ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def loss(self, X, y):
        p = np.clip(self.predict_proba(X), 1e-8, 1-1e-8)
        return -np.mean(
            y * np.log(p) + (1-y) * np.log(1-p)
        )

    def fit(self, X, y, Xv, yv,
            epochs=100, lr=0.01, balanced=True):

        rng = np.random.default_rng(42)

        positive_weight = (
            (y == 0).sum() / max((y == 1).sum(), 1)
            if balanced else 1.0
        )

        self.train_loss = []
        self.val_loss = []

        for epoch in range(epochs):

            indices = rng.permutation(len(X))

            for start in range(0, len(X), 128):

                idx = indices[start:start+128]
                xb = X[idx]
                yb = y[idx].reshape(-1, 1)

                z1, a1, p = self.forward(xb)

                # Weighted binary cross-entropy gradient
                weights = np.where(yb == 1, positive_weight, 1)

                dz2 = (p - yb) * weights / weights.sum()

                dW2 = a1.T @ dz2
                db2 = dz2.sum(axis=0)

                dz1 = (dz2 @ self.W2.T) * (z1 > 0)

                dW1 = xb.T @ dz1
                db1 = dz1.sum(axis=0)

                self.W1 -= lr * dW1
                self.b1 -= lr * db1
                self.W2 -= lr * dW2
                self.b2 -= lr * db2

            self.train_loss.append(self.loss(X, y))
            self.val_loss.append(self.loss(Xv, yv))

        return self


# Recover unscaled features for scaling comparison
with open(F / "svm_model.pkl", "rb") as f:
    svm = pickle.load(f)

scaler = svm["scaler"]

experiments = [
    ("Scaled", X_train, X_val, X_test, False),
    ("Scaled balanced", X_train, X_val, X_test, True),
    ("Unscaled balanced",
     scaler.inverse_transform(X_train),
     scaler.inverse_transform(X_val),
     scaler.inverse_transform(X_test), True)
]

results = []
best_score = -1
best_model = None
best_name = None

plt.figure(figsize=(10, 6))

for name, Xt, Xv, Xte, balanced in experiments:

    start = time.perf_counter()

    model = NeuralNetwork(Xt.shape[1])
    model.fit(Xt, y_train, Xv, y_val, balanced=balanced)

    elapsed = time.perf_counter() - start

    val_f1 = f1_score(
        y_val, model.predict(Xv), average="macro"
    )

    pred = model.predict(Xte)

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "validation_f1": val_f1,
        "training_time": elapsed,
        "predicted_positives": int(pred.sum())
    })

    plt.plot(model.train_loss, label=name + " train")
    plt.plot(model.val_loss, "--", label=name + " validation")

    if val_f1 > best_score:
        best_score = val_f1
        best_model = model
        best_name = name

plt.xlabel("Epoch")
plt.ylabel("Unweighted binary cross-entropy")
plt.title("Neural Network Learning Curves")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(F / "nn_loss_curves.png")
plt.close()

results = pd.DataFrame(results)
results.to_csv(F / "nn_results.csv", index=False)

print("\nNEURAL NETWORK RESULTS:")
print(results.round(4).to_string(index=False))

print("\nBest configuration:", best_name)

print("\nSVM COMPARISON:")
print(pd.read_csv(F / "svm_results.csv").to_string(index=False))

np.savez(
    F / "nn_model.npz",
    W1=best_model.W1,
    b1=best_model.b1,
    W2=best_model.W2,
    b2=best_model.b2,
    scaled=(best_name != "Unscaled balanced")
)

print("\nC6 Neural Network completed!")
