
import numpy as np
import pandas as pd
import pickle
import time
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
F = DATA / "features"

cvs = pd.read_pickle(DATA / "processed/cvs_processed.pkl")
jds = pd.read_pickle(DATA / "processed/jds_processed.pkl")
pairs = pd.read_csv(DATA / "processed/labelled_pairs.csv")

semantic = np.load(F / "semantic_scores.npy")
skills = np.load(F / "skill_scores.npy")

cv_index = dict(zip(cvs["ID"], range(len(cvs))))
jd_index = dict(zip(jds["jd_id"], range(len(jds))))

ci = pairs["candidate_id"].map(cv_index).to_numpy()
ji = pairs["jd_id"].map(jd_index).to_numpy()

# Shared features for SVM and neural network
X = np.column_stack([
    semantic[ci, ji],
    skills[ci, ji]
])

y = pairs["label"].to_numpy()

train = pairs["split"] == "train"
val = pairs["split"] == "validation"
test = pairs["split"] == "test"

scaler = StandardScaler()
X_train = scaler.fit_transform(X[train])
X_val = scaler.transform(X[val])
X_test = scaler.transform(X[test])

y_train = y[train]
y_val = y[val]
y_test = y[test]

# SVM from scratch
class ScratchSVM:
    def __init__(self, lr=0.01, lam=0.01,
                 epochs=50, penalty="l2"):
        self.lr = lr
        self.lam = lam
        self.epochs = epochs
        self.penalty = penalty

    def fit(self, X, y):
        y = 2 * y - 1
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.losses = []

        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            indices = rng.permutation(len(X))

            for start in range(0, len(X), 128):
                idx = indices[start:start+128]
                xb, yb = X[idx], y[idx]

                margins = yb * (xb @ self.w + self.b)
                active = margins < 1

                if self.penalty == "l1":
                    dw = self.lam * np.sign(self.w)
                else:
                    dw = self.lam * self.w

                dw -= xb[active].T @ yb[active] / len(xb)
                db = -yb[active].sum() / len(xb)

                self.w -= self.lr * dw
                self.b -= self.lr * db

            hinge = np.maximum(
                0, 1 - y * (X @ self.w + self.b)
            ).mean()

            reg = (
                self.lam * np.abs(self.w).sum()
                if self.penalty == "l1"
                else 0.5 * self.lam * np.sum(self.w**2)
            )

            self.losses.append(hinge + reg)

        return self

    def predict(self, X):
        return (X @ self.w + self.b >= 0).astype(int)

# Hyperparameter experiments
results = []
best_score = -1
best_model = None
best_params = None

plt.figure(figsize=(10, 6))

for lr in [0.0001, 0.01, 1.0]:
    for lam in [0, 0.01, 1.0]:
        for epochs in [25, 50]:

            start = time.perf_counter()

            model = ScratchSVM(lr, lam, epochs)
            model.fit(X_train, y_train)

            elapsed = time.perf_counter() - start

            pred = model.predict(X_val)
            score = f1_score(
                y_val, pred, average="macro"
            )

            results.append([
                lr, lam, epochs, score, elapsed
            ])

            if epochs == 50:
                plt.plot(
                    model.losses,
                    label=f"lr={lr}, lambda={lam}"
                )

            if score > best_score:
                best_score = score
                best_model = model
                best_params = (lr, lam, epochs)

plt.xlabel("Epoch")
plt.ylabel("Objective loss")
plt.title("Scratch SVM loss curves")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(F / "svm_loss_curves.png")
plt.close()

pd.DataFrame(results, columns=[
    "learning_rate", "lambda", "epochs",
    "validation_macro_f1", "training_time"
]).to_csv(F / "svm_experiments.csv", index=False)

# L1 comparison
l1 = ScratchSVM(*best_params, penalty="l1")
l1.fit(X_train, y_train)

# Scikit-learn benchmark
benchmark = LinearSVC(
    random_state=42, max_iter=5000
)
benchmark.fit(X_train, y_train)

comparison = []

for name, model in [
    ("Scratch SVM L2", best_model),
    ("Scratch SVM L1", l1),
    ("LinearSVC", benchmark)
]:
    pred = model.predict(X_test)

    comparison.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(
            y_test, pred, average="macro"
        )
    })

comparison = pd.DataFrame(comparison)

print("Best parameters:", best_params)
print("Validation macro F1:", best_score)
print("\nTEST RESULTS:")
print(comparison.to_string(index=False))

print("\nL2 weights:", best_model.w)
print("L1 weights:", l1.w)

comparison.to_csv(F / "svm_results.csv", index=False)

# Save shared features for C6
np.savez(
    F / "classifier_features.npz",
    X_train=X_train, X_val=X_val, X_test=X_test,
    y_train=y_train, y_val=y_val, y_test=y_test
)

with open(F / "svm_model.pkl", "wb") as f:
    pickle.dump({
        "weights": best_model.w,
        "bias": best_model.b,
        "scaler": scaler,
        "parameters": best_params
    }, f)

print("\nC5 SVM training completed!")
