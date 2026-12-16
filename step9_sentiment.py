import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, confusion_matrix
from gensim.models import Word2Vec

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
F = DATA / "features"

np.random.seed(42)
# Synthetic candidate feedback
positive = [
    "The candidate demonstrated strong",
    "The applicant showed excellent",
    "The interview revealed impressive",
    "The candidate displayed good",
    "We were satisfied with the candidate's",
    "The applicant demonstrated outstanding",
    "The candidate performed well in",
    "We were impressed by the candidate's",
    "The candidate showed remarkable",
    "The applicant exceeded expectations in"
]

negative = [
    "The candidate demonstrated poor",
    "The applicant lacked sufficient",
    "The interview revealed inadequate",
    "The candidate showed weak",
    "We were disappointed with the candidate's",
    "The applicant failed to demonstrate",
    "The candidate performed poorly in",
    "We were not satisfied with the candidate's",
    "The candidate did not demonstrate strong",
    "The applicant failed to meet expectations in"
]

aspects = [
    "communication skills",
    "technical knowledge",
    "problem solving",
    "teamwork",
    "leadership",
    "analytical skills",
    "professionalism",
    "time management",
    "Python programming",
    "decision making",
    "adaptability",
    "presentation skills",
    "project management",
    "domain knowledge",
    "attention to detail",
    "critical thinking",
    "interpersonal skills",
    "software development",
    "customer handling",
    "organisational skills"
]

feedback = pd.DataFrame(
    [(f"{p} {a}.", 1) for p in positive for a in aspects] +
    [(f"{n} {a}.", 0) for n in negative for a in aspects],
    columns=["text", "label"]
)

feedback = feedback.sample(
    frac=1, random_state=42
).reset_index(drop=True)

feedback.to_csv(
    DATA / "raw/feedback.csv", index=False
)

print("Feedback samples:", len(feedback))
print(feedback["label"].value_counts())


import ast
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay

# Reuse existing classifier definitions
def load_class(filename, classname):
    tree = ast.parse((BASE / "src" / filename).read_text(
        encoding="utf-8"
    ))
    node = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == classname
    )
    exec(compile(ast.Module(
        body=[node], type_ignores=[]
    ), filename, "exec"), globals())

load_class("step7_svm.py", "ScratchSVM")
load_class("step8_neural_network.py", "NeuralNetwork")

# Split by sentence template to avoid template leakage
def make_split(start, end):
    return pd.DataFrame(
        [(f"{p} {a}.", 1)
         for p in positive[start:end] for a in aspects] +
        [(f"{n} {a}.", 0)
         for n in negative[start:end] for a in aspects],
        columns=["text", "label"]
    ).sample(frac=1, random_state=42)

train = make_split(0, 6)
val = make_split(6, 8)
test = make_split(8, 10)

y_train = train["label"].to_numpy()
y_val = val["label"].to_numpy()
y_test = test["label"].to_numpy()

# TF-IDF: preserve negation words
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words=None
)

tf_train = vectorizer.fit_transform(train["text"]).toarray()
tf_val = vectorizer.transform(val["text"]).toarray()
tf_test = vectorizer.transform(test["text"]).toarray()

# Word2Vec
def tokenize(text):
    return text.lower().replace(".", "").split()

sentences = [tokenize(t) for t in train["text"]]

w2v = Word2Vec(
    sentences,
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,
    epochs=20,
    workers=1,
    seed=42
)

def embed(text):
    vectors = [
        w2v.wv[w] for w in tokenize(text)
        if w in w2v.wv
    ]
    return np.mean(vectors, axis=0) if vectors else np.zeros(50)

wv_train = np.array([embed(t) for t in train["text"]])
wv_val = np.array([embed(t) for t in val["text"]])
wv_test = np.array([embed(t) for t in test["text"]])

representations = {
    "TF-IDF": (tf_train, tf_val, tf_test),
    "Word2Vec": (wv_train, wv_val, wv_test)
}

results = []

# Four classification experiments
for feature, (Xt, Xv, Xte) in representations.items():

    scaler = StandardScaler()
    Xt = scaler.fit_transform(Xt)
    Xv = scaler.transform(Xv)
    Xte = scaler.transform(Xte)

    svm = ScratchSVM(lr=0.01, lam=0.01, epochs=50)
    svm.fit(Xt, y_train)

    nn = NeuralNetwork(Xt.shape[1])
    nn.fit(Xt, y_train, Xv, y_val, epochs=100)

    for name, model in [("SVM", svm), ("NN", nn)]:

        pred = model.predict(Xte)

        score = f1_score(
            y_test, pred, average="macro"
        )

        cm = confusion_matrix(
            y_test, pred, labels=[0, 1]
        )

        results.append({
            "classifier": name,
            "features": feature,
            "macro_f1": score
        })

        print("\n", name, feature)
        print("Macro-F1:", round(score, 4))
        print("Confusion matrix:\n", cm)

        ConfusionMatrixDisplay(
            cm, display_labels=["Negative", "Positive"]
        ).plot(cmap="Blues")

        plt.title(f"{name} - {feature}")
        plt.tight_layout()
        plt.savefig(F / f"sentiment_{name}_{feature}.png")
        plt.close()

results = pd.DataFrame(results)
results.to_csv(F / "sentiment_results.csv", index=False)

print("\nFINAL SENTIMENT RESULTS:")
print(results.to_string(index=False))

print("\nC7 sentiment analysis completed!")
