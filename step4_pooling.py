
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA = BASE_DIR / "data"
FEATURES = DATA / "features"

cvs = pd.read_pickle(DATA / "processed/cvs_processed.pkl")
jds = pd.read_pickle(DATA / "processed/jds_processed.pkl")
pairs = pd.read_csv(DATA / "processed/labelled_pairs.csv")

with open(FEATURES / "tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

vectorizer = tfidf["vectorizer"]
idf = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))

# Mean and TF-IDF weighted pooling
def pool(tokens, model, weighted=False):
    words = [w for w in tokens if w in model.wv]

    # OOV handling
    if not words:
        return np.zeros(model.vector_size)

    vectors = np.array([model.wv[w] for w in words])

    if weighted:
        weights = [idf.get(w, 0.0) for w in words]
        if sum(weights) > 0:
            return np.average(vectors, axis=0, weights=weights)

    return vectors.mean(axis=0)

# Validation data for comparison
validation = pairs[pairs["split"] == "validation"]

cv_index = dict(zip(cvs["ID"], range(len(cvs))))
jd_index = dict(zip(jds["jd_id"], range(len(jds))))

ci = validation["candidate_id"].map(cv_index).to_numpy()
ji = validation["jd_id"].map(jd_index).to_numpy()
labels = validation["label"].to_numpy()

results = []

def evaluate(name, cv_vectors, jd_vectors):
    scores = cosine_similarity(cv_vectors, jd_vectors)
    ap = average_precision_score(labels, scores[ci, ji])
    results.append({"model": name, "average_precision": ap})
    print(name, "AP:", round(ap, 4), flush=True)

# TF-IDF baseline
evaluate("TF-IDF", tfidf["cv_vectors"], tfidf["jd_vectors"])

# Evaluate all saved Word2Vec models
for path in sorted(FEATURES.glob("*.model")):
    model = Word2Vec.load(str(path))

    for weighted in [False, True]:
        method = "weighted" if weighted else "mean"
        name = f"{path.stem}_{method}"

        cv_vectors = np.array([
            pool(t, model, weighted) for t in cvs["tokens"]
        ])

        jd_vectors = np.array([
            pool(t, model, weighted) for t in jds["tokens"]
        ])

        np.savez(
            FEATURES / f"{name}.npz",
            cv_vectors=cv_vectors,
            jd_vectors=jd_vectors
        )

        evaluate(name, cv_vectors, jd_vectors)

    oov = [
        sum(w not in model.wv for w in t) / max(len(t), 1)
        for t in jds["tokens"]
    ]

    print("JD OOV rate:", round(np.mean(oov) * 100, 2), "%")

results = pd.DataFrame(results).sort_values(
    "average_precision", ascending=False
)

results.to_csv(FEATURES / "embedding_results.csv", index=False)

print("\nFINAL COMPARISON:")
print(results.to_string(index=False))
print("\nC2 pooling and evaluation completed!")
