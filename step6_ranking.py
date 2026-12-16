
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import ndcg_score

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
F = DATA / "features"

cvs = pd.read_pickle(DATA / "processed/cvs_processed.pkl")
jds = pd.read_pickle(DATA / "processed/jds_processed.pkl")
pairs = pd.read_csv(DATA / "processed/labelled_pairs.csv")

# Load TF-IDF
with open(F / "tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

tfidf_scores = cosine_similarity(
    tfidf["cv_vectors"], tfidf["jd_vectors"]
)

# Select best Word2Vec configuration using validation results
comparison = pd.read_csv(F / "embedding_results.csv")

best = comparison[
    comparison["model"] != "TF-IDF"
].sort_values("average_precision", ascending=False).iloc[0]["model"]

embeddings = np.load(F / f"{best}.npz")

w2v_scores = cosine_similarity(
    embeddings["cv_vectors"], embeddings["jd_vectors"]
)

skill_scores = np.load(F / "skill_scores.npy")

print("Selected Word2Vec model:", best)

# Combine semantic and skill similarity
semantic = (tfidf_scores + np.clip(w2v_scores, 0, 1)) / 2

configs = {
    "TF-IDF": tfidf_scores,
    "Word2Vec": w2v_scores,
    "Hybrid_70_30": 0.7 * semantic + 0.3 * skill_scores,
    "Hybrid_50_50": 0.5 * semantic + 0.5 * skill_scores
}

cv_index = dict(zip(cvs["ID"], range(len(cvs))))
jd_index = dict(zip(jds["jd_id"], range(len(jds))))

# Ranking evaluation
def evaluate(matrix, split, k=10):
    results = []

    for jd_id, group in pairs[pairs["split"] == split].groupby("jd_id"):
        ci = group["candidate_id"].map(cv_index).to_numpy()
        ji = jd_index[jd_id]

        scores = matrix[ci, ji]
        labels = group["label"].to_numpy()

        order = np.argsort(-scores, kind="stable")
        ranked = labels[order]

        precision = ranked[:k].sum() / k
        recall = ranked[:k].sum() / max(labels.sum(), 1)

        relevant = np.flatnonzero(ranked == 1)

        ap = (
            np.mean(np.cumsum(ranked)[relevant] / (relevant + 1))
            if len(relevant) else 0
        )

        mrr = 1 / (relevant[0] + 1) if len(relevant) else 0

        ndcg = ndcg_score(
            labels.reshape(1, -1),
            scores.reshape(1, -1),
            k=k
        )

        results.append([precision, recall, ap, ndcg, mrr])

    return np.mean(results, axis=0)

# Compare configurations
rows = []

for name, matrix in configs.items():
    for split in ["validation", "test"]:
        metrics = evaluate(matrix, split)

        rows.append([name, split, *metrics])

results = pd.DataFrame(rows, columns=[
    "model", "split", "Precision@10", "Recall@10",
    "MAP", "NDCG@10", "MRR"
])

print("\nRANKING RESULTS:")
print(results.round(4).to_string(index=False))

results.to_csv(F / "ranking_results.csv", index=False)

# Select best hybrid configuration using validation MAP
best_config = results[
    (results["split"] == "validation") &
    (results["model"].str.startswith("Hybrid"))
].sort_values("MAP", ascending=False).iloc[0]["model"]

final_scores = configs[best_config]

np.save(F / "final_ranking_scores.npy", final_scores)
np.save(F / "semantic_scores.npy", semantic)

print("\nSelected hybrid:", best_config)

# Rank all candidates against every JD
rankings = []

for j, jd in jds.iterrows():
    order = np.argsort(-final_scores[:, j], kind="stable")

    for rank, i in enumerate(order, 1):
        rankings.append({
            "jd_id": jd["jd_id"],
            "rank": rank,
            "candidate_id": cvs.iloc[i]["ID"],
            "category": cvs.iloc[i]["Category"],
            "semantic_score": semantic[i, j],
            "skill_score": skill_scores[i, j],
            "final_score": final_scores[i, j],
            "label": int(
                cvs.iloc[i]["Category"].strip().upper()
                == jd["family"].strip().upper()
            )
        })

rankings = pd.DataFrame(rankings)
rankings.to_csv(F / "candidate_rankings.csv", index=False)

# Top-10 error analysis on held-out candidates
test_ids = pairs.loc[
    pairs["split"] == "test", "candidate_id"
].unique()

errors = []

for jd_id in jds["jd_id"].iloc[:2]:
    top10 = rankings[
        (rankings["jd_id"] == jd_id) &
        (rankings["candidate_id"].isin(test_ids))
    ].head(10).copy()

    top10["assessment"] = np.where(
        top10["label"] == 1,
        "Proxy relevant",
        "Proxy false positive"
    )

    errors.append(top10)

    print("\nTOP 10:", jd_id)
    print(top10.round(4).to_string(index=False))

pd.concat(errors).to_csv(
    F / "top10_error_analysis.csv", index=False
)

print("\nC4 candidate ranking completed!")
