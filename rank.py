import numpy as np
import pandas as pd
import pickle
import spacy
from pathlib import Path
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from src.step5_skills import extract_skills, skill_match

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
F = DATA / "features"

# Load existing datasets and scores
cvs = pd.read_pickle(DATA / "processed/cvs_processed.pkl")
jds = pd.read_pickle(DATA / "processed/jds_processed.pkl")
pairs = pd.read_csv(DATA / "processed/labelled_pairs.csv")

semantic = np.load(F / "semantic_scores.npy")
skills = np.load(F / "skill_scores.npy")
final = np.load(F / "final_ranking_scores.npy")

with open(F / "svm_model.pkl", "rb") as f:
    svm = pickle.load(f)

with open(F / "tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

cv_index = dict(zip(cvs["ID"], range(len(cvs))))
jd_index = dict(zip(jds["jd_id"], range(len(jds))))

# Probability calibration
val = pairs[pairs["split"] == "validation"]

ci = val["candidate_id"].map(cv_index).to_numpy()
ji = val["jd_id"].map(jd_index).to_numpy()

X_val = np.column_stack([
    semantic[ci, ji],
    skills[ci, ji]
])

X_val = svm["scaler"].transform(X_val)
margins = X_val @ svm["weights"] + svm["bias"]

calibrator = LogisticRegression(random_state=42)
calibrator.fit(margins.reshape(-1, 1), val["label"])

# Select best Word2Vec configuration
comparison = pd.read_csv(F / "embedding_results.csv")

best = comparison[
    comparison["model"] != "TF-IDF"
].sort_values(
    "average_precision", ascending=False
).iloc[0]["model"]

# Select best hybrid ranking configuration
ranking = pd.read_csv(F / "ranking_results.csv")

best_config = ranking[
    (ranking["split"] == "validation") &
    (ranking["model"].str.startswith("Hybrid"))
].sort_values("MAP", ascending=False).iloc[0]["model"]

weight = 0.7 if best_config == "Hybrid_70_30" else 0.5


# Process a new job description
def new_jd_scores(text, language):

    model_name = (
        "en_core_web_sm" if language == "en"
        else "de_core_news_sm"
    )

    nlp = spacy.load(model_name)

    tokens = [
        token.lemma_.lower()
        for token in nlp(text)
        if token.is_alpha
        and not token.is_stop
        and not token.is_punct
    ]

    # TF-IDF similarity
    vectorizer = tfidf["vectorizer"]
    jd_vector = vectorizer.transform([" ".join(tokens)])

    tfidf_score = cosine_similarity(
        tfidf["cv_vectors"], jd_vector
    ).ravel()

    # Word2Vec similarity
    model_name, method = best.rsplit("_", 1)

    model = Word2Vec.load(
        str(F / f"{model_name}.model")
    )

    embeddings = np.load(F / f"{best}.npz")

    words = [w for w in tokens if w in model.wv]

    if not words:
        vector = np.zeros(model.vector_size)

    else:
        vectors = np.array([model.wv[w] for w in words])

        idf = dict(zip(
            vectorizer.get_feature_names_out(),
            vectorizer.idf_
        ))

        weights = [idf.get(w, 0.0) for w in words]

        if method == "weighted" and sum(weights) > 0:
            vector = np.average(
                vectors, axis=0, weights=weights
            )
        else:
            vector = vectors.mean(axis=0)

    w2v_score = cosine_similarity(
        embeddings["cv_vectors"],
        vector.reshape(1, -1)
    ).ravel()

    semantic_score = (
        tfidf_score + np.clip(w2v_score, 0, 1)
    ) / 2

    # Skill matching
    jd_skills = extract_skills(text)
    cv_skills = cvs["Resume_str"].apply(extract_skills)

    skill_score = np.array([
        sum(
            max(
                (skill_match(c, s) for c in cv),
                default=0
            )
            for s in jd_skills
        ) / max(len(jd_skills), 1)
        for cv in cv_skills
    ])

    print("\nExtracted JD skills:", sorted(jd_skills))

    if not jd_skills:
        print("Warning: No recognised skills found.")

    final_score = (
        weight * semantic_score +
        (1 - weight) * skill_score
    )

    return semantic_score, skill_score, final_score


# Display available job descriptions
print("\nJOB-CANDIDATE MATCHING ENGINE")
print("=" * 50)

print(jds[["jd_id", "title"]].to_string(index=False))
print("\nNEW - Enter a new job description")

choice = input("\nEnter JD ID or NEW: ").strip().upper()

if choice == "NEW":

    language = input(
        "Language (en/de): "
    ).strip().lower()

    if language not in ["en", "de"]:
        raise SystemExit("Invalid language.")

    print("\nPaste job description.")
    print("Type END on a separate line when finished.")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        lines.append(line)

    text = "\n".join(lines)

    if not text.strip():
        raise SystemExit("Job description cannot be empty.")

    semantic_score, skill_score, final_score = (
        new_jd_scores(text, language)
    )

elif choice in jd_index:

    j = jd_index[choice]

    semantic_score = semantic[:, j]
    skill_score = skills[:, j]
    final_score = final[:, j]

else:
    raise SystemExit("Invalid Job Description ID.")


# Generate classifier probabilities
X = np.column_stack([
    semantic_score,
    skill_score
])

X = svm["scaler"].transform(X)

margins = X @ svm["weights"] + svm["bias"]

probabilities = calibrator.predict_proba(
    margins.reshape(-1, 1)
)[:, 1]

# Rank candidates
results = pd.DataFrame({
    "candidate_id": cvs["ID"],
    "category": cvs["Category"],
    "semantic_score": semantic_score,
    "skill_score": skill_score,
    "classifier_probability": probabilities,
    "final_score": final_score
})

results = results.sort_values(
    "final_score",
    ascending=False,
    kind="stable"
).head(10).reset_index(drop=True)

results.insert(0, "rank", range(1, len(results) + 1))

print("\nTOP 10 CANDIDATES")
print(results.round(4).to_string(index=False))

results.to_csv(F / "demo_shortlist.csv", index=False)

print("\nShortlist saved successfully!")