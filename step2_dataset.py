
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load previously processed data (no need to rerun spaCy)
cvs = pd.read_pickle(DATA_DIR / "processed" / "cvs_processed.pkl")
jds = pd.read_pickle(DATA_DIR / "processed" / "jds_processed.pkl")

# Normalise category and family names
cvs["Category"] = cvs["Category"].astype(str).str.strip().str.upper()
jds["family"] = jds["family"].astype(str).str.strip().str.upper()

# Split candidates BEFORE creating candidate-job pairs
candidate_ids = cvs["ID"].unique()

train_ids, remaining_ids = train_test_split(
    candidate_ids, test_size=0.30, random_state=42
)

val_ids, test_ids = train_test_split(
    remaining_ids, test_size=0.50, random_state=42
)

# Assign each candidate to one split
split_map = {}
for cid in train_ids:
    split_map[cid] = "train"
for cid in val_ids:
    split_map[cid] = "validation"
for cid in test_ids:
    split_map[cid] = "test"

cvs["split"] = cvs["ID"].map(split_map)

# Create all candidate-job pairs
pairs = []

for _, cv in cvs.iterrows():
    for _, jd in jds.iterrows():
        pairs.append({
            "candidate_id": cv["ID"],
            "jd_id": jd["jd_id"],
            "family": jd["family"],
            "label": int(cv["Category"] == jd["family"]),
            "split": cv["split"],
            "cv_tokens": " ".join(cv["tokens"]),
            "jd_tokens": " ".join(jd["tokens"])
        })

pairs = pd.DataFrame(pairs)

# Save labelled dataset
output_dir = DATA_DIR / "processed"
pairs.to_csv(output_dir / "labelled_pairs.csv", index=False)

# Dataset statistics
print("LABELLED DATASET CREATED")
print("Total CVs:", len(cvs))
print("Total JDs:", len(jds))
print("Total pairs:", len(pairs))

print("\nSplit sizes:")
print(pairs.groupby("split")["candidate_id"].nunique())

print("\nLabel distribution:")
print(pairs["label"].value_counts())

print("\nLabel distribution by split:")
print(pd.crosstab(pairs["split"], pairs["label"]))

# Vocabulary size
vocabulary = set()
for tokens in cvs["tokens"]:
    vocabulary.update(tokens)
for tokens in jds["tokens"]:
    vocabulary.update(tokens)

print("\nVocabulary size:", len(vocabulary))

# Check JD word counts
print("\nJD word counts:")
for _, jd in jds.iterrows():
    print(jd["jd_id"], len(str(jd["text"]).split()), "words")

# Check for candidate leakage
candidate_splits = pairs.groupby("candidate_id")["split"].nunique()
print("\nCandidates appearing in multiple splits:", 
      (candidate_splits > 1).sum())

print("\nSaved to:", output_dir / "labelled_pairs.csv")
