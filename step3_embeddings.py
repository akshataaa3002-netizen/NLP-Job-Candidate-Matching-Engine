import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load processed datasets
cvs = pd.read_pickle(DATA_DIR / "processed/cvs_processed.pkl")
jds = pd.read_pickle(DATA_DIR / "processed/jds_processed.pkl")
pairs = pd.read_csv(DATA_DIR / "processed/labelled_pairs.csv")

# Select training candidates
train_ids = pairs.loc[
    pairs["split"] == "train", "candidate_id"
].unique()

train_cvs = cvs[cvs["ID"].isin(train_ids)]

# Convert tokens into text
cv_text = cvs["tokens"].apply(" ".join)
jd_text = jds["tokens"].apply(" ".join)
train_text = train_cvs["tokens"].apply(" ".join)

# TF-IDF baseline
vectorizer = TfidfVectorizer(
    max_features=10000,
    min_df=2
)

vectorizer.fit(train_text)

cv_tfidf = vectorizer.transform(cv_text)
jd_tfidf = vectorizer.transform(jd_text)

# Save features
features_dir = DATA_DIR / "features"
features_dir.mkdir(exist_ok=True)

with open(features_dir / "tfidf.pkl", "wb") as f:
    pickle.dump({
        "vectorizer": vectorizer,
        "cv_vectors": cv_tfidf,
        "jd_vectors": jd_tfidf
    }, f)

print("TF-IDF completed successfully!")
print("CV vector shape:", cv_tfidf.shape)
print("JD vector shape:", jd_tfidf.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

# Word2Vec embeddings
from gensim.models import Word2Vec

sentences = train_cvs["tokens"].tolist()

for architecture, sg in [("cbow", 0), ("skipgram", 1)]:
    for dim in [50, 100]:
        for window in [3, 5]:

            name = f"{architecture}_{dim}_{window}"

            print("Training:", name, flush=True)

            model = Word2Vec(
                sentences=sentences,
                vector_size=dim,
                window=window,
                min_count=2,
                sg=sg,
                workers=1,
                epochs=5,
                seed=42
            )

            model.save(str(features_dir / f"{name}.model"))

            if "python" in model.wv:
                print("Python neighbours:")
                print(model.wv.most_similar("python", topn=5))
            else:
                print("Python is out of vocabulary")

print("\nWord2Vec training completed!")