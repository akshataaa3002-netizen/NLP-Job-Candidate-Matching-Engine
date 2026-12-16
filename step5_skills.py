import re
import pandas as pd
import numpy as np
from pathlib import Path
from functools import lru_cache
from sklearn.metrics import precision_score, recall_score, f1_score

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"

# Skill lexicon with aliases
LEXICON = {
    "python": ["python", "python3", "py"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "sql": ["sql"],
    "mysql": ["mysql"],
    "java": ["java"],
    "javascript": ["javascript", "js"],
    "machine learning": ["machine learning", "ml"],
    "data analysis": ["data analysis", "data analytics", "datenanalyse"],
    "excel": ["excel", "ms excel"],
    "project management": ["project management", "projektmanagement"],
    "communication": ["communication", "kommunikation"],
    "teamwork": ["teamwork", "teamarbeit"],
    "accounting": ["accounting", "buchhaltung"],
    "finance": ["finance", "finanzen"],
    "recruitment": ["recruitment", "recruiting"],
    "human resources": ["human resources", "hr"],
    "sales": ["sales", "vertrieb"],
    "marketing": ["marketing"],
    "healthcare": ["healthcare", "gesundheitswesen"],
    "engineering": ["engineering", "ingenieurwesen"],
    "sap": ["sap"],
    "quality management": ["quality management", "qualitätsmanagement"],
    "customer service": ["customer service", "kundenservice"],
    "leadership": ["leadership", "führung"],
    "data science": ["data science"],
    "production": ["production", "produktion"],
    "manufacturing": ["manufacturing", "fertigung"],
    "hardware": ["hardware"],
    "software": ["software"],
    "automation": ["automation", "automatisierung"],
    "testing": ["testing", "testen", "prüfung"],
    "electronics": ["electronics", "elektronik"],
    "maintenance": ["maintenance", "wartung"],
    "process optimisation": [
        "process optimization",
        "process optimisation",
        "prozessoptimierung"
    ],
    "technical support": ["technical support", "it support"],
    "business development": ["business development"],
    "negotiation": ["negotiation", "verhandlung"],
    "financial modelling": [
        "financial modelling", "financial modeling"
    ],
    "medical devices": ["medical devices", "medizintechnik"],
    "employee relations": ["employee relations"]
}


# Levenshtein similarity
def levenshtein(a, b):
    row = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):
        new = [i]

        for j, y in enumerate(b, 1):
            new.append(min(
                new[-1] + 1,
                row[j] + 1,
                row[j - 1] + (x != y)
            ))

        row = new

    return 1 - row[-1] / max(len(a), len(b), 1)


# Character trigram Jaccard similarity
def jaccard(a, b):
    def trigrams(s):
        return {s[i:i+3] for i in range(len(s)-2)} or {s}

    x, y = trigrams(a), trigrams(b)
    return len(x & y) / len(x | y)


# Extract canonical skills
def extract_skills(text):
    text = str(text).lower()
    found = set()

    for skill, aliases in LEXICON.items():
        for alias in aliases:
            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            if re.search(pattern, text):
                found.add(skill)
                break

    return found


# Fuzzy skill matching
@lru_cache(maxsize=None)
def skill_match(a, b):
    if a == b:
        return 1.0

    if {a, b} in [{"sql", "mysql"}, {"java", "javascript"}]:
        return 0.0

    similarity = (levenshtein(a, b) + jaccard(a, b)) / 2

    return similarity if similarity >= 0.7 else 0.0


if __name__ == "__main__":

    # Load processed datasets
    cvs = pd.read_pickle(DATA / "processed/cvs_processed.pkl")
    jds = pd.read_pickle(DATA / "processed/jds_processed.pkl")

    cv_skills = cvs["Resume_str"].apply(extract_skills)
    jd_skills = jds["text"].apply(extract_skills)

    # Skill coverage score
    scores = np.zeros((len(cvs), len(jds)))

    for i, cv in enumerate(cv_skills):
        for j, jd in enumerate(jd_skills):
            scores[i, j] = len(cv & jd) / max(len(jd), 1)

    np.save(DATA / "features/skill_scores.npy", scores)

    print("Skill extraction completed!")
    print("Skill lexicon size:", len(LEXICON))
    print("Skill score matrix:", scores.shape)

    print("\nJD skills:")

    for jd_id, skills in zip(jds["jd_id"], jd_skills):
        print(jd_id, sorted(skills))

    print("\nString similarity examples:")

    for a, b in [
        ("python", "python3"),
        ("scikit-learn", "sklearn"),
        ("sql", "mysql"),
        ("java", "javascript")
    ]:
        print(
            a, b,
            "Levenshtein:", round(levenshtein(a, b), 3),
            "Jaccard:", round(jaccard(a, b), 3)
        )

    # Manually specified equivalent skill variants
    positive_pairs = [
        ("python", "python3"),
        ("python", "py"),
        ("scikit-learn", "sklearn"),
        ("javascript", "js"),
        ("excel", "ms excel"),
        ("machine learning", "ml"),
        ("human resources", "hr"),
        ("sales", "vertrieb"),
        ("production", "produktion"),
        ("manufacturing", "fertigung"),
        ("automation", "automatisierung"),
        ("electronics", "elektronik"),
        ("maintenance", "wartung"),
        ("accounting", "buchhaltung"),
        ("finance", "finanzen"),
        ("teamwork", "teamarbeit"),
        ("communication", "kommunikation"),
        ("recruitment", "recruiting"),
        ("data analysis", "data analytics"),
        ("financial modelling", "financial modeling"),
        ("python", "pyhton"),
        ("python", "pyton"),
        ("java", "jvaa"),
        ("javascript", "java script"),
        ("scikit-learn", "scikit learn"),
        ("scikit-learn", "scikitlearn"),
        ("sql", "s q l"),
        ("mysql", "my sql"),
        ("machine learning", "machine-learning"),
        ("data science", "datascience"),
        ("data analysis", "data-analysis"),
        ("excel", "excell"),
        ("project management", "project-management"),
        ("communication", "comunication"),
        ("teamwork", "team work"),
        ("accounting", "acounting"),
        ("finance", "finace"),
        ("recruitment", "recrutment"),
        ("marketing", "marketting"),
        ("healthcare", "health care"),
        ("engineering", "enginering"),
        ("leadership", "leadershp"),
        ("software", "soft ware"),
        ("hardware", "hard ware"),
        ("automation", "automatation"),
        ("testing", "testng"),
        ("electronics", "electonics"),
        ("maintenance", "maintenence"),
        ("production", "prodution"),
        ("manufacturing", "manufactring"),
        ("negotiation", "negotiaton"),
        ("customer service", "customer-service"),
        ("technical support", "technical-support"),
        ("medical devices", "medical device"),
        ("employee relations", "employee relation")
    ]

    # Explicitly labelled non-equivalent pairs
    negative_pairs = [
        ("java", "javascript"),
        ("sql", "mysql"),
        ("python", "java"),
        ("finance", "sales"),
        ("hardware", "software"),
        ("accounting", "recruitment"),
        ("excel", "excellent"),
        ("testing", "marketing"),
        ("production", "recruitment"),
        ("healthcare", "hardware"),
        ("python", "pytorch"),
        ("java", "javascript developer"),
        ("sql", "nosql"),
        ("mysql", "postgresql"),
        ("excel", "powerpoint"),
        ("excel", "excellence"),
        ("finance", "financing"),
        ("accounting", "account"),
        ("marketing", "market"),
        ("sales", "salary"),
        ("healthcare", "health insurance"),
        ("engineering", "engine"),
        ("software", "software testing"),
        ("hardware", "hardware maintenance"),
        ("automation", "automobile"),
        ("testing", "testimony"),
        ("production", "product management"),
        ("manufacturing", "manufacturer"),
        ("leadership", "leaderboard"),
        ("communication", "community"),
        ("teamwork", "network"),
        ("recruitment", "requirement"),
        ("human resources", "human rights"),
        ("data science", "data entry"),
        ("data analysis", "data storage"),
        ("machine learning", "machine repair"),
        ("project management", "product management"),
        ("customer service", "web service"),
        ("technical support", "financial support"),
        ("medical devices", "medical insurance"),
        ("employee relations", "public relations"),
        ("electronics", "electricity"),
        ("maintenance", "management"),
        ("negotiation", "navigation"),
        ("quality management", "quantity management")
    ]

    # Create evaluation dataset
    evaluation = pd.DataFrame(
        [(a, b, 1) for a, b in positive_pairs] +
        [(a, b, 0) for a, b in negative_pairs],
        columns=["skill_a", "skill_b", "label"]
    )

    evaluation["levenshtein"] = evaluation.apply(
        lambda r: levenshtein(r.skill_a, r.skill_b), axis=1
    )

    evaluation["jaccard"] = evaluation.apply(
        lambda r: jaccard(r.skill_a, r.skill_b), axis=1
    )

    # Evaluate similarity methods
    for method in ["levenshtein", "jaccard"]:
        predicted = (evaluation[method] >= 0.7).astype(int)

        print("\nMethod:", method)

        print("Precision:", precision_score(
            evaluation["label"], predicted, zero_division=0
        ))

        print("Recall:", recall_score(
            evaluation["label"], predicted, zero_division=0
        ))

        print("F1:", f1_score(
            evaluation["label"], predicted, zero_division=0
        ))

    evaluation.to_csv(
        DATA / "features/skill_evaluation.csv", index=False
    )

    # Final fuzzy skill scoring
    for i, cv in enumerate(cv_skills):
        for j, jd in enumerate(jd_skills):
            scores[i, j] = sum(
                max((skill_match(c, s) for c in cv), default=0)
                for s in jd
            ) / max(len(jd), 1)

    np.save(DATA / "features/skill_scores.npy", scores)

    print("\nTotal evaluation pairs:", len(evaluation))

    # Failure case analysis
    for method in ["levenshtein", "jaccard"]:
        failures = evaluation[
            (evaluation[method] >= 0.7).astype(int)
            != evaluation["label"]
        ]

        print("\nFailure cases:", method)
        print(failures.head(3).to_string(index=False))

    print("\nC3 evaluation and fuzzy scoring completed!")