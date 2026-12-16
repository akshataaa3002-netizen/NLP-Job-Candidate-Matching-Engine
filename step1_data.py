import re
import pandas as pd
import spacy
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CV_PATH = BASE_DIR / "data" / "raw" / "Resume.csv" / "Resume.csv"
JD_PATH = BASE_DIR / "data" / "raw" / "job_descriptions.csv"

# Load datasets
cvs = pd.read_csv(CV_PATH)
jds = pd.read_csv(JD_PATH)


# Remove potential contact information
def anonymise_text(text):
    text = "" if pd.isna(text) else str(text)

    text = re.sub(
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        "[EMAIL]", text
    )

    text = re.sub(
        r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
        "[PHONE]", text
    )

    return text


cvs["Resume_str"] = cvs["Resume_str"].apply(anonymise_text)
cvs = cvs.drop(columns=["Resume_html"], errors="ignore")

jds["text"] = jds["text"].apply(anonymise_text)


# Load language models
nlp_en = spacy.load("en_core_web_sm")
nlp_de = spacy.load("de_core_news_sm")


# Text preprocessing
def preprocess_text(text, language="en"):
    nlp = nlp_en if language == "en" else nlp_de
    doc = nlp(str(text))

    return [
        token.lemma_.lower()
        for token in doc
        if token.is_alpha
        and not token.is_stop
        and not token.is_punct
    ]


# Process CVs
cvs["tokens"] = cvs["Resume_str"].apply(
    lambda text: preprocess_text(text, "en")
)

# Process job descriptions
german_jds = ["JD01", "JD02", "JD04"]

jds["tokens"] = jds.apply(
    lambda row: preprocess_text(
        row["text"],
        "de" if row["jd_id"] in german_jds else "en"
    ),
    axis=1
)


# Structured section extraction
def extract_sections(text):
    sections = {
        "skills": [],
        "experience": [],
        "education": [],
        "other": []
    }

    headings = {
        "skills": [
            "technical skills", "key skills",
            "skills and abilities", "skills",
            "highlights", "requirements",
            "what you bring", "qualifikationen",
            "anforderungen", "kenntnisse", "dein profil"
        ],
        "experience": [
            "professional experience", "work experience",
            "employment history", "work history",
            "experience", "responsibilities",
            "your responsibilities", "what you will do",
            "berufserfahrung", "deine aufgaben", "aufgaben"
        ],
        "education": [
            "educational background", "academic background",
            "education", "qualifications",
            "ausbildung", "studium"
        ],
        "other": [
            "professional summary", "summary",
            "accomplishments", "certifications",
            "interests", "languages", "benefits",
            "wir bieten", "über uns"
        ]
    }

    heading_map = {
        heading: section
        for section, names in headings.items()
        for heading in names
    }

    alternatives = "|".join(
        re.escape(h)
        for h in sorted(heading_map, key=len, reverse=True)
    )

    pattern = (
        rf"(?:^|\n|[ \t]{{2,}})"
        rf"[ \t]*({alternatives})"
        rf"(?=[ \t]{{2,}}|[ \t]*:|\n|$)"
        rf"[ \t]*:?"
    )

    text = "" if pd.isna(text) else str(text)

    current_section = "other"
    last_position = 0

    for match in re.finditer(pattern, text, re.IGNORECASE):
        content = text[last_position:match.start()].strip()

        if content:
            sections[current_section].append(content)

        current_section = heading_map[match.group(1).lower()]
        last_position = match.end()

    remaining = text[last_position:].strip()

    if remaining:
        sections[current_section].append(remaining)

    return {
        section: " ".join(content)
        for section, content in sections.items()
    }


# Extract sections from CVs
cv_sections = cvs["Resume_str"].apply(extract_sections)

cvs["skills"] = cv_sections.apply(lambda x: x["skills"])
cvs["experience"] = cv_sections.apply(lambda x: x["experience"])
cvs["education"] = cv_sections.apply(lambda x: x["education"])
cvs["other_text"] = cv_sections.apply(lambda x: x["other"])


# Extract sections from job descriptions
jd_sections = jds["text"].apply(extract_sections)

jds["skills"] = jd_sections.apply(lambda x: x["skills"])
jds["experience"] = jd_sections.apply(lambda x: x["experience"])
jds["education"] = jd_sections.apply(lambda x: x["education"])
jds["other_text"] = jd_sections.apply(lambda x: x["other"])


# Save processed datasets
processed_dir = BASE_DIR / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

cvs.to_pickle(processed_dir / "cvs_processed.pkl")
jds.to_pickle(processed_dir / "jds_processed.pkl")


# Display results
print("Multilingual preprocessing completed successfully!")
print("Processed CVs:", len(cvs))
print("Processed JDs:", len(jds))

print("\nSample processed CV:")
print(cvs["tokens"].iloc[0][:20])

print("\nSample processed JD:")
print(jds["tokens"].iloc[0][:20])


# Structured section coverage
print("\nCV section extraction coverage:")

for section in ["skills", "education", "experience"]:
    count = cvs[section].str.strip().ne("").sum()
    percentage = count / len(cvs) * 100
    print(f"{section}: {count}/{len(cvs)} ({percentage:.2f}%)")

print("\nJD section extraction coverage:")

for section in ["skills", "education", "experience"]:
    count = jds[section].str.strip().ne("").sum()
    print(f"{section}: {count}/{len(jds)}")


# Verify contact-information removal
print("\nAnonymisation verification:")

email_count = cvs["Resume_str"].str.contains(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
).sum()

phone_count = cvs["Resume_str"].str.contains(
    r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"
).sum()

print("Remaining detected emails:", email_count)
print("Remaining detected phone numbers:", phone_count)
print("HTML column present:", "Resume_html" in cvs.columns)

print("\nC1 preprocessing and section extraction completed!")