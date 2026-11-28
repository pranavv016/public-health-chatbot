import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Use Colab's dataset folder during development.
# On Render, use the data folder included with this project.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = (
    Path("/content/wellcare_data")
    if Path("/content/wellcare_data").exists()
    else BASE_DIR / "data"
)
DATA_DIR = Path(os.getenv("WELLCARE_DATA_DIR", str(DEFAULT_DATA_DIR)))

app = FastAPI(
    title="WellCare AI API",
    description="Educational health-awareness assistant using public datasets",
    version="2.0.0",
)

# Allow the GitHub Pages frontend and optional local development origins.
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "https://pranavv016.github.io,http://localhost:8000,http://127.0.0.1:5500"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class SymptomRequest(BaseModel):
    # Kept compatible with the current index.html, which sends a list.
    symptoms: list[str] = Field(default_factory=list)
    # Optional full text can be sent by a future frontend version.
    text: Optional[str] = None


class AssessmentRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    text: Optional[str] = None
    additional_text: Optional[str] = None
    answers: dict[str, Optional[bool]] = Field(default_factory=dict)
    followup_count: int = Field(default=0, ge=0, le=10)


def find_csv(filename: str) -> Path:
    """Find a dataset CSV even if KaggleHub created an extra nested folder."""
    matches = list(DATA_DIR.rglob(filename)) if DATA_DIR.exists() else []
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {DATA_DIR}. "
            "Check that both Kaggle datasets have been downloaded."
        )
    return matches[0]


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip(" .,:;!?\t\n")


def normalize_disease(name: str) -> str:
    name = clean_text(name)
    aliases = {
        "dimorphic hemmorhoids(piles)": "dimorphic hemorrhoids",
        "dimorphic hemorrhoids": "dimorphic hemorrhoids",
        "gerd": "gastroesophageal reflux disease",
        "gastroesophageal reflux disease": "gastroesophageal reflux disease",
        "peptic ulcer diseae": "peptic ulcer disease",
        "peptic ulcer disease": "peptic ulcer disease",
    }
    return aliases.get(name, name)


# -----------------------------------------------------------------------------
# Load and prepare the five CSV files once when the API starts.
# -----------------------------------------------------------------------------
try:
    disease_data = pd.read_csv(find_csv("dataset.csv"))
    disease_description = pd.read_csv(find_csv("symptom_Description.csv"))
    symptom_severity = pd.read_csv(find_csv("Symptom-severity.csv"))
    symptom_precaution = pd.read_csv(find_csv("symptom_precaution.csv"))
    symptom2disease = pd.read_csv(find_csv("Symptom2Disease.csv"))

    disease_data["Disease_clean"] = disease_data["Disease"].apply(normalize_disease)

    symptom_columns = [c for c in disease_data.columns if c.lower().startswith("symptom_")]
    disease_symptoms: dict[str, set[str]] = {}
    for _, row in disease_data.iterrows():
        disease = row["Disease_clean"]
        values = {clean_text(row[col]) for col in symptom_columns}
        values.discard("")
        disease_symptoms.setdefault(disease, set()).update(values)

    severity_weights = {}
    for _, row in symptom_severity.iterrows():
        symptom = clean_text(row.get("Symptom", ""))
        if symptom:
            try:
                severity_weights[symptom] = float(row.get("weight", 1) or 1)
            except (TypeError, ValueError):
                severity_weights[symptom] = 1.0

    descriptions = {}
    for _, row in disease_description.iterrows():
        descriptions[normalize_disease(row.get("Disease", ""))] = str(row.get("Description", "") or "")

    precautions = {}
    precaution_columns = [c for c in symptom_precaution.columns if c.lower().startswith("precaution_")]
    for _, row in symptom_precaution.iterrows():
        disease = normalize_disease(row.get("Disease", ""))
        items = [str(row[col]).strip() for col in precaution_columns
                 if pd.notna(row.get(col)) and str(row[col]).strip()]
        precautions[disease] = items

    # Prepare Dataset 2 for nearest-text-example retrieval.
    if "label" not in symptom2disease.columns or "text" not in symptom2disease.columns:
        raise ValueError("Symptom2Disease.csv must contain 'label' and 'text' columns.")

    symptom2disease = symptom2disease.dropna(subset=["label", "text"]).copy()
    symptom2disease["label_clean"] = symptom2disease["label"].apply(normalize_disease)
    symptom2disease["text_clean"] = symptom2disease["text"].astype(str).str.strip()

    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    text_matrix = tfidf.fit_transform(symptom2disease["text_clean"])

    # All known symptom names are used to find symptoms inside natural sentences.
    known_symptoms = sorted(
        {s for symptoms in disease_symptoms.values() for s in symptoms},
        key=len,
        reverse=True,
    )

except Exception as exc:
    raise RuntimeError(
        f"WellCare AI could not load its datasets: {exc}. "
        f"Expected CSV files somewhere inside {DATA_DIR}."
    ) from exc


# -----------------------------------------------------------------------------
# Matching helpers
# -----------------------------------------------------------------------------
def extract_symptoms(user_text: str) -> set[str]:
    """Find dataset symptom phrases in the user's sentence."""
    text = clean_text(user_text)
    found = set()
    for symptom in known_symptoms:
        # Match complete phrases, not partial words.
        pattern = r"(?<![a-z0-9])" + re.escape(symptom) + r"(?![a-z0-9])"
        if re.search(pattern, text):
            found.add(symptom)
    return found


def get_text_matches(user_text: str, limit: int = 3) -> list[dict]:
    """Return closest Dataset 2 text examples; scores are similarity, not risk."""
    query = tfidf.transform([user_text])
    similarities = cosine_similarity(query, text_matrix).ravel()
    if similarities.size == 0:
        return []

    # Keep the best example for each normalized disease label.
    best_by_disease = {}
    for index, similarity in enumerate(similarities):
        label = symptom2disease.iloc[index]["label_clean"]
        if label not in best_by_disease or similarity > best_by_disease[label]["similarity"]:
            best_by_disease[label] = {
                "disease": label,
                "similarity": float(similarity),
                "matched_example": symptom2disease.iloc[index]["text_clean"],
            }

    ranked = sorted(best_by_disease.values(), key=lambda x: x["similarity"], reverse=True)
    return [item for item in ranked if item["similarity"] > 0][:limit]


def disease_details(disease: str) -> dict:
    return {
        "description": descriptions.get(disease, ""),
        "precautions": precautions.get(disease, []),
    }


# -----------------------------------------------------------------------------
# API routes
# -----------------------------------------------------------------------------

def rank_assessment_candidates(positive: set[str], negative: set[str]):
    """Rank dataset matches using reported and explicitly denied symptoms.
    This is a dataset-fit heuristic, not a clinical probability.
    """
    ranked = []

    for disease, symptoms in disease_symptoms.items():
        matched = symptoms.intersection(positive)
        contradicted = symptoms.intersection(negative)

        if not matched:
            continue

        total_weight = sum(severity_weights.get(s, 1.0) for s in symptoms) or 1.0
        matched_weight = sum(severity_weights.get(s, 1.0) for s in matched)

        recall = matched_weight / total_weight
        precision = len(matched) / max(1, len(positive))
        contradiction = len(contradicted) / max(1, len(negative))

        fit = 100 * (0.65 * recall + 0.35 * precision)
        fit *= (1 - 0.65 * contradiction)

        ranked.append({
            "disease": disease.title(),
            "dataset_match_index": round(max(0, fit), 1),
            "matched_symptoms": sorted(matched),
            "conflicting_symptoms": sorted(contradicted),
            "description": descriptions.get(disease, ""),
        })

    ranked.sort(
        key=lambda item: (
            item["dataset_match_index"],
            len(item["matched_symptoms"]),
            -len(item["conflicting_symptoms"]),
        ),
        reverse=True,
    )
    return ranked


def choose_followup_question(candidates, answered: set[str]):
    """Choose a dataset symptom that best separates candidate diseases."""
    if len(candidates) < 2:
        return None

    # Compare the top ten candidates, not the entire disease list.
    pool = candidates[:10]
    all_candidate_symptoms = set()

    for candidate in pool:
        disease_key = normalize_disease(candidate["disease"])
        all_candidate_symptoms.update(disease_symptoms.get(disease_key, set()))

    best_symptom = None
    best_information_score = 0

    for symptom in all_candidate_symptoms - answered:
        present_count = 0

        for candidate in pool:
            disease_key = normalize_disease(candidate["disease"])
            if symptom in disease_symptoms.get(disease_key, set()):
                present_count += 1

        proportion = present_count / len(pool)
        information_score = proportion * (1 - proportion)

        if information_score > best_information_score:
            best_information_score = information_score
            best_symptom = symptom

    # Avoid asking a question that barely distinguishes the candidates.
    if best_information_score < 0.08:
        return None

    return best_symptom


@app.post("/assessment/next")
def next_assessment_step(request: AssessmentRequest):
    """Return either a discriminating follow-up question or up to 3 matches."""

    parts = [str(item) for item in request.symptoms if str(item).strip()]

    if request.text and request.text.strip():
        parts.append(request.text.strip())

    if request.additional_text and request.additional_text.strip():
        parts.append(request.additional_text.strip())

    user_text = " ".join(parts).strip()

    positive = extract_symptoms(user_text)
    negative = set()

    for symptom, answer in request.answers.items():
        normalized = clean_text(symptom)
        if normalized not in known_symptoms:
            continue

        if answer is True:
            positive.add(normalized)
        elif answer is False:
            negative.add(normalized)

    # An explicitly reported symptom takes priority over an old answer.
    negative -= positive

    if not user_text and not positive:
        return {
            "done": False,
            "question": "Please describe at least one symptom you are experiencing.",
            "options": [],
            "results": [],
            "message": "You can type your symptoms in your own words.",
            "followup_count": request.followup_count,
        }

    # Basic safety escalation for potentially urgent warning signs.
    urgent_patterns = [
        r"(severe chest pain|chest pain with breathlessness)",
        r"(difficulty breathing|trouble breathing|cannot breathe)",
        r"(severe bleeding|uncontrolled bleeding)",
        r"(fainting|unconscious|unresponsive)",
        r"(seizure|convulsion)",
        r"(sudden weakness|face drooping|slurred speech)",
        r"(blue lips|severe allergic reaction)",
    ]

    if any(re.search(pattern, clean_text(user_text)) for pattern in urgent_patterns):
        return {
            "done": True,
            "question": None,
            "options": [],
            "results": [],
            "message": (
                "Your description includes a potentially urgent warning sign. "
                "Please seek urgent medical assessment now through your local "
                "emergency service or nearest emergency department. Do not wait "
                "for this questionnaire to finish. This chatbot cannot assess emergencies."
            ),
            "followup_count": request.followup_count,
            "urgent": True,
        }

    if not positive:
        return {
            "done": True,
            "question": None,
            "options": [],
            "results": [],
            "message": (
                "I could not identify a symptom from the supplied datasets. "
                "Please describe your concern in more detail or consult a qualified "
                "healthcare professional. An unrecognized symptom does not mean "
                "that nothing is wrong."
            ),
            "followup_count": request.followup_count,
        }

    candidates = rank_assessment_candidates(positive, negative)

    if not candidates:
        return {
            "done": True,
            "question": None,
            "options": [],
            "results": [],
            "message": (
                "The supplied datasets did not produce a useful match. "
                "This does not rule out a health condition. Please consult a "
                "qualified healthcare professional."
            ),
            "recognized_symptoms": sorted(positive),
            "followup_count": request.followup_count,
        }

    answered = positive | negative | {clean_text(s) for s in request.answers.keys()}
    question_count = request.followup_count

    next_symptom = None
    if question_count < 5 and len(candidates) > 1:
        next_symptom = choose_followup_question(candidates, answered)

    common_message = (
        "These are educational matches from the supplied datasets, not a medical "
        "diagnosis. The dataset match index is not a disease probability or a "
        "measure of medical risk. A healthcare professional must assess health concerns."
    )

    if next_symptom:
        return {
            "done": False,
            "question": f"Are you also experiencing {next_symptom}?",
            "question_symptom": next_symptom,
            "options": ["Yes", "No", "Not sure"],
            "results": [],
            "message": common_message,
            "recognized_symptoms": sorted(positive),
            "followup_count": question_count,
        }

    return {
        "done": True,
        "question": None,
        "options": [],
        "results": candidates[:3],
        "message": common_message,
        "recognized_symptoms": sorted(positive),
        "followup_count": question_count,
    }


@app.get("/")
def home():
    return {
        "message": "WellCare AI API is running",
        "status": "ok",
        "dataset_diseases": len(disease_symptoms),
        "known_symptoms": len(known_symptoms),
        "text_examples": len(symptom2disease),
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "datasets_loaded": True}


@app.post("/check-symptoms")
def check_symptoms(request: SymptomRequest):
    # Support both the current frontend's list and an optional full-text field.
    parts = [str(item) for item in request.symptoms if str(item).strip()]
    if request.text and request.text.strip():
        parts.append(request.text.strip())
    user_text = " ".join(parts).strip()

    if not user_text:
        raise HTTPException(status_code=400, detail="Please enter a symptom or describe your concern.")

    matched_symptoms = extract_symptoms(user_text)
    structured_results = []

    for disease, symptoms in disease_symptoms.items():
        matched = sorted(symptoms.intersection(matched_symptoms))
        if not matched:
            continue

        total_weight = sum(severity_weights.get(s, 1.0) for s in symptoms) or 1.0
        matched_weight = sum(severity_weights.get(s, 1.0) for s in matched)
        coverage = round((matched_weight / total_weight) * 100, 1)
        details = disease_details(disease)

        structured_results.append({
            "disease": disease.title(),
            "score": coverage,  # Dataset coverage only; not a probability.
            "match_type": "structured_symptom_match",
            "matched_symptoms": matched,
            "matched_symptom_count": len(matched),
            "description": details["description"],
            "precautions": details["precautions"],
        })

    structured_results.sort(
        key=lambda item: (item["matched_symptom_count"], item["score"]),
        reverse=True,
    )

    text_matches = get_text_matches(user_text)

    # If no structured symptoms were recognized, show text similarity matches.
    # Otherwise, attach the nearest text similarity as a separate field when available.
    text_score_by_disease = {item["disease"]: item for item in text_matches}
    for result in structured_results:
        key = normalize_disease(result["disease"])
        if key in text_score_by_disease:
            result["text_similarity"] = round(
                text_score_by_disease[key]["similarity"] * 100, 1
            )

    if structured_results:
        results = structured_results[:10]
        method = "structured symptom matching"
    else:
        results = []
        for item in text_matches:
            details = disease_details(item["disease"])
            results.append({
                "disease": item["disease"].title(),
                "score": round(item["similarity"] * 100, 1),
                "match_type": "text_similarity_only",
                "matched_symptoms": [],
                "description": details["description"],
                "precautions": details["precautions"],
                "matched_example": item["matched_example"],
            })
        method = "text similarity only"

    return {
        "message": (
            "These are educational matches from the supplied datasets, not a medical diagnosis. "
            "Scores describe dataset matching or text similarity; they are not disease probabilities. "
            "A qualified healthcare professional must assess health concerns."
        ),
        "method": method,
        "recognized_symptoms": sorted(matched_symptoms),
        "results": results,
    }
