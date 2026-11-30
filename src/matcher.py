"""Personne B : similarite semantique et score de correspondance."""


def compute_match(cv_profile: dict, job_profile: dict, cv_text: str, job_text: str) -> dict:
    """Compare le CV a l'offre.

    Retour :
    {
        "score": 72.5,          # sur 100
        "matched": ["python"],  # competences de l'offre presentes dans le CV
        "missing": ["docker"],  # competences de l'offre absentes du CV
    }
    TODO (B) : embeddings (sentence-transformers) + similarite cosinus
    + taux de competences communes, puis formule du score.
    """
    cv_skills = set(cv_profile.get("skills", []))
    job_skills = set(job_profile.get("skills", []))
    matched = sorted(cv_skills & job_skills)
    missing = sorted(job_skills - cv_skills)
    # --- Score provisoire : seulement le taux de competences communes ---
    score = round(100 * len(matched) / len(job_skills), 1) if job_skills else 0.0
    return {"score": score, "matched": matched, "missing": missing}
