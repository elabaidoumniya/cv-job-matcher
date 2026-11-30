"""Personne A : extraction des competences et entites (spaCy)."""


def extract_profile(text: str) -> dict:
    """Transforme un texte (CV ou offre) en profil structure.

    Retour :
    {
        "skills": ["python", "sql"],
        "entities": {"diplomes": [], "orgs": []},
        "lang": "fr",
    }
    TODO (A) : PhraseMatcher spaCy + data/skills.csv, detection de langue.
    """
    # --- Version provisoire ---
    return {
        "skills": ["python", "sql", "docker", "git"],
        "entities": {"diplomes": [], "orgs": []},
        "lang": "fr",
    }
