"""Personne C : conseils generes par un LLM."""


def generate_advice(match_result: dict, cv_profile: dict, job_profile: dict) -> dict:
    """Envoie les resultats au LLM et retourne des conseils.

    Retour :
    {
        "summary": "Resume en une ou deux phrases",
        "suggestions": ["Conseil 1", "Conseil 2"],
        "priority_skills": ["docker"],
    }
    TODO (C) : prompt, appel du LLM (cle dans .env), sortie JSON, gestion des erreurs.
    """
    # --- Version provisoire ---
    return {
        "summary": "Conseils factices en attendant le LLM.",
        "suggestions": [f"Ajoutez un projet utilisant {s}." for s in match_result.get("missing", [])],
        "priority_skills": match_result.get("missing", [])[:3],
    }
