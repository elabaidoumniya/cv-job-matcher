"""matcher.py : Personne B - matching sémantique et scoring.

Contrat :
    compute_match(cv_profile, job_profile, cv_text, job_text) -> dict
    {"score": float (0-100), "matched": [...], "missing": [...]}

Score global = W_SKILLS * taux de compétences + W_SEMANTIC * similarité sémantique
"""
import numpy as np

W_SKILLS = 0.6      # poids du taux de compétences de l'offre présentes dans le CV
W_SEMANTIC = 0.4    # poids de la similarité cosinus des embeddings
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # FR + EN
CHUNK_WORDS = 100   # ce modèle tronque vers 128 tokens : on découpe les longs textes

_model = None


def _get_model():
    """Chargement paresseux (le modèle n'est chargé qu'une fois)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _normalize(skills):
    """Minuscules, sans espaces superflus, sans doublons (ordre conservé)."""
    seen, out = set(), []
    for s in skills or []:
        s = str(s).strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _embed(text):
    """Embedding d'un texte long = moyenne des embeddings de ses morceaux."""
    words = (text or "").split()
    if not words:
        return None
    chunks = [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)]
    vecs = _get_model().encode(chunks, normalize_embeddings=True)
    mean = vecs.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm else None


def semantic_similarity(cv_text, job_text):
    """Similarité cosinus entre 0 et 1."""
    a, b = _embed(cv_text), _embed(job_text)
    if a is None or b is None:
        return 0.0
    return float(np.clip(np.dot(a, b), 0.0, 1.0))


def compute_match(cv_profile, job_profile, cv_text, job_text):
    cv_skills = _normalize(cv_profile.get("skills"))
    job_skills = _normalize(job_profile.get("skills"))

    matched = [s for s in job_skills if s in set(cv_skills)]
    missing = [s for s in job_skills if s not in set(cv_skills)]

    skill_rate = len(matched) / len(job_skills) if job_skills else 0.0
    semantic = semantic_similarity(cv_text, job_text)

    if job_skills:
        score = 100 * (W_SKILLS * skill_rate + W_SEMANTIC * semantic)
    else:  # offre sans compétence détectée : on ne se fie qu'au sémantique
        score = 100 * semantic

    return {
        "score": round(score, 1),
        "matched": matched,
        "missing": missing,
    }
