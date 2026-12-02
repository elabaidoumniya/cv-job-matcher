
import json
import os

from dotenv import load_dotenv
import time
from openai import OpenAI, APIConnectionError, InternalServerError, RateLimitError
load_dotenv()


def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
    )


def call_llm(prompt: str, retries: int = 3) -> str:
    """Appelle le LLM. Réessaie en cas de surcharge (503), quota (429) ou coupure réseau,
    puis essaie un modèle de secours s'il est défini dans le .env."""
    models = [os.getenv("LLM_MODEL")]
    fallback = os.getenv("LLM_FALLBACK_MODEL")
    if fallback:
        models.append(fallback)

    last_error = None
    for model in models:
        for attempt in range(retries):
            try:
                response = _get_client().chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                )
                return response.choices[0].message.content
            except (InternalServerError, RateLimitError, APIConnectionError) as e:
                last_error = e
                print(f"[advisor] {model}, tentative {attempt + 1}/{retries} : {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)   # attend 1 s, puis 2 s
    raise last_error


def build_prompt(match_result: dict, cv_profile: dict, job_profile: dict) -> str:
    lang = cv_profile.get("lang", "fr")
    return f"""Tu es un conseiller en recrutement. Tu aides un candidat à adapter son CV à une offre.

Résultat de l'analyse :
- Score de correspondance : {match_result.get('score', 0)}/100
- Compétences déjà présentes : {match_result.get('matched', [])}
- Compétences manquantes : {match_result.get('missing', [])[:8]}

Règles :
- Chaque conseil cite une compétence manquante précise et propose une action concrète
  (projet à réaliser, certification, section à ajouter au CV).
- N'invente aucune expérience que le candidat n'a pas.
- Pas de phrases génériques.
- Ne présente JAMAIS une compétence de la liste « déjà présentes » comme absente du CV.
  Tu peux t'appuyer dessus (exemple : "Vous maîtrisez déjà Docker, utilisez-le pour...").
- Les compétences à travailler doivent venir uniquement de la liste des manquantes.
Mauvais conseil : "Améliorez vos compétences techniques."
Bon conseil : "Ajoutez un projet d'API avec Docker, car l'offre exige Docker et votre CV n'en mentionne aucun."

Réponds uniquement avec un JSON de ce format, sans texte autour :
{{"summary": "2 phrases maximum",
  "suggestions": ["3 à 5 conseils"],
  "priority_skills": ["3 compétences maximum"]}}

Langue de la réponse : {lang}."""


def generate_advice(match_result: dict, cv_profile: dict, job_profile: dict) -> dict:
    try:
        raw = call_llm(build_prompt(match_result, cv_profile, job_profile))
        raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
        data = json.loads(raw)
        missing = set(match_result.get("missing", []))
        priority = [s for s in data.get("priority_skills", []) if s in missing]
        return {
            "summary": data.get("summary", ""),
            "suggestions": data.get("suggestions", []),
            "priority_skills": data.get("priority_skills", []),
        }
    except Exception as e:
        print(f"[advisor] LLM indisponible : {e}")   # utile pour débugger
        missing = match_result.get("missing", [])
        return {
            "summary": "Conseils automatiques (le LLM n'est pas disponible).",
            "suggestions": [f"Ajoutez un projet ou une formation sur {s}." for s in missing],
            "priority_skills": missing[:3],
        }