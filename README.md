# CV Agent : agent IA NLP d'analyse de CV et d'offres d'emploi

Projet d'equipe (3 personnes). L'agent extrait les competences d'un CV et d'une offre,
calcule un score de correspondance et genere des conseils avec un LLM.

## Installation
```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download fr_core_news_md
python -m spacy download en_core_web_md
cp .env.example .env             # puis ajouter la cle LLM
```

## Lancer
```bash
streamlit run app.py
pytest
```

## Repartition
| Personne | Code | Interface | Tests |
|---|---|---|---|
| A | `src/parser.py`, `src/extractor.py`, `data/skills.csv` | upload CV + offre | 3 paires CV/offre |
| B | `src/matcher.py` | affichage des resultats | 3 paires CV/offre |
| C | `src/advisor.py`, `requirements.txt`, README | zone de conseils | 3 paires CV/offre |

## Contrat entre modules (ne pas changer sans prevenir les autres)
```python
read_document(file) -> str
extract_profile(text) -> {"skills": [...], "entities": {...}, "lang": "fr"}
compute_match(cv_profile, job_profile, cv_text, job_text) -> {"score": 72.5, "matched": [...], "missing": [...]}
generate_advice(match_result, cv_profile, job_profile) -> {"summary": "...", "suggestions": [...], "priority_skills": [...]}
```

## Regles Git
- Une branche par personne : `feature/parser-extractor`, `feature/matcher`, `feature/advisor`
- Ne jamais commiter `.env` (cle API)
- `git pull` avant de commencer, petits commits, pull request vers `main`
