"""Test de compute_match avec de faux profils (sans attendre le code de A)."""
from src.matcher import compute_match

cv_text = "Étudiante ingénieure. Projets en Python, SQL et machine learning. Stage en data."
job_text = "Nous recherchons un data engineer maîtrisant Python, SQL, Docker et Kubernetes."

cv_profile = {"skills": ["Python", "SQL", "machine learning"], "entities": {}, "lang": "fr"}
job_profile = {"skills": ["python", "sql", "docker", "kubernetes"], "entities": {}, "lang": "fr"}

result = compute_match(cv_profile, job_profile, cv_text, job_text)
print(result)

assert 0 <= result["score"] <= 100
assert result["matched"] == ["python", "sql"]
assert result["missing"] == ["docker", "kubernetes"]
print("OK")