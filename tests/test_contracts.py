"""Verifie que chaque fonction respecte le format convenu. A lancer avec : pytest"""
from src.extractor import extract_profile
from src.matcher import compute_match
from src.advisor import generate_advice


def test_extract_profile_format():
    p = extract_profile("Python et SQL")
    assert {"skills", "entities", "lang"} <= set(p)


def test_compute_match_format():
    cv = {"skills": ["python"], "entities": {}, "lang": "fr"}
    job = {"skills": ["python", "docker"], "entities": {}, "lang": "fr"}
    r = compute_match(cv, job, "cv", "offre")
    assert {"score", "matched", "missing"} <= set(r)
    assert r["missing"] == ["docker"]


def test_generate_advice_format():
    r = {"score": 50, "matched": ["python"], "missing": ["docker"]}
    a = generate_advice(r, {}, {})
    assert {"summary", "suggestions", "priority_skills"} <= set(a)
