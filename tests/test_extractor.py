"""Tests de src/extractor.py (Personne A).

Trois CV et trois offres, avec pour chacun les competences que l'extraction
DOIT trouver et celles qu'elle ne doit PAS trouver (pieges a faux positifs).

Lancer depuis la racine du projet :  pytest -v
"""

from pathlib import Path

import pytest

from src.extractor import extract_profile, grouper_par_categorie
from src.parser import read_document

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def profils():
    """Analyse les six documents une seule fois pour tout le module."""
    documents = {
        "cv1": "cv1_data_scientist_fr.pdf",
        "cv2": "cv2_dev_web_fr.docx",
        "cv3": "cv3_devops_en.txt",
        "offre1": "offre1_data_scientist_fr.txt",
        "offre2": "offre2_dev_fullstack_fr.txt",
        "offre3": "offre3_devops_en.txt",
    }
    return {
        cle: extract_profile(read_document(FIXTURES / nom))
        for cle, nom in documents.items()
    }


# ==========================================================================
# 1. Respect du contrat (format de sortie)
# ==========================================================================

def test_structure_du_profil(profils):
    """Le dictionnaire renvoye doit toujours avoir la meme forme.

    C'est le contrat sur lequel s'appuient compute_match (Personne B) et
    generate_advice (Personne C) : il ne doit pas changer sans prevenir.
    """
    for nom, profil in profils.items():
        assert set(profil) == {"skills", "entities", "lang"}, nom
        assert isinstance(profil["skills"], list), nom
        assert all(isinstance(s, str) for s in profil["skills"]), nom
        assert profil["lang"] in ("fr", "en"), nom

        entites = profil["entities"]
        assert set(entites) == {
            "diplomes", "orgs", "durees", "annees_experience",
        }, nom
        for cle in ("diplomes", "orgs", "durees"):
            assert isinstance(entites[cle], list), f"{nom}/{cle}"
        annees = entites["annees_experience"]
        assert annees is None or isinstance(annees, int), nom


def test_competences_triees_et_uniques(profils):
    for nom, profil in profils.items():
        competences = profil["skills"]
        assert competences == sorted(competences), nom
        assert len(competences) == len(set(competences)), nom


def test_texte_vide_renvoie_un_profil_vide():
    profil = extract_profile("")

    assert profil["skills"] == []
    assert profil["entities"]["orgs"] == []
    assert profil["entities"]["annees_experience"] is None


def test_texte_sans_competence():
    profil = extract_profile(
        "J'aime la randonnee en montagne et la cuisine italienne. "
        "Le week-end, je fais du velo avec mes amis dans la foret."
    )

    assert profil["skills"] == []


# ==========================================================================
# 2. Competences attendues, document par document
# ==========================================================================

CAS_COMPETENCES = [
    # (document, doivent etre trouvees, ne doivent PAS etre trouvees)
    (
        "cv1",
        ["python", "sql", "pandas", "scikit-learn", "tensorflow", "nlp",
         "postgresql", "mongodb", "docker", "git", "power bi", "spacy",
         "machine learning", "numpy", "xgboost", "scrum", "anglais", "r"],
        ["java", "kubernetes", "php", "tableau"],
    ),
    (
        "cv2",
        ["javascript", "typescript", "react", "node.js", "php", "symfony",
         "mysql", "postgresql", "docker", "gitlab ci", "linux", "nginx",
         "html", "css", "microservices", "tdd", "agile"],
        # "tableau de bord" ne doit pas devenir l'outil BI "Tableau",
        # et le CV ne parle ni de Python ni de R.
        ["tableau", "python", "r", "kubernetes"],
    ),
    (
        "cv3",
        ["aws", "azure", "terraform", "ansible", "docker", "kubernetes",
         "jenkins", "github actions", "python", "bash", "linux", "nginx",
         "elasticsearch", "ci/cd", "go"],
        ["php", "react", "symfony", "tableau"],
    ),
    (
        "offre1",
        ["python", "pandas", "scikit-learn", "sql", "docker", "aws", "azure",
         "machine learning", "deep learning", "nlp", "spark", "airflow",
         "kubernetes", "statistiques"],
        ["react", "php", "javascript"],
    ),
    (
        "offre2",
        ["javascript", "typescript", "react", "node.js", "html", "css",
         "postgresql", "mysql", "git", "docker", "ci/cd", "graphql",
         "kubernetes", "tdd", "scrum"],
        ["python", "tensorflow", "spark"],
    ),
    (
        "offre3",
        ["aws", "gcp", "docker", "kubernetes", "terraform", "ansible",
         "python", "bash", "linux", "ci/cd", "kafka", "cybersecurite"],
        ["react", "php", "tensorflow", "go"],
    ),
]


@pytest.mark.parametrize(
    "document, attendues, interdites",
    CAS_COMPETENCES,
    ids=[cas[0] for cas in CAS_COMPETENCES],
)
def test_competences_extraites(profils, document, attendues, interdites):
    trouvees = set(profils[document]["skills"])

    manquantes = [c for c in attendues if c not in trouvees]
    assert not manquantes, f"competences non detectees dans {document} : {manquantes}"

    faux_positifs = [c for c in interdites if c in trouvees]
    assert not faux_positifs, f"faux positifs dans {document} : {faux_positifs}"


@pytest.mark.parametrize(
    "document, rappel_minimum",
    [("cv1", 15), ("cv2", 15), ("cv3", 15), ("offre1", 12), ("offre2", 12),
     ("offre3", 12)],
)
def test_assez_de_competences_detectees(profils, document, rappel_minimum):
    """Garde-fou : une regression ferait chuter le nombre de competences."""
    assert len(profils[document]["skills"]) >= rappel_minimum


# ==========================================================================
# 3. Pieges a faux positifs (cas isoles)
# ==========================================================================

@pytest.mark.parametrize(
    "texte, absente",
    [
        ("Conception du tableau de bord mensuel", "tableau"),
        ("Le tableau ci-dessous resume les resultats", "tableau"),
        ("Service R&D de l'entreprise", "r"),
        ("Il faut y aller, on go demain matin", "go"),
    ],
)
def test_mots_courants_ne_sont_pas_des_competences(texte, absente):
    """'tableau', 'R' ou 'go' en minuscules sont des mots, pas des outils."""
    assert absente not in extract_profile(texte, lang="fr")["skills"]


@pytest.mark.parametrize(
    "texte, attendue",
    [
        ("Competences : Tableau, Power BI", "tableau"),
        ("Langages : Python, R, SQL", "r"),
        ("Languages: Python, Go, Rust", "go"),
    ],
)
def test_outils_avec_majuscule_sont_reconnus(texte, attendue):
    assert attendue in extract_profile(texte, lang="fr")["skills"]


# ==========================================================================
# 4. Alias, accents et casse
# ==========================================================================

@pytest.mark.parametrize(
    "texte, attendue",
    [
        ("Experience en apprentissage automatique", "machine learning"),
        ("Maitrise du JS et du HTML", "javascript"),
        ("Traitement du langage naturel applique aux CV", "nlp"),
        ("Mise en place de l'integration continue", "ci/cd"),
        ("Developpement avec NodeJS", "node.js"),
        ("Connaissance de PostgreSQL", "postgresql"),
        ("Competences en cybersecurite", "cybersecurite"),
        ("Esprit d'analyse developpe", "esprit d'analyse"),
    ],
)
def test_alias_reconnus(texte, attendue):
    assert attendue in extract_profile(texte, lang="fr")["skills"]


@pytest.mark.parametrize(
    "variante",
    ["PYTHON", "Python", "python", "Développement PYTHON et SQL"],
)
def test_insensible_a_la_casse_et_aux_accents(variante):
    assert "python" in extract_profile(variante, lang="fr")["skills"]


def test_meme_resultat_avec_ou_sans_accents():
    """Un CV mal encode (accents perdus) doit donner le meme resultat."""
    avec = extract_profile("Competences : cybersécurité et modélisation", lang="fr")
    sans = extract_profile("Competences : cybersecurite et modelisation", lang="fr")

    assert avec["skills"] == sans["skills"]


# ==========================================================================
# 5. Entites : diplomes, organisations, durees, experience
# ==========================================================================

def test_diplomes_detectes(profils):
    diplomes_cv1 = " ".join(profils["cv1"]["entities"]["diplomes"]).lower()
    assert "master" in diplomes_cv1
    assert "licence" in diplomes_cv1

    diplomes_cv2 = " ".join(profils["cv2"]["entities"]["diplomes"]).lower()
    assert "ingénieur" in diplomes_cv2 or "bac+5" in diplomes_cv2

    diplomes_cv3 = " ".join(profils["cv3"]["entities"]["diplomes"]).lower()
    assert "bsc" in diplomes_cv3


def test_organisations_detectees(profils):
    assert "OCP Group" in profils["cv1"]["entities"]["orgs"]
    assert "Maroc Telecom" in profils["cv2"]["entities"]["orgs"]
    assert any("Fintech" in o for o in profils["cv3"]["entities"]["orgs"])


def test_organisations_sans_bruit(profils):
    """Ni intitule de poste, ni techno, ni titre de section dans les orgs."""
    indesirables = {
        "developpeur", "ingenieur", "engineer", "python", "sql", "docker",
        "competences", "formation", "missions", "tableaux",
    }
    for nom, profil in profils.items():
        for org in profil["entities"]["orgs"]:
            mots = {m.strip(",.:").lower() for m in org.split()}
            assert not (mots & indesirables), f"{nom} : organisation douteuse {org!r}"


@pytest.mark.parametrize(
    "document, annees",
    [("cv1", 2), ("cv2", 5), ("cv3", 7), ("offre1", 3), ("offre2", 3),
     ("offre3", 5)],
)
def test_annees_experience(profils, document, annees):
    assert profils[document]["entities"]["annees_experience"] == annees


@pytest.mark.parametrize(
    "texte, attendu",
    [
        ("5 ans d'experience en developpement", 5),
        ("Experience requise : 3 ans", 3),
        ("7 years of experience in cloud", 7),
        ("Minimum 10 ans d'experience", 10),
        ("Jeune diplome, premier emploi", None),
    ],
)
def test_annees_experience_cas_isoles(texte, attendu):
    assert extract_profile(texte, lang="fr")["entities"]["annees_experience"] == attendu


def test_durees_detectees(profils):
    durees_cv1 = profils["cv1"]["entities"]["durees"]
    assert any("2021" in d for d in durees_cv1)
    assert any("mois" in d.lower() for d in durees_cv1)

    durees_cv3 = profils["cv3"]["entities"]["durees"]
    assert any("present" in d.lower() for d in durees_cv3)


# ==========================================================================
# 6. Langue
# ==========================================================================

@pytest.mark.parametrize(
    "document, langue",
    [("cv1", "fr"), ("cv2", "fr"), ("cv3", "en"),
     ("offre1", "fr"), ("offre2", "fr"), ("offre3", "en")],
)
def test_langue_du_profil(profils, document, langue):
    assert profils[document]["lang"] == langue


def test_langue_forcee():
    """On peut imposer la langue (utile si la detection se trompe)."""
    assert extract_profile("Python SQL Docker", lang="en")["lang"] == "en"


# ==========================================================================
# 7. Fonction de confort pour l'interface
# ==========================================================================

def test_groupement_par_categorie(profils):
    groupes = grouper_par_categorie(profils["cv1"]["skills"])

    assert "langage" in groupes
    assert "python" in groupes["langage"]
    assert all(isinstance(v, list) for v in groupes.values())
