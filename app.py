"""Interface Streamlit : lancer avec  streamlit run app.py"""
import streamlit as st

from src.parser import DocumentError, read_document
from src.extractor import extract_profile, grouper_par_categorie
from src.matcher import compute_match
from src.advisor import generate_advice

st.set_page_config(page_title="CV Agent", page_icon="📄")
st.title("📄 Agent d'analyse de CV et d'offres d'emploi")


# --- Outils d'affichage (Personne A) ---
# Le cache evite de relire le PDF et de relancer spaCy a chaque interaction.
@st.cache_data(show_spinner=False)
def lire_cv(contenu: bytes, nom: str) -> str:
    return read_document(contenu, filename=nom)


@st.cache_data(show_spinner=False)
def analyser(texte: str) -> dict:
    return extract_profile(texte)


def afficher_profil(profile: dict, titre: str) -> None:
    """Affiche les competences par categorie et les entites extraites."""
    entities = profile["entities"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Competences", len(profile["skills"]))
    c2.metric("Langue", profile["lang"].upper())
    annees = entities["annees_experience"]
    c3.metric("Experience", f"{annees} ans" if annees else "—")

    st.markdown(f"**Competences detectees dans {titre}**")
    for categorie, competences in grouper_par_categorie(profile["skills"]).items():
        st.markdown(f"*{categorie}* : {', '.join(competences)}")

    with st.expander("Entites extraites (diplomes, organisations, durees)"):
        if entities["diplomes"]:
            st.markdown("**Diplomes**")
            for diplome in entities["diplomes"]:
                st.markdown(f"- {diplome}")
        if entities["orgs"]:
            st.markdown("**Organisations** : " + ", ".join(entities["orgs"]))
        if entities["durees"]:
            st.markdown("**Periodes** : " + ", ".join(entities["durees"]))
        if not any(entities[k] for k in ("diplomes", "orgs", "durees")):
            st.caption("Aucune entite detectee.")


# --- Entree (Personne A) ---
cv_file = st.file_uploader("Deposez votre CV (PDF ou DOCX)", type=["pdf", "docx", "txt"])
job_text = st.text_area("Collez l'offre d'emploi", height=200)

if st.button("Analyser"):
    if not cv_file:
        st.warning("Il manque le CV.")
    elif not job_text.strip():
        st.warning("Il manque le texte de l'offre.")
    else:
        try:
            with st.spinner("Lecture du CV..."):
                cv_text = lire_cv(cv_file.getvalue(), cv_file.name)
        except DocumentError as erreur:
            st.error(f"Impossible de lire le CV : {erreur}")
            st.stop()

        if len(cv_text) < 100:
            st.error(
                "Le CV ne contient presque pas de texte. S'il s'agit d'un PDF "
                "scanne (une image), il faudrait une etape d'OCR : exportez "
                "plutot votre CV en PDF depuis Word."
            )
            st.stop()

        with st.spinner("Analyse NLP du CV et de l'offre..."):
            cv_profile = analyser(cv_text)
            job_profile = analyser(job_text)

        # Streamlit relance tout le script a chaque clic : on garde les
        # resultats en session pour qu'ils survivent aux onglets et aux
        # depliants ci-dessous.
        st.session_state.update(
            cv_text=cv_text, job_text=job_text,
            cv_profile=cv_profile, job_profile=job_profile,
        )

if "cv_profile" in st.session_state:
    cv_text = st.session_state.cv_text
    job_text = st.session_state.job_text
    cv_profile = st.session_state.cv_profile
    job_profile = st.session_state.job_profile

    if cv_profile["lang"] != job_profile["lang"]:
        st.info(
            f"Le CV est en {cv_profile['lang'].upper()} et l'offre en "
            f"{job_profile['lang'].upper()} : la comparaison reste possible "
            "avec un modele multilingue."
        )

    st.divider()
    st.subheader("Extraction")
    onglet_cv, onglet_offre, onglet_texte = st.tabs(["CV", "Offre", "Texte lu"])
    with onglet_cv:
        afficher_profil(cv_profile, "le CV")
    with onglet_offre:
        afficher_profil(job_profile, "l'offre")
    with onglet_texte:
        st.caption("Le CV tel que l'agent le lit, apres nettoyage.")
        st.text_area("CV", cv_text, height=250, disabled=True,
                     label_visibility="collapsed")

    st.divider()

    # --- Resultats (Personne B) ---
    result = compute_match(cv_profile, job_profile, cv_text, job_text)
    st.metric("Score de correspondance", f"{result['score']} / 100")
    col1, col2 = st.columns(2)
    col1.subheader("Competences presentes")
    col1.write(result["matched"])
    col2.subheader("Competences manquantes")
    col2.write(result["missing"])

    st.divider()

    # --- Conseils (Personne C) ---
    advice = generate_advice(result, cv_profile, job_profile)
    st.subheader("Conseils")
    st.write(advice["summary"])
    for s in advice["suggestions"]:
        st.markdown(f"- {s}")
