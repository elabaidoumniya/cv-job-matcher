"""Interface Streamlit : lancer avec  streamlit run app.py"""
import streamlit as st

from src.parser import read_document
from src.extractor import extract_profile
from src.matcher import compute_match
from src.advisor import generate_advice

st.set_page_config(page_title="CV Agent", page_icon="📄")
st.title("📄 Agent d'analyse de CV et d'offres d'emploi")

# --- Entree (Personne A) ---
cv_file = st.file_uploader("Deposez votre CV (PDF ou DOCX)", type=["pdf", "docx"])
job_text = st.text_area("Collez l'offre d'emploi", height=200)

if st.button("Analyser") and cv_file and job_text.strip():
    cv_text = read_document(cv_file)
    cv_profile = extract_profile(cv_text)
    job_profile = extract_profile(job_text)

    # --- Resultats (Personne B) ---
    result = compute_match(cv_profile, job_profile, cv_text, job_text)
    st.metric("Score de correspondance", f"{result['score']} / 100")
    col1, col2 = st.columns(2)
    col1.subheader("Competences presentes")
    col1.write(result["matched"])
    col2.subheader("Competences manquantes")
    col2.write(result["missing"])

    # --- Conseils (Personne C) ---
    advice = generate_advice(result, cv_profile, job_profile)
    st.subheader("Conseils")
    st.write(advice["summary"])
    for s in advice["suggestions"]:
        st.markdown(f"- {s}")
