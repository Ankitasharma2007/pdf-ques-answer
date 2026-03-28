import streamlit as st
from app.retrieval import retrieve_docs
from app.gemini_llm import generate_answer

st.set_page_config(page_title="PDF QA", layout="centered")

st.title("📄 PDF Question Answering (Gemini)")

question = st.text_input("Ask a question from your PDFs")

if question:

    with st.spinner("Searching and generating answer..."):

        try:
            docs = retrieve_docs(question)

            answer = generate_answer(question, docs)

            st.subheader("Answer")
            st.write(answer)

        except Exception as e:
            st.error(f"Error: {e}")