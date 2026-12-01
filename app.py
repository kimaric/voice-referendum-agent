import streamlit as st
from agent import load_database, llm_agent

st.set_page_config(page_title="Voice Referendum Agent", page_icon="📚")
st.title("2023 Voice Referendum AI Agent")
st.write("Ask a question about Australia's 2023 Indigenous Voice Referendum.")
st.caption("Pilot version • AI-generated answers may contain errors. Check the retrieved evidence. Do not enter personal information.")

@st.cache_resource
def database():
    return load_database()

with st.form("question_form"):
    question = st.text_area("Your question", max_chars=1000, placeholder="What was the purpose of the 2023 Voice Referendum?")
    submitted = st.form_submit_button("Ask Agent")
if submitted:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Searching documents and generating an answer..."):
                st.session_state.result = llm_agent(database(), question.strip())
        except Exception as exc:
            st.error(f"The agent could not complete your request ({type(exc).__name__}). Please contact the pilot test organiser.")
if "result" in st.session_state:
    result = st.session_state.result
    st.subheader("Answer")
    st.markdown(result["answer"])
    st.subheader("Retrieved evidence")
    if not result["evidence"]:
        st.info("No documents were retrieved for this answer.")
    for hit in result["evidence"]:
        with st.expander(hit["source"]):
            st.write(hit["text"])
