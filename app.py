
import streamlit as st

from agent import load_database, llm_agent
from research_tools import list_countries

st.set_page_config(
    page_title="Indigenous Governance Atlas",
    page_icon="🌏",
    layout="wide"
)

ui_language = st.sidebar.radio(
    "Interface language / 화면 언어",
    ["English", "한국어"]
)

is_korean = ui_language == "한국어"

st.title(
    "세계 원주민 거버넌스 아틀라스"
    if is_korean
    else "Indigenous Governance Atlas"
)

st.subheader(
    "Global Indigenous Constitutional "
    "and Legislative Research Agent"
)

st.write(
    "Explore and compare how Indigenous peoples "
    "around the world are recognised, represented "
    "and protected through constitutions, "
    "legislation and political institutions."
)

st.caption(
    "Understanding Indigenous rights, "
    "representation, governance and political power."
)

@st.cache_resource
def database():
    return load_database()


collection = database()

available = [
    c for c in list_countries(collection)
    if c != "international"
]

language = st.selectbox(
    "Response language / 답변 언어",
    [
        "Auto / 자동",
        "English",
        "한국어"
    ]
)

# Choose the research mode
mode = st.radio(
    "What would you like to do?",
    ["Ask", "Explore", "Compare"],
    horizontal=True
)


# Choose countries
countries = st.multiselect(
    "Select countries",
    options=available,
    format_func=lambda x: (
        x.replace("_", " ").title()
    )
)


# Choose research topics
topics = st.multiselect(
    "Research topics (optional)",
    [
        "Historical background",
        "Constitutional recognition",
        "Legislation",
        "Political representation",
        "Self-determination",
        "Land and resource rights",
        "Political challenges"
    ]
)


# Question box
question = st.text_area(
    "Your question",
    placeholder=(
        "How are Indigenous peoples "
        "recognised in the constitution?"
    ),
    height=120
)


if st.button(
    "Start research",
    type="primary"
):

    st.session_state.pop("result", None)

    if not countries:

        st.warning("Select at least one country.")

    elif mode == "Compare" and len(countries) < 2:

        st.warning(
            "Select at least two countries."
        )

    elif mode == "Ask" and not question.strip():

        st.warning("Please enter a question.")

    else:

        if mode == "Explore" and not question.strip():

            question = (
                "Provide an accessible overview "
                "of Indigenous constitutional "
                "recognition, legislation, "
                "representation and political "
                "challenges."
            )

        elif mode == "Compare" and not question.strip():

            question = (
                "Compare Indigenous constitutional "
                "recognition, legislation and "
                "political representation."
            )

        objective = (
            f"Research mode: {mode}\n"
            f"Countries: {countries}\n"
            f"Topics: {topics}\n"
            f"Response language: {language}\n"
            f"Question: {question}"
        )

        try:

            with st.status(
                "Conducting research...",
                expanded=True
            ) as status:

                result = llm_agent(
                    collection,
                    objective,
                    countries=countries,
                    on_event=st.write
                )

                st.session_state.result = result

                status.update(
                    label="Research run finished",
                    state="complete"
                )

        except Exception as exc:

            st.error(
                f"Research failed: "
                f"{type(exc).__name__}"
            )


# Display research results
if "result" in st.session_state:

    result = st.session_state.result

    if not result["complete"]:
        st.warning(
            "Research is incomplete. "
            "Some evidence may be missing."
        )

    st.header(
    "연구 결과"
    if is_korean
    else "Research findings"
)

    st.markdown(result["answer"])

    st.download_button(
        "Download research report",
        data=result["answer"],
        file_name="research_report.md",
        mime="text/markdown"
    )

    st.header("Evidence coverage")

    for country, info in result["coverage"].items():

        st.write(
            country.replace("_", " ").title(),
            "-",
            info["source_count"],
            "source files"
        )

    st.header("Retrieved evidence")

    for hit in result["evidence"]:

        with st.expander(hit["source"]):

            st.write(hit["text"])

    with st.expander("Agent execution log"):

        for message in result["logs"]:

            st.write(message)
