"""
Streamlit entry point for the RAG Q&A tool.

Run with:
    streamlit run app/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make the project root importable when Streamlit is launched from /app.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from pipeline import RAGPipeline  # noqa: E402


st.set_page_config(
    page_title="Document Q&A System",
    page_icon="📄",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading documents and building index...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(data_dir=config.DATA_DIR)


EXAMPLE_QUESTIONS = [
    "How many days of earned leave do I get per year? Can I carry them forward?",
    "What is the target water absorption rate for floor tiles?",
    "What is the PO approval process for a purchase of INR 10 lakh?",
    "What discount can a B-grade dealer get? What is the maximum total discount allowed?",
    "What is the company’s policy on remote work?",
]


def render_sources(result) -> None:
    if not result.sources:
        return

    st.markdown("### Sources")
    for i, s in enumerate(result.sources, start=1):
        with st.expander(f"[{i}] {s.chunk.citation} - similarity={s.score:.3f}"):
            st.write(s.chunk.text)


def main() -> None:
    st.title("Document Q&A System")
    st.caption(
        "Ask questions about company policy documents. "
        "Answers are generated only from retrieved document content."
    )

    pipeline = get_pipeline()

    if not pipeline.documents:
        st.warning(
            "No .docx files found in the `data/` folder. "
            "Please add your documents and restart the app."
        )
        return

    with st.expander("Example questions"):
        for q in EXAMPLE_QUESTIONS:
            st.markdown(f"- {q}")

    with st.form("qa-form", clear_on_submit=False):
        question = st.text_input(
            "Your question",
            placeholder="e.g. What is the PO approval process for a purchase of INR 10 lakh?",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Retrieving answer..."):
            try:
                result = pipeline.ask(question)
            except Exception as e:  # noqa: BLE001
                st.error(f"Failed to generate answer: {e}")
                return

        st.markdown("### Answer")
        st.write(result.answer)
        render_sources(result)


if __name__ == "__main__":
    main()