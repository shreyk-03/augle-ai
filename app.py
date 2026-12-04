"""Optional Streamlit UI for the RAG data auditor.

Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from llm_auditor import DEFAULT_COCO, DEFAULT_LOG, RAGAuditor

st.set_page_config(page_title="Robotic Arm Dataset Auditor", layout="wide")
st.title("Robotic Arm Dataset Auditor")
st.caption("RAG over COCO annotations + training logs, with deterministic tool calls.")


@st.cache_resource(show_spinner="Building index...")
def load_auditor(use_fallback: bool) -> RAGAuditor:
    return RAGAuditor(DEFAULT_COCO, DEFAULT_LOG, force_fallback=use_fallback)


with st.sidebar:
    fallback = st.checkbox("Use hashing fallback embedder", value=False,
                           help="Skip Sentence-Transformers (offline mode)")
    st.code("streamlit run app.py", language="bash")

if not Path(DEFAULT_COCO).exists():
    st.error("Missing data/annotations/instances.json. Run collect_and_annotate.py first.")
    st.stop()

auditor = load_auditor(fallback)
llm_on = bool(auditor.llm and auditor.llm.available)
st.caption(f"Answer mode: {'hosted LLM tool-calling' if llm_on else 'offline deterministic'}")

examples = [
    "Are there suspiciously small bounding boxes?",
    "What is the class distribution and is the dataset imbalanced?",
    "How did validation loss evolve over epochs?",
    "Find images where the robotic arm covers most of the frame.",
]
query = st.text_input("Ask about the dataset", value=examples[0])
cols = st.columns(len(examples))
for col, example in zip(cols, examples):
    if col.button(example, use_container_width=True):
        query = example

if query:
    result = auditor.ask(query)
    st.subheader("Answer")
    st.write(result["answer"])
    if result["tool_calls"]:
        st.subheader("Tool calls")
        st.json(result["tool_calls"])
    st.subheader("Retrieved context")
    for src, score in result["sources"]:
        with st.expander(f"{src['doc_id']} — score {score:.3f}"):
            st.write(src["text"])
