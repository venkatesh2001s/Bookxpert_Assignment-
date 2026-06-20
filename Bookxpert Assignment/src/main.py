import streamlit as st
import os
from query import query_rag_pipeline
import config

st.set_page_config(page_title="Document Q&A Bot", page_icon="🤖", layout="wide")

st.title("🤖 Enterprise Document Q&A Bot")
st.subheader("Retrieval-Augmented Generation (RAG) System powered by Gemini")

st.sidebar.title("System Status")
if os.path.exists(config.DB_PATH):
    st.sidebar.success("✅ Vector Knowledge Base Active")
else:
    st.sidebar.error("❌ Knowledge Base missing. Run Ingestion Pipeline.")

st.sidebar.markdown(f"**Text Chunk Size:** `{config.CHUNK_SIZE}`")
st.sidebar.markdown(f"**Chunk Overlap:** `{config.CHUNK_OVERLAP}`")
st.sidebar.markdown(f"**Embedding Engine:** `text-embedding-004`")
st.sidebar.markdown(f"**Inference Model:** `gemini-2.5-flash`")

user_query = st.text_input("Ask a question about your uploaded documents:", placeholder="e.g., What was the net revenue growth for FY2026?")

if user_query:
    with st.spinner("Searching files and generating answer..."):
        response = query_rag_pipeline(user_query)
        
        st.markdown("### 📋 Grounded Answer")
        st.write(response["answer"])
        
        if response.get("citations"):
            st.markdown("---")
            st.markdown("#### 🔍 Verifiable Sources & Reference Documents Used:")
            for cite in response["citations"]:
                st.markdown(f"- `{cite}`")