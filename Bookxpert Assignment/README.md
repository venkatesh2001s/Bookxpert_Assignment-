# AI Engineering Assignment: Document Q&A Bot with RAG

A production-ready Retrieval-Augmented Generation (RAG) system built to eliminate LLM hallucinations and extend intelligence to internal private files.

## Technical Architecture Blueprint
1. **Extraction Layer:** Fast page extraction maps filenames and index records (`pypdf`, `python-docx`).
2. **Chunking Engine:** Recursive contextual split slicing blocks of 1000 tokens with 200 character overlaps.
3. **Semantic Mapping Vector Store:** Dense embeddings calculated using Google `text-embedding-004` stored inside a persistent standalone local instance of `ChromaDB`.
4. **Synthesis Engine:** Grounded context delivery injected using strict system prompt formatting constraints inside the `gemini-2.5-flash` generation workspace.

## Setup Instructions

### 1. Initialize Workspace & Dependencies
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install package dependencies
pip install -r requirements.txt