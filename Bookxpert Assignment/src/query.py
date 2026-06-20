import os
import google.generativeai as genai
import chromadb
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
from dotenv import load_dotenv
import config

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=api_key)

def query_rag_pipeline(user_query: str) -> dict:
    """Performs document search lookup and outputs strict contextual answers."""
    client = chromadb.PersistentClient(path=config.DB_PATH)
    embedding_fn = GoogleGenerativeAiEmbeddingFunction(
        api_key=api_key,
        model_name=config.EMBEDDING_MODEL
    )

    try:
        collection = client.get_collection(
            name="document_knowledge_base",
            embedding_function=embedding_fn
        )
    except Exception:
        return {
            "answer": "The Vector Database does not exist yet. Please run the ingestion process (`python src/ingest.py`) first.",
            "citations": []
        }

    results = collection.query(
        query_texts=[user_query],
        n_results=config.TOP_K_RETRIVAL
    )

    if not results or not results['documents'] or not results['documents'][0]:
        return {
            "answer": "I am sorry, but no matching context was found within the knowledge database.",
            "citations": []
        }

    context_blocks = []
    citations = []

    for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
        source_name = meta['source']
        page_num = meta['page']
        citation_str = f"Source: {source_name}, Page: {page_num}"
        context_blocks.append(f"[{citation_str}]\nContext: {doc}")
        citations.append(citation_str)

    context_payload = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a professional, accurate document Q&A assistant. "
        "Answer the user's question using ONLY the provided document context below. "
        "Cite the sources (filenames and pages) inline next to facts you reference. "
        "If the answer cannot be found in the context, clearly state: "
        "'I am sorry, but the provided documents do not contain the answer to your question.' "
        "Do not make up facts or use external knowledge sources."
    )

    prompt = (
        f"{system_prompt}\n\n"
        f"CONTEXT INFORMATION:\n{context_payload}\n\n"
        f"USER QUESTION: {user_query}\n\n"
        f"GROUNDED ANSWER:"
    )

    model = genai.GenerativeModel(config.GENERATION_MODEL)
    response = model.generate_content(prompt)

    return {
        "answer": response.text,
        "citations": list(set(citations))
    }