import os
from pypdf import PdfReader
from docx import Document
import chromadb
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
from tqdm import tqdm
from dotenv import load_dotenv
import config

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

def extract_pdf_pages(file_path: str) -> list[dict]:
    """Extracts text page-by-page from a PDF file."""
    extracted_data = []
    file_name = os.path.basename(file_path)
    try:
        reader = PdfReader(file_path)
        for index, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                clean_text = " ".join(text.split())
                extracted_data.append({
                    "text": clean_text,
                    "metadata": {"source": file_name, "page": index + 1}
                })
    except Exception as e:
        print(f"[-] Error parsing PDF {file_name}: {e}")
    return extracted_data

def extract_docx_text(file_path: str) -> list[dict]:
    """Extracts text from Word documents, simulating page segments by paragraphs."""
    extracted_data = []
    file_name = os.path.basename(file_path)
    try:
        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())
        
        # Batch paragraphs to create pseudo-pages for structured tracking
        combined_text = " ".join(full_text)
        if combined_text:
            extracted_data.append({
                "text": combined_text,
                "metadata": {"source": file_name, "page": 1}
            })
    except Exception as e:
        print(f"[-] Error parsing DOCX {file_name}: {e}")
    return extracted_data

def chunk_extracted_pages(pages: list[dict], chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """Splits page-level documents into smaller semantic overlapping chunks."""
    chunks = []
    for page in pages:
        text = page["text"]
        metadata = page["metadata"]
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunk_text = text[start:end]
            
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "chunk_range": f"{start}-{end}"
                }
            })
            start += (chunk_size - chunk_overlap)
    return chunks

def run_ingestion_pipeline():
    """Scans data directory, extracts, chunks and populates ChromaDB."""
    if not api_key:
        raise ValueError("CRITICAL: GEMINI_API_KEY missing from environment variables.")

    if not os.path.exists(config.DATA_DIR):
        os.makedirs(config.DATA_DIR)
        print(f"[*] Created empty data folder at: {config.DATA_DIR}. Drop your files here.")
        return

    all_pages = []
    files = [f for f in os.listdir(config.DATA_DIR) if f.endswith(('.pdf', '.docx'))]
    
    if not files:
        print("[-] No source documents found in data/ folder. Pipeline idle.")
        return

    print(f"[*] Found {len(files)} documents. Beginning text extraction processing...")
    for file in tqdm(files, desc="Extracting Text"):
        file_path = os.path.join(config.DATA_DIR, file)
        if file.endswith('.pdf'):
            all_pages.extend(extract_pdf_pages(file_path))
        elif file.endswith('.docx'):
            all_pages.extend(extract_docx_text(file_path))

    chunks = chunk_extracted_pages(all_pages)
    print(f"[*] Created {len(chunks)} structural chunks. Initializing Vector Database Storage...")

    client = chromadb.PersistentClient(path=config.DB_PATH)
    embedding_fn = GoogleGenerativeAiEmbeddingFunction(
        api_key=api_key,
        model_name=config.EMBEDDING_MODEL
    )

    collection = client.get_or_create_collection(
        name="document_knowledge_base",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    if len(chunks) > 0:
        ids = [f"id_{i}" for i in range(len(chunks))]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"[+] Success! Indexed {len(chunks)} chunks into Vector store at {config.DB_PATH}.")

if __name__ == "__main__":
    run_ingestion_pipeline()