import os

# Base Directory Configurations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(BASE_DIR, "db")

# Model Architecture Settings
EMBEDDING_MODEL = "models/text-embedding-004"
GENERATION_MODEL = "gemini-2.5-flash-preview-09-2025"

# RAG Hyperparameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RETRIVAL = 4