import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("STUDYASSIST_DATA", "./data")).resolve()
DB_PATH = DATA_DIR / "studyassist.db"
FILES_DIR = DATA_DIR / "files"
SECRET_KEY = os.environ.get("STUDYASSIST_SECRET", "dev-secret-change-me")
MAX_PDF_BYTES = 20 * 1024 * 1024          # RF-03
TOKEN_TTL_SECONDS = 7 * 24 * 3600
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
TOP_K = 5
# Limiar de similaridade abaixo do qual o sistema declara falta de informação (RF-11)
MIN_SCORE = float(os.environ.get("STUDYASSIST_MIN_SCORE", "0.12"))
PROMPT_VERSION = "v1.0"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
GEMINI_EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
AI_TIMEOUT = 30.0
AI_RETRIES = 2
# "gemini" usa a API do Google; "mock" usa o provedor local determinístico (testes/demonstração sem chave)
AI_PROVIDER = os.environ.get("AI_PROVIDER", "gemini" if GEMINI_API_KEY else "mock")
