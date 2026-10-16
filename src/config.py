"""
Centralized configuration for the AI Document Summarizer.
Edit these values or override them with environment variables.
"""
import os


# ── Paths ─────────────────────────────────────────────────────
# Anchor all relative paths to the project root (parent of src/),
# so the server starts correctly regardless of the launch CWD.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SRC_DIR)


def _resolve_path(path: str) -> str:
    """Make a path absolute, relative to the project root."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# ── Server ────────────────────────────────────────────────────
HOST = os.getenv("APP_HOST", "0.0.0.0")          # 0.0.0.0 = accessible on LAN
PORT = int(os.getenv("APP_PORT", "8000"))

# ── CORS (Cross-Origin Resource Sharing) ──────────────────────
# Allow any origin by default so external apps, mobile apps,
# React/Vue frontends, etc. can call the API freely.
# NOTE: a wildcard origin ("*") is never combined with credentials
# (see server.py) — browsers reject that combination anyway, so
# credentialed access requires explicit origins:
# e.g. APP_CORS_ORIGINS=https://mysite.com,http://localhost:3000
CORS_ORIGINS = os.getenv("APP_CORS_ORIGINS", "*").split(",")

# ── Model ─────────────────────────────────────────────────────
MODEL_PATH = os.getenv("APP_MODEL_PATH", "models/final")
FALLBACK_MODEL = "t5-small"   # downloaded from HuggingFace if local missing

# ── Upload ────────────────────────────────────────────────────
UPLOAD_DIR = _resolve_path(os.getenv("APP_UPLOAD_DIR", "uploads"))
STATIC_DIR = _resolve_path("static")
MAX_UPLOAD_MB = int(os.getenv("APP_MAX_UPLOAD_MB", "25"))

# ── Summarization ────────────────────────────────────────────
MAX_CHUNK_WORDS = 350         # words per section chunk
MAX_SUMMARY_LENGTH = 150      # max tokens in generated summary
MAX_SECTION_SUMMARY = 120     # max tokens per section summary

# ── File support ──────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".text", ".md"}
