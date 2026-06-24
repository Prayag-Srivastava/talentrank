"""
Configuration module for TalentRank AI.

This loads environment variables and defines all project-wide settings.
We centralize everything here so no other file needs to touch .env directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv()

# Disable LangSmith if no valid key (prevents 403 errors)
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# ── API Keys ──────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ── Paths ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CANDIDATES_CSV = DATA_DIR / "candidates.csv"
JD_DIR = DATA_DIR / "job_descriptions"
OUTPUT_DIR = DATA_DIR / "output"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Create directories if they don't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
JD_DIR.mkdir(parents=True, exist_ok=True)

# ── Model Settings ────────────────────────────────────────
# Using Groq — fast and generous free tier
# Available models:
#   - "groq:llama-3.3-70b-versatile"  (best quality, slower)
#   - "groq:llama-3.1-8b-instant"     (fast, good quality)
#   - "groq:openai/gpt-oss-20b"       (alternative)
DEFAULT_MODEL = "groq:llama-3.3-70b-versatile"
FAST_MODEL = "groq:llama-3.1-8b-instant"
PARSING_TEMPERATURE = 0.0
ANALYSIS_TEMPERATURE = 0.3
CREATIVE_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096

# ── Embedding Settings ────────────────────────────────────
# HuggingFace embeddings — free, local, no API needed
# (Groq doesn't provide embeddings, so we use HF)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ── Retrieval Settings ────────────────────────────────────
TOP_K_CANDIDATES = 25      # Retrieve top 25 from vector search
FINAL_RANK_COUNT = 15      # Final ranked list size     # How many in final ranked output
SIMILARITY_THRESHOLD = 0.5 # Minimum similarity score