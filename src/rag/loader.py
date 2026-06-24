"""
Document loaders for candidate and JD data.
"""

import pandas as pd
from pathlib import Path
from typing import Optional
from langchain_core.documents import Document
from src.config import CANDIDATES_CSV, JD_DIR


def load_candidates_as_documents(
    file_path: Optional[str] = None,
    text_columns: Optional[list[str]] = None,
) -> list[Document]:
    """
    Load candidates from CSV as Documents.
    
    Prefers the 'profile_text' column (rich representation) if available.
    Falls back to combining text columns otherwise.
    """
    path = file_path or str(CANDIDATES_CSV)
    df = pd.read_csv(path)
    
    # Detect ID column
    id_cols = [c for c in df.columns if 'id' in c.lower()]
    id_col = id_cols[0] if id_cols else None
    
    documents = []
    for idx, row in df.iterrows():
        # Use profile_text if available (from real dataset prep)
        if "profile_text" in df.columns and pd.notna(row.get("profile_text")):
            page_content = str(row["profile_text"])
        else:
            # Fallback: combine text columns
            if text_columns is None:
                text_columns = df.select_dtypes(include=["object"]).columns.tolist()
            text_parts = []
            for col in text_columns:
                value = row[col]
                if pd.notna(value):
                    text_parts.append(f"{col}: {value}")
            page_content = "\n".join(text_parts)
        
        # Metadata — only include simple fields, skip profile_text (too long)
        metadata = {
            "source": path,
            "row_index": idx,
            "type": "candidate",
        }
        
        if id_col:
            metadata["candidate_id"] = str(row[id_col])
        
        # Add key fields to metadata (skip long text fields)
        skip_cols = {"profile_text", "summary"}
        for col in df.columns:
            if col in skip_cols:
                continue
            if pd.notna(row[col]):
                value = row[col]
                # ChromaDB only accepts str, int, float, bool in metadata
                if isinstance(value, (str, int, float, bool)):
                    metadata[col] = value
                else:
                    metadata[col] = str(value)
        
        documents.append(Document(
            page_content=page_content,
            metadata=metadata,
        ))
    
    return documents


def load_jd_as_document(jd_text: str, jd_name: str = "job_description") -> Document:
    """Convert JD text to Document."""
    return Document(
        page_content=jd_text,
        metadata={"source": jd_name, "type": "job_description"}
    )


def load_jd_from_file(file_path: str | Path) -> Document:
    """Load JD from text file."""
    path = Path(file_path)
    return load_jd_as_document(path.read_text(encoding="utf-8"), jd_name=path.stem)


def load_all_jds(directory: Optional[str] = None) -> list[Document]:
    """Load all JDs from a directory."""
    jd_dir = Path(directory) if directory else JD_DIR
    return [load_jd_from_file(p) for p in jd_dir.glob("*.txt")]