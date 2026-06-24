"""
Vector store management with ChromaDB.

PART 3 CONCEPT: Vector Store
─────────────────────────────
A vector store is a database that:
1. Stores documents + their embedding vectors
2. Given a query vector, finds the most similar stored vectors
3. Returns the corresponding documents

ChromaDB is lightweight, file-based, perfect for development.
For production: Pinecone, Weaviate, pgvector, etc.

The flow:
  Text → Embedding Model → Vector → ChromaDB (store)
  Query → Embedding Model → Vector → ChromaDB (search) → Similar Documents
"""

from typing import Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.rag.embeddings import get_embeddings
from src.config import CHROMA_DIR


class CandidateVectorStore:
    """
    Manages the vector store for candidate profiles.
    
    This is where semantic search happens:
    - Store: embed each candidate's profile and store in ChromaDB
    - Search: embed a JD/query and find similar candidates
    
    WHY is this better than keyword search?
    ──────────────────────────────────────
    JD says: "Experience with containerization"
    Candidate says: "Docker, Kubernetes"
    
    Keyword search: ❌ no match (different words)
    Semantic search: ✅ match (same concept)
    """
    
    def __init__(
        self,
        collection_name: str = "candidates",
        persist_directory: Optional[str] = None,
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory or str(CHROMA_DIR)
        self.embeddings = get_embeddings()
        self._vectorstore = None
    
    @property
    def vectorstore(self) -> Chroma:
        """Lazy-load the vector store."""
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
        return self._vectorstore
    
    def add_candidates(self, documents: list[Document]) -> None:
        """
        Add candidate documents to the vector store.
        
        Each document's page_content gets embedded (converted to a vector)
        and stored alongside its metadata.
        
        Args:
            documents: List of candidate Documents from the loader.
        """
        if not documents:
            return
        
        # Chroma handles embedding automatically via embedding_function
        self._vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )
    
    def search_similar(
        self,
        query: str,
        k: int = 10,
        filter_dict: Optional[dict] = None,
    ) -> list[tuple[Document, float]]:
        """
        Find candidates most similar to a query.
        
        PART 3 CONCEPT: Similarity Search
        ──────────────────────────────────
        1. `query` gets embedded into a vector
        2. ChromaDB finds the k nearest vectors
        3. Returns Documents + similarity scores
        
        The score is cosine similarity: 1.0 = identical, 0.0 = unrelated.
        
        Args:
            query: The search query (JD text, skill description, etc.)
            k: Number of results to return
            filter_dict: Optional metadata filter (e.g., {"location": "Remote"})
        
        Returns:
            List of (Document, score) tuples, sorted by similarity.
        """
        kwargs = {"k": k}
        if filter_dict:
            kwargs["filter"] = filter_dict
        
        return self.vectorstore.similarity_search_with_score(query, **kwargs)
    
    def search_mmr(
        self,
        query: str,
        k: int = 10,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ) -> list[Document]:
        """
        Maximal Marginal Relevance search.
        
        PART 3 CONCEPT: MMR
        ───────────────────
        Regular similarity search can return very similar results.
        If the top candidate is a "Python ML Engineer", you might get
        10 Python ML Engineers — missing a great "Python Backend Engineer".
        
        MMR balances:
        - Relevance to the query (you want good matches)
        - Diversity among results (you want DIFFERENT good matches)
        
        lambda_mult controls the tradeoff:
        - 1.0 = pure similarity (no diversity)
        - 0.0 = pure diversity (ignores similarity)
        - 0.5 = balanced (recommended)
        
        Args:
            query: Search query
            k: Number of results
            fetch_k: Fetch more, then re-rank for diversity
            lambda_mult: Diversity weight (0-1)
        """
        return self.vectorstore.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
        )
    
    def as_retriever(self, search_type: str = "similarity", **kwargs):
        """
        Convert to a LangChain Retriever.
        
        PART 3 CONCEPT: Retrievers
        ──────────────────────────
        A Retriever is a standard interface that takes a query string
        and returns Documents. It wraps the vector store's search methods.
        
        Why use a Retriever instead of calling search directly?
        Because Retrievers can be used in LangChain chains/agents as tools.
        
        search_type options:
        - "similarity": basic cosine similarity
        - "mmr": maximal marginal relevance (diverse results)
        - "similarity_score_threshold": only return above threshold
        """
        search_kwargs = kwargs.get("search_kwargs", {"k": 10})
        
        return self.vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )
    
    def clear(self):
        """Clear all documents from the vector store."""
        self._vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        # Delete the collection and recreate
        self._vectorstore.delete_collection()
        self._vectorstore = None