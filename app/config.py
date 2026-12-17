"""All settings in one place. Each one can be changed with an environment variable."""
import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5435/rag")
COLLECTION = os.getenv("COLLECTION", "northgate")          # prefix of the PGVector collection names

# embedding model used when nothing else is chosen; "make swap-model" changes the ACTIVE one (stored in the DB)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "   # bge needs this on queries

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))          # characters (300 tokens, model limit is 512)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))     # 1-2 sentences repeated between chunks

CANDIDATES = int(os.getenv("CANDIDATES", "50"))            # chunks each retriever returns before fusion
RRF_C = 60                                                 # the "k" constant of Reciprocal Rank Fusion
WEIGHTED_ALPHA = float(os.getenv("WEIGHTED_ALPHA", "0.4"))   # weighted mode: vector weight (0.4 = best in the alpha sweep)
CODE_BM25_WEIGHT = float(os.getenv("CODE_BM25_WEIGHT", "2.0"))   # BM25 weight when the query looks like a code
SUPERSEDED_PENALTY = float(os.getenv("SUPERSEDED_PENALTY", "0.5"))  # old versions keep half their score
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.62"))  # below this -> "low confidence"

RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_TOP = int(os.getenv("RERANK_TOP", "20"))            # how many fused results the cross-encoder re-scores

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
