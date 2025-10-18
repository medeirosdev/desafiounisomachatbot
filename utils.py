# utils.py
import re
import chromadb
from openai import OpenAI


# ---- ChromaDB ----
def get_chroma_collection(persist_dir: str, name: str):
    """Obtém ou cria uma coleção no ChromaDB persistente (SQLite)."""
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(name=name)


# ---- Embeddings ----
def embed_text(client: OpenAI, model: str, text: str):
    """Gera o embedding de um texto usando a API da OpenAI."""
    return client.embeddings.create(model=model, input=text).data[0].embedding


# ---- Retrieval (busca vetorizada) ----
def retrieve_chunks(collection, query_vec, k=6):
    """Busca os k chunks mais relevantes no banco vetorizado."""
    res = collection.query(query_embeddings=[query_vec], n_results=k)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    ids = res.get("ids", [[]])[0]
    dists = res.get("distances", [[]])[0] if "distances" in res else [None] * len(docs)

    hits = []
    for i, doc in enumerate(docs):
        hits.append({
            "id": ids[i],
            "document": doc,
            "metadata": metas[i] if i < len(metas) and metas[i] else {},
            "score": dists[i],
            "snippet": doc[:400] + ("..." if len(doc) > 400 else "")
        })
    return hits


def build_context(hits, max_chars=9000):
    """Constrói o contexto para enviar ao modelo, limitado por número de caracteres."""
    used = []
    parts = []
    total = 0
    for h in hits:
        block = f"[DOC] {h['document']}\n[FONTE: {h['metadata'].get('title', '')} | {h['metadata'].get('source', '')}]\n\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        used.append(h)
        total += len(block)
    return "".join(parts), used


# ---- Moderação (Guard Rails) ----
def _serialize_moderation_result(resp):
    """Serializa resposta da API de moderação da OpenAI."""
    r = resp.results[0]

    def to_dict(x):
        if hasattr(x, "model_dump"):
            return x.model_dump()
        try:
            return dict(x)
        except Exception:
            return {k: getattr(x, k) for k in dir(x) if not k.startswith("_") and isinstance(getattr(x, k), (bool, float, int, str, dict))}

    cats = to_dict(r.categories)
    scores = to_dict(r.category_scores)
    return {
        "flagged": bool(getattr(r, "flagged", False)),
        "categories": cats,
        "category_scores": scores
    }


def check_moderation_in(client: OpenAI, text: str):
    """Checa moderação da entrada (pergunta do usuário)."""
    resp = client.moderations.create(model="omni-moderation-latest", input=text)
    data = _serialize_moderation_result(resp)
    if data["flagged"]:
        return {
            "allowed": False,
            "message": "Conteúdo não permitido pela política.",
            "details": data
        }
    return {"allowed": True, "details": data}


def check_moderation_out(client: OpenAI, text: str):
    """Checa moderação da saída (resposta do chatbot)."""
    resp = client.moderations.create(model="omni-moderation-latest", input=text)
    data = _serialize_moderation_result(resp)
    if data["flagged"]:
        return {
            "allowed": False,
            "message": "Bloqueado pela política de saída.",
            "details": data
        }
    return {"allowed": True, "details": data}


# ---- Normalização de Texto ----
def normalize_text(s: str) -> str:
    """Remove caracteres especiais e espaços extras."""
    s = s or ""
    s = s.replace("\u200b", "")  # zero-width space
    s = re.sub(r"\s+", " ", s).strip()
    return s


def approx_token_count(s: str) -> int:
    """Estimativa grosseira de contagem de tokens (1 token ~ 4 chars)."""
    return max(1, len(s) // 4)
