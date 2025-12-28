import os
import re
import json
import httpx
import numpy as np
import difflib
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss

# =============================
# CONFIG
# =============================
DATA_FILE = r"rag/final_data.json"
BATCH_SIZE = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.5

# =============================
# LOAD DATA
# =============================
with open(DATA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

texts_fr_to_tn = [item["french"] for item in data]
texts_tn_to_fr = [item["tunisian"] for item in data]

tn_to_fr_map = {item["tunisian"]: item["french"] for item in data}
fr_to_tn_map = {item["french"]: item["tunisian"] for item in data}

# =============================
# INIT FAISS
# =============================
model_embed = SentenceTransformer(EMBEDDING_MODEL)

def build_faiss_index(texts):
    embs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        emb = model_embed.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
        embs.append(emb)
    matrix = np.vstack(embs).astype("float32")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index

print("Building FAISS indexes...")
index_fr_to_tn = build_faiss_index(texts_fr_to_tn)
index_tn_to_fr = build_faiss_index(texts_tn_to_fr)
print("FAISS indexes ready.")

def search_faiss(index, texts, query, k=5):
    q_emb = model_embed.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    dists, idxs = index.search(q_emb.astype("float32"), k)
    return [
        {"text": texts[i], "score": float(s), "idx": int(i)}
        for i, s in zip(idxs[0], dists[0])
        if 0 <= i < len(texts)
    ]

# =============================
# OpenAI Client
# =============================
client = OpenAI(
    api_key="sk-34ef7724dde84849819a687a17406604",
    base_url="https://tokenfactory.esprit.tn/api",
    http_client=httpx.Client(verify=False)
)

# =============================
# Normalization
# =============================
def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r'(.)\1{3,}', r'\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# =============================
# Chunking (UNCHANGED PROMPT)
# =============================
def llm_chunk_text(text: str):
    system_prompt = """
You are an expert text processor. Split the sentence into smaller meaningful phrases suitable for
dictionary-based semantic search. Preserve context, do not break phrases unnaturally.
Return ONLY a JSON array of strings.
"""
    user_prompt = f"Input sentence:\n{text}"

    try:
        response = client.chat.completions.create(
            model="hosted_vllm/Llama-3.1-70B-Instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
            max_tokens=200
        )
        raw = response.choices[0].message.content.strip()
        chunks = json.loads(raw)
        if isinstance(chunks, list):
            return [c.strip() for c in chunks if c.strip()]
    except Exception:
        pass

    return [s.strip() for s in re.split(r'[,.!?;]', text) if s.strip()]

# =============================
# Dictionary Hints
# =============================
def get_dict_hints(text: str, direction="T2F"):
    text = re.sub(r'^\s*(tun:|fr:)\s*', '', text, flags=re.I)
    chunks = llm_chunk_text(text)
    print(f"🟢 Chunking result: {chunks}")

    hints = []
    for c in chunks:
        if direction == "T2F":
            results = search_faiss(index_tn_to_fr, texts_tn_to_fr, c)
            for r in results:
                if r["score"] >= SIMILARITY_THRESHOLD:
                    target = tn_to_fr_map.get(r["text"])
                    if target:
                        hints.append({"source": r["text"], "target": target, "score": r["score"]})
        else:
            results = search_faiss(index_fr_to_tn, texts_fr_to_tn, c)
            for r in results:
                if r["score"] >= SIMILARITY_THRESHOLD:
                    target = fr_to_tn_map.get(r["text"])
                    if target:
                        hints.append({"source": r["text"], "target": target, "score": r["score"]})

    seen = set()
    final = []
    for h in hints:
        key = (h["source"], h["target"])
        if key not in seen:
            final.append(f"{h['source']} → {h['target']} (sim={h['score']:.2f})")
            seen.add(key)

    return final


# =============================
# Semantic Translation (PROMPTS UNCHANGED)
# =============================
def semantic_translate(text: str, direction="T2F") -> dict:
    normalized = normalize_text(text)
    dict_hints = get_dict_hints(normalized, direction)

    # Determine target language
    target_lang = "French" if direction == "T2F" else "Tunisian Arabic (Latin)"

    system_prompt = f"""
You are an expert multilingual translator specialized in Tunisian Arabic dialect.

Rules:
- Understand meaning, NOT word-by-word translation.
- Preserve full context and intent.
- Handle medical, emotional, casual, and mixed dialect naturally.
- Use dictionary hints provided if relevant.
- Do NOT hallucinate or add information.
- Translate clearly and simply into {target_lang}.
"""

    user_prompt = f"""
Input sentence:
{normalized}

Dictionary hints (optional guidance):
{json.dumps(dict_hints, ensure_ascii=False, indent=2)}

Task:
Translate the sentence into {target_lang} clearly and naturally.
"""

    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.25,
        max_tokens=300
    )

    return {
        "raw_input": text,
        "normalized": normalized,
        "dictionary_hints": dict_hints,
        "translation": response.choices[0].message.content.strip()
    }
