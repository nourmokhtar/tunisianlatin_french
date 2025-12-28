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
# CONFIG: FAISS dictionary
# =============================
DATA_FILE = r"rag/final_data.json"  # French–Tunisian JSON dictionary
BATCH_SIZE = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.5

# =============================
# LOAD DATA
# =============================
with open(DATA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# Precompute text lists and maps
texts_fr_to_tn = [item["french"] for item in data]
texts_tn_to_fr = [item["tunisian"] for item in data]

fr_to_tn_map = {item["french"]: item["tunisian"] for item in data}
tn_to_fr_map = {item["tunisian"]: item["french"] for item in data}

# =============================
# INIT FAISS
# =============================
model_embed = SentenceTransformer(EMBEDDING_MODEL)

def build_faiss_index(texts):
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        emb = model_embed.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        all_embeddings.append(emb)

    emb_matrix = np.vstack(all_embeddings).astype("float32")
    dim = emb_matrix.shape[1]

    index = faiss.IndexFlatIP(dim)  # cosine similarity
    index.add(emb_matrix)
    return index

print("Building FAISS indexes (this may take a moment)...")
index_fr_to_tn = build_faiss_index(texts_fr_to_tn)
index_tn_to_fr = build_faiss_index(texts_tn_to_fr)
print("FAISS indexes ready.")

def search_faiss(index, texts, query, k=5):
    query_emb = model_embed.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    distances, indices = index.search(query_emb.astype("float32"), k)

    results = []
    for i, score in zip(indices[0], distances[0]):
        if i < 0 or i >= len(texts):
            continue
        results.append({
            "text": texts[i],
            "score": float(score),
            "idx": int(i)
        })
    return results

# =============================
# OpenAI Client
# =============================
client = OpenAI(
    api_key="sk-34ef7724dde84849819a687a17406604",
    base_url="https://tokenfactory.esprit.tn/api",
    http_client=httpx.Client(verify=False)
)

# =============================
# Text normalization
# =============================
def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r'(.)\1{3,}', r'\1', text)  # loooool -> lol
    text = re.sub(r'\s+', ' ', text)
    return text

# =============================
# LLM-based intelligent chunking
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

        try:
            chunks = json.loads(raw)
            if isinstance(chunks, list):
                return [c.strip() for c in chunks if isinstance(c, str) and c.strip()]
        except Exception:
            pass

        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        if len(lines) > 1:
            return lines

    except Exception:
        pass

    # Fallbacks
    split_punct = [
        s.strip()
        for s in re.split(r'[,.!?;]\s*', text)
        if s.strip()
    ]
    if split_punct:
        return split_punct

    words = text.split()
    return [" ".join(words[i:i + 6]) for i in range(0, len(words), 6)]

# =============================
# Get dictionary hints via FAISS
# =============================
def get_dict_hints(text: str, top_k=5, threshold=SIMILARITY_THRESHOLD):
    text = re.sub(r'^\s*(fr:|tun:)\s*', '', text, flags=re.IGNORECASE).strip()
    chunks = llm_chunk_text(text)

    print(f"🟢 Chunking result: {chunks}")

    hints = []
    for c in chunks:
        results = search_faiss(index_fr_to_tn, texts_fr_to_tn, c, k=top_k)
        for r in results:
            if r["score"] >= threshold:
                match_tun = fr_to_tn_map.get(r["text"])
                if not match_tun and r["idx"] is not None:
                    try:
                        match_tun = data[r["idx"]]["tunisian"]
                    except Exception:
                        pass

                if match_tun:
                    hints.append({
                        "source": r["text"],
                        "target": match_tun,
                        "score": r["score"]
                    })

    # Deduplicate
    seen = set()
    final_hints = []
    for h in hints:
        key = (h["source"], h["target"])
        if key not in seen:
            final_hints.append(h)
            seen.add(key)

    return [
        f"{h['source']} → {h['target']} (sim={h['score']:.2f})"
        for h in final_hints
    ]

# =============================
# Semantic translation (French → Tunisian)
# =============================



# =============================
# Tunisian Expression Enhancer
def refine_tunisian(french_source: str, tunisian_text: str, hints: list) -> str:
    """
    Enhances fluency of a Tunisian sentence while respecting dictionary hints.
    """
    system_prompt = """
You are a linguistic refinement agent specialized in Tunisian Arabic (Tounsi).

STRICT RULES:
- Input is already correctly translated.
- Your job is ONLY to improve fluency and naturalness.
- DO NOT change the meaning.
- DO NOT add or remove information.
- DO NOT answer the user again.
- DO NOT use Moroccan, Algerian, or Middle Eastern words.
- Output MUST be Tunisian Arabic written in Latin characters.
- Sound like a real Tunisian speaking naturally.
- Use dictionary hints ONLY if relevant and helpful.
"""
    user_prompt = f"""
French meaning (for reference, DO NOT translate again):
{french_source}

Current Tunisian version:
{tunisian_text}

Dictionary hints (high similarity only, if relevant):
{json.dumps(hints, ensure_ascii=False, indent=2)}

Task:
Rewrite the Tunisian sentence to sound more natural and fluent,
while keeping EXACTLY the same meaning.
Output ONLY the improved Tunisian sentence.
"""

    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.25,
        max_tokens=150
    )

    return response.choices[0].message.content.strip()


def semantic_translate_fr_to_tun(text: str) -> dict:
    normalized = normalize_text(text)
    all_hints = get_dict_hints(normalized)

    # Keep only hints with sim >= 0.6
    filtered_hints = []
    for h in all_hints:
        m = re.search(r"\(sim=(0\.\d+|1\.0+)\)", h)
        if m and float(m.group(1)) >= 0.6:
            filtered_hints.append(h)

    # ❗ Step 1: initial translation using semantic + hints
    system_prompt = """
You are a professional translator specialized ONLY in Tunisian Arabic dialect (Tounsi).

STRICT RULES (MANDATORY):
- Output MUST be Tunisian Arabic written in Latin characters.
- Use vocabulary commonly spoken in Tunisia ONLY.
- DO NOT use Moroccan, Algerian, or Middle Eastern words.
- Prefer Tunisian words like: nheb, taw, win, barsha, behi, chwaya.
- Use Tunisian grammar and sentence structure.
- If unsure, choose the most widely understood Tunisian phrasing.
- Do NOT translate word-by-word; translate meaning naturally.
- If a dictionary hint has HIGH importance, you MUST use its Tunisian translation.
"""

    user_prompt = f"""
Input sentence:
{normalized}

Dictionary hints (use only if relevant, sim >= 0.6):
{json.dumps(filtered_hints, ensure_ascii=False, indent=2)}

Task:
Translate the sentence into clear Tunisian Arabic (Latin), using hints if helpful.
Do NOT include hints or scores in your output.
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
    translation = response.choices[0].message.content.strip()

    # ✨ Step 2: polish fluency using refinement agent WITH hints
    enhanced_translation = refine_tunisian(
        french_source=normalized,
        tunisian_text=translation,
        hints=filtered_hints  # important!
    )

    return {
        "raw_input": text,
        "normalized": normalized,
        "dictionary_hints": filtered_hints,
        "translation": enhanced_translation,  # already polished
    }


# =============================
# CLI
# =============================
if __name__ == "__main__":
    print("French → Tunisian semantic translator")
    while True:
        user_input = input("fr: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break

        result = semantic_translate_fr_to_tun(user_input)

        print("\ntranslation:", result["translation"])
        if result["dictionary_hints"]:
            print("hints:", result["dictionary_hints"])
        print("-" * 40)
