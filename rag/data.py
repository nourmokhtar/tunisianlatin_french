import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ----------------------------
# CONFIG
# ----------------------------
DATA_FILE = "final_data.json"

FAISS_INDEX_FR_TO_TN = "index_fr_to_tn.faiss"
FAISS_INDEX_TN_TO_FR = "index_tn_to_fr.faiss"

METADATA_FR_TO_TN = "metadata_fr_to_tn.json"
METADATA_TN_TO_FR = "metadata_tn_to_fr.json"

BATCH_SIZE = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # multilingual, good for FR + TN

# ----------------------------
# LOAD DATA
# ----------------------------
with open(DATA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# ----------------------------
# INIT MODEL
# ----------------------------
model = SentenceTransformer(EMBEDDING_MODEL)

# ----------------------------
# FUNCTION TO BUILD FAISS INDEX
# ----------------------------
def build_faiss_index(texts, metadata_file, index_file):
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        emb = model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        all_embeddings.append(emb)
        print(f"Processed {i + len(batch)} / {len(texts)} items")

    emb_matrix = np.vstack(all_embeddings).astype("float32")
    dimension = emb_matrix.shape[1]

    # Cosine similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(emb_matrix)

    # Save index + metadata
    faiss.write_index(index, index_file)
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Index saved: {index_file}")
    print(f"Metadata saved: {metadata_file}")

    return index

# ----------------------------
# BUILD INDEXES
# ----------------------------
texts_fr_to_tn = [item["french"] for item in data]
index_fr_to_tn = build_faiss_index(
    texts_fr_to_tn,
    METADATA_FR_TO_TN,
    FAISS_INDEX_FR_TO_TN
)

texts_tn_to_fr = [item["tunisian"] for item in data]
index_tn_to_fr = build_faiss_index(
    texts_tn_to_fr,
    METADATA_TN_TO_FR,
    FAISS_INDEX_TN_TO_FR
)

# ----------------------------
# SEARCH FUNCTION
# ----------------------------
def search_faiss(index, metadata, query, k=5):
    query_emb = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    distances, indices = index.search(query_emb.astype("float32"), k)
    return [metadata[i] for i in indices[0]]

# ----------------------------
# EXAMPLE USAGE
# ----------------------------
if __name__ == "__main__":

    query_fr = "J'ai mal à la tête"
    top_fr_to_tn = search_faiss(index_fr_to_tn, data, query_fr)

    print("\nFrench → Tunisian:")
    for r in top_fr_to_tn:
        print(f"{r['french']} → {r['tunisian']}")

    query_tn = "Rasi youja3"
    top_tn_to_fr = search_faiss(index_tn_to_fr, data, query_tn)

    print("\nTunisian → French:")
    for r in top_tn_to_fr:
        print(f"{r['tunisian']} → {r['french']}")
