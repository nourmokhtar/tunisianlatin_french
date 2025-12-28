import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --- Load your dataset ---
with open("tunisian_dictionary.json", "r", encoding="utf-8") as f:
    data = json.load(f)

tunisian_texts = data["tunisian"]
english_texts = data["english"]

# Separate words and sentences
word_texts = []
word_meanings = []
sentence_texts = []
sentence_meanings = []

for tunisian, english in zip(tunisian_texts, english_texts):
    tunisian = tunisian.strip()
    english = english.strip()
    if " " in tunisian:  # Treat as sentence
        sentence_texts.append(tunisian)
        sentence_meanings.append(english)
    else:  # Treat as word
        word_texts.append(tunisian)
        word_meanings.append(english)

print(f"Words: {len(word_texts)}, Sentences: {len(sentence_texts)}")

# --- Load embedding model ---
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# --- Word embeddings & FAISS index ---
word_embeddings = embed_model.encode(word_texts, convert_to_numpy=True)
dim = word_embeddings.shape[1]
word_index = faiss.IndexFlatL2(dim)
word_index.add(word_embeddings)

# Save word FAISS index
faiss.write_index(word_index, "faiss_word_index.index")

# Save word mapping
word_db = {"tunisian": word_texts, "english": word_meanings}
with open("word_vector_db.json", "w", encoding="utf-8") as f:
    json.dump(word_db, f, ensure_ascii=False, indent=2)

# --- Sentence embeddings & FAISS index ---
sentence_embeddings = embed_model.encode(sentence_texts, convert_to_numpy=True)
sentence_index = faiss.IndexFlatL2(dim)
sentence_index.add(sentence_embeddings)

# Save sentence FAISS index
faiss.write_index(sentence_index, "faiss_sentence_index.index")

# Save sentence mapping
sentence_db = {"tunisian": sentence_texts, "english": sentence_meanings}
with open("sentence_vector_db.json", "w", encoding="utf-8") as f:
    json.dump(sentence_db, f, ensure_ascii=False, indent=2)

print("✅ Word and sentence FAISS indices created successfully.")
