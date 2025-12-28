import re
import json
import csv
import httpx
import nltk
from openai import OpenAI
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

# Download necessary NLTK data
nltk.download('wordnet')
nltk.download('omw-1.4')

# --- Load FAISS vector database ---
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

# Load FAISS indices
word_index = faiss.read_index("faiss_word_index.index")
sentence_index = faiss.read_index("faiss_sentence_index.index")

# Load mapping JSON (Tunisian ↔ English)
with open("word_vector_db.json", "r", encoding="utf-8") as f:
    word_db = json.load(f)
word_tunisian = word_db["tunisian"]
word_english = word_db["english"]

with open("sentence_vector_db.json", "r", encoding="utf-8") as f:
    sentence_db = json.load(f)
sentence_tunisian = sentence_db["tunisian"]
sentence_english = sentence_db["english"]

# Load embedding model used during index creation
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -------------------------
# FAISS Lookup: sentence first, fallback to word
# -------------------------
def faiss_lookup_sentence_then_words(text, sentence_threshold=0.5, word_threshold=0.5):
    results = {}
    # Encode full sentence
    embedding = embed_model.encode([text])
    D, I = sentence_index.search(np.array(embedding), 1)
    dist = float(D[0][0])
    idx = I[0][0]

    if dist <= sentence_threshold:  # strict sentence match
        results[text] = (sentence_tunisian[idx], sentence_english[idx], dist)
    else:  # fallback to word-by-word
        for w in text.split():
            if w.strip():
                emb = embed_model.encode([w])
                D_w, I_w = word_index.search(np.array(emb), 1)
                idx_w = I_w[0][0]
                dist_w = float(D_w[0][0])
                if dist_w <= word_threshold:  # strict word match
                    results[w] = (word_tunisian[idx_w], word_english[idx_w], dist_w)
    return results

# --- Helper Functions ---
def clean_translation_text(text):
    if "Final Translation:" in text:
        text = text.split("Final Translation:")[-1].strip()
    return text.strip('"').strip()

def evaluate_translation(reference, candidate):
    reference = clean_translation_text(reference)
    candidate = clean_translation_text(candidate)
    
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    smoothie = SmoothingFunction().method4
    bleu = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothie)
    meteor = meteor_score([ref_tokens], cand_tokens)
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rougeL = scorer.score(reference.lower(), candidate.lower())['rougeL'].fmeasure
    
    return {"BLEU": round(bleu, 3), "METEOR": round(meteor, 3), "ROUGE-L": round(rougeL, 3)}

# --- Setup OpenAI client ---
http_client = httpx.Client(verify=False)
client = OpenAI(
    api_key="sk-34ef7724dde84849819a687a17406604",
    base_url="https://tokenfactory.esprit.tn/api",
    http_client=http_client
)

# --- Stage 1: Normalization ---
def normalize_tunisian(text):
    text = text.lower()
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    replacements = {
        r'\b3\b': 'ع', r'\b7\b': 'ح', r'\b2\b': 'ء',
        'i3a': 'يا', '9': 'ق', 'ch': 'ش', 'gh': 'غ', 'kh': 'خ',
        'ou': 'و', 'ee': 'ي', 'aa': 'ا'
    }
    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def llm_chunk_text(text):
    """
    Ask the LLM to split a Tunisian sentence into semantically meaningful chunks.
    Returns a list of chunks.
    """
    prompt = f"""
You are an expert in Tunisian Arabic text analysis.
Split the following sentence into smaller, meaningful phrases suitable for individual translation.
- Keep each phrase concise.
- Do not lose meaning.
- Return only a Python list of strings.

Sentence: "{text}"
"""
    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300
    )
    
    # Try to parse the LLM output into a Python list
    try:
        chunks = eval(response.choices[0].message.content.strip())
        if isinstance(chunks, list):
            return chunks
        else:
            return [text]  # fallback
    except:
        return [text]  # fallback


# --- Stage 2: Meaning Extraction (strict breakdown style) ---
def meaning_agent(text, dictionary):
    words = text.split()
    dict_str = "\n".join([f"{k}: {v}" for k, v in dictionary.items()])
    prompt = f"""
You are an expert in Tunisian Arabic. Analyze this sentence in detail:

"{text}"

Context:
- Words before and after matter for meaning.
- Use the dictionary below if needed:
{dict_str}

Task:
1. Provide a **concise, natural English meaning** of the full sentence.
2. Provide a **breakdown of tricky words/phrases** and how you interpreted them.
3. Use the following output format:

**Concise, natural English meaning:**
"...."

**Breakdown and tricky words:**
- "word1" -> explanation
- "word2" -> explanation
...
"""
    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500
    )
    return response.choices[0].message.content.strip()


# --- Stage 3: Translation Generation ---
def generation_agent(meaning_text):
    prompt = f"""
You are a professional translator. Your task is to translate the following meaning into **a clear, fluent English sentence**.
Do not provide reasoning, explanations, or lists. Only output the final English sentence.

Meaning: {meaning_text}
"""
    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300
    )
    return response.choices[0].message.content.strip()

output_file = r"tunizi_translated_agents_QA.csv"

# --- Stage 4: QA Agent ---
def qa_agent(original, meaning, translation):
    prompt = f"""
Check if the translation below is accurate, complete, and faithful to the original meaning.
Original: {original}
Meaning: {meaning}
Translation: {translation}

Return only one line:
- VALID if correct.
- INVALID + reason if incorrect.
"""
    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=150
    )
    return response.choices[0].message.content.strip()


# --- Interactive Chat Loop with LLM Chunking ---
print("\n💬 === Tunisian-English Translator with Multi-Agent Pipeline ===")
print("Type 'exit' to quit.\n")

csvfile = open(output_file, 'w', newline='', encoding='utf-8')
writer = csv.writer(csvfile)
writer.writerow([
    "raw_text", "normalized", "meaning", "english_translation", 
    "QA_status", "BLEU", "METEOR", "ROUGE-L"
])

while True:
    user_input = input("\n🗣️ You (Tunisian text): ")
    if user_input.lower() in ["exit", "quit"]:
        break

    # -------------------------
    # 0. Chunk the input with LLM
    # -------------------------
    print("\n🔹 [0] LLM-based Chunking...")
    chunks = llm_chunk_text(user_input)
    print(f"📌 LLM suggested chunks: {chunks}")

    # -------------------------
    # 1. Normalization Agent
    # -------------------------
    print("\n🔹 [1] Normalization Agent Working...")
    normalized = normalize_tunisian(user_input)
    print(f"👉 Normalized Text: {normalized}")

    # -------------------------
    # 2. FAISS Lookup per chunk
    # -------------------------
    chunk_results = []
    for chunk in chunks:
        res = faiss_lookup_sentence_then_words(chunk)
        chunk_results.append(res)
    
    # Optional: print FAISS suggestions per chunk
    for i, res in enumerate(chunk_results):
        print(f"\n📘 Chunk {i+1} FAISS Suggestions:")
        for token, (term, meaning, dist) in res.items():
            print(f"  - {token} → '{term}' → {meaning} (distance={dist:.4f})")

    # -------------------------
    # 3. Meaning Extraction per chunk
    # -------------------------
    chunk_meanings = []
    for i, chunk in enumerate(chunks):
        faiss_hint = ""
        for token, (term, meaning, dist) in chunk_results[i].items():
            faiss_hint += f"{token} ≈ {term}: {meaning}\n"
        meaning_text = meaning_agent(faiss_hint + chunk, {})
        chunk_meanings.append(meaning_text)

    # Merge chunk meanings into final meaning
    final_meaning = "\n".join(chunk_meanings)
    print(f"\n📘 Extracted Meaning (merged chunks): {final_meaning}")

    # -------------------------
    # 4. Translation Agent
    # -------------------------
    print("\n📝 [4] Translation Agent Working...")
    translation = generation_agent(final_meaning)
    print(f"✅ Final English Translation: {translation}")

    # -------------------------
    # 5. QA / Validation Agent
    # -------------------------
    print("\n🔍 [5] QA / Validation Agent Checking Accuracy...")
    qa_result = qa_agent(normalized, final_meaning, translation)
    print(f"📊 QA Result: {qa_result}")

    # -------------------------
    # 6. Evaluation + Save CSV
    # -------------------------
    scores = evaluate_translation(final_meaning, translation)
    writer.writerow([
        user_input, normalized, final_meaning, translation,
        qa_result, scores["BLEU"], scores["METEOR"], scores["ROUGE-L"]
    ])

csvfile.close()
print("✅ All done! Results saved.")