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

# --- File paths ---
output_file = r"tunizi_translated_agents_QA.csv"
dictionary_file = r"C:\Users\Lenovo-Thinkpad\Downloads\llm\augmented_tunisian.json"

# --- Load dictionary JSON (list -> dict) ---
with open(dictionary_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Convert JSON list to dict: tunisian text -> english meaning
dialect_dict = {item["tunisian"]: item["english"] for item in data}


# --- Stage 1.5: Dictionary chunk lookup before normalization ---
def dictionary_lookup_chunks(text, dictionary):
    """
    For each word or multi-word chunk, check if it's in the dictionary.
    Return:
      - known_meanings: list of meanings found in dictionary
      - unknown_text: text of words not found in dictionary (to send to LLM)
    """
    words = text.split()
    known_meanings = []
    unknown_words = []

    i = 0
    while i < len(words):
        found = False
        # Try 3-word chunk
        if i + 2 < len(words):
            chunk = " ".join(words[i:i+3])
            meaning = dictionary.get(chunk)
            if meaning:
                known_meanings.append(f"{chunk} -> {meaning}")
                i += 3
                continue
        # Try 2-word chunk
        if i + 1 < len(words):
            chunk = " ".join(words[i:i+2])
            meaning = dictionary.get(chunk)
            if meaning:
                known_meanings.append(f"{chunk} -> {meaning}")
                i += 2
                continue
        # Single word
        word = words[i]
        meaning = dictionary.get(word)
        if meaning:
            known_meanings.append(f"{word} -> {meaning}")
        else:
            unknown_words.append(word)
        i += 1

    unknown_text = " ".join(unknown_words)
    return known_meanings, unknown_text

# --- Helper Functions ---
def clean_translation_text(text):
    """Strip extra labels and quotes from translation for evaluation."""
    if "Final Translation:" in text:
        text = text.split("Final Translation:")[-1].strip()
    return text.strip('"').strip()

def evaluate_translation(reference, candidate):
    """
    Evaluate translation using BLEU, METEOR, ROUGE-L
    """
    reference = clean_translation_text(reference)
    candidate = clean_translation_text(candidate)
    
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    # BLEU
    smoothie = SmoothingFunction().method4
    bleu = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothie)
    
    # METEOR
    meteor = meteor_score([ref_tokens], cand_tokens)
    
    # ROUGE-L
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rougeL = scorer.score(reference.lower(), candidate.lower())['rougeL'].fmeasure
    
    return {
        "BLEU": round(bleu, 3),
        "METEOR": round(meteor, 3),
        "ROUGE-L": round(rougeL, 3),
    }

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

# --- Stage 2: Meaning Extraction ---
def meaning_agent(text, dictionary):
    words = text.split()
    meaning_suggestion = []
    for w in words:
        if w in dictionary:
            meaning_suggestion.append(dictionary[w])
        else:
            meaning_suggestion.append(w)
    
    # Create a mini-dictionary string for context
    dict_str = "\n".join([f"{k}: {v}" for k, v in dictionary.items()])
    
    prompt = f"""
You are an expert in Tunisian Arabic. Analyze this sentence:

"{text}"

Context:
- Words before and after matter for meaning.
- Use the dictionary below if needed:
{dict_str}

Task:
1. Provide a concise, natural English meaning of the full sentence.
2. Optionally, indicate tricky words that required interpretation.
"""
    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300
    )
    meaning = response.choices[0].message.content.strip()
    return meaning
# --- Stage 3: Translation Generation (Clean output only) ---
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
    translation = response.choices[0].message.content.strip()
    return translation

def extract_final_translation(output_text):
    """
    Extract the final translation from the LLM output.
    If 'Final Translation:' is present, use it.
    Otherwise, try to find the last line that is a proper sentence.
    """
    if "Final Translation:" in output_text:
        return output_text.split("Final Translation:")[-1].strip().split("\n")[0]
    elif "2." in output_text:
        # fallback if numbered step exists
        return output_text.split("2.")[-1].strip().split("\n")[0]
    else:
        # fallback: take last non-empty line
        lines = [l.strip() for l in output_text.split("\n") if l.strip()]
        return lines[-1] if lines else ""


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
    judgment = response.choices[0].message.content.strip()
    return judgment

# --- Interactive Chat Loop ---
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
    # --- Inside the chat loop ---
    print("\n🔹 [0.5] Dictionary Lookup for Chunks...")
    known_meanings, unknown_text = dictionary_lookup_chunks(user_input, dialect_dict)
    print(f"📗 Dictionary Meanings Found: {known_meanings}")
    print(f"❓ Words to send to LLM: {unknown_text}")

    print("\n🔹 [1] Normalization Agent Working...")
    normalized = normalize_tunisian(user_input)
    print(f"👉 Normalized Text: {normalized}")

    print("\n🧠 [2] Meaning Extraction Agent Working...")
    # Append dictionary meanings as a + to LLM prompt
    meaning_prefix = ""
    if known_meanings:
        meaning_prefix = "Also, these words are already in dictionary with meanings:\n" + "\n".join(known_meanings) + "\n\n"

    meaning = meaning_agent(meaning_prefix + normalized, dialect_dict)
    print(f"📘 Extracted Meaning: {meaning}")


    print("\n📝 [3] Translation Agent Working...")
    translation = generation_agent(meaning)

    print(f"✅ Final English Translation: {translation}")

    print("\n🔍 [4] QA / Validation Agent Checking Accuracy...")
    qa_result = qa_agent(normalized, meaning, translation)
    print(f"📊 QA Result: {qa_result}")

    # Evaluate translation automatically
    scores = evaluate_translation(meaning, translation)

    # Save to CSV
    writer.writerow([
        user_input, normalized, meaning, translation,
        qa_result, scores["BLEU"], scores["METEOR"], scores["ROUGE-L"]
    ])

csvfile.close()
print("✅ All done! Results saved to", output_file)
