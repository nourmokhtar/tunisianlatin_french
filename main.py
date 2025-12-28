import fasttext
import numpy as np
import httpx
from openai import OpenAI

from tun_to_eng import semantic_translate as tun_to_fr_translate
from eng_to_tun import semantic_translate_fr_to_tun as fr_to_tun_translate


# =============================
# Load fastText language detection model
# =============================
model = fasttext.load_model(
    r"C:\Users\Lenovo-Thinkpad\Downloads\llm\lang_detect.ftz"
)


def detect_language(text):
    """Detect language using fastText (NumPy 2.x safe)."""
    if not text:
        return "unknown"

    text = text.strip()
    text = text[0].upper() + text[1:] if text else text

    original_np_array = np.array

    def safe_np_array(obj, *args, **kwargs):
        if kwargs.get("copy") is False:
            kwargs.pop("copy")
            return np.asarray(obj)
        try:
            return original_np_array(obj, *args, **kwargs)
        except Exception:
            return np.asarray(obj)

    np.array = safe_np_array
    try:
        labels, _ = model.predict(text)
    finally:
        np.array = original_np_array

    return labels[0].replace("__label__", "")


# =============================
# OpenAI-compatible LLM client
# =============================
client = OpenAI(
    api_key="sk-34ef7724dde84849819a687a17406604",
    base_url="https://tokenfactory.esprit.tn/api",
    http_client=httpx.Client(verify=False)
)


# =============================
# English → French
# =============================
def english_to_french(text: str) -> str:
    system_prompt = """
You are a professional translator.
Translate the following text from English to French.
- Keep the meaning exact
- Use natural French
- Output ONLY the translation
"""

    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text}
        ],
        temperature=0.0,
        max_tokens=200
    )

    return response.choices[0].message.content.strip()


# =============================
# French → English
# =============================
def french_to_english(text: str) -> str:
    system_prompt = """
You are a professional translator.
Translate the following text from French to English.
- Keep the meaning exact
- Use natural English
- Output ONLY the translation
"""

    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text}
        ],
        temperature=0.0,
        max_tokens=200
    )

    return response.choices[0].message.content.strip()


# =============================
# French-only LLM brain (RAG simulated)
# =============================
def french_llm_brain(french_query: str) -> str:
    system_prompt = """
Tu es un assistant intelligent qui répond UNIQUEMENT en français.
Tu aides l'utilisateur de manière claire, naturelle et professionnelle.
Réponds en une ou deux phrases concises.
N'utilise aucune autre langue que le français.
"""

    response = client.chat.completions.create(
        model="hosted_vllm/Llama-3.1-70B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": french_query}
        ],
        temperature=0.3,
        max_tokens=300
    )

    return response.choices[0].message.content.strip()


# =============================
# CLI Chatbot
# =============================
print("💬 Chatbot RAG simulé (FR brain + traduction auto)")
print("Tapez 'exit' pour quitter.\n")

while True:
    user_input = input("🗣️ Vous: ").strip()
    if user_input.lower() == "exit":
        break

    # Step 1: detect language
    lang = detect_language(user_input)
    print(f"🌐 Langue détectée: {lang}")

    # Step 2: normalize input → French
    if lang in ["tuniso-latin", "arabic"]:
        french_query = tun_to_fr_translate(user_input)["translation"]

    elif lang in ["français", "francais", "fr"]:
        french_query = user_input

    elif lang in ["anglais", "english", "en"]:
        french_query = english_to_french(user_input)

    else:
        print("⚠️ Langue non supportée.")
        continue

    print(f"🧠 [→ FR]: {french_query}")

    # Step 3: French-only LLM
    french_response = french_llm_brain(french_query)
    print(f"📘 [LLM FR]: {french_response}")

    # Step 4: translate BACK to original language
    if lang in ["tuniso-latin", "arabic"]:
        final_response = fr_to_tun_translate(french_response)["translation"]

    elif lang in ["anglais", "english", "en"]:
        final_response = french_to_english(french_response)

    else:
        final_response = french_response

    print(f"🤖 Chatbot: {final_response}")
    print("-" * 50)
