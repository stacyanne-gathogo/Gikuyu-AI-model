import os
import sys
import csv
from datetime import datetime
import streamlit as st

# Allow importing from Stacee/src/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

from predict import ThiomiTranslator

# Page Configuration
st.set_page_config(
    page_title="Gĩkũyũ AI",
    page_icon="🌍",
    layout="wide",
)

# Cache the model in memory so Streamlit doesn't reload 2.4 GB on every click
@st.cache_resource
def load_translator():
    return ThiomiTranslator()

translator = load_translator()

# Initialize Session State for History, Chat, and Current Output
if "translation_history" not in st.session_state:
    st.session_state.translation_history = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {
            "role": "assistant",
            "content": "Wĩ mwega! Ask me to translate any English word, phrase, or sentence into Gĩkũyũ (e.g., 'How do you say good morning in Kikuyu?' or just type an English sentence).",
        }
    ]
if "latest_translation" not in st.session_state:
    st.session_state.latest_translation = ""
if "latest_input" not in st.session_state:
    st.session_state.latest_input = ""

FEEDBACK_FILE = os.path.join(BASE_DIR, "results", "user_feedback.csv")

def save_feedback(source_text, src_lang, tgt_lang, translated_text, rating, comment):
    os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
    file_exists = os.path.exists(FEEDBACK_FILE)
    with open(FEEDBACK_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "source_lang", "target_lang", "source_text", "translated_text", "rating", "comment"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), src_lang, tgt_lang, source_text, translated_text, rating, comment])

def extract_text_from_chat(prompt: str) -> str:
    """Extracts the core phrase if the user asks a conversational translation question."""
    cleaned = prompt.strip()
    lower = cleaned.lower()
    prefixes = [
        "how do you say ",
        "how do i say ",
        "translate ",
        "what is ",
        "what does ",
        "in kikuyu ",
        "in gikuyu ",
    ]
    for prefix in prefixes:
        if lower.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            break
    for suffix in [" in kikuyu?", " in gikuyu?", " in kikuyu", " in gikuyu", "?"]:
        if cleaned.lower().endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned.strip("\"'")

# --- Header / Homepage Banner ---
st.title("Gĩkũyũ AI: English-to-Gĩkũyũ Translation & Conversational App")
st.markdown(
    "Translate English words, sentences, or paragraphs into **Gĩkũyũ (Kikuyu)** using our fine-tuned **NLLB-200** model trained on the **Thiomi Multilingual Text** dataset."
)
st.divider()

# --- Main Layout: Translator (Left) & Conversational Chatbox (Right) ---
col_trans, col_chat = st.columns([1.15, 1], gap="large")

with col_trans:
    st.subheader("1. English-to-Gĩkũyũ Translator")

    lang_col1, lang_col2 = st.columns(2)
    with lang_col1:
        source_language = st.selectbox(
            "Source Language",
            options=["English", "Kikuyu", "Kiswahili"],
            index=0,
        )
    with lang_col2:
        target_language = st.selectbox(
            "Target Language",
            options=["Kikuyu", "English", "Kiswahili"],
            index=0,
        )

    input_text = st.text_area(
        "Enter English text (words, sentences, or paragraphs):",
        height=130,
        placeholder="Type English text here, e.g., Good morning, how is your family?",
    )

    if st.button("Translate", type="primary", use_container_width=True):
        if not input_text.strip():
            st.warning("Please enter text to translate.")
        else:
            with st.spinner("Translating into Gĩkũyũ..."):
                output = translator.predict(input_text, source_language, target_language)
                st.session_state.latest_input = input_text.strip()
                st.session_state.latest_translation = output
                st.session_state.translation_history.insert(
                    0,
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "direction": f"{source_language} → {target_language}",
                        "input": input_text.strip(),
                        "output": output,
                    },
                )

    # Display Translation + Copy Button + User Feedback
    if st.session_state.latest_translation:
        st.markdown("#### Gĩkũyũ Translation")
        st.success(st.session_state.latest_translation)

        # Feature 3: One-Click Copy Translation (st.code includes built-in copy icon)
        st.caption("Click the copy icon on the right to copy the translation:")
        st.code(st.session_state.latest_translation, language=None)

        # Feature 5: User Feedback
        with st.expander("Rate or Give Feedback on This Translation", expanded=False):
            fb_rating = st.radio(
                "How accurate is this translation?",
                options=["Accurate", "Partially Accurate", "Incorrect / Unclear"],
                horizontal=True,
                key="fb_rating",
            )
            fb_comment = st.text_input(
                "Suggested correction or comment (optional):",
                placeholder="Write the better Gĩkũyũ phrasing here...",
                key="fb_comment",
            )
            if st.button("Submit Feedback"):
                save_feedback(
                    st.session_state.latest_input,
                    source_language,
                    target_language,
                    st.session_state.latest_translation,
                    fb_rating,
                    fb_comment,
                )
                st.toast("Thank you! Your feedback has been saved.")
                st.info("Feedback recorded in results/user_feedback.csv.")

# --- Feature 2: Conversational Chatbox ---
with col_chat:
    st.subheader("2. Gĩkũyũ Conversational Chatbox")
    chat_container = st.container(height=360)
    with chat_container:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    user_prompt = st.chat_input("Ask a translation question or type English text...")
    if user_prompt:
        st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
        phrase_to_translate = extract_text_from_chat(user_prompt)

        with st.spinner("Thinking in Gĩkũyũ..."):
            translated_reply = translator.predict(phrase_to_translate, "English", "Kikuyu")

        bot_response = (
            f"**Gĩkũyũ Translation:** {translated_reply}\n\n"
            f"*(Translated from: \"{phrase_to_translate}\")*"
        )
        st.session_state.chat_messages.append({"role": "assistant", "content": bot_response})
        st.session_state.translation_history.insert(
            0,
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "direction": "English → Kikuyu (Chat)",
                "input": phrase_to_translate,
                "output": translated_reply,
            },
        )
        st.rerun()

# --- Feature 4: Translation History ---
st.divider()
hist_header_col, hist_clear_col = st.columns([4, 1])
with hist_header_col:
    st.subheader("3. Translation History")
with hist_clear_col:
    if st.session_state.translation_history and st.button("Clear History"):
        st.session_state.translation_history = []
        st.rerun()

if not st.session_state.translation_history:
    st.caption("No translations yet. Your translated phrases will appear here automatically.")
else:
    for item in st.session_state.translation_history:
        with st.container(border=True):
            st.caption(f"{item['time']}  |  {item['direction']}")
            st.markdown(f"**Input:** {item['input']}")
            st.markdown(f"**Gĩkũyũ:** {item['output']}")