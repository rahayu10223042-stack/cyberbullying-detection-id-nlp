import os
import re
import joblib
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(
    page_title="Deteksi Cyberbullying Twitter Indonesia",
    page_icon="🛡️",
    layout="centered",
)

# 1. Load Model, Vectorizer & Resource Preprocessing (cached agar cepat)
@st.cache_resource
def load_assets():
    model = joblib.load("best_model_cyberbullying.joblib")
    tfidf = joblib.load("tfidf_vectorizer_cyberbullying.joblib")

    stop_factory = StopWordRemoverFactory()
    stopwords_id = set(stop_factory.get_stop_words())
    negasi = {"tidak", "bukan", "jangan", "belum", "tanpa"}
    stopwords_id = stopwords_id - negasi
    stopwords_id.update({
        "yg", "dg", "dgn", "ny", "nya", "aja", "kok", "sih", "lah", "kah",
        "nih", "dong", "tuh", "ya", "yah", "klo", "kl", "sm", "tp", "bgt",
        "user", "url", "rt", "amp",
    })

    stemmer = StemmerFactory().create_stemmer()

    # Load kamus slang jika tersedia lokal (opsional: unduh dari GitHub)
    slang_dict = {}
    kamus_local = "new_kamusalay.csv"
    kamus_url = (
        "https://raw.githubusercontent.com/okkyibrohim/"
        "id-multi-label-hate-speech-and-abusive-language-detection/"
        "master/new_kamusalay.csv"
    )
    try:
        path = kamus_local if os.path.exists(kamus_local) else kamus_url
        kamus_df = pd.read_csv(path, encoding="cp1252", header=None, names=["slang", "formal"])
        slang_dict = dict(zip(kamus_df["slang"].astype(str), kamus_df["formal"].astype(str)))
    except Exception:
        slang_dict = {}

    return model, tfidf, stopwords_id, stemmer, slang_dict


def preprocess_text(text, stopwords_id, stemmer, slang_dict):
    text = str(text).lower()
    text = re.sub(r"\\x[0-9a-fA-F]{2}", " ", text)
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\b(user|rt|url)\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [slang_dict.get(tok, tok) for tok in text.split()]
    tokens = [tok for tok in tokens if tok not in stopwords_id and len(tok) > 1]
    cleaned = " ".join(tokens)
    return stemmer.stem(cleaned)


model, tfidf, stopwords_id, stemmer, slang_dict = load_assets()

# 2. Tampilan Utama
st.title("🛡️ Deteksi Cyberbullying Twitter Indonesia")
st.write(
    "Aplikasi ini mengklasifikasikan komentar berbahasa Indonesia menjadi "
    "**Bullying** atau **Non-bullying** menggunakan model Machine Learning "
    "yang dilatih pada dataset *Indonesian Abusive and Hate Speech Twitter Text* "
    "(Ibrohim & Budi, 2019)."
)

# Contoh cepat untuk memudahkan demo
col1, col2 = st.columns(2)
with col1:
    if st.button("Contoh Non-bullying"):
        st.session_state["input_text"] = "Terima kasih infonya, sangat bermanfaat dan membantu sekali!"
with col2:
    if st.button("Contoh Bullying"):
        st.session_state["input_text"] = "Dasar bodoh, mukanya jelek banget tidak pantas di sini!"

user_input = st.text_area(
    "Masukkan komentar / tweet yang ingin dianalisis:",
    key="input_text",
    height=130,
    placeholder="Ketik atau tempel teks komentar bahasa Indonesia di sini...",
)

if st.button("Analisis Komentar", type="primary"):
    if not user_input.strip():
        st.warning("Silakan masukkan teks komentar terlebih dahulu.")
    else:
        cleaned = preprocess_text(user_input, stopwords_id, stemmer, slang_dict)
        if not cleaned:
            st.warning("Teks tidak mengandung kata bermakna setelah preprocessing.")
        else:
            vec = tfidf.transform([cleaned])
            pred = int(model.predict(vec)[0])

            st.subheader("Hasil Prediksi")
            if pred == 1:
                st.error("⚠️ **Terdeteksi: BULLYING / Ujaran Kasar**")
            else:
                st.success("✅ **Terdeteksi: NON-BULLYING (Aman)**")

            # Tampilkan skor keyakinan (mendukung model dengan predict_proba maupun LinearSVC)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                st.write(f"**Probabilitas Non-bullying:** `{proba[0]*100:.2f}%` | **Bullying:** `{proba[1]*100:.2f}%`")
                st.progress(float(proba[1]))
            elif hasattr(model, "decision_function"):
                score = float(model.decision_function(vec)[0])
                st.write(f"**Skor Keputusan Model (Margin SVM):** `{score:.4f}`")

            with st.expander("Lihat hasil text preprocessing"):
                st.code(cleaned)
