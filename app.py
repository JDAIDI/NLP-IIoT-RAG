import os
import re
import textwrap
import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from groq import Groq

# Page Config
st.set_page_config(
    page_title="IIoT RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling
st.markdown("""
<style>
    /* Global styles */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Gradient */
    .header-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #ffffff, #e0e0e0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .header-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        font-weight: 300;
    }
    
    /* Card Styles */
    .source-card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        transition: all 0.3s ease;
    }
    .source-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        border-color: #2a5298;
    }
    .source-badge {
        background: linear-gradient(90deg, #1e3c72, #2a5298);
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 0.5rem;
    }
    .score-badge {
        background-color: #2e7d32;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Description Header
st.markdown("""
<div class="header-container">
    <div class="header-title">🤖 Assistant RAG pour l'IIoT</div>
    <div class="header-subtitle">Posez vos questions sur le document de cours <b>LFI_Doc9_IIoT.pdf</b></div>
</div>
""", unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.markdown("### ⚙️ Configuration")

# Groq API Key Setup (needed for generation)
groq_api_key = os.environ.get("GROQ_API_KEY", "")
if not groq_api_key:
    groq_api_key = st.sidebar.text_input(
        "Clé API Groq",
        type="password",
        placeholder="Saisissez votre clé gsk_...",
        help="Nécessaire pour générer les réponses (100% gratuit)"
    )
else:
    st.sidebar.success("Clé API Groq détectée dans l'environnement.")

# Helper class for TF-IDF Search (100% Local, Zero Downloads)
class TFIDFSearcher:
    def __init__(self, chunks_df):
        self.chunks_df = chunks_df
        # Use French stopwords if available, otherwise default
        try:
            from nltk.corpus import stopwords
            french_stopwords = stopwords.words('french')
        except:
            french_stopwords = None
            
        self.vectorizer = TfidfVectorizer(stop_words=french_stopwords)
        self.tfidf_matrix = self.vectorizer.fit_transform(chunks_df["text"].tolist())
        
    def search(self, query, top_k=3):
        query_vec = self.vectorizer.transform([query])
        # Cosine similarity is dot product of normalized vectors
        scores = np.dot(self.tfidf_matrix, query_vec.T).toarray().flatten()
        best_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(best_indices, start=1):
            row = self.chunks_df.iloc[idx]
            results.append({
                "score": float(scores[idx]),
                "text": row["text"],
                "chunk_id": row["chunk_id"]
            })
        return results

# Helper functions for processing document
@st.cache_resource(show_spinner="Chargement et indexation locale du PDF...")
def process_pdf_local(pdf_path):
    # 1. Load PDF
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    
    # 2. Clean and Chunk
    cleaned = re.sub(r"\s+", " ", full_text).strip()
    words = cleaned.split()
    
    chunk_size = 150
    overlap = 30
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        if end >= len(words):
            break
        start = end - overlap
    
    chunks_df = pd.DataFrame({
        "doc_id": [f"chunk_{i}" for i in range(len(chunks))],
        "title": ["IIoT Support"] * len(chunks),
        "chunk_id": range(len(chunks)),
        "text": chunks
    })
    
    # 3. Initialize TF-IDF Searcher (instant local setup)
    searcher = TFIDFSearcher(chunks_df)
    
    return chunks_df, searcher, len(reader.pages)

# Check if PDF exists
pdf_path = "LFI_Doc9_IIoT.pdf"
if not os.path.exists(pdf_path):
    st.error(f"Fichier PDF introuvable : '{pdf_path}'. Veuillez le placer à la racine du dossier.")
    st.stop()

# If Groq Key is not provided, stop and request it
if not groq_api_key:
    st.warning("⚠️ Veuillez entrer votre clé API Groq dans la barre latérale pour charger et indexer le PDF.")
    st.stop()

# Process the PDF (runs once & gets cached)
try:
    chunks_df, searcher, num_pages = process_pdf_local(pdf_path)
except Exception as e:
    st.error(f"Erreur lors du traitement du PDF : {e}")
    st.stop()

# Retrieval Params
top_k = st.sidebar.slider(
    "Nombre de sources à récupérer (top_k)",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

# LLM Model Selector
llm_model = st.sidebar.selectbox(
    "Modèle LLM (Groq)",
    options=["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Statistiques du Document")
st.sidebar.markdown(f"📄 **Nombre de pages :** {num_pages}")
st.sidebar.markdown(f"✂️ **Nombre de chunks :** {len(chunks_df)}")
st.sidebar.markdown(f"🤖 **Recherche :** TF-IDF Locale (Ultra-rapide, 0 téléchargement)")

# Chat State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 Sources utilisées"):
                for src in msg["sources"]:
                    st.markdown(f"""
                    <div class="source-card">
                        <span class="source-badge">Chunk {src['chunk_id']}</span>
                        <span class="score-badge">Score: {src['score']:.3f}</span>
                        <div style="margin-top:0.5rem; font-style: italic;">"{src['text']}"</div>
                    </div>
                    """, unsafe_allow_html=True)

# User Chat Input
if question := st.chat_input("Posez votre question sur le cours d'IIoT..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
        
    # Generate Response
    with st.chat_message("assistant"):
        # 1. Search using local TF-IDF (instant)
        retrieved = searcher.search(question, top_k=top_k)
        
        # 2. Build Prompt
        context = "\n\n".join([f"[Source {i+1}] {c['text']}" for i, c in enumerate(retrieved)])
        prompt = f"""
        Tu es un assistant expert sur l'Internet Industriel des Objets (IIoT).
        Réponds à la question en utilisant UNIQUEMENT le contexte fourni ci-dessous.
        Si la réponse n'est pas dans le contexte, dis : "Je ne sais pas à partir des documents fournis."
        Réponds de manière concise, précise et claire en français.

        CONTEXTE :
        {context}

        QUESTION :
        {question}

        RÉPONSE :
        """
        prompt = textwrap.dedent(prompt).strip()
        
        # 3. Call Groq
        with st.spinner("Génération de la réponse en cours..."):
            try:
                client = Groq(api_key=groq_api_key)
                chat_completion = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=llm_model,
                    temperature=0.2,
                )
                answer = chat_completion.choices[0].message.content
            except Exception as e:
                answer = f"Erreur lors de l'appel à l'API Groq : {e}"
        
        # Display answer
        st.markdown(answer)
        
        # Display sources
        if retrieved:
            with st.expander("🔍 Sources utilisées"):
                for src in retrieved:
                    st.markdown(f"""
                    <div class="source-card">
                        <span class="source-badge">Chunk {src['chunk_id']}</span>
                        <span class="score-badge">Score: {src['score']:.3f}</span>
                        <div style="margin-top:0.5rem; font-style: italic;">"{src['text']}"</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Save history
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": retrieved
        })
