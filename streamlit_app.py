# streamlit_app.py

import os
import pickle
import faiss
import numpy as np
import openai
import requests
from bs4 import BeautifulSoup
import time
from openai import RateLimitError, OpenAIError
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── CONFIG ─────────────────────────────────────────────
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    st.error("Missing OPENAI_API_KEY. Please set it in your environment or Streamlit secrets.")
    st.stop()

FAISS_FILE = "index.faiss"
META_FILE  = "index_meta.pkl"
EMBED_MODEL = "text-embedding-ada-002"  # must match the model used to build the index
CHAT_MODEL  = "gpt-4o"  # gpt-3.5-turbo, used until Dec 2026, is no longer served

# ── LOAD & CACHE RESOURCES ─────────────────────────────
@st.cache_resource
def load_index():
    idx = faiss.read_index(FAISS_FILE)
    with open(META_FILE, "rb") as f:
        meta = pickle.load(f)
    return idx, meta

faiss_index, index_meta = load_index()

# ── EMBEDDING & RETRIEVAL ────────────────────────────
def get_embedding(text: str, model=EMBED_MODEL, retries=3):
    for i in range(retries):
        try:
            resp = openai.embeddings.create(model=model, input=[text])
            return np.array(resp.data[0].embedding, dtype=np.float32)
        except RateLimitError as e:
            st.error(f"Rate limit error: {e}")
            time.sleep(2**i)
        except OpenAIError as e:
            st.error(f"Embedding error: {e}")
            return None
    st.error("Embedding failed after retries.")
    return None

def retrieve_top_k(query: str, k=3):
    q_emb = get_embedding(query)
    if q_emb is None:
        return []
    # The index holds the same page under several URLs (different case,
    # with and without www), so search wider and keep one hit per page.
    D, I = faiss_index.search(q_emb.reshape(1,-1), k * 10)
    results, seen = [], set()
    for d, i in zip(D[0], I[0]):
        if i < 0:
            continue
        url = index_meta[i]["url"]
        key = url.lower().replace("://www.", "://").rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        results.append({
            "url":     url,
            "snippet": index_meta[i]["snippet"],
            # IndexFlatL2 returns squared L2 distance; for unit-length
            # embeddings, cosine similarity = 1 - d / 2.
            "score":   1 - d / 2,
        })
        if len(results) == k:
            break
    return results

def ask_gpt_with_context(query: str, contexts):
    system = "You are a helpful assistant that uses provided snippets to answer."
    combined = "\n\n".join(f"URL: {c['url']}\nSnippet: {c['snippet']}" for c in contexts)
    prompt = f"{combined}\n\nQuestion: {query}\nAnswer concisely."
    resp = openai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role":"system","content":system},
            {"role":"user","content":prompt}
        ]
    )
    return resp.choices[0].message.content.strip()

# ── STREAMLIT PAGE LAYOUT ────────────────────────────
st.set_page_config(page_title="CanaraBot", page_icon="🤖")
st.title("🤖 Canara Bank Chatbot")

query = st.text_input("Ask me anything about Canara Bank:")
if st.button("Submit") and query:
    with st.spinner("Thinking…"):
        tops = retrieve_top_k(query, k=3)
        if not tops:
            st.warning("Couldn't retrieve any context.")
        else:
            st.markdown("**Top candidates:**")
            for i, c in enumerate(tops, 1):
                st.markdown(f"{i}. [{c['score']:.2f}] [{c['url']}]({c['url']})")
            answer = ask_gpt_with_context(query, tops)
            st.markdown("---")
            st.subheader("💡 Answer")
            st.write(answer)
