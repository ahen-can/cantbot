# Canara Bank website chatbot

A small chatbot that answers questions about Canara Bank's products and services using text from the public canarabank.com website, and shows the pages it used.

**Status:** built in May 2025 as a first retrieval-augmented generation (RAG) project. Fixed and tidied in December 2026. Not under active development.

**Live app:** https://canarabot.streamlit.app/ (Streamlit Community Cloud). The app sleeps when nobody uses it. If it shows a sleep screen, click the button to wake it and wait a minute.

## How it works

```mermaid
flowchart LR
    A[canarabank.com<br/>sitemap] --> B[build_index.py<br/>fetch + embed]
    B --> C[index.faiss<br/>index_meta.pkl]
    Q[Question] --> D[streamlit_app.py<br/>embed question]
    C --> D
    D --> E[Top 3 pages]
    E --> F[GPT-4o<br/>answer]
```

1. **Build the index (done once, offline).** `build_index.py` reads the sitemap at canarabank.com, fetches each page, strips scripts, menus and footers, and keeps the first 500 characters of visible text. It embeds each snippet with OpenAI `text-embedding-ada-002` and saves a FAISS index (`index.faiss`) plus each page's URL and snippet (`index_meta.pkl`).
2. **Answer a question.** `streamlit_app.py` embeds the question with the same model, finds the 3 closest pages, and shows them with a similarity score. It sends the 3 snippets and the question to `gpt-4o`, then shows the answer.

## Index

The index was committed on 21 May 2025:

- 1,427 entries, 1,536 dimensions each
- 615 distinct pages. The sitemap lists many pages more than once, with different capitalisation or with and without `www`, so the app removes duplicates when it picks the top 3.
- 8 entries hold only a URL, because the page could not be fetched

## Run locally

You need Python 3.11 or later and an OpenAI API key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your key in .env
streamlit run streamlit_app.py
```

Each question makes one embeddings call and one GPT-4o call.

## Rebuild the index

```bash
rm index.faiss index_meta.pkl
python build_index.py
```

This fetches every page in the sitemap and makes one embeddings call per page. If you change `EMBED_MODEL` in `build_index.py`, change it in `streamlit_app.py` too, because the question and the index must use the same model.

## Deploy

The app runs on Streamlit Community Cloud from the `main` branch of this repository. Streamlit installs `requirements.txt` and runs `streamlit_app.py`. The OpenAI key is stored in the app's settings under "Secrets" as `OPENAI_API_KEY = "..."`. Pushing to `main` redeploys the app.

`.devcontainer/` lets you open the repository in GitHub Codespaces with everything installed.

## Files

```
streamlit_app.py   the web app
build_index.py     builds index.faiss and index_meta.pkl from canarabank.com
index.faiss        search index (FAISS)
index_meta.pkl     URL and text snippet for each index entry
requirements.txt   Python packages, pinned
.env.example       the environment variable to set for local runs
.devcontainer/     GitHub Codespaces setup
```

## Known limits

- The index holds only the first 500 characters of each page, so details further down a page are missing.
- The content dates from May 2025 or earlier. Rates and schemes may have changed since then.
- The prompt asks the model to use the snippets but does not forbid other knowledge, so an answer can include facts that are not in the sources.
- Each question stands alone. The app does not remember earlier questions.
- There are no automated tests.

## History

- **May 2025.** Built a sitemap crawler, a first index of page titles (not kept), a second index of page text (the one in use), a command-line chat script and the Streamlit app.
- **June 2026.** The app now shows OpenAI rate-limit errors instead of failing silently.
- **December 2026.** The app had stopped working because OpenAI no longer serves `gpt-3.5-turbo`. Switched to `gpt-4o`, removed duplicate pages from the results, fixed the similarity score, removed the old command-line script, renamed the files and pinned the package versions.

## Disclaimer

This is a personal project. It is not affiliated with, endorsed by or connected to Canara Bank. Answers come from an automated system and may be wrong or out of date. Check canarabank.com or ask the bank before acting on them.
