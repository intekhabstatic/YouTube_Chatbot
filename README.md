# YouTube Chat Studio

**Live app:** [Open YouTube Chat Studio](https://youtube-chatbot-qlq8.onrender.com)

An interactive frontend for the RAG workflow in `YouTube_Chatbot.ipynb`. Paste a YouTube link, ingest its captions, and chat with answers grounded in retrieved transcript passages.

The original notebook is included unchanged. The app keeps the same core pipeline: `youtube-transcript-api` for captions, LangChain text splitting, OpenRouter embeddings, FAISS similarity search, and an OpenRouter chat model.

## Features

- Load a video from a YouTube URL or video ID.
- Choose the caption language.
- Split the transcript into overlapping chunks and build a FAISS index.
- Ask questions in an interactive chat with starter prompts and persistent session history.
- See the transcript passages used to ground each answer.
- Preview the video and the indexed transcript.
- Configure the OpenRouter model and passage count in the sidebar.

## Run on Windows

Use Python 3.11 or 3.12 for the smoothest compatibility with the project's FAISS dependency.

```powershell
cd "C:\path\to\YouTube_Chatbot_Project"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your OpenRouter API key. Or leave `.env` alone and enter the key in the app sidebar. Then launch:

```powershell
streamlit run streamlit_app.py
```

The app opens at `http://localhost:8501`.

## Deploy to Render

The repository includes a `render.yaml` Blueprint for a free Render web service. In Render, create a new Blueprint and connect `intekhabstatic/YouTube_Chatbot` on the `main` branch. Render will install `requirements.txt` and launch the Streamlit app using its assigned port.

The app needs an OpenRouter API key to index transcripts and answer questions. Visitors can enter their own key in the sidebar. To provide a shared key for all visitors, add `OPENROUTER_API_KEY` under the service's **Environment** settings in Render; keep it there as a secret and never commit it to GitHub. Requests using a shared key are billed to that OpenRouter account.

The free service may spin down when idle, so its first request after inactivity can take longer to load.

## Notes

- Transcript indexing uses OpenRouter's embedding endpoint; chat answers use the selected OpenRouter model. Those API calls may incur charges under your OpenRouter account.
- The FAISS index and conversation are kept in the current app session. Reloading the app may require indexing the video again.
- Some videos have captions disabled, lack captions in the selected language, or may be unavailable to transcript requests.
- The model is prompted to answer only from retrieved transcript context and show passage references. Always check important claims against the video.

