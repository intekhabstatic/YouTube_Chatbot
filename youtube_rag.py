from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import (
    InvalidVideoId,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)


class TranscriptIngestionError(Exception):
    """A clear, user-facing transcript ingestion failure."""


def extract_video_id(value: str) -> str:
    """Accept a YouTube URL or a bare video ID and return the ID."""
    candidate = value.strip()
    if not candidate:
        raise TranscriptIngestionError("Paste a YouTube video URL or ID first.")

    if "youtube.com" not in candidate and "youtu.be" not in candidate:
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
            return candidate
        raise TranscriptIngestionError("That doesn’t look like a valid YouTube video ID or URL.")

    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    host = parsed.netloc.lower().removeprefix("www.")
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = [part for part in parsed.path.split("/") if part]
            video_id = parts[1] if len(parts) > 1 and parts[0] in {"embed", "shorts", "live"} else ""
    else:
        video_id = ""

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise TranscriptIngestionError("Couldn’t find a valid video ID in that link.")
    return video_id


def fetch_transcript(video_id: str, language: str = "en") -> str:
    """Fetch captions and combine caption snippets into plain text."""
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=[language])
    except TranscriptsDisabled as exc:
        raise TranscriptIngestionError("Captions are disabled for this video.") from exc
    except NoTranscriptFound as exc:
        raise TranscriptIngestionError(
            f"No transcript was found in the selected language ({language}). Try another language."
        ) from exc
    except (VideoUnavailable, InvalidVideoId) as exc:
        raise TranscriptIngestionError("This video is unavailable or its link is invalid.") from exc
    except RequestBlocked as exc:
        raise TranscriptIngestionError(
            "YouTube blocked the transcript request. Try again later or run the app from another network."
        ) from exc

    transcript = " ".join(snippet.text.strip() for snippet in fetched if snippet.text.strip())
    if not transcript:
        raise TranscriptIngestionError("The transcript came back empty for this video.")
    return transcript


def build_video_index(
    video_id: str,
    language: str,
    api_key: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[FAISS, str, list]:
    """Fetch captions, split them, embed them, and create the FAISS index."""
    transcript = fetch_transcript(video_id, language)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.create_documents([transcript])
    for index, chunk in enumerate(chunks, start=1):
        chunk.metadata.update({"chunk": index, "video_id": video_id})

    embeddings = OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        tiktoken_model_name="text-embedding-3-small",
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store, transcript, chunks


def answer_question(
    vector_store: FAISS,
    question: str,
    api_key: str,
    model_name: str = "openai/gpt-4o-mini",
    top_k: int = 4,
) -> tuple[str, list]:
    """Retrieve relevant transcript chunks and answer using only that context."""
    source_docs = vector_store.similarity_search(question, k=top_k)
    context = "\n\n".join(
        f"[Passage {doc.metadata.get('chunk', '?')}]\n{doc.page_content}"
        for doc in source_docs
    )
    prompt = PromptTemplate.from_template(
        """You are a helpful video assistant. Answer only from the transcript context below.
If the context does not contain the answer, say that you do not know based on this video.
Keep the answer clear and concise. Cite supporting passages with their labels, such as [Passage 2].

Transcript context:
{context}

Question:
{question}
"""
    )
    model = ChatOpenRouter(model=model_name, api_key=api_key, temperature=0.2)
    result = model.invoke(prompt.format(context=context, question=question))
    return str(result.content), source_docs

