from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from youtube_rag import (
    TranscriptIngestionError,
    answer_question,
    build_video_index,
    extract_video_id,
)


PROJECT_DIR = Path(__file__).parent
load_dotenv(PROJECT_DIR / ".env")

st.set_page_config(
    page_title="YouTube Chat Studio",
    page_icon=":material/smart_display:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(145deg, #0b1020 0%, #101827 55%, #11152b 100%); }
    [data-testid="stSidebar"] { background: #0c1322; border-right: 1px solid #202b40; }
    .hero { padding: 1.5rem 1.7rem; border-radius: 22px; background: linear-gradient(120deg, #17243a 0%, #182039 58%, #27204c 100%); border: 1px solid #303b57; margin: .3rem 0 1.3rem; }
    .hero-kicker { color: #9fb4d8; text-transform: uppercase; letter-spacing: .12em; font-size: .76rem; font-weight: 700; }
    .hero h1 { color: #f4f7ff; font-size: clamp(2rem, 4vw, 3rem); margin: .35rem 0; }
    .hero p { color: #c1cee3; margin: 0; font-size: 1rem; }
    .step { color: #bac9df; font-size: .9rem; }
    .stButton > button[kind="primary"] { border: 0; background: linear-gradient(100deg, #6c7cff, #a16bff); }
    div[data-testid="stChatMessage"] { border: 1px solid rgba(139, 160, 195, .15); border-radius: 18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("video_index", None)
st.session_state.setdefault("video_id", None)
st.session_state.setdefault("video_url", "")
st.session_state.setdefault("transcript", "")
st.session_state.setdefault("chunks", [])
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_question", "")


with st.sidebar:
    st.markdown("## :material/auto_awesome: YouTube Chat Studio")
    st.caption("Ask questions grounded in a video’s captions.")
    st.markdown("### Connection")
    api_key = st.text_input(
        "OpenRouter API key",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        type="password",
        help="Used for transcript embeddings and chat responses. You can also add it to the project .env file.",
    )
    model_name = st.text_input(
        "Chat model",
        value="openai/gpt-4o-mini",
        help="Enter an OpenRouter model ID.",
    )
    language = st.selectbox(
        "Transcript language",
        options=[("English", "en"), ("Hindi", "hi"), ("Spanish", "es"), ("French", "fr"), ("German", "de")],
        format_func=lambda option: option[0],
        index=0,
    )[1]
    top_k = st.slider("Transcript passages per answer", min_value=2, max_value=8, value=4)
    st.caption("The notebook uses OpenRouter chat + embeddings and FAISS retrieval.")
    if st.button("Start a new video", icon=":material/add:", width="stretch"):
        st.session_state.video_index = None
        st.session_state.video_id = None
        st.session_state.video_url = ""
        st.session_state.transcript = ""
        st.session_state.chunks = []
        st.session_state.messages = []
        st.rerun()


st.markdown(
    """
    <section class="hero">
      <div class="hero-kicker">Your video, searchable</div>
      <h1>Chat with a YouTube video</h1>
      <p>Load a video transcript, then ask questions and get answers grounded in its content.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.subheader("1 · Add a video")
    source_col, action_col = st.columns([5, 1], vertical_alignment="bottom")
    with source_col:
        video_url = st.text_input(
            "YouTube video URL or ID",
            value=st.session_state.video_url or "https://www.youtube.com/watch?v=LPZh9BOjkQs",
            placeholder="Paste a YouTube link",
            help="Public videos need captions in the selected language.",
        )
    with action_col:
        load_video = st.button(
            "Load video",
            type="primary",
            icon=":material/bolt:",
            width="stretch",
        )

    if load_video:
        if not api_key.strip():
            st.error("Add your OpenRouter API key in the sidebar to build the searchable index.")
        else:
            try:
                video_id = extract_video_id(video_url)
                with st.status("Preparing your video…", expanded=True) as status:
                    st.write("Fetching captions")
                    index, transcript, chunks = build_video_index(
                        video_id=video_id,
                        language=language,
                        api_key=api_key.strip(),
                    )
                    st.write("Splitting transcript and creating embeddings")
                    status.update(label="Video is ready to chat with", state="complete", expanded=False)

                st.session_state.video_index = index
                st.session_state.video_id = video_id
                st.session_state.video_url = f"https://www.youtube.com/watch?v={video_id}"
                st.session_state.transcript = transcript
                st.session_state.chunks = chunks
                st.session_state.messages = []
                st.toast("Transcript indexed successfully", icon=":material/check_circle:")
            except TranscriptIngestionError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not prepare this video: {exc}")


if st.session_state.video_index is None:
    info_col, preview_col = st.columns([1.1, 1], vertical_alignment="center")
    with info_col:
        st.markdown("### From video link to useful answers")
        st.markdown(
            """
            <div class="step">① Fetch captions &nbsp; → &nbsp; ② Build a searchable index &nbsp; → &nbsp; ③ Ask away</div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Try the sample video already filled in above, or paste another YouTube link.")
    with preview_col:
        st.video("https://www.youtube.com/watch?v=LPZh9BOjkQs")
else:
    video_id = st.session_state.video_id
    metrics = st.columns(3)
    metrics[0].metric("Transcript size", f"{len(st.session_state.transcript):,} chars")
    metrics[1].metric("Searchable passages", len(st.session_state.chunks))
    metrics[2].metric("Source video", video_id)

    left, right = st.columns([1, 1.45], gap="large")
    with left:
        st.video(st.session_state.video_url)
        with st.expander("Preview indexed transcript"):
            st.write(st.session_state.transcript[:6000])
            if len(st.session_state.transcript) > 6000:
                st.caption("Preview truncated. The full transcript is used for retrieval.")

    with right:
        st.subheader("2 · Ask the video")
        if not st.session_state.messages:
            st.caption("Try one of these to get started:")
            prompt_cols = st.columns(3)
            starter_questions = [
                "Summarize this video",
                "What are the main ideas?",
                "Explain a key concept",
            ]
            for col, question in zip(prompt_cols, starter_questions):
                with col:
                    if st.button(question, key=f"starter_{question}", width="stretch"):
                        st.session_state.pending_question = question
                        st.rerun()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander(f"Sources · {len(message['sources'])} transcript passages"):
                        for source in message["sources"]:
                            st.markdown(f"**{source['label']}**")
                            st.caption(source["text"])

        question = st.chat_input("Ask something about the video…", key="question_input")
        if not question:
            question = st.session_state.pending_question
            st.session_state.pending_question = ""
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                with st.spinner("Searching the transcript and drafting an answer…"):
                    try:
                        answer, source_docs = answer_question(
                            vector_store=st.session_state.video_index,
                            question=question,
                            api_key=api_key.strip(),
                            model_name=model_name.strip(),
                            top_k=top_k,
                        )
                        st.markdown(answer)
                        sources = [
                            {
                                "label": f"Passage {doc.metadata.get('chunk', '?')}",
                                "text": doc.page_content,
                            }
                            for doc in source_docs
                        ]
                        with st.expander(f"Sources · {len(sources)} transcript passages"):
                            for source in sources:
                                st.markdown(f"**{source['label']}**")
                                st.caption(source["text"])
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    except Exception as exc:
                        st.error(f"Could not generate an answer: {exc}")

st.caption("Answers are based on retrieved transcript passages; verify important details against the video.")

