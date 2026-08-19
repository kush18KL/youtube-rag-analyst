"""
YouTube Video Transcriber & Analyst
------------------------------------
Paste a YouTube URL, and either chat with the video's content (RAG over
the transcript) or get a structured summary — key points and chapters.

Run:
    streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv

from src.transcript_fetcher import TranscriptError, extract_video_id, fetch_transcript, format_timestamp
from src.chunking import chunk_transcript
from src.vector_store import build_vector_store
from src.rag_chain import build_qa_chain, summarize_transcript

load_dotenv()

st.set_page_config(page_title="YouTube RAG Analyst", page_icon="🎬", layout="wide")


def init_state():
    defaults = {
        "video_id": None,
        "segments": None,
        "vector_store": None,
        "qa_chain": None,
        "chat_history": [],
        "summary": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_video_state():
    for key in ["video_id", "segments", "vector_store", "qa_chain", "chat_history", "summary"]:
        st.session_state[key] = [] if key == "chat_history" else None


def process_video(url: str):
    with st.spinner("Fetching transcript..."):
        segments = fetch_transcript(url)

    with st.spinner("Chunking and indexing transcript..."):
        chunks = chunk_transcript(segments)
        video_id = extract_video_id(url)
        vector_store = build_vector_store(chunks, video_id)

    st.session_state.video_id = video_id
    st.session_state.segments = segments
    st.session_state.vector_store = vector_store
    st.session_state.qa_chain = build_qa_chain(vector_store)
    st.session_state.chat_history = []
    st.session_state.summary = None


def main():
    init_state()

    st.title("🎬 YouTube Video Transcriber & Analyst")
    st.caption("RAG over YouTube transcripts — ask questions or get a structured summary, with timestamp citations.")

    if not os.getenv("GROQ_API_KEY"):
        st.warning(
            "No `GROQ_API_KEY` found. Set it in a `.env` file or environment variable "
            "before asking questions or generating summaries. Get a free key at console.groq.com.",
            icon="⚠️",
        )

    with st.sidebar:
        st.header("Load a video")
        url = st.text_input("YouTube URL or video ID", placeholder="https://www.youtube.com/watch?v=...")
        if st.button("Process video", type="primary", use_container_width=True):
            if not url:
                st.error("Paste a URL first.")
            else:
                try:
                    reset_video_state()
                    process_video(url)
                    st.success("Transcript indexed. Switch tabs to ask questions or summarize.")
                except TranscriptError as e:
                    st.error(str(e))

        if st.session_state.video_id:
            st.divider()
            st.markdown(f"**Loaded video:** `{st.session_state.video_id}`")
            st.markdown(f"[Watch on YouTube](https://www.youtube.com/watch?v={st.session_state.video_id})")
            n_segments = len(st.session_state.segments)
            st.caption(f"{n_segments} transcript segments indexed.")

    if not st.session_state.video_id:
        st.info("👈 Paste a YouTube URL in the sidebar and click **Process video** to get started.")
        return

    tab_chat, tab_summary, tab_transcript = st.tabs(["💬 Ask Questions", "📋 Summary", "📜 Raw Transcript"])

    with tab_chat:
        for role, content in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(content)

        question = st.chat_input("Ask something about the video...")
        if question:
            st.session_state.chat_history.append(("user", question))
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = st.session_state.qa_chain.invoke(question)
                    except Exception as e:  # noqa: BLE001
                        answer = f"Something went wrong calling the model: {e}"
                st.markdown(answer)
            st.session_state.chat_history.append(("assistant", answer))

    with tab_summary:
        if st.button("Generate summary"):
            with st.spinner("Summarizing..."):
                full_text = " ".join(s.text for s in st.session_state.segments)
                try:
                    st.session_state.summary = summarize_transcript(full_text)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Something went wrong calling the model: {e}")
        if st.session_state.summary:
            st.markdown(st.session_state.summary)

    with tab_transcript:
        for seg in st.session_state.segments:
            st.markdown(f"**[{format_timestamp(seg.start)}]** {seg.text}")


if __name__ == "__main__":
    main()
