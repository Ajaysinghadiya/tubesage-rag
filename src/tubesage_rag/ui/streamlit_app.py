"""Minimal Streamlit UI with clickable timestamp citations."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="TubeSage RAG", page_icon="📺", layout="wide")
st.title("TubeSage RAG")
st.caption("Ask questions across a YouTube transcript library — answers cite exact timestamps.")

with st.sidebar:
    st.header("Retrieval")
    mode = st.selectbox("Mode", ["hybrid", "dense", "bm25"], index=0)
    enable_rerank = st.checkbox("Rerank (local cross-encoder)", value=True)
    strategy = st.selectbox("Chunk strategy filter", ["fixed", "semantic", ""], index=0)
    channel = st.text_input("Channel filter (optional)", value="")
    top_k = st.slider("Top K", 3, 12, 5)
    st.markdown(f"API: `{API_URL}`")

question = st.text_input(
    "Question",
    placeholder="What does Karpathy say about building neural nets from scratch?",
)

if st.button("Ask", type="primary") and question.strip():
    payload = {
        "question": question.strip(),
        "retrieval_mode": mode,
        "enable_rerank": enable_rerank,
        "top_k": top_k,
        "channel": channel.strip() or None,
        "chunk_strategy": strategy or None,
    }
    with st.spinner("Retrieving + generating..."):
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(f"{API_URL.rstrip('/')}/ask", json=payload)
                if resp.status_code >= 400:
                    st.error(f"API error {resp.status_code}: {resp.text}")
                else:
                    data = resp.json()
                    if data.get("refused"):
                        st.warning("Refused / not confidently grounded in the library")
                    st.subheader("Answer")
                    st.write(data.get("answer", ""))
                    cols = st.columns(3)
                    cols[0].metric("Confidence", f"{data.get('confidence', 0):.2f}")
                    cols[1].metric("Latency (ms)", f"{data.get('latency_ms', 0):.0f}")
                    cols[2].metric("Est. cost (USD)", f"{data.get('estimated_cost_usd', 0):.4f}")

                    cites = data.get("citations") or []
                    if cites:
                        st.subheader("Citations")
                        for c in cites:
                            label = c.get("title") or c.get("video_id")
                            start = int(c.get("start_sec") or 0)
                            url = c.get("url")
                            quote = c.get("quote") or ""
                            if url:
                                st.markdown(f"- **[{label} @ {start}s]({url})** — _{quote}_")
                            else:
                                st.markdown(
                                    f"- **{label} @ {start}s** (`{c.get('video_id')}`) — _{quote}_"
                                )

                    flags = data.get("guardrail_flags") or []
                    if flags:
                        st.info("Guardrail flags: " + ", ".join(flags))
        except httpx.HTTPError as exc:
            st.error(f"Could not reach API at {API_URL}: {exc}")
else:
    st.info("Enter a question and click Ask. Make sure the API is running (`make serve-api`).")
