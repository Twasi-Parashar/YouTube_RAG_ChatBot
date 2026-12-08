# YouTube RAG Chat (Simple Local Version)

https://youtube-rag-chatbot-1-nu2v.onrender.com

Paste a YouTube URL, ask questions about the video, get answers grounded in
the transcript with clickable timestamp citations that seek the embedded
player. Runs entirely on your machine — no Docker, no database server.

## Stack

- **Frontend**: plain HTML + Bootstrap 5 + vanilla JS, YouTube IFrame Player API
- **Backend**: Flask
- **RAG**: LangChain + Gemini (`langchain-google-genai`) for embeddings & generation
- **Vector store**: FAISS, saved to disk per video under `vectorstores/` (so reloading a video you've already chatted with is instant and free — no re-embedding)
- **Transcript source**: `youtube-transcript-api`

## How it works

```
YouTube URL
   → extract video_id (validated, only real YouTube hosts allowed)
   → fetch transcript segments (youtube-transcript-api)
   → group into timestamp-aware chunks (~800 chars, preserves real start/end times)
   → embed each chunk (Gemini text-embedding-004) → FAISS index (cached to disk)

Question
   → hybrid retrieval: dense (FAISS embeddings) + lexical (BM25 keyword
     search), fused via Reciprocal Rank Fusion → top-6 chunks
   → Gemini answers using ONLY that evidence, forced into JSON:
        {"answer": "...", "citation_ids": [...], "grounded": true/false}
   → citation_ids are validated against what was actually retrieved
     (any id the model invents is silently dropped — never shown to the user)
   → frontend renders the answer + clickable timestamp chips that seek the
     embedded YouTube player
```

**Hybrid retrieval**: pure embedding similarity can miss exact terms — a
proper noun, a number, an acronym said once — because a semantically-similar
chunk can outscore the chunk that actually contains the literal word. BM25
(classic keyword search) is blind to paraphrase but very good at exact
matches. Combining both via Reciprocal Rank Fusion covers each other's blind
spots without a second vector index or paid service — the BM25 index is
pure Python (`rank_bm25`), built lazily per video and cached in memory.

If the transcript doesn't support an answer, the model is instructed to say
so rather than guess, and the UI flags ungrounded answers with a small
warning indicator instead of a citation chip.

Answers **stream** to the UI token-by-token as Gemini generates them (via
`fetch` + newline-delimited JSON, not the older wait-for-the-whole-response
approach) — citations are still only attached after the full answer is in
and validated, so streaming speed never comes at the cost of citation
accuracy. You can click the stop icon mid-generation to cancel. Text is
revealed one character at a time on the frontend (a real typewriter effect,
decoupled from how the network happens to batch chunks), at roughly 70
characters/second.

**Multilingual transcripts**: the app no longer forces every transcript to
English. It prefers an English transcript if one exists, but if a video only
has captions in another language (Hindi, Spanish, Japanese, etc.), it uses
that transcript directly — no forced translation, which was both a failure
point and lossy. Gemini's embeddings and chat model are natively
multilingual, so retrieval and answering both work correctly on non-English
evidence, and the model answers in whichever language you ask your question
in. The detected transcript language is shown as a small badge next to the
video title.

**Videos with no captions at all** (in any language) fail cleanly with an
explicit message rather than a stack trace or a silent wrong answer.

**Summarize & Quiz**: two extra buttons in the chat header. "Summarize"
generates a citation-validated bullet-point overview; "Quiz me" generates
5 multiple-choice questions with explanations and citation links, graded
interactively client-side. Both sample chunks evenly spaced across the
*whole* video (not similarity-searched against a query, since there isn't
one) so long videos don't blow the token budget while still covering
beginning-to-end.

## Setup

1. **Get a free Gemini API key**: https://aistudio.google.com/apikey

2. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure**:
   ```bash
   cp .env.example .env
   # edit .env and set GOOGLE_API_KEY=<your key>
   ```

4. **Run**:
   ```bash
   python app.py
   ```

5. Open **http://localhost:5000**, paste a YouTube URL (must have captions —
   auto-generated captions work fine), click **Load Video**, then chat.

## Evaluation dashboard

At `/eval` (e.g. `http://localhost:5000/eval`) — a real, working RAG evaluation
dashboard, not a mockup:

- **Live traces**: every real chat turn (streaming or not) is automatically
  logged to a local SQLite file (`eval_data.db`) — question, answer,
  citation count, groundedness, retrieved-chunk count, latency, model. The
  dashboard shows aggregate metrics (total traces, avg/p95 latency, grounded
  rate, avg citations, zero-citation count) plus a table of recent traces.
- **Golden dataset**: save a small set of test questions, each tied to a
  video you've already loaded (picked from a dropdown of currently cached
  videos) with keywords you expect a correct answer to mention.
- **Evaluation runs**: click "Run evaluation" to run every saved golden
  question through the real RAG pipeline in one click. Each is scored two
  ways:
  - **Deterministic** (grounded, has a validated citation, mentions the
    expected keyword) — cheap, fast, $0, and has no failure modes of its own.
  - **LLM-as-judge**: a separate Gemini call rates the answer 1-5 on
    faithfulness (does it stick to the evidence, without inventing or
    contradicting it?) and relevance (does it actually address the
    question?), with a one-line reasoning shown per question. This is a
    genuinely *separate* signal, never blended into the deterministic
    pass/fail — a judge call can itself be wrong, so if judging fails for
    an example (API hiccup, etc.) that example still gets its deterministic
    score; only the judge columns show "n/a".
  Runs are saved so you can compare pass rates and judge scores over time
  as you change the app (chunking size, retrieval top-k, prompts, etc.).

A question can only be scored for a video that's currently indexed
(visible in the video-picker dropdown when adding one); if you later clear
the cache or refresh, existing golden questions stay saved but will show as
"skipped" in a run until that video is loaded again.

## Project structure

```
app.py                 Flask routes (load_video, chat, chat_stream, reset,
                        cleanup, eval dashboard routes, health)
rag.py                 All RAG logic: URL parsing, transcript fetch,
                        chunking, embedding/indexing, retrieval, grounded
                        generation (streaming + non-streaming), citation
                        validation
evaluation.py           Trace logging + golden dataset + evaluation runs
                        (SQLite, stdlib only)
templates/index.html   Chat app page layout
templates/eval_dashboard.html  Evaluation dashboard page layout
static/css/style.css   Chat app styling
static/css/eval.css    Evaluation dashboard styling (extends style.css)
static/js/main.js      YouTube player control, fetch calls, rendering
static/js/eval.js      Evaluation dashboard: tabs, tables, run triggering
vectorstores/          FAISS indexes, one folder per video_id (auto-created)
eval_data.db            SQLite file for traces/golden dataset/runs (auto-created)
.env.example           Config template
```

## Notes & limitations

- **Single-process, single-user**: conversation history is kept in memory
  (`_CONVERSATIONS` dict in `app.py`), not a database. Restarting the server
  clears chat history (but not the FAISS caches — those persist on disk).
- **Videos without captions** can't be ingested — YouTube's own captions
  (manual or auto-generated) are the only transcript source used.
- **YouTube occasionally blocks transcript requests** from certain networks/IPs
  (returns a 403 under the hood). If "Load Video" fails with a message about
  requests being blocked, wait a bit and retry, or try a different network.
  This is a YouTube-side restriction, not a bug in this app.
- **Cache lifecycle**: FAISS indexes persist to disk (`vectorstores/`) for
  instant reload *within* a session, but are wiped automatically when the
  tab is closed or refreshed (via `navigator.sendBeacon` on page unload), or
  manually via the "Clear cache" button in the top nav. This trades away
  cross-session caching in exchange for not accumulating disk space with
  every video you ever try. If you want a video to stay cached across
  restarts instead, that behavior is easy to remove — just delete the
  `pagehide` listener in `static/js/main.js`.
- **Citations link to real timestamps only**: the backend builds the
  `citation_ids → timestamp` mapping from the chunks actually retrieved for
  that question; the model never gets to invent a timestamp.
- To re-index a video with different chunking settings, delete its folder
  under `vectorstores/<video_id>` and load it again.
- This is intentionally the simple, single-machine version — no
  authentication, no multi-user isolation, no evaluation dashboard.
