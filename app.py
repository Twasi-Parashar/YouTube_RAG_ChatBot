"""
app.py — Flask server for the simple YouTube RAG chatbot.

Run:
    pip install -r requirements.txt
    cp .env.example .env   # then add your GOOGLE_API_KEY
    python app.py

Then open http://localhost:5000
The RAG evaluation dashboard lives at http://localhost:5000/eval
"""
import json
import os
import time

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import evaluation
import rag

load_dotenv()

app = Flask(__name__)
evaluation.init_db()

# Very small in-memory per-conversation history store, keyed by video_id.
# This is a single-user local app, so a process-wide dict is enough — no
# database needed. History resets when the server restarts.
_CONVERSATIONS: dict[str, list[dict]] = {}

MAX_HISTORY_TURNS = 20


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/load_video", methods=["POST"])
def load_video():
    body = request.get_json(silent=True) or {}
    url = body.get("url", "")

    try:
        result = rag.ingest_video(url)
    except rag.InvalidYouTubeURLError as exc:
        return jsonify({"error": str(exc)}), 400
    except rag.TranscriptUnavailableError as exc:
        return jsonify({"error": str(exc)}), 422
    except rag.RagError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Unexpected error during ingestion")
        return jsonify({"error": f"Unexpected error: {exc}"}), 500

    _CONVERSATIONS.setdefault(result["video_id"], [])
    return jsonify(result), 200


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(silent=True) or {}
    video_id = body.get("video_id", "")
    question = body.get("question", "")

    if not video_id:
        return jsonify({"error": "video_id is required. Load a video first."}), 400

    history = _CONVERSATIONS.get(video_id, [])

    start = time.perf_counter()
    try:
        result = rag.answer_question(video_id, question, history)
    except rag.VideoNotIndexedError as exc:
        return jsonify({"error": str(exc)}), 404
    except rag.RagError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Unexpected error during chat")
        return jsonify({"error": f"Unexpected error: {exc}"}), 500
    latency_ms = (time.perf_counter() - start) * 1000

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"]})
    _CONVERSATIONS[video_id] = history[-(MAX_HISTORY_TURNS * 2):]

    evaluation.record_trace(
        video_id=video_id,
        question=question,
        answer=result["answer"],
        citation_count=len(result.get("citations") or []),
        grounded=bool(result.get("grounded", False)),
        latency_ms=latency_ms,
        retrieved_count=result.get("retrieved_count", 0),
        model=rag.CHAT_MODEL,
        source="chat",
    )

    return jsonify(result), 200


@app.route("/api/chat_stream", methods=["POST"])
def chat_stream():
    """Streams the answer as newline-delimited JSON events:
        {"type": "delta", "text": "..."}          zero or more, in order
        {"type": "done", "answer": ..., "citations": [...], "grounded": ...}
        {"type": "error", "message": "..."}       terminal; no "done" follows

    NDJSON (rather than a chunked-JSON blob) so the frontend can render each
    delta the instant it arrives without waiting for the whole response.
    """
    body = request.get_json(silent=True) or {}
    video_id = body.get("video_id", "")
    question = body.get("question", "")

    if not video_id:
        return jsonify({"error": "video_id is required. Load a video first."}), 400

    history = _CONVERSATIONS.get(video_id, [])

    def generate():
        full_answer = ""
        done_event = None
        start = time.perf_counter()
        try:
            for event in rag.answer_question_stream(video_id, question, history):
                if event["type"] == "delta":
                    full_answer += event["text"]
                elif event["type"] == "done":
                    done_event = event
                yield json.dumps(event) + "\n"
                if event["type"] == "error":
                    return  # don't persist a partial/failed turn to history
        except Exception as exc:  # noqa: BLE001 - last-resort safety net
            app.logger.exception("Unexpected error during streaming chat")
            yield json.dumps({"type": "error", "message": f"Unexpected error: {exc}"}) + "\n"
            return
        latency_ms = (time.perf_counter() - start) * 1000

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": full_answer})
        _CONVERSATIONS[video_id] = history[-(MAX_HISTORY_TURNS * 2):]

        if done_event is not None:
            evaluation.record_trace(
                video_id=video_id,
                question=question,
                answer=done_event.get("answer", full_answer),
                citation_count=len(done_event.get("citations") or []),
                grounded=bool(done_event.get("grounded", False)),
                latency_ms=latency_ms,
                retrieved_count=done_event.get("retrieved_count", 0),
                model=rag.CHAT_MODEL,
                source="chat_stream",
            )

    resp = Response(stream_with_context(generate()), mimetype="application/x-ndjson")
    # Discourage any intermediary (proxy, etc.) from holding the whole body
    # before sending — this response is meant to be flushed chunk-by-chunk
    # as it's generated, not batched. (Note: NOT setting direct_passthrough
    # here — that flag requires the generator to yield raw bytes, and this
    # one yields str; Flask already streams generator responses via chunked
    # transfer-encoding without it.)
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"  # no-op outside nginx, harmless here
    return resp


@app.route("/api/summarize", methods=["POST"])
def summarize():
    body = request.get_json(silent=True) or {}
    video_id = body.get("video_id", "")
    if not video_id:
        return jsonify({"error": "video_id is required."}), 400

    try:
        result = rag.generate_summary(video_id)
    except rag.VideoNotIndexedError as exc:
        return jsonify({"error": str(exc)}), 404
    except rag.RagError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Unexpected error during summarization")
        return jsonify({"error": f"Unexpected error: {exc}"}), 500

    return jsonify(result), 200


@app.route("/api/quiz", methods=["POST"])
def quiz():
    body = request.get_json(silent=True) or {}
    video_id = body.get("video_id", "")
    num_questions = body.get("num_questions", 5)
    try:
        num_questions = max(1, min(10, int(num_questions)))
    except (TypeError, ValueError):
        num_questions = 5

    if not video_id:
        return jsonify({"error": "video_id is required."}), 400

    try:
        result = rag.generate_quiz(video_id, num_questions=num_questions)
    except rag.VideoNotIndexedError as exc:
        return jsonify({"error": str(exc)}), 404
    except rag.RagError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Unexpected error during quiz generation")
        return jsonify({"error": f"Unexpected error: {exc}"}), 500

    if not result["questions"]:
        return jsonify({"error": "Could not generate any valid quiz questions. Try again."}), 500

    return jsonify(result), 200


@app.route("/api/reset", methods=["POST"])
def reset_conversation():
    body = request.get_json(silent=True) or {}
    video_id = body.get("video_id", "")
    _CONVERSATIONS[video_id] = []
    return jsonify({"ok": True}), 200


@app.route("/api/cleanup", methods=["POST"])
def cleanup():
    """Wipes all cached video indexes (disk + memory) and all conversation
    history. Called automatically by the frontend when the tab is closed or
    refreshed (via navigator.sendBeacon), and also available as a manual
    "Clear cache" button — so a fresh session doesn't slowly accumulate one
    FAISS folder per video ever tried.

    sendBeacon requests don't wait for or care about the response body, but
    we still return a normal JSON response so the manual button can show a
    confirmation.
    """
    result = rag.clear_all_cache()
    _CONVERSATIONS.clear()
    app.logger.info("Cache cleared: %s", result)
    return jsonify({"ok": True, **result}), 200


@app.route("/health")
def health():
    return jsonify({"status": "ok", "api_key_configured": bool(os.getenv("GOOGLE_API_KEY"))})


# --------------------------------------------------------------------------
# Evaluation dashboard
# --------------------------------------------------------------------------

@app.route("/eval")
def eval_dashboard():
    return render_template("eval_dashboard.html")


@app.route("/api/eval/summary")
def eval_summary():
    return jsonify(evaluation.get_dashboard_summary()), 200


@app.route("/api/eval/examples", methods=["GET"])
def eval_list_examples():
    return jsonify(evaluation.list_eval_examples()), 200


@app.route("/api/eval/examples", methods=["POST"])
def eval_add_example():
    body = request.get_json(silent=True) or {}
    try:
        example_id = evaluation.add_eval_example(
            video_id=body.get("video_id", ""),
            question=body.get("question", ""),
            expected_keywords=body.get("expected_keywords", ""),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"id": example_id}), 201


@app.route("/api/eval/examples/<int:example_id>", methods=["DELETE"])
def eval_delete_example(example_id):
    evaluation.delete_eval_example(example_id)
    return jsonify({"ok": True}), 200


@app.route("/api/eval/run", methods=["POST"])
def eval_run():
    try:
        result = evaluation.run_evaluation(rag)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Evaluation run failed")
        return jsonify({"error": f"Evaluation run failed: {exc}"}), 500
    return jsonify(result), 200


@app.route("/api/eval/runs", methods=["GET"])
def eval_list_runs():
    return jsonify(evaluation.list_eval_runs()), 200


@app.route("/api/eval/runs/<int:run_id>", methods=["GET"])
def eval_run_detail(run_id):
    detail = evaluation.get_eval_run_detail(run_id)
    if detail is None:
        return jsonify({"error": "Run not found."}), 404
    return jsonify(detail), 200


@app.route("/api/eval/cached_videos", methods=["GET"])
def eval_cached_videos():
    """Lists currently loaded/cached video_ids so the dashboard can offer
    them as a dropdown when adding a golden example, instead of the user
    having to copy-paste a raw video ID."""
    videos = []
    if os.path.isdir(rag.VECTORSTORE_DIR):
        for entry in sorted(os.listdir(rag.VECTORSTORE_DIR)):
            entry_path = os.path.join(rag.VECTORSTORE_DIR, entry)
            if os.path.isdir(entry_path) and rag.is_indexed(entry):
                videos.append(entry)
    return jsonify(videos), 200


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "true").lower() == "true"
    # threaded=True matters for streaming responses: the single-threaded dev
    # server can otherwise hold a request open in a way that delays chunks
    # being flushed to the client until the generator fully finishes.
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
