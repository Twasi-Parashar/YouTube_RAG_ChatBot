"""
evaluation.py — lightweight RAG evaluation layer for the YouTube RAG chatbot.

Two things live here:

1. TRACE LOGGING — every real chat turn (streaming or not) gets recorded:
   question, answer, citation count, groundedness, latency, retrieved-chunk
   count, model used. This is the raw material an eval dashboard needs to
   answer "is this actually working well?" instead of just "did it crash?".

2. GOLDEN DATASET + EVAL RUNS — you can save a small set of test questions
   (each tied to a video_id you've already loaded, with keywords you expect
   a correct answer to mention), then run all of them through the real RAG
   pipeline in one click. Each example is scored on:
     - grounded          did the model claim it found support in the transcript?
     - has_citation      did it produce at least one *validated* citation?
     - keyword_hit       does the answer mention the expected keyword(s)?
     - passed            grounded AND has_citation AND keyword_hit
   This is intentionally simple and deterministic rather than another LLM
   call grading the first one — deterministic checks are cheap, fast, $0,
   and don't have their own failure modes to debug.

Storage: a single SQLite file (stdlib `sqlite3`, no new dependency). Fine
for a single-user local app; would need a real database under concurrent
multi-user load, which this app was never designed for anyway.
"""
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = os.getenv("EVAL_DB_PATH", "eval_data.db")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    """Adds any missing columns to an existing table (SQLite has no
    'ADD COLUMN IF NOT EXISTS', so we check PRAGMA table_info ourselves).
    Used so upgrading this app doesn't break an eval_data.db that already
    has real traces/runs recorded in it from before these columns existed.
    """
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, col_type in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                video_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citation_count INTEGER NOT NULL,
                grounded INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                retrieved_count INTEGER NOT NULL,
                model TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'chat'
            );

            CREATE TABLE IF NOT EXISTS eval_examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                video_id TEXT NOT NULL,
                question TEXT NOT NULL,
                expected_keywords TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS eval_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                total_examples INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                skipped INTEGER NOT NULL DEFAULT 0,
                avg_latency_ms REAL NOT NULL,
                avg_citations REAL NOT NULL,
                grounded_rate REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS eval_run_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                example_id INTEGER,
                video_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                expected_keywords TEXT NOT NULL DEFAULT '',
                citation_count INTEGER NOT NULL,
                grounded INTEGER NOT NULL,
                keyword_hit INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                skipped INTEGER NOT NULL DEFAULT 0,
                skip_reason TEXT,
                latency_ms REAL NOT NULL,
                FOREIGN KEY(run_id) REFERENCES eval_runs(id)
            );
            """
        )
        # Added after the tables above already shipped once — migrate
        # existing eval_data.db files forward safely instead of requiring a
        # fresh database (the original CREATE TABLE IF NOT EXISTS blocks
        # above won't add columns to a table that already exists).
        _ensure_columns(conn, "eval_run_results", {
            "judge_faithfulness": "INTEGER",
            "judge_relevance": "INTEGER",
            "judge_reasoning": "TEXT",
            "judge_error": "TEXT",
        })
        _ensure_columns(conn, "eval_runs", {
            "avg_judge_faithfulness": "REAL",
            "avg_judge_relevance": "REAL",
        })


# --------------------------------------------------------------------------
# Trace logging (called from app.py after every real chat turn)
# --------------------------------------------------------------------------

def record_trace(
    *,
    video_id: str,
    question: str,
    answer: str,
    citation_count: int,
    grounded: bool,
    latency_ms: float,
    retrieved_count: int,
    model: str,
    source: str = "chat",
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO traces
                (created_at, video_id, question, answer, citation_count,
                 grounded, latency_ms, retrieved_count, model, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now_iso(), video_id, question, answer, citation_count,
                int(grounded), latency_ms, retrieved_count, model, source,
            ),
        )


def get_dashboard_summary(recent_limit: int = 25) -> dict:
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_traces,
                COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                COALESCE(AVG(citation_count), 0) AS avg_citations,
                COALESCE(AVG(grounded), 0) AS grounded_rate,
                COALESCE(SUM(CASE WHEN citation_count = 0 THEN 1 ELSE 0 END), 0) AS zero_citation_count
            FROM traces
            """
        ).fetchone()

        recent = conn.execute(
            """
            SELECT id, created_at, video_id, question, citation_count,
                   grounded, latency_ms, retrieved_count, model, source
            FROM traces
            ORDER BY id DESC
            LIMIT ?
            """,
            (recent_limit,),
        ).fetchall()

        latencies = [
            r["latency_ms"]
            for r in conn.execute("SELECT latency_ms FROM traces ORDER BY latency_ms").fetchall()
        ]

    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)

    return {
        "total_traces": row["total_traces"],
        "avg_latency_ms": round(row["avg_latency_ms"], 1),
        "p50_latency_ms": round(p50, 1),
        "p95_latency_ms": round(p95, 1),
        "avg_citations": round(row["avg_citations"], 2),
        "grounded_rate": round(row["grounded_rate"], 3),
        "zero_citation_count": row["zero_citation_count"],
        "recent_traces": [dict(r) for r in recent],
    }


def _percentile(sorted_values: list, pct: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * (pct / 100)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


# --------------------------------------------------------------------------
# Golden dataset management
# --------------------------------------------------------------------------

def add_eval_example(video_id: str, question: str, expected_keywords: str) -> int:
    if not video_id.strip() or not question.strip():
        raise ValueError("video_id and question are required.")
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO eval_examples (created_at, video_id, question, expected_keywords)
            VALUES (?, ?, ?, ?)
            """,
            (_now_iso(), video_id.strip(), question.strip(), expected_keywords.strip()),
        )
        return cur.lastrowid


def list_eval_examples() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM eval_examples ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_eval_example(example_id: int) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM eval_examples WHERE id = ?", (example_id,))


# --------------------------------------------------------------------------
# LLM-as-judge
# --------------------------------------------------------------------------
# Deterministic checks (grounded/citation/keyword) catch obvious failures
# cheaply, but can't tell "technically mentions the keyword but the answer
# is actually kind of rambling and half-wrong" from "genuinely good answer".
# An LLM judge fills that gap. It's deliberately a SEPARATE signal from the
# deterministic pass/fail, not blended into it — a judge call can itself be
# wrong, so it's shown alongside the deterministic result rather than
# silently overriding it.

JUDGE_PROMPT = """You are grading an AI assistant's answer to a question about a YouTube \
video's transcript. Judge ONLY based on the evidence given — you were not shown the \
full video, only these excerpts.

Question: {question}

Transcript evidence the assistant had access to:
{evidence}

Assistant's answer:
{answer}

Rate two dimensions, each an integer from 1 (worst) to 5 (best):
- faithfulness: Does the answer stick to what the evidence actually supports, without \
contradicting it or inventing specifics (numbers, names, claims) the evidence doesn't contain? \
An answer that correctly says "the evidence doesn't cover this" when that's true should score high, \
not low.
- relevance: Does the answer actually address the question asked, rather than being off-topic \
or non-responsive?

Respond with ONLY valid JSON, no markdown fences, no preamble, matching exactly:
{{"faithfulness": <1-5>, "relevance": <1-5>, "reasoning": "<one short sentence>"}}
"""


def judge_answer(rag_module, question: str, answer: str, evidence_text: str) -> dict:
    """Calls the same Gemini chat model the app already uses (reusing
    rag_module's client/JSON-parsing helpers rather than duplicating them)
    to rate an answer on faithfulness + relevance. Returns None-valued
    scores with an error message on any failure — never raises, since one
    bad judge call shouldn't abort an entire evaluation run."""
    try:
        llm = rag_module._get_llm()
        prompt = JUDGE_PROMPT.format(
            question=question,
            evidence=(evidence_text or "(no evidence was retrieved)")[:6000],
            answer=answer or "(empty answer)",
        )
        response = llm.invoke(prompt)
        parsed = rag_module._parse_llm_json(response.content)

        faithfulness = parsed.get("faithfulness")
        relevance = parsed.get("relevance")
        faithfulness = int(faithfulness) if isinstance(faithfulness, (int, float)) else None
        relevance = int(relevance) if isinstance(relevance, (int, float)) else None
        if faithfulness is not None:
            faithfulness = max(1, min(5, faithfulness))
        if relevance is not None:
            relevance = max(1, min(5, relevance))

        return {
            "faithfulness": faithfulness,
            "relevance": relevance,
            "reasoning": str(parsed.get("reasoning", ""))[:500],
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - judge failures must not abort the run
        return {"faithfulness": None, "relevance": None, "reasoning": None, "error": str(exc)}


# --------------------------------------------------------------------------
# Evaluation runs
# --------------------------------------------------------------------------

def run_evaluation(rag_module) -> dict:
    """Runs every saved golden example through the real RAG pipeline
    (rag_module.answer_question) and scores it. `rag_module` is passed in
    (rather than imported at module load) purely to keep this module
    testable in isolation with a fake/mock rag module.
    """
    examples = list_eval_examples()
    results = []

    for ex in examples:
        video_id = ex["video_id"]
        question = ex["question"]
        keywords = [k.strip().lower() for k in ex["expected_keywords"].split(",") if k.strip()]

        if not rag_module.is_indexed(video_id):
            results.append(
                {
                    "example_id": ex["id"],
                    "video_id": video_id,
                    "question": question,
                    "answer": "",
                    "expected_keywords": ex["expected_keywords"],
                    "citation_count": 0,
                    "grounded": False,
                    "keyword_hit": False,
                    "passed": False,
                    "skipped": True,
                    "skip_reason": "Video not currently indexed/cached — load it in the app first.",
                    "latency_ms": 0.0,
                    "judge_faithfulness": None,
                    "judge_relevance": None,
                    "judge_reasoning": None,
                    "judge_error": None,
                }
            )
            continue

        start = time.perf_counter()
        try:
            answer_result = rag_module.answer_question(video_id, question, history=[])
            latency_ms = (time.perf_counter() - start) * 1000
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start) * 1000
            results.append(
                {
                    "example_id": ex["id"],
                    "video_id": video_id,
                    "question": question,
                    "answer": "",
                    "expected_keywords": ex["expected_keywords"],
                    "citation_count": 0,
                    "grounded": False,
                    "keyword_hit": False,
                    "passed": False,
                    "skipped": True,
                    "skip_reason": f"Generation failed: {exc}",
                    "latency_ms": latency_ms,
                    "judge_faithfulness": None,
                    "judge_relevance": None,
                    "judge_reasoning": None,
                    "judge_error": None,
                }
            )
            continue

        answer_text = answer_result.get("answer", "")
        citations = answer_result.get("citations", []) or []
        grounded = bool(answer_result.get("grounded", False))
        answer_lower = answer_text.lower()
        keyword_hit = (not keywords) or any(k in answer_lower for k in keywords)
        passed = grounded and len(citations) > 0 and keyword_hit

        judge = judge_answer(
            rag_module, question, answer_text, answer_result.get("evidence_text", "")
        )

        results.append(
            {
                "example_id": ex["id"],
                "video_id": video_id,
                "question": question,
                "answer": answer_text,
                "expected_keywords": ex["expected_keywords"],
                "citation_count": len(citations),
                "grounded": grounded,
                "keyword_hit": keyword_hit,
                "passed": passed,
                "skipped": False,
                "skip_reason": None,
                "latency_ms": latency_ms,
                "judge_faithfulness": judge["faithfulness"],
                "judge_relevance": judge["relevance"],
                "judge_reasoning": judge["reasoning"],
                "judge_error": judge["error"],
            }
        )

    scored = [r for r in results if not r["skipped"]]
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    skipped_count = sum(1 for r in results if r["skipped"])
    avg_latency = sum(r["latency_ms"] for r in scored) / len(scored) if scored else 0.0
    avg_citations = sum(r["citation_count"] for r in scored) / len(scored) if scored else 0.0
    grounded_rate = sum(1 for r in scored if r["grounded"]) / len(scored) if scored else 0.0

    judged = [r for r in scored if r["judge_faithfulness"] is not None]
    avg_judge_faithfulness = (
        sum(r["judge_faithfulness"] for r in judged) / len(judged) if judged else None
    )
    judged_rel = [r for r in scored if r["judge_relevance"] is not None]
    avg_judge_relevance = (
        sum(r["judge_relevance"] for r in judged_rel) / len(judged_rel) if judged_rel else None
    )

    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO eval_runs
                (created_at, total_examples, passed, skipped, avg_latency_ms, avg_citations,
                 grounded_rate, avg_judge_faithfulness, avg_judge_relevance)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now_iso(), total, passed_count, skipped_count, avg_latency, avg_citations,
                grounded_rate, avg_judge_faithfulness, avg_judge_relevance,
            ),
        )
        run_id = cur.lastrowid

        for r in results:
            conn.execute(
                """
                INSERT INTO eval_run_results
                    (run_id, example_id, video_id, question, answer, expected_keywords,
                     citation_count, grounded, keyword_hit, passed, skipped, skip_reason, latency_ms,
                     judge_faithfulness, judge_relevance, judge_reasoning, judge_error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, r["example_id"], r["video_id"], r["question"], r["answer"],
                    r["expected_keywords"], r["citation_count"], int(r["grounded"]),
                    int(r["keyword_hit"]), int(r["passed"]), int(r["skipped"]),
                    r["skip_reason"], r["latency_ms"],
                    r["judge_faithfulness"], r["judge_relevance"], r["judge_reasoning"], r["judge_error"],
                ),
            )

    return {
        "run_id": run_id,
        "total_examples": total,
        "passed": passed_count,
        "skipped": skipped_count,
        "avg_latency_ms": round(avg_latency, 1),
        "avg_citations": round(avg_citations, 2),
        "grounded_rate": round(grounded_rate, 3),
        "avg_judge_faithfulness": round(avg_judge_faithfulness, 2) if avg_judge_faithfulness is not None else None,
        "avg_judge_relevance": round(avg_judge_relevance, 2) if avg_judge_relevance is not None else None,
        "results": results,
    }


def list_eval_runs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_eval_run_detail(run_id: int) -> dict | None:
    with _connect() as conn:
        run = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            return None
        results = conn.execute(
            "SELECT * FROM eval_run_results WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
    return {"run": dict(run), "results": [dict(r) for r in results]}
