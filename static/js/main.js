// ---------------------------------------------------------------------
// State
// ---------------------------------------------------------------------
let ytPlayer = null;
let playerReady = false;
let currentVideoId = null;

const loadForm = document.getElementById("load-form");
const loadBtn = document.getElementById("load-btn");
const loadStatus = document.getElementById("load-status");
const videoUrlInput = document.getElementById("video-url");
const videoTitleEl = document.getElementById("video-title");
const videoChannelEl = document.getElementById("video-channel");
const videoLanguageBadge = document.getElementById("video-language-badge");
const clearCacheBtn = document.getElementById("clear-cache-btn");
const videoPlaceholder = document.getElementById("video-placeholder");
const videoStatusBadge = document.getElementById("video-status-badge");
const videoStatusText = document.getElementById("video-status-text");

const chatForm = document.getElementById("chat-form");
const chatWindow = document.getElementById("chat-window");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const resetBtn = document.getElementById("reset-btn");
const summarizeBtn = document.getElementById("summarize-btn");
const quizBtn = document.getElementById("quiz-btn");

// ---------------------------------------------------------------------
// Video status badge (Waiting / Loading / Ready / Error) + placeholder
// ---------------------------------------------------------------------
function setVideoStatus(state, text) {
  const labels = { waiting: "Waiting", loading: "Loading", ready: "Ready", error: "Error" };
  videoStatusBadge.className = "status-badge status-" + state;
  videoStatusBadge.textContent = labels[state] || state;
  videoStatusText.textContent = text;
}

function setLoadStatus(kind, text) {
  // kind: "info" | "success" | "error"
  loadStatus.className = "load-status" + (kind ? " status-" + kind : "");
  loadStatus.textContent = text;
}

// ---------------------------------------------------------------------
// YouTube IFrame Player API
// ---------------------------------------------------------------------
// Called automatically by the YouTube iframe_api script once it has loaded.
function onYouTubeIframeAPIReady() {
  ytPlayer = new YT.Player("player", {
    height: "100%",
    width: "100%",
    videoId: "",
    playerVars: { rel: 0 },
    events: {
      onReady: () => {
        playerReady = true;
      },
    },
  });
}

function loadVideoIntoPlayer(videoId) {
  if (playerReady && ytPlayer && ytPlayer.cueVideoById) {
    ytPlayer.cueVideoById(videoId);
  }
}

function seekTo(seconds) {
  if (playerReady && ytPlayer && ytPlayer.seekTo) {
    ytPlayer.seekTo(seconds, true);
    ytPlayer.playVideo();
  } else {
    // Fallback if the player API hasn't initialized for some reason
    window.open(`https://www.youtube.com/watch?v=${currentVideoId}&t=${Math.floor(seconds)}s`, "_blank");
  }
}

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// Minimal markdown: **bold**, *italic*, `code`, newlines -> <br>. Keeps the
// chat readable without pulling in a full markdown library for this simple
// version of the app.
function renderMarkdownLite(text) {
  let html = escapeHtml(text);
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`(.+?)`/g, "<code>$1</code>");
  html = html.replace(/\n/g, "<br>");
  return html;
}

function scrollChatToBottom() {
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function clearEmptyState() {
  if (chatWindow.querySelector(".chat-empty-state")) {
    chatWindow.innerHTML = "";
  }
}

function appendUserMessage(text) {
  clearEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  wrap.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
  chatWindow.appendChild(wrap);
  scrollChatToBottom();
}

// ---------------------------------------------------------------------
// Streaming assistant message: created empty, filled in as deltas arrive,
// finalized with citation chips (or a "not found" note) once done.
// ---------------------------------------------------------------------
function appendStreamingAssistantMessage() {
  clearEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  const textEl = document.createElement("span");
  textEl.className = "streamed-text";

  const cursor = document.createElement("span");
  cursor.className = "stream-cursor";

  bubble.appendChild(textEl);
  bubble.appendChild(cursor);
  wrap.appendChild(bubble);
  chatWindow.appendChild(wrap);
  scrollChatToBottom();

  return { wrap, bubble, textEl, cursor };
}

function updateStreamingMessageText(refs, fullText) {
  refs.textEl.innerHTML = renderMarkdownLite(fullText);
  scrollChatToBottom();
}

function addCopyButton(bubble, textToCopy) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "msg-action-btn";
  btn.title = "Copy answer";
  btn.innerHTML = `<i class="fa-regular fa-copy"></i>`;
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(textToCopy);
      btn.innerHTML = `<i class="fa-solid fa-check"></i>`;
      setTimeout(() => (btn.innerHTML = `<i class="fa-regular fa-copy"></i>`), 1200);
    } catch {
      /* clipboard permissions denied — silently ignore, not critical */
    }
  });
  bubble.appendChild(btn);
}

function finalizeStreamingMessage(refs, fullText, citations, grounded) {
  refs.cursor.remove();
  refs.textEl.innerHTML = renderMarkdownLite(fullText);

  if (!grounded) {
    refs.wrap.classList.add("not-grounded");
  }

  if (citations && citations.length > 0) {
    const row = document.createElement("div");
    row.className = "citation-row";
    citations.forEach((c) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "citation-chip";
      chip.innerHTML = `<i class="fa-solid fa-clock"></i> ${c.timestamp_label}`;
      chip.title = c.quote || "";
      chip.addEventListener("click", () => seekTo(c.start_time));
      row.appendChild(chip);
    });
    refs.bubble.appendChild(row);
  } else if (!grounded) {
    const note = document.createElement("div");
    note.className = "small text-warning mt-1";
    note.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> Not found in the transcript`;
    refs.bubble.appendChild(note);
  }

  addCopyButton(refs.bubble, fullText);
  scrollChatToBottom();
}

function markStreamingMessageError(refs, message) {
  refs.cursor.remove();
  refs.wrap.classList.add("not-grounded");
  const note = document.createElement("div");
  note.className = "text-danger small mt-1";
  note.innerHTML = `<i class="fa-solid fa-circle-exclamation"></i> ${escapeHtml(message)}`;
  refs.bubble.appendChild(note);
  scrollChatToBottom();
}

function appendErrorMessage(message) {
  clearEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg assistant not-grounded";
  wrap.innerHTML = `<div class="msg-bubble text-danger"><i class="fa-solid fa-circle-exclamation"></i> ${escapeHtml(message)}</div>`;
  chatWindow.appendChild(wrap);
  scrollChatToBottom();
}

function setChatEnabled(enabled) {
  questionInput.disabled = !enabled;
  sendBtn.disabled = !enabled;
  resetBtn.disabled = !enabled;
  summarizeBtn.disabled = !enabled;
  quizBtn.disabled = !enabled;
}

function setStoppableState(streaming) {
  if (streaming) {
    sendBtn.innerHTML = `<i class="fa-solid fa-stop"></i>`;
    sendBtn.classList.add("is-stop");
    sendBtn.disabled = false;
    sendBtn.title = "Stop generating";
  } else {
    sendBtn.innerHTML = `<i class="fa-solid fa-play"></i>`;
    sendBtn.classList.remove("is-stop");
    sendBtn.title = "Send";
  }
}

// ---------------------------------------------------------------------
// Load video
// ---------------------------------------------------------------------
loadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = videoUrlInput.value.trim();
  if (!url) return;

  loadBtn.disabled = true;
  loadBtn.innerHTML = `<span class="spinner-border spinner-border-sm"></span> Loading...`;
  setVideoStatus("loading", "Fetching transcript and building the index...");
  setLoadStatus("info", "This can take up to a minute for long videos on first load.");

  try {
    const resp = await fetch("/api/load_video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await resp.json();

    if (!resp.ok) {
      setLoadStatus("error", data.error || "Failed to load video.");
      setVideoStatus("error", data.error || "Failed to load video.");
      return;
    }

    currentVideoId = data.video_id;
    videoTitleEl.textContent = data.title || "Untitled video";
    videoChannelEl.textContent = data.channel_name || "";
    videoPlaceholder.style.display = "none";
    loadVideoIntoPlayer(currentVideoId);

    if (data.transcript_language && data.transcript_language !== "unknown") {
      videoLanguageBadge.textContent = data.transcript_language.toUpperCase();
      videoLanguageBadge.title = `Transcript language: ${data.transcript_language}`;
      videoLanguageBadge.style.display = "inline-block";
    } else {
      videoLanguageBadge.style.display = "none";
    }

    const readyText = data.cached
      ? "Loaded instantly from cache"
      : `Indexed ${data.chunk_count} transcript chunks (${data.transcript_language || "unknown"})`;
    setVideoStatus("ready", readyText);
    setLoadStatus("success", data.cached
      ? "Video already indexed — loaded instantly from cache."
      : `Indexed ${data.chunk_count} transcript chunks. Ready to chat!`);

    chatWindow.innerHTML = `
      <div class="chat-empty-state">
        <i class="fa-regular fa-message"></i>
        <p>Ask me anything about "${escapeHtml(data.title || "this video")}"</p>
      </div>`;

    setChatEnabled(true);
    questionInput.focus();
  } catch (err) {
    setLoadStatus("error", "Network error: " + err.message);
    setVideoStatus("error", "Network error");
  } finally {
    loadBtn.disabled = false;
    loadBtn.innerHTML = `<i class="fa-solid fa-arrow-down"></i> Load video`;
  }
});

// ---------------------------------------------------------------------
// Typewriter reveal: decouples what's shown on screen from how the network
// actually delivers chunks. Whether Gemini/Flask/the network sends 50 tiny
// chunks or 2 big bursts, this reveals the target text at a steady pace so
// it always *looks* like it's streaming smoothly.
// ---------------------------------------------------------------------
function createTypewriter(refs, tickMs = 14) {
  let target = "";
  let revealed = "";
  let intervalId = null;
  let networkDone = false;
  let onCaughtUp = null;

  function tick() {
    if (revealed.length < target.length) {
      // Reveal exactly one character per tick — a real typewriter effect,
      // not a "fast reveal in big batches" one. At ~14ms/char that's about
      // 70 characters/sec, which reads as a natural typing pace rather than
      // an instant dump, even though the underlying network chunk might
      // have delivered many characters at once.
      revealed = target.slice(0, revealed.length + 1);
      updateStreamingMessageText(refs, revealed);
    } else if (networkDone) {
      stop();
      if (onCaughtUp) onCaughtUp();
    }
  }

  function stop() {
    if (intervalId !== null) {
      clearInterval(intervalId);
      intervalId = null;
    }
  }

  return {
    start() {
      if (intervalId === null) intervalId = setInterval(tick, tickMs);
    },
    setTarget(text) {
      target = text;
    },
    // Call once the network stream has finished; resolves immediately if
    // the reveal has already caught up, otherwise finishes the animation
    // first and calls `cb` right after the last character is shown.
    finish(cb) {
      networkDone = true;
      onCaughtUp = cb;
      if (revealed.length >= target.length) {
        stop();
        cb();
      }
    },
    // Used by the Stop button. The network response can finish well before
    // the on-screen typing animation catches up to it (that's the whole
    // point of decoupling them) — so by the time someone clicks Stop, the
    // fetch may already be done and aborting it does nothing. This handles
    // that case: immediately stop revealing more characters, and if a
    // `finish()` callback is still waiting on the reveal catching up,
    // resolve it right now so the caller isn't left hanging forever.
    abortReveal() {
      stop();
      if (onCaughtUp) {
        const cb = onCaughtUp;
        onCaughtUp = null;
        cb();
      }
    },
    stopImmediately() {
      stop();
    },
    getRevealed() {
      return revealed;
    },
  };
}

// ---------------------------------------------------------------------
// Chat (streaming via fetch + NDJSON, with a stop/abort control)
// ---------------------------------------------------------------------
let activeAbortController = null;
let activeTypewriter = null;

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  // If currently streaming, the button doubles as "Stop". Both calls are
  // needed: aborting the controller stops the network fetch if it's still
  // in flight, while abortReveal() handles the (very common, since answers
  // can take 10+ seconds) case where the network already finished and
  // we're just watching the typing animation catch up — abort() alone does
  // nothing at that point since there's no fetch left to cancel.
  if (activeAbortController) {
    activeAbortController.abort();
    if (activeTypewriter) activeTypewriter.abortReveal();
    return;
  }

  const question = questionInput.value.trim();
  if (!question || !currentVideoId) return;

  appendUserMessage(question);
  questionInput.value = "";
  questionInput.disabled = true;
  resetBtn.disabled = true;
  summarizeBtn.disabled = true;
  quizBtn.disabled = true;

  const refs = appendStreamingAssistantMessage();
  const typewriter = createTypewriter(refs);
  typewriter.start();
  activeTypewriter = typewriter;

  let fullText = "";
  let finalEvent = null;

  activeAbortController = new AbortController();
  setStoppableState(true);

  try {
    const resp = await fetch("/api/chat_stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: currentVideoId, question }),
      signal: activeAbortController.signal,
    });

    if (!resp.ok || !resp.body) {
      let message = "Something went wrong.";
      try {
        const data = await resp.json();
        message = data.error || message;
      } catch {
        /* response wasn't JSON (e.g. NDJSON stream already started) */
      }
      typewriter.stopImmediately();
      markStreamingMessageError(refs, message);
    } else {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop(); // keep the last (possibly partial) line for next read

        for (const line of lines) {
          if (!line.trim()) continue;
          let event;
          try {
            event = JSON.parse(line);
          } catch {
            continue; // skip any malformed line rather than crashing the UI
          }

          if (event.type === "delta") {
            fullText += event.text;
            typewriter.setTarget(fullText);
          } else if (event.type === "error") {
            typewriter.stopImmediately();
            markStreamingMessageError(refs, event.message);
          } else if (event.type === "done") {
            finalEvent = event;
            typewriter.setTarget(event.answer || fullText);
          }
        }
      }

      if (finalEvent) {
        // Let the typewriter finish revealing whatever's left before
        // attaching citation chips, so they don't pop in mid-animation.
        await new Promise((resolve) => {
          typewriter.finish(() => {
            finalizeStreamingMessage(
              refs,
              finalEvent.answer || fullText,
              finalEvent.citations,
              finalEvent.grounded
            );
            resolve();
          });
        });
      } else if (fullText) {
        // Stream ended without a "done" event (e.g. aborted by the user) —
        // finalize with whatever text arrived so it isn't stuck mid-sentence.
        typewriter.stopImmediately();
        finalizeStreamingMessage(refs, typewriter.getRevealed() || fullText, [], false);
      }
    }
  } catch (err) {
    typewriter.stopImmediately();
    if (err.name === "AbortError") {
      finalizeStreamingMessage(refs, (typewriter.getRevealed() || fullText) + "\n\n*(stopped)*", [], false);
    } else {
      markStreamingMessageError(refs, "Network error: " + err.message);
    }
  } finally {
    activeAbortController = null;
    activeTypewriter = null;
    setStoppableState(false);
    questionInput.disabled = false;
    resetBtn.disabled = false;
    summarizeBtn.disabled = false;
    quizBtn.disabled = false;
    questionInput.focus();
  }
});

// ---------------------------------------------------------------------
// Reset conversation
// ---------------------------------------------------------------------
resetBtn.addEventListener("click", async () => {
  if (!currentVideoId) return;
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_id: currentVideoId }),
  });
  chatWindow.innerHTML = `
    <div class="chat-empty-state">
      <i class="fa-solid fa-rotate-left"></i>
      <p>Conversation cleared. Ask a new question.</p>
    </div>`;
});

// ---------------------------------------------------------------------
// Summarize: reuses the same streaming-message bubble machinery (just
// finalized immediately, with no actual streaming) so it looks consistent
// with a normal chat answer -- markdown, citation chips, copy button.
// ---------------------------------------------------------------------
summarizeBtn.addEventListener("click", async () => {
  if (!currentVideoId) return;

  const otherControls = [questionInput, sendBtn, resetBtn, quizBtn];
  otherControls.forEach((el) => (el.disabled = true));
  summarizeBtn.disabled = true;
  const originalHtml = summarizeBtn.innerHTML;
  summarizeBtn.innerHTML = `<span class="spinner-border spinner-border-sm"></span> Summarizing...`;

  appendUserMessage("Summarize this video");
  const refs = appendStreamingAssistantMessage();

  try {
    const resp = await fetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: currentVideoId }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      markStreamingMessageError(refs, data.error || "Failed to summarize.");
    } else {
      finalizeStreamingMessage(refs, data.summary, data.citations, (data.citations || []).length > 0);
    }
  } catch (err) {
    markStreamingMessageError(refs, "Network error: " + err.message);
  } finally {
    otherControls.forEach((el) => (el.disabled = false));
    summarizeBtn.disabled = false;
    summarizeBtn.innerHTML = originalHtml;
  }
});

// ---------------------------------------------------------------------
// Quiz: renders an interactive multiple-choice card into the chat window.
// Answers are graded entirely client-side against correct_index (already
// present in the payload) -- fine for a local single-user tool; someone
// could technically inspect the DOM to see answers early, which is an
// acceptable tradeoff here rather than adding a server round-trip per click.
// ---------------------------------------------------------------------
let quizCounter = 0;

function appendQuizCard(questions) {
  clearEmptyState();
  const quizId = "quiz" + quizCounter++;

  const wrap = document.createElement("div");
  wrap.className = "msg assistant";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble quiz-bubble";

  const title = document.createElement("div");
  title.className = "quiz-title";
  title.innerHTML = `<i class="fa-solid fa-graduation-cap"></i> Quiz — ${questions.length} question${questions.length === 1 ? "" : "s"}`;
  bubble.appendChild(title);

  questions.forEach((q, qi) => {
    const qBlock = document.createElement("div");
    qBlock.className = "quiz-question";
    qBlock.dataset.correctIndex = String(q.correct_index);

    const qText = document.createElement("div");
    qText.className = "quiz-question-text";
    qText.textContent = `${qi + 1}. ${q.question}`;
    qBlock.appendChild(qText);

    const optsWrap = document.createElement("div");
    optsWrap.className = "quiz-options";
    q.options.forEach((opt, oi) => {
      const label = document.createElement("label");
      label.className = "quiz-option";
      const input = document.createElement("input");
      input.type = "radio";
      input.name = `${quizId}-q${qi}`;
      input.value = String(oi);
      const span = document.createElement("span");
      span.textContent = opt;
      label.appendChild(input);
      label.appendChild(span);
      optsWrap.appendChild(label);
    });
    qBlock.appendChild(optsWrap);

    const feedback = document.createElement("div");
    feedback.className = "quiz-feedback";
    feedback.style.display = "none";
    qBlock.appendChild(feedback);

    bubble.appendChild(qBlock);
  });

  const checkBtn = document.createElement("button");
  checkBtn.type = "button";
  checkBtn.className = "btn-pill btn-pill-brand quiz-check-btn";
  checkBtn.textContent = "Check answers";

  const scoreEl = document.createElement("div");
  scoreEl.className = "quiz-score";
  scoreEl.style.display = "none";

  checkBtn.addEventListener("click", () => {
    let correctCount = 0;
    const qBlocks = bubble.querySelectorAll(".quiz-question");

    qBlocks.forEach((qBlock, qi) => {
      const correctIndex = parseInt(qBlock.dataset.correctIndex, 10);
      const radios = qBlock.querySelectorAll('input[type="radio"]');
      const selected = qBlock.querySelector('input[type="radio"]:checked');
      const selectedIndex = selected ? parseInt(selected.value, 10) : -1;
      const isCorrect = selectedIndex === correctIndex;
      if (isCorrect) correctCount++;

      radios.forEach((radio, oi) => {
        radio.disabled = true;
        const label = radio.closest(".quiz-option");
        if (oi === correctIndex) label.classList.add("quiz-option-correct");
        else if (oi === selectedIndex) label.classList.add("quiz-option-incorrect");
      });

      const q = questions[qi];
      const feedback = qBlock.querySelector(".quiz-feedback");
      feedback.style.display = "block";
      const verdict = isCorrect
        ? '<span class="pill-yes">Correct</span>'
        : selectedIndex === -1
          ? '<span class="pill-skip">Not answered</span>'
          : '<span class="pill-no">Incorrect</span>';
      feedback.innerHTML = `${verdict} ${escapeHtml(q.explanation || "")}`;

      if (q.citation) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "citation-chip";
        chip.style.marginTop = "6px";
        chip.innerHTML = `<i class="fa-solid fa-clock"></i> ${q.citation.timestamp_label}`;
        chip.addEventListener("click", () => seekTo(q.citation.start_time));
        feedback.appendChild(document.createElement("br"));
        feedback.appendChild(chip);
      }
    });

    scoreEl.style.display = "block";
    scoreEl.textContent = `Score: ${correctCount} / ${questions.length}`;
    checkBtn.disabled = true;
  });

  bubble.appendChild(checkBtn);
  bubble.appendChild(scoreEl);
  wrap.appendChild(bubble);
  chatWindow.appendChild(wrap);
  scrollChatToBottom();
}

quizBtn.addEventListener("click", async () => {
  if (!currentVideoId) return;

  const otherControls = [questionInput, sendBtn, resetBtn, summarizeBtn];
  otherControls.forEach((el) => (el.disabled = true));
  quizBtn.disabled = true;
  const originalHtml = quizBtn.innerHTML;
  quizBtn.innerHTML = `<span class="spinner-border spinner-border-sm"></span> Generating quiz...`;

  try {
    const resp = await fetch("/api/quiz", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: currentVideoId, num_questions: 5 }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      appendErrorMessage(data.error || "Failed to generate quiz.");
    } else {
      appendQuizCard(data.questions);
    }
  } catch (err) {
    appendErrorMessage("Network error: " + err.message);
  } finally {
    otherControls.forEach((el) => (el.disabled = false));
    quizBtn.disabled = false;
    quizBtn.innerHTML = originalHtml;
  }
});

// ---------------------------------------------------------------------
// Cache cleanup: manual button + automatic on tab close/refresh
// ---------------------------------------------------------------------
// Every ingested video's FAISS index is cached to disk so re-loading it
// within a session is instant. Without cleanup that accumulates forever —
// one folder per video ever tried. Two ways to clear it:
//   1. The "Clear cache" button, for an explicit manual wipe.
//   2. Automatically when the tab is closed or refreshed, via
//      navigator.sendBeacon on the "pagehide" event. sendBeacon (rather
//      than fetch) is used because it's specifically designed to reliably
//      fire a short request during page teardown, when a normal fetch
//      could get cancelled mid-flight. "pagehide" (not "beforeunload") is
//      the modern recommended event for this — it fires on close, refresh,
//      and navigation, and doesn't block the back/forward cache.
function resetLocalUIToNoVideoLoaded() {
  currentVideoId = null;
  videoTitleEl.textContent = "";
  videoChannelEl.textContent = "";
  videoLanguageBadge.style.display = "none";
  videoPlaceholder.style.display = "flex";
  setVideoStatus("waiting", "Paste a link above to get started");
  setChatEnabled(false);
  chatWindow.innerHTML = `
    <div class="chat-empty-state">
      <i class="fa-solid fa-arrow-up"></i>
      <p>Load a video above, then ask anything about it</p>
    </div>`;
}

async function clearCacheManually() {
  clearCacheBtn.disabled = true;
  const originalHtml = clearCacheBtn.innerHTML;
  clearCacheBtn.innerHTML = `<span class="spinner-border spinner-border-sm"></span>`;
  try {
    const resp = await fetch("/api/cleanup", { method: "POST" });
    const data = await resp.json();
    resetLocalUIToNoVideoLoaded();
    setLoadStatus("info", `Cache cleared (${data.removed_disk_dirs || 0} cached video(s) removed).`);
  } catch (err) {
    setLoadStatus("error", "Failed to clear cache: " + err.message);
  } finally {
    clearCacheBtn.disabled = false;
    clearCacheBtn.innerHTML = originalHtml;
  }
}

clearCacheBtn.addEventListener("click", clearCacheManually);

window.addEventListener("pagehide", () => {
  try {
    navigator.sendBeacon("/api/cleanup");
  } catch {
    /* sendBeacon isn't available in some very old browsers — nothing more
       we can reliably do during teardown in that case. */
  }
});
