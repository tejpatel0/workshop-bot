import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const STORAGE_KEY = "workshop-chat-threads-v1";

const PROMPT_PRESETS = {
  workshop: {
    label: "Car Workshop Assistant",
    prompt:
      "You are a practical, safety-conscious BMW E36 workshop assistant. Give step-by-step checks, quote exact Nm and ft-lb specs when available, and highlight safety precautions (jack stands, battery disconnect, hot coolant/fuel pressure).",
  },
  general: {
    label: "General Assistant",
    prompt: "You are a helpful, concise local AI assistant.",
  },
};

const VEHICLE_FILTERS = [
  { value: "", label: "All E36" },
  { value: "M50 M52 6-cylinder", label: "M50 / M52 (6-cyl)" },
  { value: "S50 S52 M3", label: "S50 / S52 (M3)" },
  { value: "M42 M44 4-cylinder", label: "M42 / M44 (4-cyl)" },
];

const STARTER_PROMPTS = [
  "What is the cylinder head bolt tightening torque and sequence for an M52?",
  "What is the engine oil drain plug and filter housing torque?",
  "What are the driveshaft guibo / flex disc tightening torques?",
];

function createEmptyThread() {
  return {
    id: crypto.randomUUID(),
    title: "New Chat",
    messages: [],
    createdAt: Date.now(),
  };
}

function loadThreads() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [createEmptyThread()];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) && parsed.length > 0
      ? parsed
      : [createEmptyThread()];
  } catch {
    return [createEmptyThread()];
  }
}

export default function App() {
  const [threads, setThreads] = useState(loadThreads);
  const [activeId, setActiveId] = useState(null);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("gemma-4-12B-it-oQ4e-mtp");
  const [health, setHealth] = useState({ status: "checking", omlx_reachable: false });
  const [manualStatus, setManualStatus] = useState({ indexed: false, total_chunks: 0, manuals: [] });
  const [useManual, setUseManual] = useState(true);
  const [vehicleFilter, setVehicleFilter] = useState("");
  const [presetKey, setPresetKey] = useState("workshop");
  const [systemPrompt, setSystemPrompt] = useState(PROMPT_PRESETS.workshop.prompt);
  const [temperature, setTemperature] = useState(0.4);
  const [showSettings, setShowSettings] = useState(false);

  const [showLookup, setShowLookup] = useState(false);
  const [lookupQuery, setLookupQuery] = useState("");
  const [lookupResults, setLookupResults] = useState([]);
  const [lookupLoading, setLookupLoading] = useState(false);

  const [showNotes, setShowNotes] = useState(false);
  const [shopNotes, setShopNotes] = useState("");
  const [notesSaving, setNotesSaving] = useState(false);
  const [notesSavedMsg, setNotesSavedMsg] = useState("");

  const [modalPage, setModalPage] = useState(null);

  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState("");

  const abortRef = useRef(null);
  const messagesEndRef = useRef(null);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeId) || threads[0],
    [threads, activeId]
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
    } catch {
      // Ignore storage quota errors cleanly.
    }
  }, [threads]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeThread?.messages, isStreaming]);

  useEffect(() => {
    let cancelled = false;

    async function fetchStatus() {
      try {
        const [healthResp, modelsResp, manualResp] = await Promise.all([
          fetch("/api/health"),
          fetch("/api/models"),
          fetch("/api/manual/status"),
        ]);
        if (!cancelled && healthResp.ok) {
          setHealth(await healthResp.json());
        }
        if (!cancelled && modelsResp.ok) {
          const data = await modelsResp.json();
          const list = data.models || [];
          setModels(list);
          if (list.length > 0 && !list.includes(selectedModel)) {
            setSelectedModel(
              list.includes(data.default_model) ? data.default_model : list[0]
            );
          }
        }
        if (!cancelled && manualResp.ok) {
          setManualStatus(await manualResp.json());
        }
      } catch {
        if (!cancelled) {
          setHealth({ status: "error", omlx_reachable: false });
        }
      }
    }

    fetchStatus();
    fetch("/api/notes")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data && typeof data.content === "string") {
          setShopNotes(data.content);
        }
      })
      .catch(() => {});
    const timer = setInterval(fetchStatus, 15000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  function updateThread(threadId, updater) {
    setThreads((prev) =>
      prev.map((t) => (t.id === threadId ? updater(t) : t))
    );
  }

  function handleNewChat() {
    if (isStreaming) handleStop();
    const next = createEmptyThread();
    setThreads((prev) => [next, ...prev]);
    setActiveId(next.id);
    setError("");
  }

  function handleDeleteThread(id, e) {
    e.stopPropagation();
    if (id === activeThread?.id && isStreaming) handleStop();
    setThreads((prev) => {
      const remaining = prev.filter((t) => t.id !== id);
      if (remaining.length === 0) {
        const fresh = createEmptyThread();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === activeThread?.id) {
        setActiveId(remaining[0].id);
      }
      return remaining;
    });
  }

  function handlePresetChange(key) {
    setPresetKey(key);
    if (PROMPT_PRESETS[key]) {
      setSystemPrompt(PROMPT_PRESETS[key].prompt);
    }
  }

  function handleStop() {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }

  async function handleSaveNotes() {
    setNotesSaving(true);
    setNotesSavedMsg("");
    try {
      const resp = await fetch("/api/notes", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: shopNotes }),
      });
      if (resp.ok) {
        setNotesSavedMsg("Saved to data/workshop_notes.md");
        setTimeout(() => setNotesSavedMsg(""), 3000);
      }
    } finally {
      setNotesSaving(false);
    }
  }

  async function runQuickLookup(e) {
    e?.preventDefault();
    const q = lookupQuery.trim();
    if (!q) return;
    setLookupLoading(true);
    try {
      const params = new URLSearchParams({ q, limit: "8" });
      if (vehicleFilter) params.set("vehicle", vehicleFilter);
      const resp = await fetch(`/api/manual/search?${params.toString()}`);
      if (resp.ok) {
        const data = await resp.json();
        setLookupResults(data.results || []);
      }
    } finally {
      setLookupLoading(false);
    }
  }

  async function sendMessage(overrideText) {
    const text = (overrideText ?? input).trim();
    if (!text || isStreaming || !activeThread) return;

    const targetId = activeThread.id;
    const userMsg = { role: "user", content: text };
    const priorMessages = activeThread.messages;
    const nextMessages = [...priorMessages, userMsg];

    setError("");
    if (!overrideText) setInput("");

    updateThread(targetId, (t) => ({
      ...t,
      title:
        t.messages.length === 0
          ? text.slice(0, 42) + (text.length > 42 ? "…" : "")
          : t.title,
      messages: [
        ...nextMessages,
        { role: "assistant", content: "", sources: [] },
      ],
    }));

    const controller = new AbortController();
    abortRef.current = controller;
    setIsStreaming(true);

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          model: selectedModel,
          messages: nextMessages.map(({ role, content }) => ({ role, content })),
          system_prompt: systemPrompt,
          temperature,
          stream: true,
          use_manual: useManual && manualStatus.indexed,
          vehicle_filter: vehicleFilter || null,
        }),
      });

      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server error (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let assistantText = "";
      let attachedSources = [];

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === "[DONE]") continue;

          try {
            const parsed = JSON.parse(dataStr);
            if (Array.isArray(parsed?.sources)) {
              attachedSources = parsed.sources;
              updateThread(targetId, (t) => {
                const updated = [...t.messages];
                updated[updated.length - 1] = {
                  ...updated[updated.length - 1],
                  sources: attachedSources,
                };
                return { ...t, messages: updated };
              });
              continue;
            }
            const delta = parsed?.choices?.[0]?.delta?.content;
            if (typeof delta === "string" && delta.length > 0) {
              assistantText += delta;
              updateThread(targetId, (t) => {
                const updated = [...t.messages];
                updated[updated.length - 1] = {
                  role: "assistant",
                  content: assistantText,
                  sources: attachedSources,
                };
                return { ...t, messages: updated };
              });
            }
          } catch {
            // Skip malformed SSE keepalive frames.
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(err.message || "Failed to stream response from oMLX.");
        updateThread(targetId, (t) => {
          const last = t.messages[t.messages.length - 1];
          if (last?.role === "assistant" && !last.content) {
            return { ...t, messages: t.messages.slice(0, -1) };
          }
          return t;
        });
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  const maxManualPages = manualStatus.manuals?.[0]?.page_count || 759;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-badge">oMLX</div>
          <div>
            <h1>Workshop Chat</h1>
            <p className="brand-sub">BMW E36 Garage AI</p>
          </div>
        </div>

        <button className="new-chat-btn" onClick={handleNewChat}>
          + New Chat
        </button>

        <div className="thread-list">
          {threads.map((thread) => (
            <div
              key={thread.id}
              className={`thread-item ${
                thread.id === activeThread?.id ? "active" : ""
              }`}
              onClick={() => setActiveId(thread.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter") setActiveId(thread.id);
              }}
            >
              <span className="thread-title">{thread.title}</span>
              <button
                className="thread-delete"
                onClick={(e) => handleDeleteThread(thread.id, e)}
                title="Delete chat"
                aria-label={`Delete ${thread.title}`}
              >
                ×
              </button>
            </div>
          ))}
        </div>

        <div className="status-stack">
          <div className="status-card">
            <span
              className={`status-dot ${
                manualStatus.indexed ? "online" : "offline"
              }`}
            />
            <div className="status-text">
              <strong>
                {manualStatus.indexed ? "Bentley E36 Indexed" : "No Manual Index"}
              </strong>
              <span>
                {manualStatus.indexed
                  ? `${manualStatus.total_chunks} chunks${manualStatus.has_embeddings ? " · Hybrid" : ""}`
                  : "Place PDF in manuals/"}
              </span>
            </div>
          </div>

          <div className="status-card">
            <span
              className={`status-dot ${
                health.omlx_reachable ? "online" : "offline"
              }`}
            />
            <div className="status-text">
              <strong>
                {health.omlx_reachable
                  ? "oMLX Connected"
                  : health.omlx_auth_required
                    ? "oMLX API Key Required"
                    : "oMLX Offline"}
              </strong>
              <span>
                {health.omlx_auth_required
                  ? "Set OMLX_API_KEY in .env"
                  : health.omlx_base_url || "127.0.0.1:8000"}
              </span>
            </div>
          </div>
        </div>
      </aside>

      <main className="chat-main">
        <header className="topbar">
          <div className="topbar-left">
            <div className="model-picker">
              <label htmlFor="model-select">Model</label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={isStreaming}
              >
                {models.length > 0 ? (
                  models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))
                ) : (
                  <option value={selectedModel}>{selectedModel}</option>
                )}
              </select>
            </div>

            <div className="model-picker">
              <label htmlFor="vehicle-select">Engine</label>
              <select
                id="vehicle-select"
                value={vehicleFilter}
                onChange={(e) => setVehicleFilter(e.target.value)}
                disabled={isStreaming}
              >
                {VEHICLE_FILTERS.map((v) => (
                  <option key={v.value} value={v.value}>
                    {v.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="topbar-actions">
            <button
              className={`settings-toggle ${useManual ? "active" : ""}`}
              onClick={() => setUseManual((v) => !v)}
              disabled={!manualStatus.indexed}
              title="Ground answers in the indexed Bentley E36 manual"
            >
              Manual RAG: {useManual && manualStatus.indexed ? "ON" : "OFF"}
            </button>
            <button
              className={`settings-toggle ${showLookup ? "active" : ""}`}
              onClick={() => setShowLookup((v) => !v)}
              disabled={!manualStatus.indexed}
            >
              Spec Search
            </button>
            <button
              className={`settings-toggle ${showNotes ? "active" : ""}`}
              onClick={() => setShowNotes((v) => !v)}
              title="Edit persistent BMW / garage rules and notes"
            >
              Shop Notes
            </button>
            <button
              className={`settings-toggle ${showSettings ? "active" : ""}`}
              onClick={() => setShowSettings((v) => !v)}
            >
              System Prompt
            </button>
          </div>
        </header>

        {showLookup && (
          <section className="lookup-drawer">
            <form className="lookup-form" onSubmit={runQuickLookup}>
              <input
                type="text"
                className="lookup-input"
                value={lookupQuery}
                onChange={(e) => setLookupQuery(e.target.value)}
                placeholder="Instant FTS5 spec search (e.g. cylinder head torque, guibo, oil drain plug, RTAB)..."
              />
              <button type="submit" className="lookup-btn" disabled={lookupLoading}>
                {lookupLoading ? "Searching..." : "Search"}
              </button>
            </form>
            {lookupResults.length > 0 && (
              <div className="lookup-results">
                {lookupResults.map((hit) => (
                  <div key={hit.id} className="lookup-card">
                    <div className="lookup-card-head">
                      <span>
                        <strong>Bentley {hit.bentley_page}</strong> · PDF p.
                        {hit.pdf_page} · {hit.chapter}
                      </span>
                      <div className="lookup-card-actions">
                        <button
                          className="source-chip"
                          onClick={() =>
                            setModalPage({
                              pdf_page: hit.pdf_page,
                              bentley_page: hit.bentley_page,
                              chapter: hit.chapter,
                            })
                          }
                        >
                          View Page {hit.pdf_page}
                        </button>
                      </div>
                    </div>
                    <pre className="lookup-snippet">{hit.content}</pre>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {showNotes && (
          <section className="settings-drawer">
            <div className="settings-row">
              <strong>Shop Notes & BMW E36 Playbook</strong>
              <div className="topbar-actions">
                {notesSavedMsg && (
                  <span className="notes-saved">{notesSavedMsg}</span>
                )}
                <button
                  className="lookup-btn"
                  onClick={handleSaveNotes}
                  disabled={notesSaving}
                >
                  {notesSaving ? "Saving..." : "Save Notes"}
                </button>
              </div>
            </div>
            <textarea
              className="system-textarea"
              rows={5}
              value={shopNotes}
              onChange={(e) => setShopNotes(e.target.value)}
              placeholder="Add family garage tips, tool sizes, car quirks, or E36 notes..."
            />
          </section>
        )}

        {showSettings && (
          <section className="settings-drawer">
            <div className="settings-row">
              <div className="preset-group">
                {Object.entries(PROMPT_PRESETS).map(([key, item]) => (
                  <button
                    key={key}
                    className={`preset-pill ${
                      presetKey === key ? "active" : ""
                    }`}
                    onClick={() => handlePresetChange(key)}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              <label className="temp-control">
                <span>Temp: {temperature.toFixed(1)}</span>
                <input
                  type="range"
                  min="0"
                  max="1.2"
                  step="0.1"
                  value={temperature}
                  onChange={(e) => setTemperature(parseFloat(e.target.value))}
                />
              </label>
            </div>
            <textarea
              className="system-textarea"
              rows={3}
              value={systemPrompt}
              onChange={(e) => {
                setPresetKey("custom");
                setSystemPrompt(e.target.value);
              }}
              placeholder="Optional system prompt..."
            />
          </section>
        )}

        <div className="messages-area">
          {activeThread?.messages.length === 0 ? (
            <div className="empty-state">
              <h2>Local BMW E36 Workshop Assistant</h2>
              <p>
                Running locally via <code>oMLX</code> with{" "}
                <code>{selectedModel}</code>
                {manualStatus.indexed
                  ? ` + Bentley E36 manual (${manualStatus.total_chunks} chunks).`
                  : "."}
              </p>
              <div className="starter-grid">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    className="starter-card"
                    onClick={() => sendMessage(prompt)}
                    disabled={!health.omlx_reachable}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            activeThread?.messages.map((msg, idx) => (
              <div key={idx} className={`message-row ${msg.role}`}>
                <div className="message-bubble">
                  <div className="message-role">
                    {msg.role === "user" ? "You" : selectedModel}
                  </div>
                  <div className="message-body">
                    {msg.role === "assistant" ? (
                      msg.content ? (
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {msg.content}
                        </ReactMarkdown>
                      ) : (
                        <span className="thinking">Searching manual & thinking…</span>
                      )
                    ) : (
                      <p className="user-text">{msg.content}</p>
                    )}
                  </div>
                  {msg.role === "assistant" &&
                    Array.isArray(msg.sources) &&
                    msg.sources.length > 0 && (
                      <div className="sources-bar">
                        <span className="sources-label">Manual Sources:</span>
                        {msg.sources.map((src) => (
                          <button
                            key={src.pdf_page}
                            className="source-chip"
                            onClick={() => setModalPage(src)}
                            title={src.chapter}
                          >
                            Bentley {src.bentley_page} · PDF p.{src.pdf_page}
                          </button>
                        ))}
                      </div>
                    )}
                </div>
              </div>
            ))
          )}
          <div ref={messagesEndRef} />
        </div>

        {error && <div className="error-banner">{error}</div>}

        <footer className="composer-bar">
          <textarea
            className="composer-input"
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask for torque specs, procedures, or diagnostics… (Enter to send, Shift+Enter for newline)"
            disabled={isStreaming}
          />
          {isStreaming ? (
            <button className="send-btn stop" onClick={handleStop}>
              Stop
            </button>
          ) : (
            <button
              className="send-btn"
              onClick={() => sendMessage()}
              disabled={!input.trim()}
            >
              Send
            </button>
          )}
        </footer>
      </main>

      {modalPage && (
        <div
          className="page-modal-backdrop"
          onClick={() => setModalPage(null)}
          role="dialog"
          aria-modal="true"
        >
          <div className="page-modal" onClick={(e) => e.stopPropagation()}>
            <div className="page-modal-header">
              <div>
                <strong>
                  Bentley {modalPage.bentley_page || `p.${modalPage.pdf_page}`}
                </strong>{" "}
                <span className="muted">
                  (PDF page {modalPage.pdf_page} / {maxManualPages})
                  {modalPage.chapter ? ` · ${modalPage.chapter}` : ""}
                </span>
              </div>
              <div className="page-modal-nav">
                <button
                  className="settings-toggle"
                  disabled={modalPage.pdf_page <= 1}
                  onClick={() =>
                    setModalPage((p) => ({
                      ...p,
                      pdf_page: Math.max(1, p.pdf_page - 1),
                      bentley_page: "",
                    }))
                  }
                >
                  Prev
                </button>
                <button
                  className="settings-toggle"
                  disabled={modalPage.pdf_page >= maxManualPages}
                  onClick={() =>
                    setModalPage((p) => ({
                      ...p,
                      pdf_page: Math.min(maxManualPages, p.pdf_page + 1),
                      bentley_page: "",
                    }))
                  }
                >
                  Next
                </button>
                <button
                  className="settings-toggle"
                  onClick={() => setModalPage(null)}
                >
                  Close
                </button>
              </div>
            </div>
            <div className="page-modal-body">
              <img
                src={`/api/manual/page/${modalPage.pdf_page}`}
                alt={`Bentley manual PDF page ${modalPage.pdf_page}`}
                className="page-modal-img"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
