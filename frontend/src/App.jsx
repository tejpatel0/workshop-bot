import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const STORAGE_KEY = "workshop-chat-threads-v1";

const PROMPT_PRESETS = {
  workshop: {
    label: "Car Workshop Assistant",
    prompt:
      "You are a practical, safety-conscious automotive workshop assistant. Ask for year/make/model/engine and OBD-II codes when helpful, give step-by-step diagnostic checks before recommending parts, and highlight safety precautions (jack stands, battery disconnect, hot coolant/fuel pressure).",
  },
  general: {
    label: "General Assistant",
    prompt: "You are a helpful, concise local AI assistant.",
  },
};

const STARTER_PROMPTS = [
  "2016 BMW 340i has a rough cold-start idle and P0300. Walk me through diagnostics.",
  "What multimeter checks distinguish a weak battery from a failing alternator?",
  "Give me a pre-track-day brake fluid bleed and inspection checklist.",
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
  const [presetKey, setPresetKey] = useState("workshop");
  const [systemPrompt, setSystemPrompt] = useState(PROMPT_PRESETS.workshop.prompt);
  const [temperature, setTemperature] = useState(0.4);
  const [showSettings, setShowSettings] = useState(false);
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
        const [healthResp, modelsResp] = await Promise.all([
          fetch("/api/health"),
          fetch("/api/models"),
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
      } catch {
        if (!cancelled) {
          setHealth({ status: "error", omlx_reachable: false });
        }
      }
    }

    fetchStatus();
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
    if (id === activeId && isStreaming) handleStop();
    setThreads((prev) => {
      const remaining = prev.filter((t) => t.id !== id);
      if (remaining.length === 0) {
        const fresh = createEmptyThread();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === activeId) {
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
      messages: [...nextMessages, { role: "assistant", content: "" }],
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
          messages: nextMessages,
          system_prompt: systemPrompt,
          temperature,
          stream: true,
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
            const delta = parsed?.choices?.[0]?.delta?.content;
            if (typeof delta === "string" && delta.length > 0) {
              assistantText += delta;
              updateThread(targetId, (t) => {
                const updated = [...t.messages];
                updated[updated.length - 1] = {
                  role: "assistant",
                  content: assistantText,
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

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-badge">oMLX</div>
          <div>
            <h1>Workshop Chat</h1>
            <p className="brand-sub">Local Garage AI</p>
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
                : "127.0.0.1:8000"}
            </span>
          </div>
        </div>
      </aside>

      <main className="chat-main">
        <header className="topbar">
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

          <button
            className={`settings-toggle ${showSettings ? "active" : ""}`}
            onClick={() => setShowSettings((v) => !v)}
          >
            {showSettings ? "Hide System Prompt" : "System Prompt"}
          </button>
        </header>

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
              <h2>Local Workshop Assistant</h2>
              <p>
                Running locally via <code>oMLX</code> with{" "}
                <code>{selectedModel}</code>.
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
                        <span className="thinking">Thinking…</span>
                      )
                    ) : (
                      <p className="user-text">{msg.content}</p>
                    )}
                  </div>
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
            placeholder="Ask about diagnostics, torque specs, codes, or anything else… (Enter to send, Shift+Enter for newline)"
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
    </div>
  );
}
