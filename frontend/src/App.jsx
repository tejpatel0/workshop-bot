import { useEffect, useMemo, useState } from "react";

const VEHICLE_FILTERS = [
  { value: "", label: "All E36" },
  { value: "M50 M52 6-cylinder", label: "M50 / M52 (6-cyl)" },
  { value: "S50 S52 M3", label: "S50 / S52 (M3)" },
  { value: "M42 M44 4-cylinder", label: "M42 / M44 (4-cyl)" },
];

const QUICK_SEARCHES = [
  "M52 cylinder head bolt torque",
  "oil drain plug and filter housing torque",
  "bell housing bolts transmission to engine torque",
  "driveshaft guibo flex disc torque",
  "wheel lug bolt torque",
  "rear trailing arm bushing RTAB",
];

export default function App() {
  const [view, setView] = useState("search"); // "search" | "notes"
  const [manualStatus, setManualStatus] = useState({
    indexed: false,
    total_chunks: 0,
    has_embeddings: false,
    manuals: [],
  });
  const [chapters, setChapters] = useState([]);
  const [chapterFilterText, setChapterFilterText] = useState("");
  const [activeChapter, setActiveChapter] = useState(null);

  const [query, setQuery] = useState("");
  const [vehicleFilter, setVehicleFilter] = useState("");
  const [torqueOnly, setTorqueOnly] = useState(false);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [searchedLabel, setSearchedLabel] = useState("");

  const [shopNotes, setShopNotes] = useState("");
  const [notesSaving, setNotesSaving] = useState(false);
  const [notesSavedMsg, setNotesSavedMsg] = useState("");

  const [modalPage, setModalPage] = useState(null);

  useEffect(() => {
    Promise.all([
      fetch("/api/manual/status").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/manual/chapters").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/notes").then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([statusData, chapData, notesData]) => {
        if (statusData) setManualStatus(statusData);
        if (chapData?.chapters) setChapters(chapData.chapters);
        if (typeof notesData?.content === "string") {
          setShopNotes(notesData.content);
        }
      })
      .catch(() => setError("Failed to connect to local backend."));
  }, []);

  const filteredChapters = useMemo(() => {
    const needle = chapterFilterText.trim().toLowerCase();
    if (!needle) return chapters;
    return chapters.filter((ch) => ch.title.toLowerCase().includes(needle));
  }, [chapters, chapterFilterText]);

  async function runSearch(overrideQuery, overrideTorqueOnly) {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    if (overrideQuery !== undefined) setQuery(overrideQuery);

    const useTorqueOnly =
      overrideTorqueOnly !== undefined ? overrideTorqueOnly : torqueOnly;

    setView("search");
    setActiveChapter(null);
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams({ q, limit: "12" });
      if (vehicleFilter) params.set("vehicle", vehicleFilter);
      if (useTorqueOnly) params.set("torque_only", "true");
      const resp = await fetch(`/api/manual/search?${params.toString()}`);
      if (!resp.ok) throw new Error(`Search failed (${resp.status})`);
      const data = await resp.json();
      setResults(data.results || []);
      setSearchedLabel(`Search: "${q}"`);
    } catch (err) {
      setError(err.message || "Search failed.");
    } finally {
      setLoading(false);
    }
  }

  async function openChapter(chapter, overrideTorqueOnly) {
    const useTorqueOnly =
      overrideTorqueOnly !== undefined ? overrideTorqueOnly : torqueOnly;

    setView("search");
    setActiveChapter(chapter);
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams();
      if (useTorqueOnly) params.set("torque_only", "true");
      const resp = await fetch(
        `/api/manual/chapter/${chapter.id}?${params.toString()}`
      );
      if (!resp.ok) throw new Error(`Failed to load chapter (${resp.status})`);
      const data = await resp.json();
      setResults(data.results || []);
      setSearchedLabel(
        `${chapter.title} (PDF pp. ${chapter.start_page}–${chapter.end_page})`
      );
    } catch (err) {
      setError(err.message || "Could not load chapter.");
    } finally {
      setLoading(false);
    }
  }

  function handleTorqueToggle(checked) {
    setTorqueOnly(checked);
    if (activeChapter) {
      openChapter(activeChapter, checked);
    } else if (query.trim()) {
      runSearch(query, checked);
    }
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

  const maxManualPages = manualStatus.manuals?.[0]?.page_count || 759;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-badge">E36</div>
          <div>
            <h1>Workshop Ref</h1>
            <p className="brand-sub">Offline Manual · No LLM</p>
          </div>
        </div>

        <div className="nav-tabs">
          <button
            className={`nav-tab ${view === "search" ? "active" : ""}`}
            onClick={() => setView("search")}
          >
            Manual & Specs
          </button>
          <button
            className={`nav-tab ${view === "notes" ? "active" : ""}`}
            onClick={() => setView("notes")}
          >
            Shop Notes
          </button>
        </div>

        <div className="chapter-section">
          <div className="chapter-header">
            <span>Bentley Chapters ({chapters.length})</span>
          </div>
          <input
            type="text"
            className="chapter-filter"
            value={chapterFilterText}
            onChange={(e) => setChapterFilterText(e.target.value)}
            placeholder="Filter chapters (e.g. 230, cooling)..."
          />
          <div className="chapter-list">
            {filteredChapters.map((ch) => (
              <button
                key={ch.id}
                className={`chapter-item ${
                  activeChapter?.id === ch.id ? "active" : ""
                }`}
                onClick={() => openChapter(ch)}
                title={`${ch.title} (p.${ch.start_page}–${ch.end_page})`}
              >
                <span className="chapter-title">{ch.title}</span>
                {ch.torque_chunks > 0 && (
                  <span className="torque-badge">{ch.torque_chunks}T</span>
                )}
              </button>
            ))}
          </div>
        </div>

        <div className="status-card">
          <span
            className={`status-dot ${
              manualStatus.indexed ? "online" : "offline"
            }`}
          />
          <div className="status-text">
            <strong>
              {manualStatus.indexed ? "Bentley E36 Ready" : "No Manual Index"}
            </strong>
            <span>
              {manualStatus.indexed
                ? `${manualStatus.total_chunks} chunks · ${
                    manualStatus.has_embeddings ? "Hybrid CPU" : "FTS5"
                  }`
                : "Put PDF in manuals/"}
            </span>
          </div>
        </div>
      </aside>

      <main className="main-area">
        {view === "notes" ? (
          <section className="notes-view">
            <div className="notes-header">
              <div>
                <h2>Shop Notes & BMW E36 Playbook</h2>
                <p className="muted">
                  Saved locally to <code>data/workshop_notes.md</code>
                </p>
              </div>
              <div className="notes-actions">
                {notesSavedMsg && (
                  <span className="notes-saved">{notesSavedMsg}</span>
                )}
                <button
                  className="primary-btn"
                  onClick={handleSaveNotes}
                  disabled={notesSaving}
                >
                  {notesSaving ? "Saving..." : "Save Notes"}
                </button>
              </div>
            </div>
            <textarea
              className="notes-editor"
              value={shopNotes}
              onChange={(e) => setShopNotes(e.target.value)}
              placeholder="Record car quirks, tool sizes, part numbers, and garage lessons..."
            />
          </section>
        ) : (
          <>
            <header className="search-header">
              <form
                className="search-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  runSearch();
                }}
              >
                <input
                  type="text"
                  className="search-input"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search specs, torques, or procedures (e.g. bell housing bolts, M52 head torque, RTAB)..."
                />
                <button
                  type="submit"
                  className="primary-btn"
                  disabled={loading || !query.trim()}
                >
                  {loading ? "Searching..." : "Search"}
                </button>
              </form>

              <div className="filter-bar">
                <div className="filter-group">
                  <label htmlFor="vehicle-select">Engine</label>
                  <select
                    id="vehicle-select"
                    value={vehicleFilter}
                    onChange={(e) => setVehicleFilter(e.target.value)}
                  >
                    {VEHICLE_FILTERS.map((v) => (
                      <option key={v.value} value={v.value}>
                        {v.label}
                      </option>
                    ))}
                  </select>
                </div>

                <label className="torque-toggle">
                  <input
                    type="checkbox"
                    checked={torqueOnly}
                    onChange={(e) => handleTorqueToggle(e.target.checked)}
                  />
                  <span>Torque specs only</span>
                </label>

                {searchedLabel && (
                  <div className="result-summary">
                    <span>
                      {searchedLabel} · <strong>{results.length}</strong> match
                      {results.length === 1 ? "" : "es"}
                    </span>
                    <button
                      className="clear-btn"
                      onClick={() => {
                        setResults([]);
                        setSearchedLabel("");
                        setActiveChapter(null);
                      }}
                    >
                      Clear
                    </button>
                  </div>
                )}
              </div>
            </header>

            {error && <div className="error-banner">{error}</div>}

            <div className="results-area">
              {results.length === 0 && !searchedLabel ? (
                <div className="empty-state">
                  <h2>BMW E36 Bentley Spec Finder</h2>
                  <p>
                    Instant hybrid search across all 759 pages with zero LLM RAM
                    overhead. Click any chip below or pick a chapter on the left.
                  </p>
                  <div className="quick-grid">
                    {QUICK_SEARCHES.map((q) => (
                      <button
                        key={q}
                        className="quick-card"
                        onClick={() => runSearch(q)}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              ) : results.length === 0 && !loading ? (
                <div className="empty-state">
                  <h3>No matches found</h3>
                  <p>
                    Try turning off <strong>Torque specs only</strong> or using
                    simpler terms.
                  </p>
                </div>
              ) : (
                <div className="results-list">
                  {results.map((hit) => (
                    <article key={hit.id} className="result-card">
                      <div className="result-card-head">
                        <div className="result-meta">
                          <span className="page-pill">
                            Bentley {hit.bentley_page}
                          </span>
                          <span className="pdf-pill">
                            PDF p.{hit.pdf_page}
                          </span>
                          <span className="chapter-label">{hit.chapter}</span>
                        </div>
                        <button
                          className="view-page-btn"
                          onClick={() =>
                            setModalPage({
                              pdf_page: hit.pdf_page,
                              bentley_page: hit.bentley_page,
                              chapter: hit.chapter,
                            })
                          }
                        >
                          View Original Page {hit.pdf_page}
                        </button>
                      </div>

                      {Array.isArray(hit.torque_lines) &&
                        hit.torque_lines.length > 0 && (
                          <div className="torque-box">
                            <div className="torque-box-title">
                              Extracted Torque Specs
                            </div>
                            <ul>
                              {hit.torque_lines.map((line, i) => (
                                <li key={i}>{line}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                      <pre className="result-content">{hit.content}</pre>
                    </article>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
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
                  className="secondary-btn"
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
                  className="secondary-btn"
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
                  className="secondary-btn"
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
