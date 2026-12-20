/**
 * a big bag of letters, shaken! shaken! — 100% Pure Static Frontend (zero Python backend).
 *
 * - Runs all semantic search, regex pre-filtering, Wiktionary PPR, domain centroids,
 *   and ONNX Runtime Web WASM embedding inside `./worker.js`.
 * - Optional click-only LLM angles call OpenRouter directly from the browser (CORS)
 *   using a user-provided key stored only in localStorage.
 * - Shortlist PyPI & npm checks call registries directly from the browser (CORS)
 *   with bounded concurrency (max 4 in-flight) and 5s timeouts.
 */

export const DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-flash-lite";
export const OPENROUTER_KEY_STORAGE = "wordsearch_openrouter_key";
export const OPENROUTER_MODEL_STORAGE = "wordsearch_openrouter_model";
const LEGACY_OPENROUTER_KEY_STORAGE = "lexicon_openrouter_key";
const LEGACY_OPENROUTER_MODEL_STORAGE = "lexicon_openrouter_model";
export const OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions";

export const OPENROUTER_SYSTEM_MSG =
  "You output only valid JSON arrays of {label, query} objects describing concrete " +
  "adjacent domains, objects, parts, materials, places, or related fields.";

const FENCE_RE = /^```(?:json)?\s*|\s*```$/gi;
const LEAD_NUM_RE = /^\s*(?:[-*•]|\d+[.)])\s*/;
const SLUG_RE = /[^a-z0-9-]+/g;
const MULTI_DASH_RE = /-{2,}/g;

/**
 * Build the OpenRouter `{label, query}` prompt for concrete adjacent domains.
 */
export function buildOpenRouterPrompt(seeds, count = 8) {
  const positives = [];
  const negatives = [];
  for (const item of Array.isArray(seeds) ? seeds : []) {
    if (typeof item === "string") {
      const t = item.trim();
      if (t.startsWith("-") && t.length > 1) negatives.push(t.slice(1).trim());
      else if (t) positives.push(t);
    } else if (item && typeof item === "object") {
      const t = String(item.text || "").trim();
      if (!t) continue;
      if (String(item.mode || "pin").toLowerCase() === "repel") negatives.push(t);
      else positives.push(t);
    }
  }
  const posStr = positives.length > 0 ? positives.join(", ") : "objects, places, fields";
  const avoidClause =
    negatives.length > 0 ? ` Avoid concepts related to: ${negatives.join(", ")}.` : "";
  return (
    `Given these seed concepts: ${posStr}.${avoidClause} ` +
    `Propose ${count} distinct lateral angles grounded in concrete adjacent domains, ` +
    `physical objects, parts, materials, places, instruments, or related fields connected to the seeds. ` +
    `Do NOT return direct synonyms of the seeds, do NOT repeat the seed words, ` +
    `and do NOT invent poetic or fantasy titles like 'Cosmic Record' or 'Memory Palace'. ` +
    `Return ONLY a valid JSON array of ${count} objects with exact keys ` +
    `{"label": "2-3 word plain domain", ` +
    `"query": "8-10 concrete dictionary-style nouns, comma-separated"}.`
  );
}

function cleanAngleText(raw, maxLen) {
  let cleaned = String(raw || "")
    .replace(LEAD_NUM_RE, "")
    .trim()
    .replace(/^["'.,;:]+|["'.,;:]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (cleaned.length > maxLen) {
    cleaned = cleaned.slice(0, maxLen).replace(/[ ,;:-]+$/, "");
  }
  return cleaned;
}

/**
 * Parse and clean a raw LLM response into `[{label, query}]`.
 */
export function parseOpenRouterAngles(rawText, seedLowers = new Set(), count = 8) {
  let text = String(rawText || "").trim();
  if (!text) return [];
  text = text.replace(FENCE_RE, "").trim();

  let parsed = null;
  try {
    parsed = JSON.parse(text);
  } catch {
    const start = text.indexOf("[");
    const end = text.lastIndexOf("]");
    if (start !== -1 && end !== -1 && end > start) {
      try {
        parsed = JSON.parse(text.slice(start, end + 1));
      } catch {
        parsed = null;
      }
    }
  }

  let rawItems = [];
  if (Array.isArray(parsed)) {
    rawItems = parsed;
  } else if (parsed && typeof parsed === "object") {
    for (const key of ["angles", "phrases", "items"]) {
      if (Array.isArray(parsed[key])) {
        rawItems = parsed[key];
        break;
      }
    }
  }

  const seedSet =
    seedLowers instanceof Set
      ? seedLowers
      : new Set(Array.from(seedLowers || []).map((s) => String(s).toLowerCase()));

  const cleaned = [];
  const seen = new Set();
  for (const item of rawItems) {
    let labelRaw = "";
    let queryRaw = "";
    if (item && typeof item === "object") {
      labelRaw = String(item.label || item.name || item.title || "");
      queryRaw = String(item.query || item.terms || item.keywords || "");
    } else if (typeof item === "string") {
      labelRaw = item;
      queryRaw = item;
    } else {
      continue;
    }

    let label = cleanAngleText(labelRaw, 40);
    let query = queryRaw ? cleanAngleText(queryRaw, 220) : label;
    if (!label && query) {
      label = cleanAngleText(query.split(",")[0], 40);
    }
    if (!query && label) {
      query = label;
    }
    if (!label || label.length < 2) continue;

    const low = label.toLowerCase();
    if (seen.has(low) || seedSet.has(low)) continue;
    seen.add(low);
    cleaned.push({ label, query });
    if (cleaned.length >= count) break;
  }

  return cleaned;
}

/**
 * Normalize a candidate word or phrase to a PyPI/npm package slug.
 */
export function normalizePackageName(word) {
  return String(word || "")
    .toLowerCase()
    .replace(SLUG_RE, "-")
    .replace(/^-+|-+$/g, "")
    .replace(MULTI_DASH_RE, "-");
}

/**
 * Direct CORS PyPI & npm availability checker with bounded concurrency and timeout.
 */
export async function checkRegistryAvailability(
  words,
  { fetchImpl = globalThis.fetch, concurrency = 4, timeoutMs = 5000 } = {}
) {
  const maxConc = Math.max(1, Math.trunc(concurrency));
  let active = 0;
  const queue = [];

  const runLimited = (fn) =>
    new Promise((resolve, reject) => {
      const execute = async () => {
        active += 1;
        try {
          resolve(await fn());
        } catch (err) {
          reject(err);
        } finally {
          active -= 1;
          if (queue.length > 0) {
            const next = queue.shift();
            next();
          }
        }
      };
      if (active < maxConc) execute();
      else queue.push(execute);
    });

  const probeUrl = (url) =>
    runLimited(async () => {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const resp = await fetchImpl(url, {
          method: "GET",
          signal: controller.signal,
        });
        if (resp.status === 200) return "taken";
        if (resp.status === 404) return "free";
        return "unknown";
      } catch {
        return "unknown";
      } finally {
        clearTimeout(timer);
      }
    });

  const results = {};
  const slugToWords = new Map();

  for (const rawWord of words || []) {
    const word = String(rawWord || "");
    const slug = normalizePackageName(word);
    if (!slug) {
      results[word] = { slug: "", pypi: "unknown", npm: "unknown" };
      continue;
    }
    let list = slugToWords.get(slug);
    if (!list) {
      list = [];
      slugToWords.set(slug, list);
    }
    list.push(word);
  }

  await Promise.all(
    Array.from(slugToWords.entries()).map(async ([slug, mappedWords]) => {
      const enc = encodeURIComponent(slug);
      const [pypi, npm] = await Promise.all([
        probeUrl(`https://pypi.org/pypi/${enc}/json`),
        probeUrl(`https://registry.npmjs.org/${enc}`),
      ]);
      for (const w of mappedWords) {
        results[w] = { slug, pypi, npm };
      }
    })
  );

  return results;
}

// ---------------------------------------------------------------------------
// Browser UI Application (skipped when imported in Node tests)
// ---------------------------------------------------------------------------

if (typeof document !== "undefined" && typeof window !== "undefined") {
  const PAGE_SIZE = 50;
  const SHORTLIST_STORAGE_KEY = "wordsearch_shortlist_v1";
  const LEGACY_SHORTLIST_STORAGE_KEY = "lexicon_shortlist_v1";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const AVAILABILITY_RETRY_MS = 15000;

  // -------------------------------------------------------------------------
  // Initial Showcase Seed & Application State
  // -------------------------------------------------------------------------
  function defaultSeeds() {
    return [{ text: "ledger", mode: "focus" }];
  }

  function cloneSeeds(seeds) {
    return seeds.map((s) => {
      const out = { text: s.text, mode: s.mode };
      if (typeof s.sense_idx === "number" && Number.isInteger(s.sense_idx) && s.sense_idx >= 0) {
        out.sense_idx = s.sense_idx;
      }
      return out;
    });
  }

  function defaultTrail() {
    return [
      {
        label: "ledger",
        seeds: defaultSeeds(),
      },
    ];
  }

  const state = {
    seeds: [],
    trail: [],

    // Zero-LLM lateral steering controls (compass opt-in by default)
    steerToward: "",
    steerAway: "",
    compass: null,
    selectedDomains: new Set(),
    suggestedDomains: [],
    focusSenses: null,

    // Explicit click-only LLM spark angles (via browser OpenRouter CORS)
    angles: [],
    anglesProvider: "",
    anglesError: "",
    activeAngles: new Map(),
    anglesOpen: false,
    anglesLoadedKey: "",
    anglesLoading: false,

    // Settings popover state
    settingsOpen: false,
    pendingAnglesAfterKeySave: false,

    regexRaw: "",
    regexError: null,
    obscurity: 0.55,
    lateral: 0.55,
    posFilters: new Set(["noun"]),
    blend: "centroid",
    hideSeedCompounds: true,
    excludeIds: [],

    items: [],
    totalMatching: 0,
    hasMore: false,
    elapsedMs: null,
    isSearching: false,
    isLoadingMore: false,

    activeId: null,
    activeWord: null,
    inspected: null,

    shortlist: loadShortlist(),
    stats: null,
    workerReady: false,
  };

  // Caches & Async Controllers
  const wordCache = new Map();
  const anglesCache = new Map();
  const availabilityCache = new Map();
  const availabilityInFlight = new Set();
  const availabilityRetryAt = new Map();
  const excludeIdsByWord = new Map();

  let searchSeq = 0;
  let inspectSeq = 0;
  let anglesSeq = 0;
  let randomizeSeq = 0;
  let hoverInspectTimer = null;
  let steerDebounceTimer = null;
  let regexDebounceTimer = null;
  let sliderDebounceTimer = null;
  let copyFeedbackTimer = null;
  let settingsStatusTimer = null;
  let progressHideTimer = null;

  // -------------------------------------------------------------------------
  // DOM References
  // -------------------------------------------------------------------------
  const el = {
    brandReset: document.getElementById("brandReset"),
    vibeBar: document.getElementById("vibeBar"),
    vibePills: document.getElementById("vibePills"),
    vibeInput: document.getElementById("vibeInput"),
    randomizeBtn: document.getElementById("randomizeBtn"),
    expandAnglesBtn: document.getElementById("expandAnglesBtn"),

    settingsAnchor: document.getElementById("settingsAnchor"),
    settingsBtn: document.getElementById("settingsBtn"),
    settingsKeyDot: document.getElementById("settingsKeyDot"),
    settingsPopover: document.getElementById("settingsPopover"),
    settingsCloseBtn: document.getElementById("settingsCloseBtn"),
    settingsHint: document.getElementById("settingsHint"),
    openrouterKeyInput: document.getElementById("openrouterKeyInput"),
    openrouterKeyToggle: document.getElementById("openrouterKeyToggle"),
    openrouterModelInput: document.getElementById("openrouterModelInput"),
    settingsSaveBtn: document.getElementById("settingsSaveBtn"),
    settingsClearBtn: document.getElementById("settingsClearBtn"),
    settingsStatus: document.getElementById("settingsStatus"),

    loadProgress: document.getElementById("loadProgress"),
    loadProgressLabel: document.getElementById("loadProgressLabel"),
    loadProgressFill: document.getElementById("loadProgressFill"),
    loadProgressPct: document.getElementById("loadProgressPct"),

    steerTowardField: document.getElementById("steerTowardField"),
    steerTowardInput: document.getElementById("steerTowardInput"),
    steerTowardClear: document.getElementById("steerTowardClear"),
    steerAwayField: document.getElementById("steerAwayField"),
    steerAwayInput: document.getElementById("steerAwayInput"),
    steerAwayClear: document.getElementById("steerAwayClear"),
    compassGroup: document.getElementById("compassGroup"),

    steeringRowB: document.getElementById("steeringRowB"),
    senseStrip: document.getElementById("senseStrip"),
    senseStripLabel: document.getElementById("senseStripLabel"),
    senseChips: document.getElementById("senseChips"),
    domainsStrip: document.getElementById("domainsStrip"),
    domainChips: document.getElementById("domainChips"),

    anglesRow: document.getElementById("anglesRow"),
    anglesChips: document.getElementById("anglesChips"),
    refreshAnglesBtn: document.getElementById("refreshAnglesBtn"),
    dismissAnglesBtn: document.getElementById("dismissAnglesBtn"),

    regexBox: document.getElementById("regexBox"),
    regexInput: document.getElementById("regexInput"),
    matchCount: document.getElementById("matchCount"),
    regexErrorRow: document.getElementById("regexErrorRow"),
    regexErrorMsg: document.getElementById("regexErrorMsg"),

    obscuritySlider: document.getElementById("obscuritySlider"),
    lateralSlider: document.getElementById("lateralSlider"),
    posControl: document.getElementById("posControl"),
    blendToggle: document.getElementById("blendToggle"),
    blendValue: document.getElementById("blendValue"),

    breadcrumbs: document.getElementById("breadcrumbs"),
    streamTiming: document.getElementById("streamTiming"),
    compoundsToggle: document.getElementById("compoundsToggle"),
    clearAllBtn: document.getElementById("clearAllBtn"),
    specimenList: document.getElementById("specimenList"),
    emptyState: document.getElementById("emptyState"),
    emptyTitle: document.getElementById("emptyTitle"),
    emptyBody: document.getElementById("emptyBody"),
    emptyResetBtn: document.getElementById("emptyResetBtn"),
    streamFooter: document.getElementById("streamFooter"),
    streamStatus: document.getElementById("streamStatus"),
    scrollSentinel: document.getElementById("scrollSentinel"),

    inspectorEmpty: document.getElementById("inspectorEmpty"),
    inspectorContent: document.getElementById("inspectorContent"),
    inspectorWord: document.getElementById("inspectorWord"),
    inspectorPivotBtn: document.getElementById("inspectorPivotBtn"),
    inspectorMeta: document.getElementById("inspectorMeta"),
    inspectorDefs: document.getElementById("inspectorDefs"),
    neighborsSection: document.getElementById("neighborsSection"),
    neighborsList: document.getElementById("neighborsList"),

    shortlistCount: document.getElementById("shortlistCount"),
    copyListBtn: document.getElementById("copyListBtn"),
    shortlistEmpty: document.getElementById("shortlistEmpty"),
    shortlistList: document.getElementById("shortlistList"),

    fontModal: document.getElementById("fontModal"),
    fontModalForm: document.getElementById("fontModalForm"),
    fontModalInput: document.getElementById("fontModalInput"),
    fontScopeGroup: document.getElementById("fontScopeGroup"),
    fontModalReset: document.getElementById("fontModalReset"),
    fontModalApply: document.getElementById("fontModalApply"),
    fontModalStatus: document.getElementById("fontModalStatus"),
  };

  // -------------------------------------------------------------------------
  // Web Worker RPC Client
  // -------------------------------------------------------------------------
  class WorkerClient {
    constructor(onProgress) {
      this.worker = new Worker(new URL("./worker.js", import.meta.url), {
        type: "module",
      });
      this.nextId = 1;
      this.pending = new Map();
      this.onProgress = onProgress;

      this.worker.onmessage = (event) => {
        const msg = event.data || {};
        if (msg.type === "progress") {
          if (this.onProgress) this.onProgress(msg);
          return;
        }
        if (msg.type === "model_ready") {
          if (this.onProgress) {
            this.onProgress({
              type: "progress",
              phase: "model_ready",
              pct: 100,
              detail: "Ready",
            });
          }
          return;
        }

        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.data);
        } else {
          entry.reject(new Error(msg.error || "Worker request failed"));
        }
      };

      this.worker.onerror = (err) => {
        const error = new Error(err && err.message ? err.message : "Worker error");
        for (const entry of this.pending.values()) {
          entry.reject(error);
        }
        this.pending.clear();
      };
    }

    call(type, payload = {}) {
      const id = this.nextId++;
      return new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject });
        this.worker.postMessage({ id, type, payload });
      });
    }
  }

  function handleWorkerProgress(msg) {
    if (!el.loadProgress) return;
    const phase = msg.phase || "data";
    const pct = Math.max(0, Math.min(100, Math.round(Number(msg.pct || 0))));
    const detail = msg.detail || "Loading…";

    clearTimeout(progressHideTimer);

    if (phase === "data") {
      el.loadProgress.hidden = false;
      el.loadProgressLabel.textContent = detail;
      el.loadProgressFill.style.width = `${pct}%`;
      el.loadProgressPct.textContent = `${pct}%`;
    } else if (phase === "data_ready") {
      el.loadProgressFill.style.width = "100%";
      el.loadProgressPct.textContent = "100%";
      el.loadProgressLabel.textContent = "Ready";
      progressHideTimer = setTimeout(() => {
        if (el.loadProgressLabel.textContent === "Ready") {
          el.loadProgress.hidden = true;
        }
      }, 350);
    } else if (phase === "model") {
      el.loadProgress.hidden = false;
      el.loadProgressLabel.textContent = detail;
      el.loadProgressFill.style.width = `${pct}%`;
      el.loadProgressPct.textContent = `${pct}%`;
    } else if (phase === "model_ready") {
      el.loadProgressFill.style.width = "100%";
      el.loadProgressPct.textContent = "100%";
      el.loadProgressLabel.textContent = "Ready";
      progressHideTimer = setTimeout(() => {
        el.loadProgress.hidden = true;
      }, 300);
    }
  }

  const workerClient = new WorkerClient(handleWorkerProgress);

  // -------------------------------------------------------------------------
  // OpenRouter LocalStorage Settings
  // -------------------------------------------------------------------------
  function getOpenRouterKey() {
    try {
      const current = localStorage.getItem(OPENROUTER_KEY_STORAGE);
      if (current !== null) return current.trim();
      return (localStorage.getItem(LEGACY_OPENROUTER_KEY_STORAGE) || "").trim();
    } catch {
      return "";
    }
  }

  function getOpenRouterModel() {
    try {
      const current = localStorage.getItem(OPENROUTER_MODEL_STORAGE);
      if (current !== null && current.trim()) return current.trim();
      const legacy = (localStorage.getItem(LEGACY_OPENROUTER_MODEL_STORAGE) || "").trim();
      return legacy || DEFAULT_OPENROUTER_MODEL;
    } catch {
      return DEFAULT_OPENROUTER_MODEL;
    }
  }

  function saveOpenRouterSettings(key, model) {
    try {
      const cleanKey = String(key || "").trim();
      const cleanModel = String(model || "").trim() || DEFAULT_OPENROUTER_MODEL;
      if (cleanKey) {
        localStorage.setItem(OPENROUTER_KEY_STORAGE, cleanKey);
      } else {
        localStorage.removeItem(OPENROUTER_KEY_STORAGE);
        localStorage.removeItem(LEGACY_OPENROUTER_KEY_STORAGE);
      }
      localStorage.setItem(OPENROUTER_MODEL_STORAGE, cleanModel);
    } catch {
      // Ignore storage failures
    }
    syncSettingsIndicator();
  }

  function clearOpenRouterSettings() {
    try {
      localStorage.removeItem(OPENROUTER_KEY_STORAGE);
      localStorage.removeItem(OPENROUTER_MODEL_STORAGE);
      localStorage.removeItem(LEGACY_OPENROUTER_KEY_STORAGE);
      localStorage.removeItem(LEGACY_OPENROUTER_MODEL_STORAGE);
    } catch {
      // Ignore
    }
    syncSettingsIndicator();
  }

  function syncSettingsIndicator() {
    const hasKey = getOpenRouterKey().length > 0;
    if (el.settingsKeyDot) {
      el.settingsKeyDot.hidden = !hasKey;
    }
    if (el.settingsBtn) {
      el.settingsBtn.title = hasKey ? "OpenRouter key saved" : "OpenRouter settings";
    }
  }

  function openSettingsPopover({ hint = "", focusKey = false, pendingAngles = false } = {}) {
    state.settingsOpen = true;
    state.pendingAnglesAfterKeySave = Boolean(pendingAngles);
    el.openrouterKeyInput.value = getOpenRouterKey();
    el.openrouterKeyInput.type = "password";
    el.openrouterKeyToggle.textContent = "Show";
    el.openrouterKeyToggle.setAttribute("aria-label", "Show API key");
    el.openrouterModelInput.value = getOpenRouterModel();
    el.settingsStatus.textContent = "";

    if (hint) {
      el.settingsHint.textContent = hint;
      el.settingsHint.hidden = false;
    } else {
      el.settingsHint.textContent = "";
      el.settingsHint.hidden = true;
    }

    el.settingsPopover.hidden = false;
    el.settingsBtn.setAttribute("aria-expanded", "true");
    if (focusKey) {
      el.openrouterKeyInput.focus();
    }
  }

  function closeSettingsPopover() {
    state.settingsOpen = false;
    state.pendingAnglesAfterKeySave = false;
    el.settingsPopover.hidden = true;
    el.settingsBtn.setAttribute("aria-expanded", "false");
  }

  // -------------------------------------------------------------------------
  // Utilities & Safe SVG Creation (Zero innerHTML)
  // -------------------------------------------------------------------------
  function formatNumber(n) {
    if (typeof n !== "number" || !Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US");
  }

  function normalizeRegex(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return "";
    const jsLiteral = trimmed.match(/^\/(.+)\/[gimsuydv]*$/);
    if (jsLiteral) {
      return jsLiteral[1];
    }
    if (trimmed.length >= 2 && trimmed.startsWith("/") && trimmed.endsWith("/")) {
      return trimmed.slice(1, -1);
    }
    return trimmed;
  }

  function seedsSignature(seeds) {
    return seeds
      .map((s) => {
        const base = `${s.mode}:${s.text.toLowerCase()}`;
        return typeof s.sense_idx === "number" ? `${base}#${s.sense_idx}` : base;
      })
      .join("|");
  }

  function computeRarityDots(rarity, zipf) {
    if (typeof rarity === "number" && Number.isFinite(rarity)) {
      if (rarity > 1) return Math.max(1, Math.min(3, Math.round(rarity)));
      if (rarity >= 0.66) return 3;
      if (rarity >= 0.33) return 2;
      return 1;
    }
    if (typeof rarity === "string") {
      const r = rarity.toLowerCase();
      if (r.includes("rare") || r.includes("obscure")) return 3;
      if (r.includes("uncommon") || r.includes("mid")) return 2;
      return 1;
    }
    if (typeof zipf === "number" && Number.isFinite(zipf)) {
      if (zipf < 2.5) return 3;
      if (zipf < 4.0) return 2;
      return 1;
    }
    return 2;
  }

  function computeRarityLabel(rarityLabel, rarity, zipf) {
    if (rarityLabel) return String(rarityLabel).trim().toLowerCase();
    const dots = computeRarityDots(rarity, zipf);
    if (dots === 3) return "rare";
    if (dots === 2) return "uncommon";
    return "common";
  }

  function isShortlisted(word) {
    const lw = String(word || "").toLowerCase();
    return state.shortlist.some((item) => item.word.toLowerCase() === lw);
  }

  function isPinned(word) {
    const lw = String(word || "").toLowerCase();
    return state.seeds.some((s) => s.mode === "pin" && s.text.toLowerCase() === lw);
  }

  function createSvg(width, height, viewBox, paths) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(height));
    svg.setAttribute("viewBox", viewBox);
    svg.setAttribute("fill", "none");
    svg.setAttribute("aria-hidden", "true");
    for (const def of paths) {
      const p = document.createElementNS(SVG_NS, "path");
      for (const [k, v] of Object.entries(def)) {
        p.setAttribute(k, v);
      }
      svg.appendChild(p);
    }
    return svg;
  }

  function createPlusIcon() {
    return createSvg(14, 14, "0 0 16 16", [
      {
        d: "M8 3.25V12.75M3.25 8H12.75",
        stroke: "currentColor",
        "stroke-width": "1.5",
        "stroke-linecap": "round",
      },
    ]);
  }

  function createMinusIcon() {
    return createSvg(14, 14, "0 0 16 16", [
      {
        d: "M3.5 8H12.5",
        stroke: "currentColor",
        "stroke-width": "1.5",
        "stroke-linecap": "round",
      },
    ]);
  }

  function createStarIcon(filled) {
    return createSvg(15, 15, "0 0 16 16", [
      {
        d: "M8 1.65L9.92 5.54L14.22 6.17L11.11 9.2L11.84 13.48L8 11.46L4.16 13.48L4.89 9.2L1.78 6.17L6.08 5.54L8 1.65Z",
        fill: filled ? "currentColor" : "none",
        stroke: "currentColor",
        "stroke-width": "1.35",
        "stroke-linejoin": "round",
      },
    ]);
  }

  // -------------------------------------------------------------------------
  // LocalStorage Shortlist Persistence
  // -------------------------------------------------------------------------
  function loadShortlist() {
    try {
      const raw =
        localStorage.getItem(SHORTLIST_STORAGE_KEY) ??
        localStorage.getItem(LEGACY_SHORTLIST_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((x) => x && typeof x.word === "string" && x.word.trim())
        .map((x) => ({
          id: x.id ?? null,
          word: x.word.trim(),
          gloss: typeof x.gloss === "string" ? x.gloss : "",
        }));
    } catch {
      return [];
    }
  }

  function saveShortlist() {
    try {
      localStorage.setItem(SHORTLIST_STORAGE_KEY, JSON.stringify(state.shortlist));
    } catch {
      // Ignore storage quota / private mode failures
    }
  }

  // -------------------------------------------------------------------------
  // Search Payload Builder
  // -------------------------------------------------------------------------
  function buildSearchPayload(offset, limit) {
    const pos = [];
    if (state.posFilters.has("noun")) pos.push("noun");
    if (state.posFilters.has("adj")) pos.push("adj");
    if (state.posFilters.has("verb")) pos.push("verb");
    if (state.posFilters.has("phrase")) pos.push("phrase");

    // Only send LLM angles when the user explicitly opened/expanded LLM sparks
    let angles = [];
    if (state.anglesOpen && state.anglesLoadedKey === seedsSignature(state.seeds)) {
      if (state.activeAngles.size > 0) {
        angles = Array.from(state.activeAngles.values()).map((a) => ({
          label: a.label,
          query: a.query,
        }));
      } else if (Number(state.lateral) > 0.05 && state.angles.length > 0) {
        angles = state.angles.map((a) => ({
          label: a.label,
          query: a.query,
        }));
      }
    }

    return {
      seeds: cloneSeeds(state.seeds),
      steer_toward: state.steerToward.trim(),
      steer_away: state.steerAway.trim(),
      compass: state.compass || null,
      domains: Array.from(state.selectedDomains),
      angles,
      regex: normalizeRegex(state.regexRaw),
      obscurity: Number(state.obscurity),
      lateral: Number(state.lateral),
      pos,
      ngrams: [],
      blend: state.blend,
      hide_seed_compounds: Boolean(state.hideSeedCompounds),
      exclude_ids: state.excludeIds.slice(),
      offset,
      limit,
    };
  }

  // -------------------------------------------------------------------------
  // Rendering: Vibe Bar, Steering, Senses, Domains & LLM Sparks
  // -------------------------------------------------------------------------
  function renderVibePills() {
    el.vibePills.textContent = "";

    for (let i = 0; i < state.seeds.length; i++) {
      const seed = state.seeds[i];
      const pill = document.createElement("span");
      pill.className = `vibe-pill vibe-pill--${seed.mode}`;

      const labelBtn = document.createElement("button");
      labelBtn.type = "button";
      labelBtn.className = "vibe-pill-btn";
      labelBtn.title =
        seed.mode === "focus"
          ? "Focus (click to pin)"
          : seed.mode === "pin"
            ? "Pin (click to focus)"
            : "Repel (click to pin)";

      const prefix = document.createElement("span");
      prefix.className = "vibe-pill-prefix";
      prefix.setAttribute("aria-hidden", "true");
      prefix.textContent =
        seed.mode === "focus" ? "→" : seed.mode === "repel" ? "−" : "+";

      const text = document.createElement("span");
      text.className = "vibe-pill-text";
      text.textContent = seed.text;

      labelBtn.appendChild(prefix);
      labelBtn.appendChild(text);
      labelBtn.addEventListener("click", () => toggleSeedMode(i));

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "vibe-pill-remove";
      removeBtn.setAttribute("aria-label", `Remove ${seed.text}`);
      removeBtn.title = `Remove ${seed.text}`;
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        removeSeedAt(i);
      });

      pill.appendChild(labelBtn);
      pill.appendChild(removeBtn);
      el.vibePills.appendChild(pill);
    }
  }

  function syncSteeringControls() {
    if (el.steerTowardInput.value !== state.steerToward) {
      el.steerTowardInput.value = state.steerToward;
    }
    if (el.steerAwayInput.value !== state.steerAway) {
      el.steerAwayInput.value = state.steerAway;
    }

    const hasToward = state.steerToward.trim().length > 0;
    const hasAway = state.steerAway.trim().length > 0;
    el.steerTowardField.classList.toggle("has-value", hasToward);
    el.steerAwayField.classList.toggle("has-value", hasAway);
    el.steerTowardClear.hidden = !hasToward;
    el.steerAwayClear.hidden = !hasAway;

    const pills = el.compassGroup.querySelectorAll(".compass-pill");
    for (const pill of pills) {
      const val = pill.dataset.compass;
      const active = state.compass === val;
      pill.classList.toggle("is-active", active);
      pill.setAttribute("aria-pressed", active ? "true" : "false");
    }
  }

  function renderSensesAndDomains() {
    // 1. Zero-LLM Sense Selector
    const fs = state.focusSenses;
    const senses = fs && Array.isArray(fs.senses) ? fs.senses : [];
    const showSenses = senses.length > 1;

    el.senseChips.textContent = "";
    if (showSenses) {
      el.senseStrip.hidden = false;
      const senseWord = fs && typeof fs.word === "string" ? fs.word : "";
      el.senseStripLabel.title = senseWord ? `Wiktionary senses for "${senseWord}"` : "Word senses";

      const selectedIdx =
        typeof fs.selected === "number" && Number.isInteger(fs.selected) ? fs.selected : 0;

      senses.forEach((glossText, idx) => {
        const cleanGloss = String(glossText || "").trim();
        if (!cleanGloss) return;

        const chip = document.createElement("button");
        chip.type = "button";
        const active = idx === selectedIdx;
        chip.className = active ? "sense-chip is-active" : "sense-chip";
        chip.setAttribute("aria-pressed", active ? "true" : "false");
        chip.title = `${idx + 1}. ${cleanGloss}`;

        const num = document.createElement("span");
        num.className = "sense-chip-num";
        num.textContent = `${idx + 1}.`;

        const txt = document.createElement("span");
        txt.className = "sense-chip-text";
        txt.textContent = cleanGloss;

        chip.appendChild(num);
        chip.appendChild(txt);
        chip.addEventListener("click", () => selectFocusSense(idx));
        el.senseChips.appendChild(chip);
      });
    } else {
      el.senseStrip.hidden = true;
    }

    // 2. Zero-LLM Adjacent Wiktionary Domains
    const domainList = [];
    const seenLower = new Set();

    for (const name of state.selectedDomains) {
      const clean = String(name || "").trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (seenLower.has(key)) continue;
      seenLower.add(key);
      const match = state.suggestedDomains.find(
        (d) => d && typeof d.name === "string" && d.name.toLowerCase() === key
      );
      domainList.push({
        name: match ? match.name : clean,
        count: match && typeof match.count === "number" ? match.count : null,
      });
    }

    for (const d of state.suggestedDomains) {
      if (!d || typeof d.name !== "string") continue;
      const clean = d.name.trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (seenLower.has(key)) continue;
      seenLower.add(key);
      domainList.push({
        name: clean,
        count: typeof d.count === "number" ? d.count : null,
      });
    }

    const showDomains = domainList.length > 0;
    el.domainChips.textContent = "";
    if (showDomains) {
      el.domainsStrip.hidden = false;
      for (const dom of domainList) {
        const active = hasSelectedDomain(dom.name);
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = active ? "domain-chip is-active" : "domain-chip";
        chip.setAttribute("aria-pressed", active ? "true" : "false");
        chip.textContent = dom.name;
        chip.title =
          dom.count !== null
            ? `${dom.name} (${formatNumber(dom.count)} entries) — click to toggle`
            : `Toggle adjacent domain: ${dom.name}`;
        chip.addEventListener("click", () => toggleDomain(dom.name));
        el.domainChips.appendChild(chip);
      }
    } else {
      el.domainsStrip.hidden = true;
    }

    el.steeringRowB.hidden = !showSenses && !showDomains;
  }

  function hasSelectedDomain(name) {
    const key = String(name || "").toLowerCase();
    for (const d of state.selectedDomains) {
      if (d.toLowerCase() === key) return true;
    }
    return false;
  }

  function toggleDomain(name) {
    const clean = String(name || "").trim();
    if (!clean) return;
    const key = clean.toLowerCase();
    let removed = false;
    for (const existing of Array.from(state.selectedDomains)) {
      if (existing.toLowerCase() === key) {
        state.selectedDomains.delete(existing);
        removed = true;
      }
    }
    if (!removed) {
      state.selectedDomains.add(clean);
    }
    renderSensesAndDomains();
    runFreshSearch();
  }

  function selectFocusSense(senseIdx) {
    if (typeof senseIdx !== "number" || !Number.isInteger(senseIdx) || senseIdx < 0) return;
    let target = state.seeds.find((s) => s.mode === "focus");
    if (!target && state.focusSenses && state.focusSenses.word) {
      const fw = state.focusSenses.word.toLowerCase();
      target = state.seeds.find((s) => s.text.toLowerCase() === fw);
    }
    if (!target) {
      target = state.seeds.find((s) => s.mode === "pin");
    }
    if (!target) return;

    const currentSelected =
      typeof target.sense_idx === "number"
        ? target.sense_idx
        : state.focusSenses && typeof state.focusSenses.selected === "number"
          ? state.focusSenses.selected
          : 0;
    if (currentSelected === senseIdx) return;

    target.sense_idx = senseIdx;
    if (state.focusSenses) {
      state.focusSenses = { ...state.focusSenses, selected: senseIdx };
    }
    clearLlmAnglesState();
    renderSensesAndDomains();
    renderAngles();
    runFreshSearch();
  }

  function renderAngles() {
    el.expandAnglesBtn.setAttribute("aria-expanded", state.anglesOpen ? "true" : "false");
    el.expandAnglesBtn.classList.toggle("is-loading", state.anglesLoading);

    if (!state.anglesOpen) {
      el.anglesRow.hidden = true;
      return;
    }

    el.anglesRow.hidden = false;
    el.anglesChips.textContent = "";

    if (state.anglesLoading && state.angles.length === 0) {
      const status = document.createElement("span");
      status.className = "angles-status";
      status.textContent = "Loading angles…";
      el.anglesChips.appendChild(status);
      el.refreshAnglesBtn.hidden = true;
      return;
    }

    if (state.anglesError && state.angles.length === 0) {
      const status = document.createElement("span");
      status.className = "angles-status";
      status.textContent = state.anglesError;
      el.anglesChips.appendChild(status);
      el.refreshAnglesBtn.hidden = state.seeds.length === 0;
      return;
    }

    if (state.angles.length === 0) {
      const status = document.createElement("span");
      status.className = "angles-status";
      status.textContent = state.seeds.length === 0 ? "Add a seed word." : "No angles.";
      el.anglesChips.appendChild(status);
      el.refreshAnglesBtn.hidden = state.seeds.length === 0;
      return;
    }

    for (const angle of state.angles) {
      const chip = document.createElement("button");
      chip.type = "button";
      const active = state.activeAngles.has(angle.label);
      chip.className = active ? "angle-chip is-active" : "angle-chip";
      chip.setAttribute("aria-pressed", active ? "true" : "false");
      chip.title = angle.query;

      if (active) {
        const dot = document.createElement("span");
        dot.className = "angle-chip-dot";
        dot.setAttribute("aria-hidden", "true");
        chip.appendChild(dot);
      }

      const txt = document.createElement("span");
      txt.textContent = angle.label;
      chip.appendChild(txt);

      chip.addEventListener("click", () => {
        if (state.activeAngles.has(angle.label)) {
          state.activeAngles.delete(angle.label);
        } else {
          state.activeAngles.set(angle.label, {
            label: angle.label,
            query: angle.query,
          });
        }
        renderAngles();
        runFreshSearch();
      });

      el.anglesChips.appendChild(chip);
    }

    el.refreshAnglesBtn.hidden = state.seeds.length === 0;
  }

  // -------------------------------------------------------------------------
  // Rendering: Filters & Breadcrumbs
  // -------------------------------------------------------------------------
  function syncFilterControls() {
    el.regexInput.value = state.regexRaw;
    el.obscuritySlider.value = String(state.obscurity);
    el.lateralSlider.value = String(state.lateral);

    const segButtons = el.posControl.querySelectorAll(".seg-btn");
    for (const btn of segButtons) {
      const key = btn.dataset.filter;
      const active = state.posFilters.has(key);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }

    el.blendToggle.dataset.blend = state.blend;
    el.blendValue.textContent = state.blend === "any" ? "Any" : "Mix";

    if (el.compoundsToggle) {
      const on = Boolean(state.hideSeedCompounds);
      el.compoundsToggle.classList.toggle("is-active", on);
      el.compoundsToggle.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }

  function renderMatchMeta() {
    if (state.regexError) {
      el.regexBox.classList.add("is-error");
      el.matchCount.textContent = "invalid regex";
      el.regexErrorMsg.textContent = state.regexError;
      el.regexErrorRow.hidden = false;
    } else {
      el.regexBox.classList.remove("is-error");
      el.regexErrorRow.hidden = true;
      el.regexErrorMsg.textContent = "";
      if (state.isSearching && state.items.length === 0) {
        el.matchCount.textContent = state.workerReady ? "searching…" : "loading…";
      } else {
        const label = state.totalMatching === 1 ? "match" : "matches";
        el.matchCount.textContent = `${formatNumber(state.totalMatching)} ${label}`;
      }
    }

    if (typeof state.elapsedMs === "number" && Number.isFinite(state.elapsedMs)) {
      el.streamTiming.textContent = `${Math.round(state.elapsedMs)} ms`;
    } else {
      el.streamTiming.textContent = "";
    }
  }

  function renderBreadcrumbs() {
    el.breadcrumbs.textContent = "";

    if (state.trail.length === 0) {
      const ph = document.createElement("span");
      ph.className = "crumb-placeholder";
      ph.textContent = state.seeds.length > 0 ? "active" : "all";
      el.breadcrumbs.appendChild(ph);
      return;
    }

    state.trail.forEach((step, idx) => {
      if (idx > 0) {
        const sep = document.createElement("span");
        sep.className = "crumb-sep";
        sep.setAttribute("aria-hidden", "true");
        sep.textContent = "›";
        el.breadcrumbs.appendChild(sep);
      }

      const isLast = idx === state.trail.length - 1;
      if (isLast) {
        const cur = document.createElement("span");
        cur.className = "crumb-current";
        cur.setAttribute("aria-current", "page");
        cur.textContent = step.label;
        el.breadcrumbs.appendChild(cur);
      } else {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "crumb-btn";
        btn.textContent = step.label;
        btn.title = `Jump back to "${step.label}"`;
        btn.addEventListener("click", () => jumpToTrailStep(idx));
        el.breadcrumbs.appendChild(btn);
      }
    });
  }

  // -------------------------------------------------------------------------
  // Rendering: Specimen Stream Rows
  // -------------------------------------------------------------------------
  function buildSpecimenRow(item) {
    const row = document.createElement("div");
    row.className = "specimen-row";
    row.setAttribute("role", "listitem");
    row.dataset.id = String(item.id);
    row.dataset.word = item.word;

    if (
      (state.activeId !== null && String(state.activeId) === String(item.id)) ||
      (state.activeWord && state.activeWord.toLowerCase() === item.word.toLowerCase())
    ) {
      row.classList.add("is-active");
    }

    // Col 1: Editorial Serif Word (click pivots!)
    const wordWrap = document.createElement("div");
    wordWrap.className = "specimen-word-wrap";

    const wordBtn = document.createElement("button");
    wordBtn.type = "button";
    wordBtn.className = "specimen-word";
    wordBtn.textContent = item.word;
    wordBtn.title = `Pivot exploration to "${item.word}"`;
    wordBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      pivotToWord(item.word, item.id, item);
    });
    wordWrap.appendChild(wordBtn);

    // Col 2: Single-line Gloss
    const gloss = document.createElement("div");
    gloss.className = "specimen-gloss";
    gloss.textContent = item.gloss || "";
    gloss.title = item.gloss || "";

    // Col 3: Meta pills (domain + origin)
    const meta = document.createElement("div");
    meta.className = "specimen-meta";

    if (item.domain) {
      const domainPill = document.createElement("span");
      domainPill.className = "meta-pill";
      domainPill.textContent = item.domain;
      meta.appendChild(domainPill);
    }

    if (item.origin) {
      const originPill = document.createElement("span");
      originPill.className = "meta-pill";
      originPill.textContent = item.origin;
      const originTips = {
        domain: "Matched via adjacent Wiktionary domain",
        gloss: "Matched via definition gloss",
        link: "Matched via Wiktionary neighbor graph",
        angle: "Matched via optional LLM spark angle",
        direct: "Direct semantic match",
      };
      if (originTips[item.origin]) {
        originPill.title = originTips[item.origin];
      }
      meta.appendChild(originPill);
    }

    // Col 4: 3 Rarity Dots
    const dotCount = computeRarityDots(item.rarity, item.zipf);
    const rarityLabel = computeRarityLabel(null, item.rarity, item.zipf);
    const dotsWrap = document.createElement("div");
    dotsWrap.className = "rarity-dots";
    const zipfText =
      typeof item.zipf === "number" && Number.isFinite(item.zipf)
        ? ` (zipf ${item.zipf.toFixed(1)})`
        : "";
    dotsWrap.title = `Rarity: ${rarityLabel}${zipfText}`;
    dotsWrap.setAttribute("aria-label", `Rarity: ${rarityLabel}`);

    for (let d = 1; d <= 3; d++) {
      const dot = document.createElement("span");
      dot.className = d <= dotCount ? "rarity-dot is-filled" : "rarity-dot";
      dotsWrap.appendChild(dot);
    }

    // Col 5: Actions (+, −, ★)
    const actions = document.createElement("div");
    actions.className = "specimen-actions";

    const pinned = isPinned(item.word);
    const pinBtn = document.createElement("button");
    pinBtn.type = "button";
    pinBtn.className = pinned
      ? "row-action-btn row-action-btn--pin is-pinned"
      : "row-action-btn row-action-btn--pin";
    pinBtn.title = pinned ? `Unpin "${item.word}"` : `Pin "${item.word}" as anchor`;
    pinBtn.setAttribute("aria-label", pinBtn.title);
    pinBtn.setAttribute("aria-pressed", pinned ? "true" : "false");
    pinBtn.appendChild(createPlusIcon());
    pinBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      togglePinWord(item.word);
    });

    const repelBtn = document.createElement("button");
    repelBtn.type = "button";
    repelBtn.className = "row-action-btn row-action-btn--repel";
    repelBtn.title = `Repel and dismiss "${item.word}"`;
    repelBtn.setAttribute("aria-label", repelBtn.title);
    repelBtn.appendChild(createMinusIcon());
    repelBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      repelItem(item);
    });

    const starred = isShortlisted(item.word);
    const starBtn = document.createElement("button");
    starBtn.type = "button";
    starBtn.className = starred
      ? "row-action-btn row-action-btn--star is-starred"
      : "row-action-btn row-action-btn--star";
    starBtn.title = starred
      ? `Remove "${item.word}" from Shortlist`
      : `Add "${item.word}" to Shortlist`;
    starBtn.setAttribute("aria-label", starBtn.title);
    starBtn.setAttribute("aria-pressed", starred ? "true" : "false");
    starBtn.appendChild(createStarIcon(starred));
    starBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      toggleShortlist(item);
    });

    actions.appendChild(pinBtn);
    actions.appendChild(repelBtn);
    actions.appendChild(starBtn);

    row.appendChild(wordWrap);
    row.appendChild(gloss);
    row.appendChild(meta);
    row.appendChild(dotsWrap);
    row.appendChild(actions);

    row.addEventListener("click", () => {
      clearTimeout(hoverInspectTimer);
      selectForInspector(item);
    });

    row.addEventListener("mouseenter", () => {
      clearTimeout(hoverInspectTimer);
      hoverInspectTimer = setTimeout(() => {
        if (String(state.activeId) !== String(item.id)) {
          selectForInspector(item);
        }
      }, 180);
    });

    row.addEventListener("mouseleave", () => {
      clearTimeout(hoverInspectTimer);
    });

    return row;
  }

  function renderLoadingSkeletons() {
    el.specimenList.textContent = "";
    el.emptyState.hidden = true;
    for (let i = 0; i < 8; i++) {
      const skel = document.createElement("div");
      skel.className = "specimen-skeleton";
      skel.setAttribute("aria-hidden", "true");

      const b1 = document.createElement("div");
      b1.className = "skel-bar skel-bar--word";
      const b2 = document.createElement("div");
      b2.className = "skel-bar skel-bar--gloss";
      const b3 = document.createElement("div");
      b3.className = "skel-bar skel-bar--meta";

      skel.appendChild(b1);
      skel.appendChild(b2);
      skel.appendChild(b3);
      el.specimenList.appendChild(skel);
    }
  }

  function renderStreamFull() {
    el.specimenList.textContent = "";

    if (state.items.length === 0) {
      el.emptyState.hidden = false;
      if (state.regexError) {
        el.emptyTitle.textContent = "Invalid regex";
        el.emptyBody.textContent = state.regexError;
      } else {
        el.emptyTitle.textContent = "No matches";
        el.emptyBody.textContent = "Adjust filters or clear regex.";
      }
      renderStreamFooter();
      return;
    }

    el.emptyState.hidden = true;
    const frag = document.createDocumentFragment();
    for (const item of state.items) {
      frag.appendChild(buildSpecimenRow(item));
    }
    el.specimenList.appendChild(frag);
    renderStreamFooter();
  }

  function appendStreamItems(newItems) {
    if (!newItems.length) {
      renderStreamFooter();
      return;
    }
    el.emptyState.hidden = true;
    const frag = document.createDocumentFragment();
    for (const item of newItems) {
      frag.appendChild(buildSpecimenRow(item));
    }
    el.specimenList.appendChild(frag);
    renderStreamFooter();
  }

  function renderStreamFooter() {
    if (state.isSearching) {
      el.streamStatus.textContent = state.workerReady ? "Searching…" : "Loading…";
      return;
    }
    if (state.isLoadingMore) {
      el.streamStatus.textContent = `${formatNumber(state.items.length)} / ${formatNumber(state.totalMatching)} · loading…`;
      return;
    }
    if (state.items.length === 0) {
      el.streamStatus.textContent = "";
      return;
    }
    if (state.hasMore) {
      el.streamStatus.textContent = `${formatNumber(state.items.length)} / ${formatNumber(state.totalMatching)}`;
    } else {
      el.streamStatus.textContent = `End · ${formatNumber(state.items.length)} shown`;
    }
  }

  function syncActiveRowHighlight() {
    const rows = el.specimenList.querySelectorAll(".specimen-row");
    for (const row of rows) {
      const matchId = state.activeId !== null && row.dataset.id === String(state.activeId);
      const matchWord =
        state.activeWord &&
        row.dataset.word &&
        row.dataset.word.toLowerCase() === state.activeWord.toLowerCase();
      row.classList.toggle("is-active", Boolean(matchId || matchWord));
    }
  }

  function syncRowButtonsState() {
    const rows = el.specimenList.querySelectorAll(".specimen-row");
    for (const row of rows) {
      const word = row.dataset.word || "";

      const starBtn = row.querySelector(".row-action-btn--star");
      if (starBtn) {
        const starred = isShortlisted(word);
        starBtn.classList.toggle("is-starred", starred);
        starBtn.setAttribute("aria-pressed", starred ? "true" : "false");
        starBtn.title = starred
          ? `Remove "${word}" from Shortlist`
          : `Add "${word}" to Shortlist`;
        starBtn.setAttribute("aria-label", starBtn.title);
        starBtn.textContent = "";
        starBtn.appendChild(createStarIcon(starred));
      }

      const pinBtn = row.querySelector(".row-action-btn--pin");
      if (pinBtn) {
        const pinned = isPinned(word);
        pinBtn.classList.toggle("is-pinned", pinned);
        pinBtn.setAttribute("aria-pressed", pinned ? "true" : "false");
        pinBtn.title = pinned ? `Unpin "${word}"` : `Pin "${word}" as anchor`;
        pinBtn.setAttribute("aria-label", pinBtn.title);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Rendering: Inspector Card
  // -------------------------------------------------------------------------
  function renderInspector(detail) {
    if (!detail || !detail.word) {
      el.inspectorEmpty.hidden = false;
      el.inspectorContent.hidden = true;
      return;
    }

    el.inspectorEmpty.hidden = true;
    el.inspectorContent.hidden = false;
    el.inspectorWord.textContent = detail.word;

    el.inspectorMeta.textContent = "";
    const parts = [];
    if (detail.pos) {
      const posSpan = document.createElement("span");
      posSpan.className = "inspector-pos-tag";
      posSpan.textContent = detail.pos;
      parts.push(posSpan);
    }

    const rLabel = computeRarityLabel(detail.rarity_label, detail.rarity, detail.zipf);
    if (rLabel) {
      const s = document.createElement("span");
      s.textContent = rLabel;
      parts.push(s);
    }

    if (typeof detail.zipf === "number" && Number.isFinite(detail.zipf)) {
      const s = document.createElement("span");
      s.textContent = `zipf ${detail.zipf.toFixed(1)}`;
      parts.push(s);
    }

    if (typeof detail.syllables === "number" && detail.syllables > 0) {
      const s = document.createElement("span");
      s.textContent = `${detail.syllables} syl`;
      parts.push(s);
    }

    parts.forEach((node, idx) => {
      if (idx > 0) {
        const dot = document.createElement("span");
        dot.className = "meta-dot";
        dot.setAttribute("aria-hidden", "true");
        dot.textContent = "·";
        el.inspectorMeta.appendChild(dot);
      }
      el.inspectorMeta.appendChild(node);
    });

    el.inspectorDefs.textContent = "";
    const defs =
      Array.isArray(detail.glosses) && detail.glosses.length > 0
        ? detail.glosses
        : detail.gloss
          ? [detail.gloss]
          : [];

    defs.forEach((defText, idx) => {
      const li = document.createElement("li");
      const num = document.createElement("span");
      num.className = "def-num";
      num.textContent = `${idx + 1}.`;
      const body = document.createTextNode(` ${defText}`);
      li.appendChild(num);
      li.appendChild(body);
      el.inspectorDefs.appendChild(li);
    });

    el.neighborsList.textContent = "";
    const neighbors = Array.isArray(detail.neighbors) ? detail.neighbors : [];
    if (neighbors.length === 0) {
      el.neighborsSection.hidden = true;
    } else {
      el.neighborsSection.hidden = false;
      for (const nb of neighbors) {
        if (!nb || !nb.word) continue;
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "neighbor-chip";
        chip.textContent = nb.word;
        chip.title = `Pivot to "${nb.word}"`;
        chip.addEventListener("click", () => {
          pivotToWord(nb.word, nb.id ?? null, null);
        });
        el.neighborsList.appendChild(chip);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Rendering: Shortlist Card & Direct CORS Availability Checks
  // -------------------------------------------------------------------------
  function buildAvailBadge(registryLabel, status) {
    const normalized = status || "checking";
    const badge = document.createElement("span");
    badge.className = `avail-badge avail-badge--${normalized}`;

    const statusText =
      normalized === "free"
        ? `Available on ${registryLabel}`
        : normalized === "taken"
          ? `Taken on ${registryLabel}`
          : normalized === "checking"
            ? `Checking ${registryLabel}…`
            : `${registryLabel} status unavailable`;
    badge.title = statusText;
    badge.setAttribute("aria-label", statusText);

    const dot = document.createElement("span");
    dot.className = "avail-dot";
    dot.setAttribute("aria-hidden", "true");

    const name = document.createElement("span");
    name.className = "avail-name";
    name.textContent = registryLabel;

    badge.appendChild(dot);
    badge.appendChild(name);
    return badge;
  }

  function renderShortlist() {
    el.shortlistCount.textContent = String(state.shortlist.length);
    el.copyListBtn.disabled = state.shortlist.length === 0;
    el.shortlistList.textContent = "";

    if (state.shortlist.length === 0) {
      el.shortlistEmpty.hidden = false;
      el.shortlistList.hidden = true;
      return;
    }

    el.shortlistEmpty.hidden = true;
    el.shortlistList.hidden = false;

    const toCheck = [];
    const now = Date.now();

    for (const item of state.shortlist) {
      const key = item.word.toLowerCase();
      let avail = availabilityCache.get(key);
      if (!avail) {
        const retryAt = availabilityRetryAt.get(key) || 0;
        if (retryAt > now && !availabilityInFlight.has(key)) {
          avail = { pypi: "unknown", npm: "unknown" };
        } else {
          avail = { pypi: "checking", npm: "checking" };
          if (!availabilityInFlight.has(key)) {
            toCheck.push(item.word);
          }
        }
      }

      const li = document.createElement("li");
      li.className = "shortlist-item";

      const left = document.createElement("div");
      left.className = "shortlist-left";

      const unstarBtn = document.createElement("button");
      unstarBtn.type = "button";
      unstarBtn.className = "shortlist-unstar";
      unstarBtn.title = `Remove "${item.word}" from Shortlist`;
      unstarBtn.setAttribute("aria-label", unstarBtn.title);
      unstarBtn.appendChild(createStarIcon(true));
      unstarBtn.addEventListener("click", () => toggleShortlist(item));

      const wordBtn = document.createElement("button");
      wordBtn.type = "button";
      wordBtn.className = "shortlist-word";
      wordBtn.textContent = item.word;
      wordBtn.title = `Inspect "${item.word}" (double-click to pivot)`;
      wordBtn.addEventListener("click", () => {
        selectForInspector({ word: item.word, gloss: item.gloss });
      });
      wordBtn.addEventListener("dblclick", () => {
        pivotToWord(item.word, null, null);
      });

      left.appendChild(unstarBtn);
      left.appendChild(wordBtn);

      const badges = document.createElement("div");
      badges.className = "shortlist-badges";
      badges.appendChild(buildAvailBadge("PyPI", avail.pypi));
      badges.appendChild(buildAvailBadge("npm", avail.npm));

      li.appendChild(left);
      li.appendChild(badges);
      el.shortlistList.appendChild(li);
    }

    if (toCheck.length > 0) {
      checkAvailabilityBatch(toCheck);
    }
  }

  async function checkAvailabilityBatch(words) {
    const unique = [];
    for (const w of words) {
      const k = w.toLowerCase();
      if (!availabilityCache.has(k) && !availabilityInFlight.has(k)) {
        availabilityInFlight.add(k);
        availabilityRetryAt.delete(k);
        unique.push(w);
      }
    }
    if (unique.length === 0) return;

    try {
      const results = await checkRegistryAvailability(unique, {
        concurrency: 4,
        timeoutMs: 5000,
      });
      const retryAt = Date.now() + AVAILABILITY_RETRY_MS;
      for (const w of unique) {
        const k = w.toLowerCase();
        const entry = results[w] || { pypi: "unknown", npm: "unknown" };
        const pypi = entry.pypi || "unknown";
        const npm = entry.npm || "unknown";
        if (pypi === "unknown" && npm === "unknown") {
          availabilityRetryAt.set(k, retryAt);
        } else {
          availabilityCache.set(k, { pypi, npm });
        }
      }
    } catch {
      const retryAt = Date.now() + AVAILABILITY_RETRY_MS;
      for (const w of unique) {
        availabilityRetryAt.set(w.toLowerCase(), retryAt);
      }
    } finally {
      for (const w of unique) {
        availabilityInFlight.delete(w.toLowerCase());
      }
      renderShortlist();
    }
  }

  // -------------------------------------------------------------------------
  // Core Actions: Search, Infinite Scroll, Inspect, Direct OpenRouter Angles
  // -------------------------------------------------------------------------
  async function runFreshSearch({ autoInspectFirst = true } = {}) {
    const seq = ++searchSeq;

    state.isSearching = true;
    state.isLoadingMore = false;
    state.hasMore = false;
    renderMatchMeta();
    renderStreamFooter();

    if (state.items.length === 0) {
      renderLoadingSkeletons();
    }

    try {
      const data = await workerClient.call("search", buildSearchPayload(0, PAGE_SIZE));
      if (seq !== searchSeq) return;

      state.workerReady = true;
      state.isSearching = false;
      state.regexError = data.regex_error || null;
      state.totalMatching = Number(data.total_matching || 0);
      state.hasMore = Boolean(data.has_more);
      state.elapsedMs = typeof data.elapsed_ms === "number" ? data.elapsed_ms : null;
      state.items = Array.isArray(data.items) ? data.items : [];
      state.focusSenses =
        data && data.focus_senses && typeof data.focus_senses === "object"
          ? data.focus_senses
          : null;
      state.suggestedDomains = Array.isArray(data.suggested_domains)
        ? data.suggested_domains
        : [];

      renderSensesAndDomains();
      renderMatchMeta();
      renderStreamFull();

      if (autoInspectFirst && state.items.length > 0) {
        const currentStillVisible = state.items.some(
          (it) => state.activeId !== null && String(it.id) === String(state.activeId)
        );
        if (!currentStillVisible && !state.inspected) {
          selectForInspector(state.items[0]);
        } else if (!currentStillVisible) {
          const focusSeed = state.seeds.find((s) => s.mode === "focus");
          const inspectedMatchesFocus =
            focusSeed &&
            state.inspected &&
            state.inspected.word &&
            state.inspected.word.toLowerCase() === focusSeed.text.toLowerCase();
          if (!inspectedMatchesFocus) {
            selectForInspector(state.items[0]);
          }
        }
      }
    } catch (err) {
      if (seq !== searchSeq) return;
      state.isSearching = false;
      state.items = [];
      state.totalMatching = 0;
      state.hasMore = false;
      renderMatchMeta();
      renderStreamFull();
      el.emptyTitle.textContent = "Load failed";
      el.emptyBody.textContent = err && err.message ? err.message : "Could not load data.";
    }
  }

  async function loadMore() {
    if (
      state.isSearching ||
      state.isLoadingMore ||
      !state.hasMore ||
      state.regexError
    ) {
      return;
    }

    const seq = searchSeq;
    state.isLoadingMore = true;
    renderStreamFooter();

    try {
      const data = await workerClient.call(
        "search",
        buildSearchPayload(state.items.length, PAGE_SIZE)
      );
      if (seq !== searchSeq) return;

      const incoming = Array.isArray(data.items) ? data.items : [];
      const seenIds = new Set(state.items.map((it) => String(it.id)));
      const uniqueNew = incoming.filter((it) => !seenIds.has(String(it.id)));

      state.items.push(...uniqueNew);
      state.totalMatching = Number(data.total_matching ?? state.totalMatching);
      state.hasMore = Boolean(data.has_more) && incoming.length > 0;
      state.isLoadingMore = false;

      appendStreamItems(uniqueNew);
    } catch {
      if (seq !== searchSeq) return;
      state.isLoadingMore = false;
      state.hasMore = false;
      renderStreamFooter();
    }
  }

  async function selectForInspector(itemOrRef) {
    if (!itemOrRef) return;
    const id = itemOrRef.id ?? null;
    const word = itemOrRef.word ?? null;
    const lookupKey = id !== null && id !== undefined ? id : word;
    if (lookupKey === null || lookupKey === undefined || lookupKey === "") return;

    state.activeId = id;
    state.activeWord = word;
    syncActiveRowHighlight();

    const cached =
      (id !== null && wordCache.get(`id:${id}`)) ||
      (word && wordCache.get(`w:${word.toLowerCase()}`));

    if (cached) {
      state.inspected = cached;
      renderInspector(cached);
      return;
    }

    if (word) {
      const optimistic = {
        id,
        word,
        pos: itemOrRef.pos || "",
        zipf: itemOrRef.zipf,
        rarity: itemOrRef.rarity,
        rarity_label: itemOrRef.rarity_label || "",
        syllables: itemOrRef.syllables || 0,
        gloss: itemOrRef.gloss || "",
        glosses: itemOrRef.gloss ? [itemOrRef.gloss] : [],
        neighbors: [],
      };
      state.inspected = optimistic;
      renderInspector(optimistic);
    }

    const seq = ++inspectSeq;
    try {
      const detail = await workerClient.call("word", { idOrWord: lookupKey });
      if (seq !== inspectSeq) return;
      if (detail) {
        if (detail.id !== undefined && detail.id !== null) {
          wordCache.set(`id:${detail.id}`, detail);
        }
        if (detail.word) {
          wordCache.set(`w:${detail.word.toLowerCase()}`, detail);
        }
        state.inspected = detail;
        renderInspector(detail);
      }
    } catch {
      // Keep optimistic preview if word is OOV
    }
  }

  async function fetchAngles({ force = false } = {}) {
    const apiKey = getOpenRouterKey();
    if (!apiKey) {
      state.anglesOpen = false;
      state.anglesLoading = false;
      renderAngles();
      openSettingsPopover({
        hint: "Add an OpenRouter key.",
        focusKey: true,
        pendingAngles: true,
      });
      return;
    }

    const sig = seedsSignature(state.seeds);
    if (!force && state.anglesLoadedKey === sig && state.angles.length > 0) {
      renderAngles();
      return;
    }

    if (state.seeds.length === 0) {
      state.angles = [];
      state.anglesError = "";
      state.anglesLoadedKey = sig;
      renderAngles();
      return;
    }

    const model = getOpenRouterModel();
    const cacheKey = `${model}::${sig}`;
    if (!force && anglesCache.has(cacheKey)) {
      state.angles = anglesCache.get(cacheKey).map((a) => ({ ...a }));
      state.anglesProvider = "openrouter";
      state.anglesError = "";
      state.anglesLoadedKey = sig;
      state.anglesLoading = false;
      renderAngles();
      if (
        state.activeAngles.size === 0 &&
        Number(state.lateral) > 0.05 &&
        state.angles.length > 0
      ) {
        runFreshSearch({ autoInspectFirst: true });
      }
      return;
    }

    const seq = ++anglesSeq;
    state.anglesLoading = true;
    state.anglesError = "";
    renderAngles();

    try {
      const prompt = buildOpenRouterPrompt(state.seeds, 8);
      const headers = {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
        "X-Title": "a big bag of letters, shaken! shaken!",
      };
      if (window.location && window.location.origin && window.location.origin !== "null") {
        headers["HTTP-Referer"] = window.location.origin;
      }

      const resp = await fetch(OPENROUTER_ENDPOINT, {
        method: "POST",
        headers,
        body: JSON.stringify({
          model,
          messages: [
            { role: "system", content: OPENROUTER_SYSTEM_MSG },
            { role: "user", content: prompt },
          ],
          temperature: 0.6,
          max_tokens: 700,
        }),
      });

      if (!resp.ok) {
        let errMsg = `OpenRouter error (HTTP ${resp.status})`;
        try {
          const errBody = await resp.json();
          if (errBody && errBody.error && errBody.error.message) {
            errMsg = errBody.error.message;
          }
        } catch {
          // Ignore body parse error
        }
        throw new Error(errMsg);
      }

      const payload = await resp.json();
      const rawContent =
        payload &&
        payload.choices &&
        payload.choices[0] &&
        payload.choices[0].message &&
        payload.choices[0].message.content
          ? String(payload.choices[0].message.content)
          : "";

      if (seq !== anglesSeq || !state.anglesOpen || seedsSignature(state.seeds) !== sig) return;

      const seedLowers = new Set(state.seeds.map((s) => s.text.toLowerCase()));
      const parsed = parseOpenRouterAngles(rawContent, seedLowers, 8);

      state.angles = parsed;
      state.anglesProvider = "openrouter";
      state.anglesError = parsed.length === 0 ? "Could not parse angles from OpenRouter response." : "";
      state.anglesLoadedKey = sig;
      state.anglesLoading = false;

      if (parsed.length > 0) {
        anglesCache.set(cacheKey, parsed.map((a) => ({ ...a })));
      }

      renderAngles();

      if (
        state.activeAngles.size === 0 &&
        Number(state.lateral) > 0.05 &&
        state.angles.length > 0
      ) {
        runFreshSearch({ autoInspectFirst: true });
      }
    } catch (err) {
      if (seq !== anglesSeq) return;
      state.anglesLoading = false;
      state.anglesError =
        err && err.message ? err.message : "Failed to reach OpenRouter.";
      renderAngles();
    }
  }

  // -------------------------------------------------------------------------
  // Seed, Trail, Pivot & Shortlist Mutations
  // -------------------------------------------------------------------------
  function recordExcludedId(word, id) {
    if (id === null || id === undefined) return;
    const lw = String(word || "").toLowerCase();
    if (lw) {
      let idSet = excludeIdsByWord.get(lw);
      if (!idSet) {
        idSet = new Set();
        excludeIdsByWord.set(lw, idSet);
      }
      idSet.add(String(id));
    }
    if (!state.excludeIds.some((eid) => String(eid) === String(id))) {
      state.excludeIds.push(id);
    }
  }

  function unexcludeWord(word, explicitId = null) {
    const lw = String(word || "").toLowerCase();
    const removedIds = new Set();
    if (lw && excludeIdsByWord.has(lw)) {
      for (const eid of excludeIdsByWord.get(lw)) {
        removedIds.add(String(eid));
      }
      excludeIdsByWord.delete(lw);
    }
    if (explicitId !== null && explicitId !== undefined) {
      removedIds.add(String(explicitId));
    }
    if (removedIds.size > 0) {
      state.excludeIds = state.excludeIds.filter((eid) => !removedIds.has(String(eid)));
    }
  }

  function reconcileExcludeIdsWithSeeds() {
    const repelledWords = new Set(
      state.seeds
        .filter((s) => s.mode === "repel")
        .map((s) => s.text.toLowerCase())
    );
    for (const wordKey of Array.from(excludeIdsByWord.keys())) {
      if (!repelledWords.has(wordKey)) {
        unexcludeWord(wordKey);
      }
    }
  }

  function clearLlmAnglesState() {
    anglesSeq++;
    state.activeAngles.clear();
    state.angles = [];
    state.anglesError = "";
    state.anglesLoadedKey = "";
    state.anglesLoading = false;
    state.anglesOpen = false;
  }

  function onSeedsChanged() {
    clearLlmAnglesState();
    renderAngles();
  }

  function addSeedFromInput(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return;

    let mode = null;
    let text = trimmed;

    if (trimmed.startsWith("-") || trimmed.startsWith("−")) {
      mode = "repel";
      text = trimmed.slice(1).trim();
    } else if (trimmed.startsWith("->")) {
      mode = "focus";
      text = trimmed.slice(2).trim();
    } else if (trimmed.startsWith("→")) {
      mode = "focus";
      text = trimmed.slice(1).trim();
    } else if (trimmed.startsWith("+")) {
      mode = "pin";
      text = trimmed.slice(1).trim();
    } else {
      const hasFocus = state.seeds.some((s) => s.mode === "focus");
      mode = hasFocus ? "pin" : "focus";
    }

    if (!text) return;
    const lw = text.toLowerCase();

    state.seeds = state.seeds.filter((s) => s.text.toLowerCase() !== lw);

    if (mode !== "repel") {
      unexcludeWord(text);
    }

    if (mode === "focus") {
      state.seeds = state.seeds.map((s) =>
        s.mode === "focus" ? { text: s.text, mode: "pin" } : s
      );
      state.seeds.push({ text, mode: "focus" });
      appendTrailStep(text);
    } else {
      state.seeds.push({ text, mode });
    }

    onSeedsChanged();
    renderVibePills();
    renderBreadcrumbs();
    syncRowButtonsState();
    runFreshSearch();
  }

  function toggleSeedMode(index) {
    const seed = state.seeds[index];
    if (!seed) return;

    if (seed.mode === "focus") {
      seed.mode = "pin";
    } else if (seed.mode === "pin") {
      state.seeds.forEach((s) => {
        if (s.mode === "focus") s.mode = "pin";
      });
      seed.mode = "focus";
      appendTrailStep(seed.text);
    } else {
      seed.mode = "pin";
      unexcludeWord(seed.text);
    }

    onSeedsChanged();
    renderVibePills();
    renderBreadcrumbs();
    syncRowButtonsState();
    runFreshSearch();
  }

  function removeSeedAt(index) {
    if (index < 0 || index >= state.seeds.length) return;
    const [removed] = state.seeds.splice(index, 1);
    if (removed) {
      unexcludeWord(removed.text);
    }
    onSeedsChanged();
    renderVibePills();
    syncRowButtonsState();
    runFreshSearch();
  }

  function togglePinWord(word) {
    const lw = word.toLowerCase();
    const idx = state.seeds.findIndex(
      (s) => s.mode === "pin" && s.text.toLowerCase() === lw
    );
    if (idx !== -1) {
      state.seeds.splice(idx, 1);
    } else {
      state.seeds = state.seeds.filter((s) => s.text.toLowerCase() !== lw);
      unexcludeWord(word);
      const focusIdx = state.seeds.findIndex((s) => s.mode === "focus");
      if (focusIdx !== -1) {
        state.seeds.splice(focusIdx, 0, { text: word, mode: "pin" });
      } else {
        state.seeds.push({ text: word, mode: "pin" });
      }
    }

    onSeedsChanged();
    renderVibePills();
    syncRowButtonsState();
    runFreshSearch();
  }

  function repelItem(item) {
    const lw = item.word.toLowerCase();
    state.seeds = state.seeds.filter((s) => s.text.toLowerCase() !== lw);
    state.seeds.push({ text: item.word, mode: "repel" });

    recordExcludedId(item.word, item.id);

    state.items = state.items.filter((it) => String(it.id) !== String(item.id));
    onSeedsChanged();
    renderVibePills();
    renderStreamFull();
    runFreshSearch();
  }

  function appendTrailStep(word) {
    const lw = word.toLowerCase();
    const last = state.trail[state.trail.length - 1];
    if (last && last.label.toLowerCase() === lw) {
      last.seeds = cloneSeeds(state.seeds);
      return;
    }
    state.trail.push({
      label: word,
      seeds: cloneSeeds(state.seeds),
    });
    if (state.trail.length > 10) {
      state.trail = state.trail.slice(state.trail.length - 10);
    }
  }

  function pivotToWord(word, id = null, itemData = null) {
    if (!word) return;
    const lw = word.toLowerCase();

    const nextSeeds = state.seeds.filter(
      (s) => s.mode !== "focus" && s.text.toLowerCase() !== lw
    );
    nextSeeds.push({ text: word, mode: "focus" });
    state.seeds = nextSeeds;

    unexcludeWord(word, id);

    appendTrailStep(word);
    onSeedsChanged();
    renderVibePills();
    renderBreadcrumbs();

    selectForInspector(itemData || { id, word });
    window.scrollTo({ top: 0, behavior: "smooth" });
    runFreshSearch({ autoInspectFirst: false });
  }

  function jumpToTrailStep(index) {
    const step = state.trail[index];
    if (!step) return;
    state.trail = state.trail.slice(0, index + 1);
    state.seeds = cloneSeeds(step.seeds);
    reconcileExcludeIdsWithSeeds();
    onSeedsChanged();
    renderVibePills();
    renderBreadcrumbs();
    selectForInspector({ word: step.label });
    window.scrollTo({ top: 0, behavior: "smooth" });
    runFreshSearch({ autoInspectFirst: false });
  }

  async function randomizeExploration() {
    const seq = ++randomizeSeq;
    clearTimeout(steerDebounceTimer);
    if (el.randomizeBtn) el.randomizeBtn.classList.add("is-loading");

    try {
      const excludeWords = state.seeds.map((s) => s.text);
      const picked = await workerClient.call("random", { exclude_words: excludeWords });
      if (seq !== randomizeSeq || !picked || !picked.word) return;

      const nextSeeds = [{ text: picked.word, mode: "focus" }];
      state.seeds = nextSeeds;
      state.trail = [{ label: picked.word, seeds: cloneSeeds(nextSeeds) }];
      state.steerToward = "";
      state.steerAway = "";
      state.selectedDomains.clear();
      state.suggestedDomains = [];
      state.focusSenses = null;
      clearLlmAnglesState();
      state.excludeIds = [];
      excludeIdsByWord.clear();
      state.activeId = null;
      state.activeWord = null;
      state.inspected = null;

      renderVibePills();
      syncSteeringControls();
      renderSensesAndDomains();
      renderAngles();
      renderBreadcrumbs();
      window.scrollTo({ top: 0, behavior: "smooth" });
      runFreshSearch({ autoInspectFirst: true });
    } catch {
      // Ignore transient random failure before init completes
    } finally {
      if (seq === randomizeSeq && el.randomizeBtn) {
        el.randomizeBtn.classList.remove("is-loading");
      }
    }
  }

  function clearExploration() {
    clearTimeout(steerDebounceTimer);
    state.seeds = [];
    state.trail = [];
    state.steerToward = "";
    state.steerAway = "";
    state.compass = null;
    state.selectedDomains.clear();
    state.suggestedDomains = [];
    state.focusSenses = null;
    clearLlmAnglesState();
    state.regexRaw = "";
    state.regexError = null;
    state.excludeIds = [];
    excludeIdsByWord.clear();
    state.obscurity = 0.55;
    state.lateral = 0.55;
    state.posFilters = new Set();
    state.blend = "centroid";
    state.activeId = null;
    state.activeWord = null;
    state.inspected = null;

    renderVibePills();
    syncSteeringControls();
    renderSensesAndDomains();
    renderAngles();
    syncFilterControls();
    renderBreadcrumbs();
    renderInspector(null);
    runFreshSearch({ autoInspectFirst: true });
    el.vibeInput.focus();
  }

  function resetFiltersOnly() {
    clearTimeout(steerDebounceTimer);
    state.regexRaw = "";
    state.regexError = null;
    state.obscurity = 0.55;
    state.lateral = 0.55;
    state.posFilters = new Set();
    state.steerToward = "";
    state.steerAway = "";
    state.compass = null;
    state.selectedDomains.clear();
    clearLlmAnglesState();
    state.excludeIds = [];
    excludeIdsByWord.clear();
    syncSteeringControls();
    renderSensesAndDomains();
    syncFilterControls();
    renderAngles();
    runFreshSearch({ autoInspectFirst: true });
  }

  function toggleShortlist(item) {
    if (!item || !item.word) return;
    const lw = item.word.toLowerCase();
    const existingIdx = state.shortlist.findIndex((s) => s.word.toLowerCase() === lw);
    if (existingIdx !== -1) {
      state.shortlist.splice(existingIdx, 1);
    } else {
      state.shortlist.unshift({
        id: item.id ?? null,
        word: item.word,
        gloss: item.gloss || "",
      });
    }
    saveShortlist();
    renderShortlist();
    syncRowButtonsState();
  }

  async function copyShortlistToClipboard() {
    if (state.shortlist.length === 0) return;

    const lines = state.shortlist.map((item) => {
      const avail = availabilityCache.get(item.word.toLowerCase());
      const pypi = avail ? avail.pypi : "unknown";
      const npm = avail ? avail.npm : "unknown";
      const glossPart = item.gloss ? ` — ${item.gloss}` : "";
      return `${item.word}${glossPart} [PyPI: ${pypi}, npm: ${npm}]`;
    });
    const text = lines.join("\n");

    let copied = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch {
        copied = false;
      }
    }

    if (!copied) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        copied = true;
      } catch {
        copied = false;
      }
      document.body.removeChild(ta);
    }

    if (copied) {
      clearTimeout(copyFeedbackTimer);
      el.copyListBtn.textContent = "Copied";
      el.copyListBtn.classList.add("is-copied");
      copyFeedbackTimer = setTimeout(() => {
        el.copyListBtn.textContent = "Copy";
        el.copyListBtn.classList.remove("is-copied");
      }, 1800);
    }
  }

  // -------------------------------------------------------------------------
  // Event Binding & Keyboard Navigation
  // -------------------------------------------------------------------------
  function bindEvents() {
    // Settings popover toggle & controls
    el.settingsBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (state.settingsOpen) {
        closeSettingsPopover();
      } else {
        openSettingsPopover({ focusKey: false });
      }
    });

    el.settingsCloseBtn.addEventListener("click", closeSettingsPopover);

    el.openrouterKeyToggle.addEventListener("click", () => {
      const showing = el.openrouterKeyInput.type === "text";
      el.openrouterKeyInput.type = showing ? "password" : "text";
      el.openrouterKeyToggle.textContent = showing ? "Show" : "Hide";
      el.openrouterKeyToggle.setAttribute(
        "aria-label",
        showing ? "Show API key" : "Hide API key"
      );
    });

    const handleSaveSettings = () => {
      const keyVal = el.openrouterKeyInput.value.trim();
      const modelVal = el.openrouterModelInput.value.trim() || DEFAULT_OPENROUTER_MODEL;
      const shouldRunAngles = state.pendingAnglesAfterKeySave && keyVal.length > 0;
      saveOpenRouterSettings(keyVal, modelVal);
      el.openrouterModelInput.value = getOpenRouterModel();
      el.settingsHint.hidden = true;
      clearTimeout(settingsStatusTimer);
      el.settingsStatus.textContent = keyVal ? "Saved" : "Cleared";
      settingsStatusTimer = setTimeout(() => {
        el.settingsStatus.textContent = "";
      }, 1800);

      if (shouldRunAngles) {
        closeSettingsPopover();
        state.anglesOpen = true;
        fetchAngles({ force: false });
      }
    };

    el.settingsSaveBtn.addEventListener("click", handleSaveSettings);
    el.openrouterKeyInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        handleSaveSettings();
      } else if (ev.key === "Escape") {
        closeSettingsPopover();
      }
    });
    el.openrouterModelInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        handleSaveSettings();
      } else if (ev.key === "Escape") {
        closeSettingsPopover();
      }
    });

    el.settingsClearBtn.addEventListener("click", () => {
      clearOpenRouterSettings();
      el.openrouterKeyInput.value = "";
      el.openrouterModelInput.value = DEFAULT_OPENROUTER_MODEL;
      clearTimeout(settingsStatusTimer);
      el.settingsStatus.textContent = "Cleared";
      settingsStatusTimer = setTimeout(() => {
        el.settingsStatus.textContent = "";
      }, 1800);
    });

    document.addEventListener("click", (ev) => {
      if (state.settingsOpen && !el.settingsAnchor.contains(ev.target)) {
        closeSettingsPopover();
      }
    });

    // Clicking Vibe Bar background focuses input
    el.vibeBar.addEventListener("click", (ev) => {
      if (ev.target === el.vibeBar || ev.target === el.vibePills) {
        el.vibeInput.focus();
      }
    });

    // Vibe Bar keyboard entry
    el.vibeInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        addSeedFromInput(el.vibeInput.value);
        el.vibeInput.value = "";
      } else if (ev.key === "Backspace" && el.vibeInput.value === "") {
        if (state.seeds.length > 0) {
          ev.preventDefault();
          removeSeedAt(state.seeds.length - 1);
        }
      } else if (ev.key === "Escape") {
        el.vibeInput.blur();
      }
    });

    // Randomize jump button
    if (el.randomizeBtn) {
      el.randomizeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        randomizeExploration();
      });
    }

    // Explicit click-only LLM Angles toggle (direct OpenRouter CORS)
    el.expandAnglesBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const sig = seedsSignature(state.seeds);
      if (state.anglesOpen) {
        const hadAppliedAngles =
          state.angles.length > 0 && state.anglesLoadedKey === sig;
        state.anglesOpen = false;
        renderAngles();
        if (hadAppliedAngles) {
          runFreshSearch();
        }
      } else {
        if (!getOpenRouterKey()) {
          openSettingsPopover({
            hint: "Add an OpenRouter key.",
            focusKey: true,
            pendingAngles: true,
          });
          return;
        }
        state.anglesOpen = true;
        if (state.anglesLoadedKey === sig && state.angles.length > 0) {
          renderAngles();
          runFreshSearch();
        } else {
          fetchAngles({ force: false });
        }
      }
    });

    el.refreshAnglesBtn.addEventListener("click", () => {
      state.activeAngles.clear();
      fetchAngles({ force: true });
    });

    el.dismissAnglesBtn.addEventListener("click", () => {
      const hadAppliedAngles = state.angles.length > 0 || state.activeAngles.size > 0;
      clearLlmAnglesState();
      renderAngles();
      if (hadAppliedAngles) {
        runFreshSearch();
      }
    });

    // Zero-LLM Steering Bar: "This way..." & "Not that way..." (debounced 250ms)
    const scheduleSteerSearch = () => {
      syncSteeringControls();
      clearTimeout(steerDebounceTimer);
      steerDebounceTimer = setTimeout(() => {
        runFreshSearch();
      }, 250);
    };

    el.steerTowardInput.addEventListener("input", () => {
      state.steerToward = el.steerTowardInput.value;
      scheduleSteerSearch();
    });

    el.steerTowardInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        clearTimeout(steerDebounceTimer);
        state.steerToward = el.steerTowardInput.value;
        syncSteeringControls();
        runFreshSearch();
      } else if (ev.key === "Escape") {
        el.steerTowardInput.blur();
      }
    });

    el.steerTowardClear.addEventListener("click", () => {
      clearTimeout(steerDebounceTimer);
      state.steerToward = "";
      syncSteeringControls();
      runFreshSearch();
      el.steerTowardInput.focus();
    });

    el.steerAwayInput.addEventListener("input", () => {
      state.steerAway = el.steerAwayInput.value;
      scheduleSteerSearch();
    });

    el.steerAwayInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        clearTimeout(steerDebounceTimer);
        state.steerAway = el.steerAwayInput.value;
        syncSteeringControls();
        runFreshSearch();
      } else if (ev.key === "Escape") {
        el.steerAwayInput.blur();
      }
    });

    el.steerAwayClear.addEventListener("click", () => {
      clearTimeout(steerDebounceTimer);
      state.steerAway = "";
      syncSteeringControls();
      runFreshSearch();
      el.steerAwayInput.focus();
    });

    // Zero-LLM Compass preset pills (toggleable, opt-in)
    el.compassGroup.addEventListener("click", (ev) => {
      const pill = ev.target.closest(".compass-pill");
      if (!pill) return;
      const val = pill.dataset.compass;
      if (!val) return;
      state.compass = state.compass === val ? null : val;
      syncSteeringControls();
      runFreshSearch();
    });

    // Regex filter input (debounced)
    el.regexInput.addEventListener("input", () => {
      state.regexRaw = el.regexInput.value;
      clearTimeout(regexDebounceTimer);
      regexDebounceTimer = setTimeout(() => {
        runFreshSearch();
      }, 180);
    });

    el.regexInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        clearTimeout(regexDebounceTimer);
        state.regexRaw = el.regexInput.value;
        runFreshSearch();
      } else if (ev.key === "Escape") {
        el.regexInput.blur();
      }
    });

    // Sliders (debounced search — 0 LLM calls)
    const onSliderChange = () => {
      state.obscurity = parseFloat(el.obscuritySlider.value);
      state.lateral = parseFloat(el.lateralSlider.value);
      clearTimeout(sliderDebounceTimer);
      sliderDebounceTimer = setTimeout(() => {
        runFreshSearch();
      }, 110);
    };
    el.obscuritySlider.addEventListener("input", onSliderChange);
    el.lateralSlider.addEventListener("input", onSliderChange);

    // POS multi-select segmented control
    el.posControl.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      const key = btn.dataset.filter;
      if (!key) return;
      if (state.posFilters.has(key)) {
        state.posFilters.delete(key);
      } else {
        state.posFilters.add(key);
      }
      syncFilterControls();
      runFreshSearch();
    });

    // Blend mode toggle (Mix / Any)
    el.blendToggle.addEventListener("click", () => {
      state.blend = state.blend === "centroid" ? "any" : "centroid";
      syncFilterControls();
      runFreshSearch();
    });

    if (el.compoundsToggle) {
      el.compoundsToggle.addEventListener("click", () => {
        state.hideSeedCompounds = !state.hideSeedCompounds;
        syncFilterControls();
        runFreshSearch();
      });
    }

    // Clear & Reset actions
    el.clearAllBtn.addEventListener("click", clearExploration);
    el.emptyResetBtn.addEventListener("click", resetFiltersOnly);

    el.brandReset.addEventListener("click", (ev) => {
      ev.preventDefault();
      clearTimeout(steerDebounceTimer);
      state.seeds = defaultSeeds();
      state.trail = defaultTrail();
      state.steerToward = "";
      state.steerAway = "";
      state.compass = null;
      state.selectedDomains.clear();
      state.suggestedDomains = [];
      state.focusSenses = null;
      clearLlmAnglesState();
      state.regexRaw = "";
      state.regexError = null;
      state.obscurity = 0.55;
      state.lateral = 0.55;
      state.posFilters = new Set(["noun"]);
      state.blend = "centroid";
      state.excludeIds = [];
      excludeIdsByWord.clear();
      state.activeId = null;
      state.activeWord = null;
      state.inspected = null;

      renderVibePills();
      syncSteeringControls();
      renderSensesAndDomains();
      renderAngles();
      syncFilterControls();
      renderBreadcrumbs();
      runFreshSearch({ autoInspectFirst: true });
    });

    // Inspector Pivot button
    el.inspectorPivotBtn.addEventListener("click", () => {
      if (state.inspected && state.inspected.word) {
        pivotToWord(state.inspected.word, state.inspected.id ?? null, state.inspected);
      }
    });

    // Shortlist Copy button
    el.copyListBtn.addEventListener("click", copyShortlistToClipboard);

    // Cmd+R / Ctrl+R Google Font Switcher
    const FONT_STORAGE_KEY = "wordsearch_font_override";
    const FONT_TOKEN_MAP = {
      jp: "JP",
      kr: "KR",
      sc: "SC",
      tc: "TC",
      hk: "HK",
      ibm: "IBM",
      biz: "BIZ",
      ud: "UD",
      udp: "UDP",
      udpgothic: "UDPGothic",
      udpmincho: "UDPMincho",
      udgothic: "UDGothic",
      udmincho: "UDMincho",
      plus: "PLUS",
      pt: "PT",
      dm: "DM",
      gt: "GT",
    };
    let fontModalOpen = false;
    let fontScope = "headline";
    const fontOverrides = {};

    function setFontModalStatus(msg, isError = false) {
      if (!el.fontModalStatus) return;
      el.fontModalStatus.textContent = msg || "";
      el.fontModalStatus.classList.toggle("is-error", Boolean(isError));
    }

    function syncFontScopeButtons() {
      if (!el.fontScopeGroup) return;
      for (const btn of el.fontScopeGroup.querySelectorAll(".font-scope-btn")) {
        const active = btn.dataset.scope === fontScope;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
    }

    function buildFontNameCandidates(raw) {
      const cleaned = String(raw || "").trim().replace(/\s+/g, " ");
      if (!cleaned) return [];
      const titled = cleaned
        .split(" ")
        .map((w) => {
          const lower = w.toLowerCase();
          if (FONT_TOKEN_MAP[lower]) return FONT_TOKEN_MAP[lower];
          return w.charAt(0).toUpperCase() + w.slice(1);
        })
        .join(" ");
      if (titled === cleaned) return [cleaned];
      return cleaned === cleaned.toLowerCase() ? [titled, cleaned] : [cleaned, titled];
    }

    function syncAllFontCssVars() {
      const root = document.documentElement.style;
      const slots = {
        headline: ["--font-display", "Georgia, serif"],
        serif: ["--font-serif", "Georgia, serif"],
        sans: ["--font-sans", "-apple-system, BlinkMacSystemFont, sans-serif"],
        mono: ["--font-mono", "ui-monospace, monospace"],
      };
      for (const [slot, [cssVar, fallback]] of Object.entries(slots)) {
        const fam = fontOverrides[slot];
        if (fam) {
          const safe = fam.replace(/["\\]/g, "");
          root.setProperty(cssVar, `"${safe}", ${fallback}`);
        } else {
          root.removeProperty(cssVar);
        }
      }
    }

    function ensureGoogleFontLink(slotKey, href) {
      const linkId = `wsDynamicFontLink_${slotKey}`;
      let link = document.getElementById(linkId);
      if (!link) {
        link = document.createElement("link");
        link.id = linkId;
        link.rel = "stylesheet";
        document.head.appendChild(link);
      }
      if (link.href === href) return Promise.resolve();
      return new Promise((resolve) => {
        link.onload = resolve;
        link.onerror = resolve;
        link.href = href;
      });
    }

    async function loadAndApplyGoogleFont(rawFamily, scope = "headline", { persist = true } = {}) {
      const candidates = buildFontNameCandidates(rawFamily);
      if (candidates.length === 0) {
        if (scope === "all") {
          resetGoogleFont();
        } else {
          delete fontOverrides[scope];
          syncAllFontCssVars();
          if (persist) {
            try {
              if (Object.keys(fontOverrides).length === 0) localStorage.removeItem(FONT_STORAGE_KEY);
              else localStorage.setItem(FONT_STORAGE_KEY, JSON.stringify({ overrides: fontOverrides, lastScope: scope }));
            } catch {}
          }
          setFontModalStatus(`Reset ${scope} to default`);
        }
        return true;
      }
      setFontModalStatus("Loading…");
      let matchedFamily = null;
      let matchedHref = null;
      for (const cand of candidates) {
        const encoded = encodeURIComponent(cand).replace(/%20/g, "+");
        const urls = [
          `https://fonts.googleapis.com/css2?family=${encoded}:wght@400;500;600;700;800&display=swap`,
          `https://fonts.googleapis.com/css2?family=${encoded}:wght@400;500;600;700&display=swap`,
          `https://fonts.googleapis.com/css2?family=${encoded}:wght@400;700&display=swap`,
          `https://fonts.googleapis.com/css2?family=${encoded}&display=swap`,
        ];
        for (const href of urls) {
          try {
            const res = await fetch(href, { mode: "cors" });
            if (res.ok) {
              matchedFamily = cand;
              matchedHref = href;
              break;
            }
          } catch {
            // Try next fallback URL
          }
        }
        if (matchedHref) break;
      }

      if (!matchedHref || !matchedFamily) {
        setFontModalStatus(`Not found on Google Fonts: ${candidates[0]}`, true);
        return false;
      }

      await ensureGoogleFontLink(scope === "all" ? "all" : scope, matchedHref);

      if (scope === "all") {
        fontOverrides.headline = matchedFamily;
        fontOverrides.serif = matchedFamily;
        fontOverrides.sans = matchedFamily;
      } else {
        fontOverrides[scope] = matchedFamily;
      }
      syncAllFontCssVars();

      if (document.fonts && typeof document.fonts.load === "function") {
        try {
          await document.fonts.load(`700 24px "${matchedFamily}"`);
        } catch {
          // Ignore font load race
        }
      }
      if (persist) {
        try {
          localStorage.setItem(
            FONT_STORAGE_KEY,
            JSON.stringify({ overrides: fontOverrides, lastScope: scope })
          );
        } catch {
          // Ignore storage quota errors
        }
      }
      if (el.fontModalInput) el.fontModalInput.value = matchedFamily;
      setFontModalStatus(`Applied: ${matchedFamily} (${scope})`);
      return true;
    }

    function resetGoogleFont() {
      for (const key of Object.keys(fontOverrides)) delete fontOverrides[key];
      syncAllFontCssVars();
      for (const link of document.querySelectorAll('link[id^="wsDynamicFontLink"]')) {
        link.remove();
      }
      try {
        localStorage.removeItem(FONT_STORAGE_KEY);
      } catch {
        // Ignore
      }
      if (el.fontModalInput) el.fontModalInput.value = "";
      setFontModalStatus("Default: Fraunces + Bodoni Moda + IBM Plex Sans");
    }

    function openFontModal() {
      if (!el.fontModal) return;
      fontModalOpen = true;
      el.fontModal.hidden = false;
      syncFontScopeButtons();
      if (el.fontModalInput) {
        el.fontModalInput.value = fontOverrides[fontScope] || "";
        el.fontModalInput.focus();
        el.fontModalInput.select();
      }
    }

    function closeFontModal() {
      if (!el.fontModal) return;
      fontModalOpen = false;
      el.fontModal.hidden = true;
    }

    // Restore persisted font override(s) if present
    try {
      const savedFont = JSON.parse(localStorage.getItem(FONT_STORAGE_KEY) || "null");
      if (savedFont && savedFont.overrides && typeof savedFont.overrides === "object") {
        if (["headline", "serif", "sans", "mono", "all"].includes(savedFont.lastScope)) {
          fontScope = savedFont.lastScope;
        }
        syncFontScopeButtons();
        for (const [slot, fam] of Object.entries(savedFont.overrides)) {
          if (["headline", "serif", "sans", "mono"].includes(slot) && fam) {
            loadAndApplyGoogleFont(fam, slot, { persist: false });
          }
        }
      } else if (savedFont && savedFont.family) {
        fontScope = ["headline", "serif", "sans", "mono", "all"].includes(savedFont.scope)
          ? savedFont.scope
          : "headline";
        syncFontScopeButtons();
        loadAndApplyGoogleFont(savedFont.family, fontScope, { persist: false });
      }
    } catch {
      // Ignore malformed storage
    }

    if (el.fontModal) {
      el.fontModal.addEventListener("click", (ev) => {
        if (ev.target === el.fontModal) closeFontModal();
      });
    }
    if (el.fontScopeGroup) {
      el.fontScopeGroup.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".font-scope-btn");
        if (!btn) return;
        fontScope = btn.dataset.scope || "headline";
        syncFontScopeButtons();
        if (el.fontModalInput) {
          el.fontModalInput.value = fontOverrides[fontScope] || "";
          el.fontModalInput.focus();
          el.fontModalInput.select();
        }
      });
    }
    if (el.fontModalForm) {
      el.fontModalForm.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const ok = await loadAndApplyGoogleFont(el.fontModalInput ? el.fontModalInput.value : "", fontScope);
        if (ok) closeFontModal();
      });
    }
    if (el.fontModalReset) {
      el.fontModalReset.addEventListener("click", () => {
        resetGoogleFont();
      });
    }

    // Capture Cmd+R / Ctrl+R before browser reload
    window.addEventListener(
      "keydown",
      (ev) => {
        if ((ev.metaKey || ev.ctrlKey) && !ev.shiftKey && !ev.altKey && ev.key.toLowerCase() === "r") {
          ev.preventDefault();
          ev.stopPropagation();
          if (fontModalOpen) {
            closeFontModal();
          } else {
            openFontModal();
          }
        }
      },
      { capture: true }
    );

    // Global keyboard shortcuts
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && fontModalOpen) {
        closeFontModal();
        return;
      }
      if (ev.key === "Escape" && state.settingsOpen) {
        closeSettingsPopover();
        return;
      }

      const tag = document.activeElement ? document.activeElement.tagName : "";
      const inEditable =
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        (document.activeElement && document.activeElement.isContentEditable);

      if (ev.key === "/" && !inEditable && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        ev.preventDefault();
        el.regexInput.focus();
        el.regexInput.select();
        return;
      }

      if (inEditable) return;

      if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        if (state.items.length === 0) return;
        ev.preventDefault();
        const curIdx = state.items.findIndex(
          (it) => state.activeId !== null && String(it.id) === String(state.activeId)
        );
        const delta = ev.key === "ArrowDown" ? 1 : -1;
        const nextIdx =
          curIdx === -1
            ? 0
            : Math.max(0, Math.min(state.items.length - 1, curIdx + delta));
        const nextItem = state.items[nextIdx];
        if (nextItem) {
          selectForInspector(nextItem);
          const rowEl = el.specimenList.querySelector(
            `.specimen-row[data-id="${CSS.escape(String(nextItem.id))}"]`
          );
          if (rowEl) {
            rowEl.scrollIntoView({ block: "nearest" });
          }
        }
      }
    });

    // Infinite scroll sentinel observer
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (entry.isIntersecting) {
              loadMore();
            }
          }
        },
        { rootMargin: "320px 0px" }
      );
      observer.observe(el.scrollSentinel);
    }
  }

  // -------------------------------------------------------------------------
  // Startup
  // -------------------------------------------------------------------------
  async function init() {
    syncSettingsIndicator();
    renderVibePills();
    syncSteeringControls();
    renderSensesAndDomains();
    renderAngles();
    syncFilterControls();
    renderBreadcrumbs();
    renderShortlist();
    bindEvents();

    renderLoadingSkeletons();
    el.matchCount.textContent = "loading…";
    el.streamStatus.textContent = "Loading…";

    try {
      const stats = await workerClient.call("init");
      state.stats = stats;
      state.workerReady = true;
      if (stats && typeof stats.count === "number") {
        el.brandReset.title = `a big bag of letters, shaken! shaken! · ${formatNumber(stats.count)} entries`;
      }
      await randomizeExploration();
      if (state.seeds.length === 0) {
        state.seeds = defaultSeeds();
        state.trail = defaultTrail();
        renderVibePills();
        renderBreadcrumbs();
        runFreshSearch({ autoInspectFirst: true });
      }
    } catch (err) {
      state.isSearching = false;
      el.loadProgress.hidden = true;
      renderStreamFull();
      el.emptyTitle.textContent = "Load failed";
      el.emptyBody.textContent = err && err.message ? err.message : "Could not load data.";
    }
  }

  init();
}
