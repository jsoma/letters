(() => {
  "use strict";

  const PAGE_SIZE = 50;
  const SHORTLIST_STORAGE_KEY = "lexicon_shortlist_v1";
  const SVG_NS = "http://www.w3.org/2000/svg";

  // ---------------------------------------------------------------------------
  // Initial Showcase Seed & Application State
  // ---------------------------------------------------------------------------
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
    seeds: defaultSeeds(),
    trail: defaultTrail(),

    // Zero-LLM lateral steering controls
    steerToward: "",
    steerAway: "",
    compass: "tactile",
    selectedDomains: new Set(),
    suggestedDomains: [],
    focusSenses: null,

    // Explicit click-only LLM spark angles
    angles: [],
    anglesProvider: "",
    activeAngles: new Map(),
    anglesOpen: false,
    anglesLoadedKey: "",
    anglesLoading: false,

    regexRaw: "",
    regexError: null,
    obscurity: 0.55,
    lateral: 0.65,
    posFilters: new Set(["noun"]),
    blend: "centroid",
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
  };

  // Caches & Async Controllers
  const wordCache = new Map();
  const availabilityCache = new Map();
  const availabilityInFlight = new Set();
  const availabilityRetryAt = new Map();
  const excludeIdsByWord = new Map();
  const AVAILABILITY_RETRY_MS = 15000;

  let searchSeq = 0;
  let inspectSeq = 0;
  let anglesSeq = 0;
  let searchAbort = null;
  let inspectAbort = null;
  let hoverInspectTimer = null;
  let steerDebounceTimer = null;
  let regexDebounceTimer = null;
  let sliderDebounceTimer = null;
  let copyFeedbackTimer = null;

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const el = {
    brandReset: document.getElementById("brandReset"),
    vibeBar: document.getElementById("vibeBar"),
    vibePills: document.getElementById("vibePills"),
    vibeInput: document.getElementById("vibeInput"),
    expandAnglesBtn: document.getElementById("expandAnglesBtn"),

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
  };

  // ---------------------------------------------------------------------------
  // Utilities & Safe SVG Creation
  // ---------------------------------------------------------------------------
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

  function normalizeAngleItem(raw) {
    if (raw && typeof raw === "object") {
      const rawLabel = typeof raw.label === "string" ? raw.label.trim() : "";
      const rawQuery = typeof raw.query === "string" ? raw.query.trim() : "";
      const label = rawLabel || rawQuery;
      const query = rawQuery || rawLabel;
      if (!label) return null;
      return { label, query };
    }
    const text = String(raw || "").trim();
    if (!text) return null;
    return { label: text, query: text };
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
      if (zipf < 3.0) return 3;
      if (zipf < 4.5) return 2;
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

  // ---------------------------------------------------------------------------
  // LocalStorage Shortlist Persistence
  // ---------------------------------------------------------------------------
  function loadShortlist() {
    try {
      const raw = localStorage.getItem(SHORTLIST_STORAGE_KEY);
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

  // ---------------------------------------------------------------------------
  // API Helpers
  // ---------------------------------------------------------------------------
  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        if (errBody && typeof errBody.detail === "string") {
          detail = errBody.detail;
        }
      } catch {
        // Fallback to HTTP status
      }
      throw new Error(detail);
    }
    return resp.json();
  }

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
      exclude_ids: state.excludeIds.slice(),
      offset,
      limit,
    };
  }

  // ---------------------------------------------------------------------------
  // Rendering: Vibe Bar & Angles
  // ---------------------------------------------------------------------------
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
          ? "Focused pivot (click to convert to pinned anchor)"
          : seed.mode === "pin"
            ? "Pinned anchor (click to set as focused pivot)"
            : "Repelled vibe (click to convert to pinned anchor)";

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
    // 1. Zero-LLM Sense Selector (when focused/primary seed has multiple senses)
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

    // Keep any explicitly selected domains visible first so active filters are always inspectable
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
      status.textContent = "Expanding LLM spark angles…";
      el.anglesChips.appendChild(status);
      el.refreshAnglesBtn.hidden = true;
      return;
    }

    if (state.angles.length === 0) {
      const status = document.createElement("span");
      status.className = "angles-status";
      status.textContent =
        state.seeds.length === 0
          ? "Add a vibe word above to generate LLM spark angles."
          : "No LLM spark angles returned for current seeds.";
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

  // ---------------------------------------------------------------------------
  // Rendering: Filters & Breadcrumbs
  // ---------------------------------------------------------------------------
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
        el.matchCount.textContent = "searching…";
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
      ph.textContent =
        state.seeds.length > 0 ? "active exploration" : "browsing full lexicon";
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

  // ---------------------------------------------------------------------------
  // Rendering: Specimen Stream Rows
  // ---------------------------------------------------------------------------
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

    // Row click selects in Inspector without changing scroll position
    row.addEventListener("click", () => {
      clearTimeout(hoverInspectTimer);
      selectForInspector(item);
    });

    // Gentle hover-intent preview in Inspector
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
        el.emptyTitle.textContent = "Invalid regular expression";
        el.emptyBody.textContent = state.regexError;
      } else {
        el.emptyTitle.textContent = "No matching specimens";
        el.emptyBody.textContent =
          "Try widening your regex pattern, adjusting obscurity, or clearing a filter.";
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
      el.streamStatus.textContent = "Searching lexicon…";
      return;
    }
    if (state.isLoadingMore) {
      el.streamStatus.textContent = `Showing ${formatNumber(state.items.length)} of ${formatNumber(state.totalMatching)} matching · loading more…`;
      return;
    }
    if (state.items.length === 0) {
      el.streamStatus.textContent = "";
      return;
    }
    if (state.hasMore) {
      el.streamStatus.textContent = `Showing ${formatNumber(state.items.length)} of ${formatNumber(state.totalMatching)} matching · scroll for more`;
    } else {
      el.streamStatus.textContent = `End of matching lexicon · ${formatNumber(state.items.length)} shown`;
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

  // ---------------------------------------------------------------------------
  // Rendering: Inspector Card
  // ---------------------------------------------------------------------------
  function renderInspector(detail) {
    if (!detail || !detail.word) {
      el.inspectorEmpty.hidden = false;
      el.inspectorContent.hidden = true;
      return;
    }

    el.inspectorEmpty.hidden = true;
    el.inspectorContent.hidden = false;

    el.inspectorWord.textContent = detail.word;

    // Metadata line: noun · rare · zipf 2.4 · 3 syl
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

    // Numbered definitions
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

    // Wiktionary Neighbors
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

  // ---------------------------------------------------------------------------
  // Rendering: Shortlist Card & Availability Badges
  // ---------------------------------------------------------------------------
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
      const data = await apiJson("/api/availability", {
        method: "POST",
        body: JSON.stringify({ words: unique }),
      });
      const results = (data && data.results) || {};
      const lowerMap = new Map();
      for (const [k, v] of Object.entries(results)) {
        lowerMap.set(k.toLowerCase(), v);
      }

      const retryAt = Date.now() + AVAILABILITY_RETRY_MS;
      for (const w of unique) {
        const k = w.toLowerCase();
        const entry = results[w] || lowerMap.get(k) || {};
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

  // ---------------------------------------------------------------------------
  // Core Actions: Search, Infinite Scroll, Inspect, Expand Angles
  // ---------------------------------------------------------------------------
  async function runFreshSearch({ autoInspectFirst = true } = {}) {
    if (searchAbort) searchAbort.abort();
    searchAbort = new AbortController();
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
      const data = await apiJson("/api/search", {
        method: "POST",
        body: JSON.stringify(buildSearchPayload(0, PAGE_SIZE)),
        signal: searchAbort.signal,
      });

      if (seq !== searchSeq) return;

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
          // Inspect the top candidate on fresh query unless we just pivoted to a specific inspected word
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
      if (err && err.name === "AbortError") return;
      if (seq !== searchSeq) return;

      state.isSearching = false;
      state.items = [];
      state.totalMatching = 0;
      state.hasMore = false;
      renderMatchMeta();
      renderStreamFull();
      el.emptyTitle.textContent = "Could not load lexicon";
      el.emptyBody.textContent =
        err && err.message ? err.message : "Check that the Lexicon API server is running.";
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
      const data = await apiJson("/api/search", {
        method: "POST",
        body: JSON.stringify(buildSearchPayload(state.items.length, PAGE_SIZE)),
        signal: searchAbort ? searchAbort.signal : undefined,
      });

      if (seq !== searchSeq) return;

      const incoming = Array.isArray(data.items) ? data.items : [];
      const seenIds = new Set(state.items.map((it) => String(it.id)));
      const uniqueNew = incoming.filter((it) => !seenIds.has(String(it.id)));

      state.items.push(...uniqueNew);
      state.totalMatching = Number(data.total_matching ?? state.totalMatching);
      state.hasMore = Boolean(data.has_more) && incoming.length > 0;
      state.isLoadingMore = false;

      appendStreamItems(uniqueNew);
    } catch (err) {
      if (err && err.name === "AbortError") return;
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
    const lookupKey = id !== null && id !== undefined ? String(id) : word;
    if (!lookupKey) return;

    state.activeId = id;
    state.activeWord = word;
    syncActiveRowHighlight();

    // Instant cache hit
    const cached =
      (id !== null && wordCache.get(`id:${id}`)) ||
      (word && wordCache.get(`w:${word.toLowerCase()}`));

    if (cached) {
      state.inspected = cached;
      renderInspector(cached);
      return;
    }

    // Optimistic preview from row data while full details load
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

    if (inspectAbort) inspectAbort.abort();
    inspectAbort = new AbortController();
    const seq = ++inspectSeq;

    try {
      const detail = await apiJson(`/api/word/${encodeURIComponent(lookupKey)}`, {
        signal: inspectAbort.signal,
      });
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
    } catch (err) {
      if (err && err.name === "AbortError") return;
      // Keep optimistic preview if backend lookup misses (e.g. free-text seed word)
    }
  }

  async function fetchAngles({ force = false } = {}) {
    const sig = seedsSignature(state.seeds);
    if (!force && state.anglesLoadedKey === sig && state.angles.length > 0) {
      renderAngles();
      return;
    }

    if (state.seeds.length === 0) {
      state.angles = [];
      state.anglesLoadedKey = sig;
      renderAngles();
      return;
    }

    const seq = ++anglesSeq;
    state.anglesLoading = true;
    renderAngles();

    try {
      const data = await apiJson("/api/expand-angles", {
        method: "POST",
        body: JSON.stringify({
          seeds: cloneSeeds(state.seeds),
          count: 8,
          refresh: Boolean(force),
        }),
      });
      if (seq !== anglesSeq || !state.anglesOpen || seedsSignature(state.seeds) !== sig) return;

      const rawAngles = Array.isArray(data.angles) ? data.angles : [];
      const normalized = [];
      const seenLabels = new Set();
      for (const item of rawAngles) {
        const parsed = normalizeAngleItem(item);
        if (!parsed) continue;
        const key = parsed.label.toLowerCase();
        if (seenLabels.has(key)) continue;
        seenLabels.add(key);
        normalized.push(parsed);
      }

      state.angles = normalized;
      state.anglesProvider = data.provider || "";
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
    } catch {
      if (seq !== anglesSeq) return;
      state.anglesLoading = false;
      renderAngles();
    }
  }

  // ---------------------------------------------------------------------------
  // Seed, Trail, Pivot & Shortlist Mutations
  // ---------------------------------------------------------------------------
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
    state.anglesLoadedKey = "";
    state.anglesLoading = false;
    state.anglesOpen = false;
  }

  function onSeedsChanged() {
    // Clear any active LLM angle chips cleanly without auto-calling the LLM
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

    // Remove existing duplicate seed if present
    state.seeds = state.seeds.filter((s) => s.text.toLowerCase() !== lw);

    if (mode !== "repel") {
      unexcludeWord(text);
    }

    if (mode === "focus") {
      // Keep existing pins/repels; demote prior focus to pin if adding via Vibe Bar
      state.seeds = state.seeds.map((s) =>
        s.mode === "focus" ? { text: s.text, mode: "pin" } : s
      );
      state.seeds.push({ text, mode: "focus" });
      appendTrailStep(text);
    } else {
      // Insert pins before focus so focus stays visually distinct, or append repels at end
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
      // Remove if already present in another mode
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

    // Immediately remove from current list for snappy feedback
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

    // Keep pins and repels, replace existing focus with new word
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

    // Inspect the pivoted word and scroll stream back to top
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
    state.lateral = 0.65;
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
    state.lateral = 0.65;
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
      el.copyListBtn.textContent = "Copied!";
      el.copyListBtn.classList.add("is-copied");
      copyFeedbackTimer = setTimeout(() => {
        el.copyListBtn.textContent = "Copy list";
        el.copyListBtn.classList.remove("is-copied");
      }, 1800);
    }
  }

  // ---------------------------------------------------------------------------
  // Event Binding & Keyboard Navigation
  // ---------------------------------------------------------------------------
  function bindEvents() {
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

    // Explicit click-only LLM Angles toggle (ZERO automatic LLM calls)
    el.expandAnglesBtn.addEventListener("click", () => {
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

    // Zero-LLM Compass preset pills (toggleable)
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
      state.compass = "tactile";
      state.selectedDomains.clear();
      state.suggestedDomains = [];
      state.focusSenses = null;
      clearLlmAnglesState();
      state.regexRaw = "";
      state.regexError = null;
      state.obscurity = 0.55;
      state.lateral = 0.65;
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

    // Global keyboard shortcuts
    document.addEventListener("keydown", (ev) => {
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

  // ---------------------------------------------------------------------------
  // Startup
  // ---------------------------------------------------------------------------
  async function loadStats() {
    try {
      const stats = await apiJson("/api/stats");
      state.stats = stats;
      if (stats && typeof stats.count === "number") {
        el.brandReset.title = `Lexicon — ${formatNumber(stats.count)} entries across ${formatNumber(stats.domains_count || 0)} domains`;
      }
    } catch {
      // Non-fatal
    }
  }

  function init() {
    renderVibePills();
    syncSteeringControls();
    renderSensesAndDomains();
    renderAngles();
    syncFilterControls();
    renderBreadcrumbs();
    renderShortlist();
    bindEvents();

    loadStats();
    runFreshSearch({ autoInspectFirst: true });
  }

  init();
})();
