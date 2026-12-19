/**
 * Pure static Lexicon Web Worker & Search Engine.
 *
 * - Runs completely client-side (zero backend) over static binary assets + ONNX Runtime Web WASM.
 * - Exportable as an ES module for Node unit tests while auto-binding `self.onmessage` in a Web Worker.
 */

import { WordPieceTokenizer } from "./wordpiece.js";

const CACHE_NAME = "wordsearch-static-v1";
const ALPHA_RE = /[^a-z]+/g;
const JS_REGEX_RE = /^\/(.*)\/([gimsuydv]*)$/s;
const DOMAIN_NORM_RE = /[-_\s]+/g;
const DEFAULT_REGEX_BUDGET_MS = 300;
const LOG1P_20 = Math.log1p(20.0);

const POS_ALIASES = {
  noun: ["noun", "n"],
  verb: ["verb", "v"],
  adj: ["adj", "adjective", "a"],
  adjective: ["adj", "adjective", "a"],
  adv: ["adv", "adverb"],
  adverb: ["adv", "adverb"],
  other: ["other", "intj", "prep", "conj", "pron", "det", "num", "name", "proper noun"],
};

// ---------------------------------------------------------------------------
// Small Vector & Text Utilities
// ---------------------------------------------------------------------------

function clamp(val, lo, hi) {
  return val < lo ? lo : val > hi ? hi : val;
}

export function l2NormalizeVec(vec) {
  const out = new Float32Array(vec.length);
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm > 1e-12) {
    const inv = 1.0 / norm;
    for (let i = 0; i < vec.length; i++) {
      out[i] = vec[i] * inv;
    }
  } else {
    for (let i = 0; i < vec.length; i++) {
      out[i] = vec[i];
    }
  }
  return out;
}

export function stripJsRegex(raw) {
  const text = String(raw || "").trim();
  if (!text) return "";
  const match = JS_REGEX_RE.exec(text);
  if (match) return match[1];
  return text;
}

export function cleanCategoryLabel(cat) {
  let label = String(cat || "").trim();
  if (label.toLowerCase().startsWith("en:")) {
    label = label.slice(3).trim();
  }
  return label;
}

export function normDomainKey(cat) {
  return cleanCategoryLabel(cat).toLowerCase().replace(DOMAIN_NORM_RE, " ").trim();
}

export function stemKey(wordLower) {
  if (!wordLower) return "";
  const spaceIdx = wordLower.indexOf(" ");
  const first = spaceIdx === -1 ? wordLower : wordLower.slice(0, spaceIdx);
  const alpha = first.replace(ALPHA_RE, "");
  if (alpha.length >= 5) return alpha.slice(0, 5);
  return alpha || first;
}

export function rarityFromZipf(zipf) {
  if (zipf >= 4.0) return [1, "common"];
  if (zipf >= 2.5) return [2, "uncommon"];
  return [3, "rare"];
}

export function normalizeSeeds(seeds) {
  const out = [];
  if (!Array.isArray(seeds)) return out;
  for (const item of seeds) {
    if (typeof item === "string") {
      let text = item.trim();
      let mode = "pin";
      if (text.startsWith("-") && text.length > 1) {
        text = text.slice(1).trim();
        mode = "repel";
      }
      if (text) {
        out.push({ text, mode, sense_idx: null });
      }
    } else if (item && typeof item === "object") {
      const text = String(item.text || "").trim();
      let mode = String(item.mode || "pin").trim().toLowerCase();
      if (mode !== "pin" && mode !== "focus" && mode !== "repel") {
        mode = "pin";
      }
      let senseIdx = null;
      const rawSense = item.sense_idx;
      if (rawSense !== null && rawSense !== undefined && rawSense !== "") {
        const parsed = Number(rawSense);
        if (Number.isFinite(parsed)) {
          senseIdx = Math.max(0, Math.trunc(parsed));
        }
      }
      if (text) {
        out.push({ text, mode, sense_idx: senseIdx });
      }
    }
  }
  return out;
}

function roundTo(val, decimals) {
  const factor = 10 ** decimals;
  return Math.round(val * factor) / factor;
}

function ensureAlignedBytes(input) {
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    const view = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    if (view.byteOffset % 4 === 0) return view;
    return view.slice();
  }
  throw new Error("Expected ArrayBuffer or TypedArray");
}

// ---------------------------------------------------------------------------
// Binary Asset Parsers & Gzip Decompression
// ---------------------------------------------------------------------------

/**
 * Decompress gzip bytes if the 0x1f 0x8b magic header is present; otherwise return raw bytes.
 */
export async function maybeDecompressGzip(bufferOrView) {
  const bytes =
    bufferOrView instanceof Uint8Array
      ? bufferOrView
      : bufferOrView instanceof ArrayBuffer
        ? new Uint8Array(bufferOrView)
        : new Uint8Array(bufferOrView.buffer, bufferOrView.byteOffset, bufferOrView.byteLength);

  if (bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("gzip");
      const stream = new Blob([bytes]).stream().pipeThrough(ds);
      const ab = await new Response(stream).arrayBuffer();
      return new Uint8Array(ab);
    }
    throw new Error("DecompressionStream('gzip') is not available in this runtime");
  }
  return bytes;
}

/**
 * Parse `gloss_vecs.int8.bin`:
 *  - 16B header LE: "LXV1" (4B), uint32 count, uint32 dim, uint32 flags
 *  - float32[count] per-row scale
 *  - int8[count * dim] quantized vectors (v_float = q_int8 * (scale / 127.0))
 */
export function parseGlossVecsBin(bufferOrView) {
  const bytes = ensureAlignedBytes(bufferOrView);
  if (bytes.byteLength < 16) {
    throw new Error("gloss_vecs.int8.bin truncated (< 16 bytes)");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== "LXV1") {
    throw new Error(`Invalid gloss_vecs magic "${magic}", expected "LXV1"`);
  }
  const count = view.getUint32(4, true);
  const dim = view.getUint32(8, true);
  const flags = view.getUint32(12, true);

  const scalesOffset = 16;
  const dataOffset = scalesOffset + count * 4;
  const expectedBytes = dataOffset + count * dim;
  if (bytes.byteLength < expectedBytes) {
    throw new Error(
      `gloss_vecs.int8.bin truncated: got ${bytes.byteLength} bytes, expected >= ${expectedBytes}`
    );
  }

  const scales = new Float32Array(bytes.buffer, bytes.byteOffset + scalesOffset, count);
  const scaleDiv127 = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    scaleDiv127[i] = scales[i] / 127.0;
  }
  const data = new Int8Array(bytes.buffer, bytes.byteOffset + dataOffset, count * dim);
  return { count, dim, flags, scales, scaleDiv127, data };
}

/**
 * Parse `domains.bin` (after gunzip):
 *  - uint32 meta_len (4B LE)
 *  - UTF-8 JSON {names, counts, dim, member_offsets, member_ids_len}
 *  - zero-padded to 4-byte boundary: offset = (4 + meta_len + 3) & ~3
 *  - uint32[member_ids_len] member_ids
 *  - float32[D * dim] L2-normalized centroids
 */
export function parseDomainsBin(bufferOrView) {
  const bytes = ensureAlignedBytes(bufferOrView);
  if (bytes.byteLength < 4) {
    throw new Error("domains.bin truncated (< 4 bytes)");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const metaLen = view.getUint32(0, true);
  const alignedOffset = (4 + metaLen + 3) & ~3;
  if (bytes.byteLength < alignedOffset) {
    throw new Error("domains.bin metadata truncated");
  }

  const metaJson = new TextDecoder("utf-8").decode(bytes.subarray(4, 4 + metaLen));
  const meta = JSON.parse(metaJson);

  const names = Array.isArray(meta.names) ? meta.names : [];
  const counts = Array.isArray(meta.counts) ? meta.counts : [];
  const dim = Number(meta.dim || 0);
  const memberOffsets = Array.isArray(meta.member_offsets) ? meta.member_offsets : [];
  const memberIdsLen = Number(meta.member_ids_len || 0);
  const numDomains = names.length;

  const membersByteLen = memberIdsLen * 4;
  const centroidsOffset = alignedOffset + membersByteLen;
  const centroidsByteLen = numDomains * dim * 4;
  if (bytes.byteLength < centroidsOffset + centroidsByteLen) {
    throw new Error("domains.bin payload truncated");
  }

  const memberIds = new Uint32Array(
    bytes.buffer,
    bytes.byteOffset + alignedOffset,
    memberIdsLen
  );
  const centroids = new Float32Array(
    bytes.buffer,
    bytes.byteOffset + centroidsOffset,
    numDomains * dim
  );

  return {
    names,
    counts: Int32Array.from(counts),
    dim,
    memberOffsets: Uint32Array.from(memberOffsets),
    memberIds,
    centroids,
  };
}

/**
 * Parse `bidir_graph.bin` (after gunzip):
 *  - 16B header LE: "LXG1" (4B), uint32 N, uint32 nnz, uint32 flags
 *  - uint32[N+1] indptr
 *  - uint32[nnz] indices
 *  - float32[nnz] smoothed weights
 */
export function parseBidirGraphBin(bufferOrView) {
  const bytes = ensureAlignedBytes(bufferOrView);
  if (bytes.byteLength < 16) {
    throw new Error("bidir_graph.bin truncated (< 16 bytes)");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== "LXG1") {
    throw new Error(`Invalid bidir_graph magic "${magic}", expected "LXG1"`);
  }
  const n = view.getUint32(4, true);
  const nnz = view.getUint32(8, true);
  const flags = view.getUint32(12, true);

  const indptrOffset = 16;
  const indicesOffset = indptrOffset + (n + 1) * 4;
  const weightsOffset = indicesOffset + nnz * 4;
  const expectedBytes = weightsOffset + nnz * 4;
  if (bytes.byteLength < expectedBytes) {
    throw new Error(
      `bidir_graph.bin truncated: got ${bytes.byteLength} bytes, expected >= ${expectedBytes}`
    );
  }

  const indptr = new Uint32Array(bytes.buffer, bytes.byteOffset + indptrOffset, n + 1);
  const indices = new Uint32Array(bytes.buffer, bytes.byteOffset + indicesOffset, nnz);
  const weights = new Float32Array(bytes.buffer, bytes.byteOffset + weightsOffset, nnz);
  return { n, nnz, flags, indptr, indices, weights };
}

// ---------------------------------------------------------------------------
// Fast Top-K Min-Heap Selector (O(N log K) with O(K) allocation)
// ---------------------------------------------------------------------------

/**
 * Select the top `k` positions (indices into `scores`) ordered by descending score,
 * breaking ties by ascending `tieBreakIds[pos]` (or ascending `pos` if omitted).
 */
function selectTopK(scores, count, k, tieBreakIds = null) {
  const m = Math.min(count, scores.length);
  if (m === 0 || k <= 0) return [];
  const cap = Math.min(k, m);

  // Min-heap storing the WORST item among the current top-cap at index 0.
  // "Worse" means lower score, or equal score with LARGER tieBreakId.
  const heapPos = new Int32Array(cap);
  const heapScore = new Float64Array(cap);
  const heapTie = new Int32Array(cap);
  let size = 0;

  const isBetter = (sA, tA, sB, tB) => sA > sB || (sA === sB && tA < tB);

  for (let i = 0; i < m; i++) {
    const sc = scores[i];
    if (!Number.isFinite(sc) && sc === -Infinity) continue;
    const tb = tieBreakIds ? tieBreakIds[i] : i;

    if (size < cap) {
      let idx = size++;
      heapPos[idx] = i;
      heapScore[idx] = sc;
      heapTie[idx] = tb;
      // Sift up: keep worst (smallest score / largest tie) at root 0
      while (idx > 0) {
        const parent = (idx - 1) >> 1;
        if (isBetter(heapScore[parent], heapTie[parent], heapScore[idx], heapTie[idx])) {
          const tp = heapPos[parent];
          const ts = heapScore[parent];
          const tt = heapTie[parent];
          heapPos[parent] = heapPos[idx];
          heapScore[parent] = heapScore[idx];
          heapTie[parent] = heapTie[idx];
          heapPos[idx] = tp;
          heapScore[idx] = ts;
          heapTie[idx] = tt;
          idx = parent;
        } else {
          break;
        }
      }
    } else if (isBetter(sc, tb, heapScore[0], heapTie[0])) {
      heapPos[0] = i;
      heapScore[0] = sc;
      heapTie[0] = tb;
      // Sift down
      let idx = 0;
      while (true) {
        const left = (idx << 1) + 1;
        if (left >= cap) break;
        const right = left + 1;
        let worst = left;
        if (
          right < cap &&
          isBetter(heapScore[left], heapTie[left], heapScore[right], heapTie[right])
        ) {
          worst = right;
        }
        if (isBetter(heapScore[idx], heapTie[idx], heapScore[worst], heapTie[worst])) {
          const tp = heapPos[idx];
          const ts = heapScore[idx];
          const tt = heapTie[idx];
          heapPos[idx] = heapPos[worst];
          heapScore[idx] = heapScore[worst];
          heapTie[idx] = heapTie[worst];
          heapPos[worst] = tp;
          heapScore[worst] = ts;
          heapTie[worst] = tt;
          idx = worst;
        } else {
          break;
        }
      }
    }
  }

  const out = new Array(size);
  for (let i = 0; i < size; i++) {
    out[i] = heapPos[i];
  }
  out.sort((a, b) => {
    const diff = scores[b] - scores[a];
    if (diff !== 0) return diff;
    const tA = tieBreakIds ? tieBreakIds[a] : a;
    const tB = tieBreakIds ? tieBreakIds[b] : b;
    return tA - tB;
  });
  return out;
}

// ---------------------------------------------------------------------------
// Fast Unrolled Int8 Dot-Product Kernels
// ---------------------------------------------------------------------------

/**
 * Compute dot product of quantized int8 row `rowIdx` with float32 query `q`.
 */
export function dotInt8Row(int8Data, scaleDiv127, dim, rowIdx, q) {
  const base = rowIdx * dim;
  let acc0 = 0.0;
  let acc1 = 0.0;
  let acc2 = 0.0;
  let acc3 = 0.0;
  let j = 0;
  const limit = dim - 7;
  for (; j < limit; j += 8) {
    const b = base + j;
    acc0 += int8Data[b] * q[j] + int8Data[b + 1] * q[j + 1];
    acc1 += int8Data[b + 2] * q[j + 2] + int8Data[b + 3] * q[j + 3];
    acc2 += int8Data[b + 4] * q[j + 4] + int8Data[b + 5] * q[j + 5];
    acc3 += int8Data[b + 6] * q[j + 6] + int8Data[b + 7] * q[j + 7];
  }
  let sum = acc0 + acc1 + acc2 + acc3;
  for (; j < dim; j++) {
    sum += int8Data[base + j] * q[j];
  }
  return sum * scaleDiv127[rowIdx];
}

// ---------------------------------------------------------------------------
// StaticLexiconEngine (Exact Parity with Python engine.py)
// ---------------------------------------------------------------------------

export class StaticLexiconEngine {
  /**
   * @param {object} assets
   * @param {object} assets.lexicon Parsed lexicon.json object
   * @param {object} assets.glossVecs Parsed parseGlossVecsBin() result
   * @param {object} [assets.domains] Parsed parseDomainsBin() result
   * @param {object} [assets.graph] Parsed parseBidirGraphBin() result
   * @param {object} [assets.compass] Parsed compass.json object
   * @param {object} [assets.meta] Parsed meta.json object
   * @param {{ embed: (texts: string[], maxLength?: number) => Promise<Float32Array[]> | Float32Array[] }} [assets.embedder]
   */
  constructor({ lexicon, glossVecs, domains = null, graph = null, compass = null, meta = null, embedder = null }) {
    if (!lexicon || !Array.isArray(lexicon.words)) {
      throw new Error("StaticLexiconEngine requires lexicon.words");
    }
    if (!glossVecs || !glossVecs.data) {
      throw new Error("StaticLexiconEngine requires parsed glossVecs");
    }

    const n = lexicon.words.length;
    if (glossVecs.count !== n) {
      throw new Error(
        `gloss_vecs row count (${glossVecs.count}) does not match lexicon (${n})`
      );
    }

    this.n = n;
    this.dim = glossVecs.dim;
    this.meta = meta && typeof meta === "object" ? { ...meta } : {};
    this.embedder = embedder || null;
    this._embedderReadyPromise = null;
    this._cSynCache = new Map();
    this._randomPool = null;

    // Int8 quantized gloss matrix (stays compact in RAM; zero Float32 matrix expansion)
    this.glossInt8 = glossVecs.data;
    this.glossScaleDiv127 = glossVecs.scaleDiv127;

    // Lexicon columns
    const posNames = Array.isArray(lexicon.pos_names)
      ? lexicon.pos_names
      : ["noun", "adj", "verb", "adv", "phrase"];
    const domainNames = Array.isArray(lexicon.domain_names) ? lexicon.domain_names : null;

    this.ids = new Int32Array(n);
    this.words = lexicon.words;
    this.wordsLower = new Array(n);
    this.pos = new Array(n);
    this.ngrams = new Int32Array(n);
    this.zipf = new Float32Array(n);
    this.syllables = new Int32Array(n);
    this.length = new Int32Array(n);
    this.gloss = new Array(n);
    this.glosses = new Array(n);
    this.domain = new Array(n);
    this.neighbors = new Array(n);

    this.idToIdx = new Map();
    this.wordToId = new Map();
    this._wordLowerToIndices = new Map();
    this._prefix5ToIndices = new Map();
    this._prefix4ToIndices = new Map();

    const posCounts = {};
    const ngramCounts = {};
    const uniqueDomains = new Set();

    const hasExplicitIds = Array.isArray(lexicon.ids) && lexicon.ids.length === n;

    for (let i = 0; i < n; i++) {
      const id = hasExplicitIds ? Number(lexicon.ids[i]) : i;
      const word = String(lexicon.words[i] ?? "");
      const wordL = word.toLowerCase();

      const rawPos = lexicon.pos ? lexicon.pos[i] : 0;
      const posVal =
        typeof rawPos === "number"
          ? String(posNames[rawPos] ?? "noun").toLowerCase()
          : String(rawPos || "noun").toLowerCase();

      const ng = lexicon.ngrams ? Number(lexicon.ngrams[i]) || 1 : 1;
      const z = lexicon.zipf ? Number(lexicon.zipf[i]) : 2.0;
      const syl = lexicon.syllables ? Number(lexicon.syllables[i]) || 1 : 1;

      const rawGlosses = Array.isArray(lexicon.glosses && lexicon.glosses[i])
        ? lexicon.glosses[i]
        : [];
      const primaryGloss = rawGlosses.length > 0 ? String(rawGlosses[0] || "") : "";

      const rawDom = lexicon.domain ? lexicon.domain[i] : "";
      const domVal =
        typeof rawDom === "number" && domainNames
          ? String(domainNames[rawDom] || "")
          : String(rawDom || "");

      this.ids[i] = id;
      this.wordsLower[i] = wordL;
      this.pos[i] = posVal;
      this.ngrams[i] = ng;
      this.zipf[i] = Number.isFinite(z) ? z : 2.0;
      this.syllables[i] = syl;
      this.length[i] = word.length;
      this.gloss[i] = primaryGloss;
      this.glosses[i] = rawGlosses;
      this.domain[i] = domVal;

      this.idToIdx.set(id, i);
      if (!this.wordToId.has(wordL)) {
        this.wordToId.set(wordL, id);
      }

      let wlArr = this._wordLowerToIndices.get(wordL);
      if (!wlArr) {
        wlArr = [];
        this._wordLowerToIndices.set(wordL, wlArr);
      }
      wlArr.push(i);

      if (wordL.length >= 5) {
        const p5 = wordL.slice(0, 5);
        let arr5 = this._prefix5ToIndices.get(p5);
        if (!arr5) {
          arr5 = [];
          this._prefix5ToIndices.set(p5, arr5);
        }
        arr5.push(i);
      }
      if (wordL.length >= 4) {
        const p4 = wordL.slice(0, 4);
        let arr4 = this._prefix4ToIndices.get(p4);
        if (!arr4) {
          arr4 = [];
          this._prefix4ToIndices.set(p4, arr4);
        }
        arr4.push(i);
      }

      posCounts[posVal] = (posCounts[posVal] || 0) + 1;
      ngramCounts[ng] = (ngramCounts[ng] || 0) + 1;
      if (domVal) uniqueDomains.add(domVal.toLowerCase());
    }

    // Resolve direct Wiktionary neighbors to internal row indices
    for (let i = 0; i < n; i++) {
      const rawNb = Array.isArray(lexicon.neighbors && lexicon.neighbors[i])
        ? lexicon.neighbors[i]
        : [];
      const resolved = [];
      for (let j = 0; j < rawNb.length; j++) {
        const item = rawNb[j];
        let targetIdx = undefined;
        if (typeof item === "number") {
          targetIdx = hasExplicitIds ? this.idToIdx.get(item) : item >= 0 && item < n ? item : undefined;
        } else if (typeof item === "string") {
          const wid = this.wordToId.get(item.toLowerCase());
          if (wid !== undefined) targetIdx = this.idToIdx.get(wid);
        }
        if (targetIdx !== undefined && targetIdx !== i) {
          resolved.push(targetIdx);
        }
      }
      this.neighbors[i] = resolved;
    }

    this._posCounts = posCounts;
    this._ngramCounts = ngramCounts;
    this._domainsCount = uniqueDomains.size;

    // Compass axes
    this.compassVecs = new Map();
    this.compassAxes = [];
    if (compass && Array.isArray(compass.axes)) {
      for (const axis of compass.axes) {
        if (!axis || !axis.id || !Array.isArray(axis.vec) || axis.vec.length !== this.dim) {
          continue;
        }
        const cid = String(axis.id).trim().toLowerCase();
        const vec = l2NormalizeVec(Float32Array.from(axis.vec));
        this.compassVecs.set(cid, vec);
        this.compassAxes.push({ id: cid, label: String(axis.label || cid) });
      }
    }

    // Domain centroids & member CSR
    this._domainNames = [];
    this._domainKeys = [];
    this._domainCounts = new Int32Array(0);
    this._domainKeyToIdx = new Map();
    this._domainMemberOffsets = new Uint32Array(0);
    this._domainMemberIdx = new Uint32Array(0);
    this._domainCentroids = new Float32Array(0);
    /** @type {Array<number[]>} */
    this._entryDomainIndices = Array.from({ length: n }, () => []);

    if (domains && Array.isArray(domains.names) && domains.names.length > 0) {
      const dCount = domains.names.length;
      this._domainNames = domains.names;
      this._domainKeys = new Array(dCount);
      this._domainCounts = domains.counts;
      this._domainMemberOffsets = domains.memberOffsets;
      this._domainCentroids = domains.centroids;

      // Map member_ids to internal row indices if explicit IDs differ from 0..n-1
      const rawMembers = domains.memberIds;
      if (hasExplicitIds) {
        const mapped = new Uint32Array(rawMembers.length);
        for (let k = 0; k < rawMembers.length; k++) {
          const mappedIdx = this.idToIdx.get(rawMembers[k]);
          mapped[k] = mappedIdx !== undefined ? mappedIdx : 0xffffffff;
        }
        this._domainMemberIdx = mapped;
      } else {
        this._domainMemberIdx = rawMembers;
      }

      for (let d = 0; d < dCount; d++) {
        const dk = normDomainKey(domains.names[d]);
        this._domainKeys[d] = dk;
        if (dk && !this._domainKeyToIdx.has(dk)) {
          this._domainKeyToIdx.set(dk, d);
        }
        const start = this._domainMemberOffsets[d];
        const end = this._domainMemberOffsets[d + 1];
        for (let p = start; p < end; p++) {
          const rowIdx = this._domainMemberIdx[p];
          if (rowIdx < n) {
            this._entryDomainIndices[rowIdx].push(d);
          }
        }
      }
    }

    // Also keep fallback domain-to-indices map for primary domains not in domains.bin
    this._primaryDomainToIndices = new Map();
    for (let i = 0; i < n; i++) {
      if (this.domain[i]) {
        const dk = normDomainKey(this.domain[i]);
        if (dk && !this._domainKeyToIdx.has(dk)) {
          let arr = this._primaryDomainToIndices.get(dk);
          if (!arr) {
            arr = [];
            this._primaryDomainToIndices.set(dk, arr);
          }
          arr.push(i);
        }
      }
    }

    // Bidirectional CSR graph
    if (graph && graph.indptr && graph.indices && graph.weights) {
      this._graphIndptr = graph.indptr;
      this._graphIndices = graph.indices;
      this._graphWeights = graph.weights;
    } else {
      this._graphIndptr = new Uint32Array(n + 1);
      this._graphIndices = new Uint32Array(0);
      this._graphWeights = new Float32Array(0);
    }
  }

  setEmbedder(embedder) {
    this.embedder = embedder;
  }

  setEmbedderReadyPromise(promise) {
    this._embedderReadyPromise = promise;
  }

  async _ensureEmbedder() {
    if (this.embedder) return this.embedder;
    if (this._embedderReadyPromise) {
      try {
        await this._embedderReadyPromise;
      } catch {
        // Non-fatal: degrade gracefully to in-vocab lookups
      }
    }
    return this.embedder;
  }

  /**
   * Reconstruct a single L2-normalized float32 vector from int8 storage.
   */
  getRowFloat32(rowIdx) {
    const dim = this.dim;
    const out = new Float32Array(dim);
    const scale = this.glossScaleDiv127[rowIdx];
    const base = rowIdx * dim;
    const data = this.glossInt8;
    for (let j = 0; j < dim; j++) {
      out[j] = data[base + j] * scale;
    }
    return l2NormalizeVec(out);
  }

  /**
   * Dot product of a single query vector against candidate row indices.
   */
  _dotCand(candIdx, q) {
    const m = candIdx.length;
    const out = new Float32Array(m);
    const data = this.glossInt8;
    const scaleDiv = this.glossScaleDiv127;
    const dim = this.dim;
    const limit = dim - 7;
    for (let c = 0; c < m; c++) {
      const rowIdx = candIdx[c];
      const base = rowIdx * dim;
      let acc0 = 0.0;
      let acc1 = 0.0;
      let acc2 = 0.0;
      let acc3 = 0.0;
      let j = 0;
      for (; j < limit; j += 8) {
        const b = base + j;
        acc0 += data[b] * q[j] + data[b + 1] * q[j + 1];
        acc1 += data[b + 2] * q[j + 2] + data[b + 3] * q[j + 3];
        acc2 += data[b + 4] * q[j + 4] + data[b + 5] * q[j + 5];
        acc3 += data[b + 6] * q[j + 6] + data[b + 7] * q[j + 7];
      }
      let sum = acc0 + acc1 + acc2 + acc3;
      for (; j < dim; j++) {
        sum += data[base + j] * q[j];
      }
      out[c] = sum * scaleDiv[rowIdx];
    }
    return out;
  }

  /**
   * Dot product of a single query vector against all N lexicon rows.
   */
  _dotAll(q) {
    const n = this.n;
    const out = new Float32Array(n);
    const data = this.glossInt8;
    const scaleDiv = this.glossScaleDiv127;
    const dim = this.dim;
    const limit = dim - 7;
    for (let i = 0; i < n; i++) {
      const base = i * dim;
      let acc0 = 0.0;
      let acc1 = 0.0;
      let acc2 = 0.0;
      let acc3 = 0.0;
      let j = 0;
      for (; j < limit; j += 8) {
        const b = base + j;
        acc0 += data[b] * q[j] + data[b + 1] * q[j + 1];
        acc1 += data[b + 2] * q[j + 2] + data[b + 3] * q[j + 3];
        acc2 += data[b + 4] * q[j + 4] + data[b + 5] * q[j + 5];
        acc3 += data[b + 6] * q[j + 6] + data[b + 7] * q[j + 7];
      }
      let sum = acc0 + acc1 + acc2 + acc3;
      for (; j < dim; j++) {
        sum += data[base + j] * q[j];
      }
      out[i] = sum * scaleDiv[i];
    }
    return out;
  }

  stats() {
    return {
      count: this.n,
      total_entries: this.n,
      domains_count: this.meta.domains_count ?? this._domainsCount,
      domain_centroids_count: this._domainKeys.length,
      dim: this.dim,
      has_word_vecs: false,
      embedder_ready: this.embedder !== null,
      compass_axes: this.compassAxes.map((a) => ({ ...a })),
      pos_counts: { ...this._posCounts },
      ngram_counts: { ...this._ngramCounts },
      meta: { ...this.meta },
    };
  }

  /**
   * Resolve a seed string to { vec: Float32Array|null, lexIdx: number|null }.
   * Instant int8 lookup for in-vocab seeds at sense_idx=0/null (gloss_vecs is already clean);
   * ONNX embedding for non-zero sense_idx or OOV seeds.
   */
  async _resolveSeedVector(text, senseIdx = null) {
    const norm = text.trim().toLowerCase();
    const wid = this.wordToId.get(norm);
    if (wid !== undefined) {
      const idx = this.idToIdx.get(wid);
      const senses = this.glosses[idx];
      if (
        senseIdx !== null &&
        senseIdx !== undefined &&
        senseIdx > 0 &&
        Array.isArray(senses) &&
        senses.length > 0
      ) {
        const clamped = Math.max(0, Math.min(senses.length - 1, senseIdx));
        const emb = await this._ensureEmbedder();
        if (emb) {
          const vecs = await emb.embed([senses[clamped]], 64);
          if (vecs && vecs[0]) {
            return { vec: l2NormalizeVec(vecs[0]), lexIdx: idx };
          }
        }
      }
      return { vec: this.getRowFloat32(idx), lexIdx: idx };
    }

    const emb = await this._ensureEmbedder();
    if (!emb) {
      return { vec: null, lexIdx: null };
    }
    const vecs = await emb.embed([text], 64);
    if (!vecs || !vecs[0]) {
      return { vec: null, lexIdx: null };
    }
    return { vec: l2NormalizeVec(vecs[0]), lexIdx: null };
  }

  /**
   * Build per-angle centroid vectors and unique in-vocab anchor vectors.
   */
  async _buildAngleRepresentations(angles, posSeedIds) {
    const parsed = [];
    for (const item of angles || []) {
      if (item && typeof item === "object") {
        const label = String(item.label || "").trim();
        const query = String(item.query || "").trim();
        if (!label && !query) continue;
        const embedText =
          label && query && label.toLowerCase() !== query.toLowerCase()
            ? `${label}: ${query}`
            : label || query;
        parsed.push({ label: label || query, query: query || label, embedText });
      } else if (typeof item === "string") {
        const s = item.trim();
        if (s) parsed.push({ label: s, query: s, embedText: s });
      }
    }

    if (parsed.length === 0) {
      return { angleCentroids: [], globalAnchors: [] };
    }

    let phraseVecs = null;
    const emb = await this._ensureEmbedder();
    if (emb) {
      const rawVecs = await emb.embed(
        parsed.map((p) => p.embedText),
        64
      );
      if (rawVecs && rawVecs.length === parsed.length) {
        phraseVecs = rawVecs.map((v) => l2NormalizeVec(v));
      }
    }

    const angleCentroids = [];
    const globalAnchorSeen = new Set();
    const globalAnchors = [];
    const dim = this.dim;

    for (let i = 0; i < parsed.length; i++) {
      const { label, query } = parsed[i];
      const perAngleSeen = new Set();
      const perAngleAnchors = [];

      for (const rawTerm of query.split(/[,;]+/)) {
        const term = rawTerm.trim().replace(/^["'().]+|["'().]+$/g, "").toLowerCase();
        if (!term) continue;
        let wid = this.wordToId.get(term);
        if (wid === undefined && term.endsWith("s")) {
          wid = this.wordToId.get(term.replace(/s+$/, ""));
        }
        if (wid === undefined || posSeedIds.has(wid)) continue;
        const rowIdx = this.idToIdx.get(wid);
        if (rowIdx === undefined) continue;
        if (!perAngleSeen.has(rowIdx)) {
          perAngleSeen.add(rowIdx);
          perAngleAnchors.push(this.getRowFloat32(rowIdx));
        }
        if (!globalAnchorSeen.has(rowIdx)) {
          globalAnchorSeen.add(rowIdx);
          globalAnchors.push(this.getRowFloat32(rowIdx));
        }
      }

      let pVec = phraseVecs ? phraseVecs[i] : null;
      if (!pVec) {
        const wid = this.wordToId.get(label.toLowerCase());
        if (wid !== undefined && !posSeedIds.has(wid)) {
          const rIdx = this.idToIdx.get(wid);
          if (rIdx !== undefined) {
            pVec = this.getRowFloat32(rIdx);
          }
        }
      }

      if (pVec && perAngleAnchors.length > 0) {
        const combined = new Float32Array(dim);
        const inv = 1.0 / perAngleAnchors.length;
        for (const av of perAngleAnchors) {
          for (let j = 0; j < dim; j++) combined[j] += av[j] * inv;
        }
        for (let j = 0; j < dim; j++) {
          combined[j] = 0.5 * pVec[j] + 0.5 * combined[j];
        }
        angleCentroids.push(l2NormalizeVec(combined));
      } else if (pVec) {
        angleCentroids.push(pVec);
      } else if (perAngleAnchors.length > 0) {
        const mean = new Float32Array(dim);
        for (const av of perAngleAnchors) {
          for (let j = 0; j < dim; j++) mean[j] += av[j];
        }
        angleCentroids.push(l2NormalizeVec(mean));
      }
    }

    return { angleCentroids, globalAnchors };
  }

  /**
   * Run a 2-step smoothed bidirectional PPR walk with `topK = 600` frontier.
   */
  _runPpr(seedIndices, seedWeights, topK = 600) {
    const n = this.n;
    const isSymNeighbor = new Uint8Array(n);
    if (!seedIndices.length || this._graphIndices.length === 0) {
      return { ppr: new Float32Array(n), isSymNeighbor };
    }

    const indptr = this._graphIndptr;
    const indices = this._graphIndices;
    const weights = this._graphWeights;

    let wSum = 0.0;
    for (let i = 0; i < seedWeights.length; i++) wSum += seedWeights[i];
    const normWeights = new Float32Array(seedIndices.length);
    if (wSum > 1e-12) {
      for (let i = 0; i < seedIndices.length; i++) normWeights[i] = seedWeights[i] / wSum;
    } else {
      normWeights.fill(1.0 / seedIndices.length);
    }

    const step1 = new Float32Array(n);
    const nzList = [];
    const seenStep1 = new Uint8Array(n);

    for (let s = 0; s < seedIndices.length; s++) {
      const sIdx = seedIndices[s];
      const sw = normWeights[s];
      const start = indptr[sIdx];
      const end = indptr[sIdx + 1];
      for (let e = start; e < end; e++) {
        const nbr = indices[e];
        isSymNeighbor[nbr] = 1;
        step1[nbr] += sw * weights[e];
        if (!seenStep1[nbr]) {
          seenStep1[nbr] = 1;
          nzList.push(nbr);
        }
      }
    }

    if (nzList.length === 0) {
      return { ppr: new Float32Array(n), isSymNeighbor };
    }

    let frontier;
    if (nzList.length > topK) {
      nzList.sort((a, b) => step1[b] - step1[a]);
      frontier = nzList.slice(0, topK);
    } else {
      frontier = nzList;
    }

    const rawPpr = new Float32Array(step1);
    for (let f = 0; f < frontier.length; f++) {
      const u = frontier[f];
      const fScore = 0.65 * step1[u];
      const start = indptr[u];
      const end = indptr[u + 1];
      for (let e = start; e < end; e++) {
        rawPpr[indices[e]] += fScore * weights[e];
      }
    }

    for (let s = 0; s < seedIndices.length; s++) {
      rawPpr[seedIndices[s]] = 0.0;
    }

    let maxVal = 0.0;
    for (let i = 0; i < n; i++) {
      if (rawPpr[i] > maxVal) maxVal = rawPpr[i];
    }
    if (maxVal <= 1e-12) {
      return { ppr: new Float32Array(n), isSymNeighbor };
    }

    const invMax = 20.0 / maxVal;
    const ppr = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (rawPpr[i] > 0.0) {
        ppr[i] = Math.log1p(rawPpr[i] * invMax) / LOG1P_20;
      }
    }
    return { ppr, isSymNeighbor };
  }

  _buildPosMask(posFilters) {
    const n = this.n;
    const allowedPos = new Set();
    let includePhrases = false;
    for (const rawTag of posFilters) {
      const t = String(rawTag || "").trim().toLowerCase();
      if (!t) continue;
      if (t === "phrase" || t === "phrases") {
        includePhrases = true;
      } else {
        const aliases = POS_ALIASES[t];
        if (aliases) {
          for (const a of aliases) allowedPos.add(a);
        } else {
          allowedPos.add(t);
        }
      }
    }

    const mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const p = this.pos[i];
      if (allowedPos.has(p) || (includePhrases && (this.ngrams[i] >= 2 || p === "phrase"))) {
        mask[i] = 1;
      }
    }
    return mask;
  }

  /**
   * Deterministically rank candidates with lightweight stem-diversity deferral (cooldown = 5).
   * Prefix is invariant to `offset` and `limit`, matching Python `_diverse_window`.
   */
  _diverseWindow(scores, candIdx, offset, limit, cooldown = 5) {
    const m = candIdx.length;
    const needed = offset + limit;
    if (m === 0 || needed <= 0) return [];

    const orderTop = (k) => {
      if (k >= m) {
        const all = new Array(m);
        for (let i = 0; i < m; i++) all[i] = i;
        all.sort((a, b) => {
          const diff = scores[b] - scores[a];
          if (diff !== 0) return diff;
          return candIdx[a] - candIdx[b];
        });
        return all;
      }
      return selectTopK(scores, m, k, candIdx);
    };

    const initialK = Math.min(m, Math.max(needed + 192, needed * 2));
    let order = orderTop(initialK);
    let fullSorted = initialK >= m;

    const emitted = [];
    const deferred = [];
    let deferredHead = 0;
    const recentStems = [];
    let cursor = 0;

    const hasRecentStem = (st) => {
      for (let i = 0; i < recentStems.length; i++) {
        if (recentStems[i] === st) return true;
      }
      return false;
    };

    const pushRecentStem = (st) => {
      recentStems.push(st);
      if (recentStems.length > cooldown) {
        recentStems.shift();
      }
    };

    while (emitted.length < needed) {
      if (deferredHead < deferred.length) {
        const dItem = deferred[deferredHead];
        if (!hasRecentStem(dItem.stem)) {
          deferredHead += 1;
          emitted.push(dItem.pos);
          pushRecentStem(dItem.stem);
          continue;
        }
      }

      if (cursor >= order.length) {
        if (!fullSorted) {
          order = orderTop(m);
          fullSorted = true;
          continue;
        }
        if (deferredHead < deferred.length) {
          const dItem = deferred[deferredHead++];
          emitted.push(dItem.pos);
          pushRecentStem(dItem.stem);
          continue;
        }
        break;
      }

      const posI = order[cursor++];
      const st = stemKey(this.wordsLower[candIdx[posI]]);
      if (hasRecentStem(st)) {
        deferred.push({ pos: posI, stem: st });
      } else {
        emitted.push(posI);
        pushRecentStem(st);
      }
    }

    return emitted.slice(offset, offset + limit);
  }

  /**
   * Execute exact regex/metadata pre-filtered semantic search.
   */
  async search(req = {}) {
    const t0 = performance.now();

    const offset = Math.max(0, Math.trunc(req.offset ?? 0));
    const limit = Math.max(1, Math.min(500, Math.trunc(req.limit ?? 60)));
    const obscurityF = clamp(Number(req.obscurity ?? 0.5), 0.0, 1.0);
    const lateralF = clamp(Number(req.lateral ?? 0.5), 0.0, 1.0);
    const compassAlpha = clamp(Number(req.compass_strength ?? 0.55), 0.0, 0.7);
    const blendMode = String(req.blend || "centroid").trim().toLowerCase() === "any" ? "any" : "centroid";
    const regexBudgetMs = Math.max(10, Number(req.regex_budget_ms ?? DEFAULT_REGEX_BUDGET_MS));

    const steerTowardClean = String(req.steer_toward || "").trim().slice(0, 200);
    const steerAwayClean = String(req.steer_away || "").trim().slice(0, 200);
    const compassKey = String(req.compass || "").trim().toLowerCase();
    const compassVec = compassKey ? this.compassVecs.get(compassKey) || null : null;
    const compassActive = compassVec !== null && compassAlpha > 0.0;

    const normSeeds = normalizeSeeds(req.seeds);
    const posSeeds = normSeeds.filter((s) => s.mode !== "repel");
    const repelSeeds = normSeeds.filter((s) => s.mode === "repel");

    // Build focus_senses payload for focused seed (or first positive seed)
    let focusSenses = null;
    if (posSeeds.length > 0) {
      const focusTarget = posSeeds.find((s) => s.mode === "focus") || posSeeds[0];
      const fWid = this.wordToId.get(focusTarget.text.toLowerCase());
      if (fWid !== undefined) {
        const fIdx = this.idToIdx.get(fWid);
        const sensesList = Array.isArray(this.glosses[fIdx]) ? this.glosses[fIdx].slice() : [];
        const rawSel = focusTarget.sense_idx;
        const sel =
          rawSel === null || rawSel === undefined || sensesList.length === 0
            ? 0
            : Math.max(0, Math.min(sensesList.length - 1, rawSel));
        focusSenses = {
          word: this.words[fIdx],
          selected: sel,
          senses: sensesList,
        };
      }
    }

    const n = this.n;
    const mask = new Uint8Array(n);
    mask.fill(1);

    // 1. POS filter
    const validNgrams = Array.isArray(req.ngrams)
      ? req.ngrams.map((x) => Math.trunc(Number(x))).filter((x) => Number.isFinite(x))
      : [];
    const cleanPos = Array.isArray(req.pos)
      ? req.pos.map((p) => String(p || "").trim()).filter(Boolean)
      : [];
    if (cleanPos.length > 0) {
      const posMask = this._buildPosMask(cleanPos);
      const wantsMultiword = validNgrams.some((g) => g >= 2);
      for (let i = 0; i < n; i++) {
        if (!posMask[i] && !(wantsMultiword && this.pos[i] === "phrase")) {
          mask[i] = 0;
        }
      }
    }

    // 2. N-grams filter
    if (validNgrams.length > 0) {
      const ngramSet = new Set(validNgrams);
      for (let i = 0; i < n; i++) {
        if (mask[i] && !ngramSet.has(this.ngrams[i])) {
          mask[i] = 0;
        }
      }
    }

    // 3. Exclude explicit IDs
    if (Array.isArray(req.exclude_ids)) {
      for (const rawId of req.exclude_ids) {
        const eIdx = this.idToIdx.get(Math.trunc(Number(rawId)));
        if (eIdx !== undefined) mask[eIdx] = 0;
      }
    }

    // 4. Exclude exact positive/negative seed words
    for (const s of normSeeds) {
      const idxs = this._wordLowerToIndices.get(s.text.toLowerCase());
      if (idxs) {
        for (const sIdx of idxs) mask[sIdx] = 0;
      }
    }

    // 4b. Optionally hide compound words/phrases containing any positive seed word
    const hideSeedCompounds = req.hide_seed_compounds !== false;
    if (hideSeedCompounds && posSeeds.length > 0) {
      const longSeeds = [];
      const shortSeedRes = [];
      for (const s of posSeeds) {
        const sLow = s.text.toLowerCase().trim();
        if (sLow.length >= 4) {
          longSeeds.push(sLow);
        } else if (sLow.length >= 2) {
          const esc = sLow.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          shortSeedRes.push(new RegExp(`\\b${esc}\\b`));
        }
      }
      if (longSeeds.length > 0 || shortSeedRes.length > 0) {
        for (let i = 0; i < n; i++) {
          if (!mask[i]) continue;
          const wLow = this.wordsLower[i];
          let drop = false;
          for (let k = 0; k < longSeeds.length; k++) {
            if (wLow.includes(longSeeds[k])) {
              drop = true;
              break;
            }
          }
          if (!drop && shortSeedRes.length > 0) {
            for (let k = 0; k < shortSeedRes.length; k++) {
              if (shortSeedRes[k].test(wLow)) {
                drop = true;
                break;
              }
            }
          }
          if (drop) mask[i] = 0;
        }
      }
    }

    // 5. Exact regex pre-filter with 300ms time guard
    const regexText = stripJsRegex(req.regex);
    let candIdx;
    if (regexText) {
      let pattern;
      try {
        pattern = new RegExp(regexText, "i");
      } catch (err) {
        return {
          total_matching: 0,
          offset,
          limit,
          has_more: false,
          regex_error: err && err.message ? err.message : "Invalid regular expression",
          elapsed_ms: roundTo(performance.now() - t0, 2),
          focus_senses: focusSenses,
          suggested_domains: [],
          items: [],
        };
      }

      const matched = [];
      const deadline = performance.now() + regexBudgetMs;
      let checked = 0;
      for (let i = 0; i < n; i++) {
        if (!mask[i]) continue;
        if ((checked & 63) === 0 && performance.now() > deadline) {
          return {
            total_matching: 0,
            offset,
            limit,
            has_more: false,
            regex_error: "Regex timed out (try a simpler pattern)",
            elapsed_ms: roundTo(performance.now() - t0, 2),
            focus_senses: focusSenses,
            suggested_domains: [],
            items: [],
          };
        }
        checked += 1;
        if (pattern.test(this.words[i])) {
          matched.push(i);
        }
      }
      if (performance.now() > deadline) {
        return {
          total_matching: 0,
          offset,
          limit,
          has_more: false,
          regex_error: "Regex timed out (try a simpler pattern)",
          elapsed_ms: roundTo(performance.now() - t0, 2),
          focus_senses: focusSenses,
          suggested_domains: [],
          items: [],
        };
      }
      candIdx = Int32Array.from(matched);
    } else {
      let count = 0;
      for (let i = 0; i < n; i++) {
        if (mask[i]) count += 1;
      }
      candIdx = new Int32Array(count);
      let ptr = 0;
      for (let i = 0; i < n; i++) {
        if (mask[i]) candIdx[ptr++] = i;
      }
    }

    const totalMatching = candIdx.length;
    if (totalMatching === 0) {
      return {
        total_matching: 0,
        offset,
        limit,
        has_more: false,
        regex_error: null,
        elapsed_ms: roundTo(performance.now() - t0, 2),
        focus_senses: focusSenses,
        suggested_domains: [],
        items: [],
      };
    }

    const m = totalMatching;
    const dim = this.dim;

    // Resolve positive seed vectors
    const posGlossList = [];
    const posWeightsList = [];
    const posLexIndices = [];
    const posLexWeights = [];
    const posSeedLowers = [];

    for (const s of posSeeds) {
      const { vec, lexIdx } = await this._resolveSeedVector(s.text, s.sense_idx);
      if (vec) {
        const wVal = s.mode === "focus" ? 1.35 : 1.0;
        posGlossList.push(vec);
        posWeightsList.push(wVal);
        posSeedLowers.push(s.text.toLowerCase());
        if (lexIdx !== null) {
          posLexIndices.push(lexIdx);
          posLexWeights.push(wVal);
        }
      }
    }

    // Typed "This Way, Not That Way" direction vector
    let dirVec = null;
    if (steerTowardClean || steerAwayClean) {
      const emb = await this._ensureEmbedder();
      if (emb) {
        let rawDir = null;
        if (steerTowardClean && steerAwayClean) {
          const vecs = await emb.embed([steerTowardClean, steerAwayClean], 64);
          if (vecs && vecs[0] && vecs[1]) {
            const vPos = l2NormalizeVec(vecs[0]);
            const vNeg = l2NormalizeVec(vecs[1]);
            rawDir = new Float32Array(dim);
            for (let j = 0; j < dim; j++) rawDir[j] = vPos[j] - vNeg[j];
          }
        } else if (steerTowardClean) {
          const vecs = await emb.embed([steerTowardClean], 64);
          if (vecs && vecs[0]) rawDir = vecs[0];
        } else {
          const vecs = await emb.embed([steerAwayClean], 64);
          if (vecs && vecs[0]) {
            rawDir = new Float32Array(dim);
            for (let j = 0; j < dim; j++) rawDir[j] = -vecs[0][j];
          }
        }
        if (rawDir) {
          let normSq = 0.0;
          for (let j = 0; j < dim; j++) normSq += rawDir[j] * rawDir[j];
          if (Math.sqrt(normSq) > 1e-12) {
            dirVec = l2NormalizeVec(rawDir);
          }
        }
      }
    }

    const posSeedIds = new Set(posLexIndices.map((idx) => this.ids[idx]));
    let glossSim = new Float32Array(m);
    let cSynVec = null;
    let qForDomains = null;

    if (posGlossList.length > 0) {
      const baseSum = new Float32Array(dim);
      for (let k = 0; k < posGlossList.length; k++) {
        const w = posWeightsList[k];
        const v = posGlossList[k];
        for (let j = 0; j < dim; j++) baseSum[j] += w * v[j];
      }
      const baseCentroid = l2NormalizeVec(baseSum);
      const cSynKey =
        n > 40 && lateralF > 0.0
          ? `${blendMode}|${this.embedder ? 1 : 0}|` +
            posSeeds
              .map((s) => `${s.mode}:${s.text.toLowerCase()}#${s.sense_idx ?? ""}`)
              .join(",")
          : null;
      const isUnsteeredCentroid = blendMode !== "any" && !dirVec && !(compassActive && compassVec);
      let cachedFullBaseSim = null;

      if (blendMode === "any") {
        const steeredVecs = posGlossList.map((v) => {
          let cur = v;
          if (dirVec) {
            const tmp = new Float32Array(dim);
            for (let j = 0; j < dim; j++) tmp[j] = cur[j] + 0.75 * dirVec[j];
            cur = l2NormalizeVec(tmp);
          }
          if (compassActive && compassVec) {
            const tmp = new Float32Array(dim);
            for (let j = 0; j < dim; j++) tmp[j] = cur[j] + compassAlpha * compassVec[j];
            cur = l2NormalizeVec(tmp);
          }
          return cur;
        });

        glossSim.fill(-Infinity);
        for (let k = 0; k < steeredVecs.length; k++) {
          const sims = this._dotCand(candIdx, steeredVecs[k]);
          const wk = posWeightsList[k];
          for (let c = 0; c < m; c++) {
            const val = sims[c] * wk;
            if (val > glossSim[c]) glossSim[c] = val;
          }
        }

        const qSum = new Float32Array(dim);
        for (let k = 0; k < steeredVecs.length; k++) {
          const w = posWeightsList[k];
          const v = steeredVecs[k];
          for (let j = 0; j < dim; j++) qSum[j] += w * v[j];
        }
        qForDomains = l2NormalizeVec(qSum);
      } else {
        let qSteered = baseCentroid;
        if (dirVec) {
          const tmp = new Float32Array(dim);
          for (let j = 0; j < dim; j++) tmp[j] = qSteered[j] + 0.75 * dirVec[j];
          qSteered = l2NormalizeVec(tmp);
        }
        if (compassActive && compassVec) {
          const tmp = new Float32Array(dim);
          for (let j = 0; j < dim; j++) tmp[j] = qSteered[j] + compassAlpha * compassVec[j];
          qSteered = l2NormalizeVec(tmp);
        }
        if (isUnsteeredCentroid && cSynKey && !this._cSynCache.has(cSynKey)) {
          // Single full pass serves both glossSim and c_syn top-40 selection
          cachedFullBaseSim = this._dotAll(baseCentroid);
          for (let c = 0; c < m; c++) {
            glossSim[c] = cachedFullBaseSim[candIdx[c]];
          }
        } else {
          glossSim = this._dotCand(candIdx, qSteered);
        }
        qForDomains = qSteered;
      }

      // Top-40 synonym-centroid deflation (c_syn) around unsteered seed query
      if (lateralF > 0.0) {
        if (n > 40) {
          const cachedCSyn = cSynKey ? this._cSynCache.get(cSynKey) : null;
          if (cachedCSyn) {
            cSynVec = cachedCSyn;
          } else {
            let fullSim;
            if (cachedFullBaseSim) {
              fullSim = cachedFullBaseSim;
            } else if (blendMode === "any") {
              fullSim = new Float32Array(n);
              fullSim.fill(-Infinity);
              for (let k = 0; k < posGlossList.length; k++) {
                const sAll = this._dotAll(posGlossList[k]);
                const wk = posWeightsList[k];
                for (let i = 0; i < n; i++) {
                  const v = sAll[i] * wk;
                  if (v > fullSim[i]) fullSim[i] = v;
                }
              }
            } else {
              fullSim = this._dotAll(baseCentroid);
            }
            for (const sIdx of posLexIndices) {
              fullSim[sIdx] = -Infinity;
            }
            const kSyn = Math.min(40, n - posLexIndices.length);
            if (kSyn > 0) {
              const topSynIdx = selectTopK(fullSim, n, kSyn);
              const synMean = new Float32Array(dim);
              for (const rowIdx of topSynIdx) {
                const rowVec = this.getRowFloat32(rowIdx);
                for (let j = 0; j < dim; j++) synMean[j] += rowVec[j];
              }
              cSynVec = l2NormalizeVec(synMean);
              if (this._cSynCache.size >= 32) {
                this._cSynCache.delete(this._cSynCache.keys().next().value);
              }
              this._cSynCache.set(cSynKey, cSynVec);
            }
          }
        } else {
          let baseSim;
          if (blendMode === "any") {
            baseSim = new Float32Array(m);
            baseSim.fill(-Infinity);
            for (let k = 0; k < posGlossList.length; k++) {
              const sCand = this._dotCand(candIdx, posGlossList[k]);
              const wk = posWeightsList[k];
              for (let c = 0; c < m; c++) {
                const v = sCand[c] * wk;
                if (v > baseSim[c]) baseSim[c] = v;
              }
            }
          } else {
            baseSim = this._dotCand(candIdx, baseCentroid);
          }
          const kSyn = Math.min(40, Math.max(1, Math.min(m, Math.max(3, Math.floor(m / 4)))));
          const synMean = new Float32Array(dim);
          if (kSyn < m) {
            const topPos = selectTopK(baseSim, m, kSyn);
            for (const p of topPos) {
              const rowVec = this.getRowFloat32(candIdx[p]);
              for (let j = 0; j < dim; j++) synMean[j] += rowVec[j];
            }
          } else {
            for (let c = 0; c < m; c++) {
              const rowVec = this.getRowFloat32(candIdx[c]);
              for (let j = 0; j < dim; j++) synMean[j] += rowVec[j];
            }
          }
          cSynVec = l2NormalizeVec(synMean);
        }
      }
    }

    // Own-domain subtraction vector (0.30 * lateral * own_dom_sim)
    let seedDomCentroid = null;
    let hasOwnDom = false;
    const numDomains = this._domainKeys.length;
    if (posLexIndices.length > 0 && lateralF > 0.0 && numDomains > 0) {
      const seenDom = new Set();
      const sumDom = new Float32Array(dim);
      let countDom = 0;
      for (const sIdx of posLexIndices) {
        const domRaw = this.domain[sIdx];
        if (!domRaw) continue;
        const dIdx = this._domainKeyToIdx.get(normDomainKey(domRaw));
        if (dIdx !== undefined && !seenDom.has(dIdx)) {
          seenDom.add(dIdx);
          const base = dIdx * dim;
          for (let j = 0; j < dim; j++) sumDom[j] += this._domainCentroids[base + j];
          countDom += 1;
        }
      }
      if (countDom > 0) {
        seedDomCentroid = l2NormalizeVec(sumDom);
        hasOwnDom = true;
      }
    }

    // Zero-LLM Wiktionary Domain-Centroid Navigator: suggested_domains & explicit/soft boost
    const suggestedDomains = [];
    const suggestedDomainKeys = [];
    if (qForDomains && numDomains > 0) {
      const domScores = new Float32Array(numDomains);
      for (let d = 0; d < numDomains; d++) {
        const base = d * dim;
        let dot = 0.0;
        for (let j = 0; j < dim; j++) {
          dot += this._domainCentroids[base + j] * qForDomains[j];
        }
        domScores[d] = dot;
      }

      // Exclude positive seeds' own domains
      for (const sIdx of posLexIndices) {
        if (this.domain[sIdx]) {
          const dIdx = this._domainKeyToIdx.get(normDomainKey(this.domain[sIdx]));
          if (dIdx !== undefined) domScores[dIdx] = -Infinity;
        }
        const memberDoms = this._entryDomainIndices[sIdx];
        if (memberDoms) {
          for (const dIdx of memberDoms) domScores[dIdx] = -Infinity;
        }
      }

      const topD = Math.min(10, numDomains);
      const topDIdx = selectTopK(domScores, numDomains, topD);
      for (const di of topDIdx) {
        const sc = domScores[di];
        if (!Number.isFinite(sc)) continue;
        suggestedDomainKeys.push(this._domainKeys[di]);
        suggestedDomains.push({
          name: this._domainNames[di],
          count: this._domainCounts[di],
          score: roundTo(sc, 4),
        });
      }
    }

    const markDomainMembers = (keys, targetMask) => {
      for (const dk of keys) {
        const dIdx = this._domainKeyToIdx.get(dk);
        if (dIdx !== undefined) {
          const start = this._domainMemberOffsets[dIdx];
          const end = this._domainMemberOffsets[dIdx + 1];
          for (let p = start; p < end; p++) {
            const rowIdx = this._domainMemberIdx[p];
            if (rowIdx < n) targetMask[rowIdx] = 1;
          }
        } else {
          const fallback = this._primaryDomainToIndices.get(dk);
          if (fallback) {
            for (const rowIdx of fallback) targetMask[rowIdx] = 1;
          }
        }
      }
    };

    const selectedDomainKeys = [];
    if (Array.isArray(req.domains)) {
      for (const dRaw of req.domains) {
        const dk = normDomainKey(dRaw);
        if (dk) selectedDomainKeys.push(dk);
      }
    }

    const candInSelectedDomain = new Uint8Array(m);
    const domainBoost = new Float32Array(m);
    if (selectedDomainKeys.length > 0) {
      const inSelFull = new Uint8Array(n);
      markDomainMembers(selectedDomainKeys, inSelFull);
      for (let c = 0; c < m; c++) {
        if (inSelFull[candIdx[c]]) {
          candInSelectedDomain[c] = 1;
          domainBoost[c] = 0.16;
        }
      }
    } else if (
      suggestedDomainKeys.length > 0 &&
      (compassActive || steerTowardClean.length > 0 || lateralF >= 0.35)
    ) {
      const inSoftFull = new Uint8Array(n);
      markDomainMembers(suggestedDomainKeys.slice(0, 8), inSoftFull);
      const boostVal = 0.045 * lateralF;
      for (let c = 0; c < m; c++) {
        if (inSoftFull[candIdx[c]]) {
          domainBoost[c] = boostVal;
        }
      }
    }

    // Averaged gentle Rocchio repel geometry (-0.28 * max(0, sim_repel))
    const repelPen = new Float32Array(m);
    if (repelSeeds.length > 0) {
      const repelSum = new Float32Array(dim);
      let repelCount = 0;
      for (const s of repelSeeds) {
        const { vec } = await this._resolveSeedVector(s.text, s.sense_idx);
        if (vec) {
          for (let j = 0; j < dim; j++) repelSum[j] += vec[j];
          repelCount += 1;
        }
      }
      if (repelCount > 0) {
        const repelCentroid = l2NormalizeVec(repelSum);
        const rSims = this._dotCand(candIdx, repelCentroid);
        for (let c = 0; c < m; c++) {
          if (rSims[c] > 0.0) {
            repelPen[c] = 0.28 * rSims[c];
          }
        }
      }
    }

    // LLM lateral angles: per-angle centroid + 2nd-highest anchor similarity
    const { angleCentroids, globalAnchors } = await this._buildAngleRepresentations(
      req.angles,
      posSeedIds
    );
    const hasAngles = angleCentroids.length > 0;
    const latSim = new Float32Array(m);
    if (hasAngles) {
      const angleSim = new Float32Array(m);
      angleSim.fill(-Infinity);
      for (let a = 0; a < angleCentroids.length; a++) {
        const sims = this._dotCand(candIdx, angleCentroids[a]);
        for (let c = 0; c < m; c++) {
          if (sims[c] > angleSim[c]) angleSim[c] = sims[c];
        }
      }

      if (globalAnchors.length >= 2) {
        const best1 = new Float32Array(m);
        const best2 = new Float32Array(m);
        best1.fill(-Infinity);
        best2.fill(-Infinity);
        for (let a = 0; a < globalAnchors.length; a++) {
          const sims = this._dotCand(candIdx, globalAnchors[a]);
          for (let c = 0; c < m; c++) {
            const v = sims[c];
            if (v > best1[c]) {
              best2[c] = best1[c];
              best1[c] = v;
            } else if (v > best2[c]) {
              best2[c] = v;
            }
          }
        }
        for (let c = 0; c < m; c++) {
          latSim[c] = 0.55 * angleSim[c] + 0.45 * best2[c];
        }
      } else {
        latSim.set(angleSim);
      }
    }

    // Bidirectional Wiktionary Graph PPR (2-step smoothed walk, top_k=600)
    const candPpr = new Float32Array(m);
    const candIsNeighbor = new Uint8Array(m);
    const linkBoost = new Float32Array(m);
    if (posLexIndices.length > 0 && lateralF > 0.0) {
      const { ppr, isSymNeighbor } = this._runPpr(posLexIndices, posLexWeights, 600);
      const scaleLink = 0.08 * lateralF;
      for (let c = 0; c < m; c++) {
        const rowIdx = candIdx[c];
        const p = ppr[rowIdx];
        candPpr[c] = p;
        candIsNeighbor[c] = isSymNeighbor[rowIdx];
        if (p > 0.0) {
          const relevance = clamp((glossSim[c] - 0.3) / 0.25, 0.2, 1.0);
          linkBoost[c] = scaleLink * p * relevance;
        }
      }
    }

    // Shared-prefix morphological clone penalty
    const prefixPen = new Float32Array(m);
    if (posSeedLowers.length > 0) {
      const prefixCloneFull = new Uint8Array(n);
      for (const sLow of posSeedLowers) {
        if (sLow.length >= 5) {
          const hits5 = this._prefix5ToIndices.get(sLow.slice(0, 5));
          if (hits5) {
            for (const idx of hits5) prefixCloneFull[idx] = 1;
          }
          const hitsExact4 = this._wordLowerToIndices.get(sLow.slice(0, 4));
          if (hitsExact4) {
            for (const idx of hitsExact4) prefixCloneFull[idx] = 1;
          }
        } else if (sLow.length === 4) {
          const hits4 = this._prefix4ToIndices.get(sLow);
          if (hits4) {
            for (const idx of hits4) prefixCloneFull[idx] = 1;
          }
        }
      }
      const penVal = 0.22 * (0.5 + lateralF);
      for (let c = 0; c < m; c++) {
        if (prefixCloneFull[candIdx[c]]) {
          prefixPen[c] = penVal;
        }
      }
    }

    // Combine c_syn + own_dom deflation into a single exact linear dot-product pass
    const synW = (hasAngles ? (hasOwnDom ? 0.2 : 0.35) : hasOwnDom ? 0.2 : 0.3) * lateralF;
    const ownDomW = hasOwnDom ? 0.3 * lateralF : 0.0;
    let deflation = null;
    if (cSynVec || seedDomCentroid) {
      const defVec = new Float32Array(dim);
      if (cSynVec && synW !== 0.0) {
        for (let j = 0; j < dim; j++) defVec[j] += synW * cSynVec[j];
      }
      if (seedDomCentroid && ownDomW !== 0.0) {
        for (let j = 0; j < dim; j++) defVec[j] += ownDomW * seedDomCentroid[j];
      }
      deflation = this._dotCand(candIdx, defVec);
    }

    // Final score combination (with Zipf obscurity preference)
    const targetZipf = 4.8 - 3.6 * obscurityF;
    const scores = new Float32Array(m);

    if (hasAngles) {
      const angleW = Math.max(0.35, 0.85 * lateralF);
      const glossW = 1.0 - 0.65 * lateralF;
      for (let c = 0; c < m; c++) {
        const zPen = 0.055 * Math.abs(this.zipf[candIdx[c]] - targetZipf);
        const defVal = deflation ? deflation[c] : 0.0;
        const base = glossW * glossSim[c] + angleW * latSim[c] - defVal;
        scores[c] = base - repelPen[c] + linkBoost[c] + domainBoost[c] - prefixPen[c] - zPen;
      }
    } else {
      for (let c = 0; c < m; c++) {
        const zPen = 0.055 * Math.abs(this.zipf[candIdx[c]] - targetZipf);
        const defVal = deflation ? deflation[c] : 0.0;
        const base = glossSim[c] - defVal;
        scores[c] = base - repelPen[c] + linkBoost[c] + domainBoost[c] - prefixPen[c] - zPen;
      }
    }

    // Sort + stem-diversity pagination slice
    const pagePositions = this._diverseWindow(scores, candIdx, offset, limit, 5);

    const items = new Array(pagePositions.length);
    for (let i = 0; i < pagePositions.length; i++) {
      const posI = pagePositions[i];
      const rowIdx = candIdx[posI];
      const z = this.zipf[rowIdx];
      const [rarity, rarityLabel] = rarityFromZipf(z);

      const gS = glossSim[posI];
      const lS = latSim[posI];
      const pprS = candPpr[posI];
      const isNb = candIsNeighbor[posI] === 1;
      const isSelDom = candInSelectedDomain[posI] === 1;

      let origin = "gloss";
      if (hasAngles && lS > gS - 0.05) {
        origin = "angle";
      } else if (isSelDom) {
        origin = "domain";
      } else if (lateralF > 0.0 && (isNb || pprS >= 0.35)) {
        origin = "link";
      }

      items[i] = {
        id: this.ids[rowIdx],
        word: this.words[rowIdx],
        pos: this.pos[rowIdx],
        ngrams: this.ngrams[rowIdx],
        zipf: roundTo(z, 2),
        rarity,
        rarity_label: rarityLabel,
        syllables: this.syllables[rowIdx],
        length: this.length[rowIdx],
        gloss: this.gloss[rowIdx],
        domain: this.domain[rowIdx],
        origin,
        score: roundTo(scores[posI], 4),
      };
    }

    return {
      total_matching: totalMatching,
      offset,
      limit,
      has_more: offset + items.length < totalMatching,
      regex_error: null,
      elapsed_ms: roundTo(performance.now() - t0, 2),
      focus_senses: focusSenses,
      suggested_domains: suggestedDomains,
      items,
    };
  }

  /**
   * Pick a curated random single-word noun jump target from the lexicon.
   */
  randomWord({ exclude_words = [] } = {}) {
    if (this.n === 0) return null;

    if (!this._randomPool) {
      const strict = [];
      const alphaRe = /^[a-z]+$/;
      for (let i = 0; i < this.n; i++) {
        if (
          this.pos[i] === "noun" &&
          this.ngrams[i] === 1 &&
          this.zipf[i] >= 2.0 &&
          this.zipf[i] <= 4.6 &&
          this.domain[i].length > 0 &&
          this.gloss[i].length > 0 &&
          this.length[i] >= 4 &&
          this.length[i] <= 14 &&
          this.neighbors[i].length >= 2 &&
          alphaRe.test(this.words[i])
        ) {
          strict.push(i);
        }
      }

      if (strict.length > 0) {
        this._randomPool = strict;
      } else {
        const relaxed = [];
        for (let i = 0; i < this.n; i++) {
          if (
            this.pos[i] === "noun" &&
            this.ngrams[i] === 1 &&
            this.gloss[i].length > 0 &&
            alphaRe.test(this.words[i])
          ) {
            relaxed.push(i);
          }
        }
        this._randomPool = relaxed.length > 0 ? relaxed : Array.from({ length: this.n }, (_, i) => i);
      }
    }

    const excludeSet = new Set(
      (Array.isArray(exclude_words) ? exclude_words : [])
        .map((w) => String(w || "").trim().toLowerCase())
        .filter(Boolean)
    );

    let candidates = this._randomPool;
    if (excludeSet.size > 0) {
      const filtered = [];
      for (let i = 0; i < this._randomPool.length; i++) {
        const idx = this._randomPool[i];
        if (!excludeSet.has(this.wordsLower[idx])) {
          filtered.push(idx);
        }
      }
      if (filtered.length > 0) {
        candidates = filtered;
      }
    }

    const pickedIdx = candidates[Math.floor(Math.random() * candidates.length)];
    return {
      id: this.ids[pickedIdx],
      word: this.words[pickedIdx],
      domain: this.domain[pickedIdx],
      gloss: this.gloss[pickedIdx],
    };
  }

  /**
   * Return full inspector payload for an entry by numeric ID or word string.
   */
  getWord(idOrWord) {
    let idx = undefined;
    if (typeof idOrWord === "number") {
      idx = this.idToIdx.get(idOrWord);
    } else {
      const raw = String(idOrWord ?? "").trim();
      if (!raw) return null;
      if (/^\d+$/.test(raw)) {
        idx = this.idToIdx.get(Number(raw));
      }
      if (idx === undefined) {
        const wid = this.wordToId.get(raw.toLowerCase());
        if (wid !== undefined) {
          idx = this.idToIdx.get(wid);
        }
      }
    }
    if (idx === undefined) return null;

    const z = this.zipf[idx];
    const [rarity, rarityLabel] = rarityFromZipf(z);
    const categories = [];
    const domIdxs = this._entryDomainIndices[idx];
    if (domIdxs) {
      for (const d of domIdxs) categories.push(this._domainNames[d]);
    }

    return {
      id: this.ids[idx],
      word: this.words[idx],
      pos: this.pos[idx],
      ngrams: this.ngrams[idx],
      zipf: roundTo(z, 2),
      rarity,
      rarity_label: rarityLabel,
      syllables: this.syllables[idx],
      length: this.length[idx],
      gloss: this.gloss[idx],
      glosses: this.glosses[idx].slice(),
      domain: this.domain[idx],
      categories,
      neighbors: this.neighbors[idx].map((nIdx) => ({
        id: this.ids[nIdx],
        word: this.words[nIdx],
      })),
    };
  }
}

// ---------------------------------------------------------------------------
// ONNX Runtime Web WASM Embedder (CLS pooling + L2 norm + LRU cache)
// ---------------------------------------------------------------------------

export class WasmOnnxEmbedder {
  constructor(ort, session, tokenizer, { cacheSize = 2048 } = {}) {
    this.ort = ort;
    this.session = session;
    this.tokenizer = tokenizer;
    this.cacheSize = Math.max(0, cacheSize);
    this._cache = new Map();
    this._inputNames = new Set(session.inputNames || ["input_ids", "attention_mask", "token_type_ids"]);
    this._outputName = (session.outputNames && session.outputNames[0]) || "last_hidden_state";
    this._queue = Promise.resolve();
  }

  async _runBatch(texts, maxLength) {
    const { inputIds, attentionMask, tokenTypeIds, dims } = this.tokenizer.encodeBatch(
      texts,
      maxLength
    );
    const [batchSize, seqLen] = dims;
    const feeds = {};
    if (this._inputNames.has("input_ids")) {
      feeds.input_ids = new this.ort.Tensor("int64", inputIds, dims);
    }
    if (this._inputNames.has("attention_mask")) {
      feeds.attention_mask = new this.ort.Tensor("int64", attentionMask, dims);
    }
    if (this._inputNames.has("token_type_ids")) {
      feeds.token_type_ids = new this.ort.Tensor("int64", tokenTypeIds, dims);
    }

    const outputs = await this.session.run(feeds);
    const tensor = outputs[this._outputName] || Object.values(outputs)[0];
    const data = tensor.data;
    const outDims = tensor.dims;

    const results = new Array(batchSize);
    if (outDims.length === 3) {
      const dim = outDims[2];
      const stride = outDims[1] * dim;
      for (let b = 0; b < batchSize; b++) {
        const start = b * stride; // CLS token is index 0
        results[b] = l2NormalizeVec(data.subarray(start, start + dim));
      }
    } else {
      const dim = outDims[outDims.length - 1];
      for (let b = 0; b < batchSize; b++) {
        const start = b * dim;
        results[b] = l2NormalizeVec(data.subarray(start, start + dim));
      }
    }
    return results;
  }

  async embed(texts, maxLength = 64) {
    if (!Array.isArray(texts) || texts.length === 0) return [];
    const maxLen = Math.max(4, Math.trunc(maxLength));
    const results = new Array(texts.length);
    const missingTexts = [];
    const missingMap = new Map();

    for (let i = 0; i < texts.length; i++) {
      const text = String(texts[i] ?? "");
      const key = `${maxLen}:${text}`;
      if (this.cacheSize > 0 && this._cache.has(key)) {
        const val = this._cache.get(key);
        this._cache.delete(key);
        this._cache.set(key, val);
        results[i] = val;
      } else {
        let positions = missingMap.get(key);
        if (!positions) {
          positions = [];
          missingMap.set(key, positions);
          missingTexts.push(text);
        }
        positions.push(i);
      }
    }

    if (missingTexts.length > 0) {
      // Serialize ONNX session.run calls cleanly (single-threaded WASM safety)
      const computed = await (this._queue = this._queue.then(
        () => this._runBatch(missingTexts, maxLen),
        () => this._runBatch(missingTexts, maxLen)
      ));

      for (let i = 0; i < missingTexts.length; i++) {
        const text = missingTexts[i];
        const key = `${maxLen}:${text}`;
        const vec = computed[i];
        const positions = missingMap.get(key);
        for (const p of positions) results[p] = vec;
        if (this.cacheSize > 0) {
          this._cache.set(key, vec);
          while (this._cache.size > this.cacheSize) {
            const oldestKey = this._cache.keys().next().value;
            this._cache.delete(oldestKey);
          }
        }
      }
    }

    return results;
  }
}

// ---------------------------------------------------------------------------
// Browser Web Worker Runtime (Cache API + Streaming Progress + Data-First Boot)
// ---------------------------------------------------------------------------

const IS_WEB_WORKER =
  typeof self !== "undefined" &&
  typeof self.postMessage === "function" &&
  typeof WorkerGlobalScope !== "undefined" &&
  self instanceof WorkerGlobalScope;

if (IS_WEB_WORKER) {
  let engine = null;
  let initPromise = null;

  function emitProgress(phase, pct, detail) {
    self.postMessage({
      type: "progress",
      phase,
      pct: Math.max(0, Math.min(100, Math.round(pct))),
      detail,
    });
  }

  async function openCacheSafe() {
    try {
      if (typeof caches !== "undefined" && caches && typeof caches.open === "function") {
        return await caches.open(CACHE_NAME);
      }
    } catch {
      // Private browsing / opaque origin fallback
    }
    return null;
  }

  async function fetchCachedBytes(relPath, onChunkProgress) {
    const url = new URL(relPath, import.meta.url).href;
    const cache = await openCacheSafe();

    if (cache) {
      try {
        const hit = await cache.match(url);
        if (hit && hit.ok) {
          const ab = await hit.arrayBuffer();
          if (onChunkProgress) onChunkProgress(ab.byteLength, ab.byteLength);
          return new Uint8Array(ab);
        }
      } catch {
        // Fallback to network fetch
      }
    }

    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch ${relPath} (HTTP ${resp.status})`);
    }

    const contentLength = Number(resp.headers.get("content-length") || 0);
    let bytes;
    if (resp.body && typeof resp.body.getReader === "function") {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          received += value.byteLength;
          if (onChunkProgress) onChunkProgress(received, contentLength);
        }
      }
      bytes = new Uint8Array(received);
      let offset = 0;
      for (const ch of chunks) {
        bytes.set(ch, offset);
        offset += ch.byteLength;
      }
    } else {
      const ab = await resp.arrayBuffer();
      bytes = new Uint8Array(ab);
      if (onChunkProgress) onChunkProgress(bytes.byteLength, bytes.byteLength);
    }

    if (cache) {
      try {
        const cacheResp = new Response(bytes, {
          status: 200,
          headers: {
            "Content-Type": resp.headers.get("content-type") || "application/octet-stream",
            "Content-Length": String(bytes.byteLength),
          },
        });
        await cache.put(url, cacheResp);
      } catch {
        // Ignore storage quota errors
      }
    }

    return bytes;
  }

  async function loadOrtModule() {
    const candidates = [
      "./vendor/ort/ort.wasm.min.mjs",
      "./vendor/ort/ort.wasm.bundle.min.mjs",
      "./vendor/ort/ort.min.mjs",
    ];
    let lastErr = null;
    for (const rel of candidates) {
      try {
        const mod = await import(rel);
        const ort = mod.InferenceSession ? mod : mod.default || mod;
        if (ort && ort.InferenceSession) return ort;
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error("Could not load onnxruntime-web module from ./vendor/ort/");
  }

  async function initOnnxEmbedder(activeEngine) {
    try {
      emitProgress("model", 5, "Loading encoder…");
      const [ort, tokBytes, modelBytes] = await Promise.all([
        loadOrtModule(),
        fetchCachedBytes("./model/tokenizer.json"),
        fetchCachedBytes("./model/model_quantized.onnx", (rec, tot) => {
          const frac = tot > 0 ? Math.min(1, rec / tot) : 0.5;
          emitProgress("model", 10 + frac * 75, "Loading encoder…");
        }),
      ]);

      emitProgress("model", 88, "Loading encoder…");
      const tokJson = JSON.parse(new TextDecoder("utf-8").decode(tokBytes));
      const tokenizer = new WordPieceTokenizer(tokJson);

      ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });

      const embedder = new WasmOnnxEmbedder(ort, session, tokenizer, { cacheSize: 2048 });
      activeEngine.setEmbedder(embedder);
      emitProgress("model_ready", 100, "Ready");
      self.postMessage({ type: "model_ready", ready: true });
      return embedder;
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      emitProgress("model_ready", 100, "Ready");
      self.postMessage({ type: "model_ready", ready: false, error: msg });
      return null;
    }
  }

  async function initEngine() {
    if (engine) return engine;
    if (initPromise) return initPromise;

    initPromise = (async () => {
      emitProgress("data", 2, "Loading…");

      // Weighted byte progress across the 6 data files (~53.2 MB total)
      const assetDefs = [
        { key: "meta", path: "./data/meta.json", est: 2641 },
        { key: "compass", path: "./data/compass.json", est: 13061 },
        { key: "domains", path: "./data/domains.bin.gz", est: 1966654 },
        { key: "graph", path: "./data/bidir_graph.bin.gz", est: 5373446 },
        { key: "lexicon", path: "./data/lexicon.json.gz", est: 7067939 },
        { key: "vecs", path: "./data/gloss_vecs.int8.bin", est: 38800016 },
      ];

      const progressMap = new Map();
      for (const a of assetDefs) {
        progressMap.set(a.key, { rec: 0, tot: a.est });
      }

      let lastPct = -1;
      const reportDataProgress = () => {
        let sumRec = 0;
        let sumTot = 0;
        for (const p of progressMap.values()) {
          sumRec += Math.min(p.rec, p.tot);
          sumTot += p.tot;
        }
        const pct = Math.min(90, Math.round((sumRec / Math.max(1, sumTot)) * 90));
        if (pct !== lastPct) {
          lastPct = pct;
          emitProgress("data", pct, "Loading…");
        }
      };

      const rawMap = {};
      await Promise.all(
        assetDefs.map(async (a) => {
          rawMap[a.key] = await fetchCachedBytes(a.path, (rec, tot) => {
            const entry = progressMap.get(a.key);
            entry.rec = rec;
            if (tot > 0) entry.tot = tot;
            reportDataProgress();
          });
        })
      );

      emitProgress("data", 92, "Loading…");
      const decoder = new TextDecoder("utf-8");

      const [lexBytes, domBytes, graphBytes] = await Promise.all([
        maybeDecompressGzip(rawMap.lexicon),
        maybeDecompressGzip(rawMap.domains),
        maybeDecompressGzip(rawMap.graph),
      ]);

      const meta = JSON.parse(decoder.decode(rawMap.meta));
      const compass = JSON.parse(decoder.decode(rawMap.compass));
      const lexicon = JSON.parse(decoder.decode(lexBytes));
      const glossVecs = parseGlossVecsBin(rawMap.vecs);
      const domains = parseDomainsBin(domBytes);
      const graph = parseBidirGraphBin(graphBytes);

      const built = new StaticLexiconEngine({
        lexicon,
        glossVecs,
        domains,
        graph,
        compass,
        meta,
      });

      engine = built;
      emitProgress("data_ready", 100, "Ready");

      // Kick off ONNX WASM encoder loading right after data is ready (non-blocking for first search!)
      const modelPromise = initOnnxEmbedder(built);
      built.setEmbedderReadyPromise(modelPromise);

      return built;
    })();

    return initPromise;
  }

  self.onmessage = async (event) => {
    const msg = event.data || {};
    const { id, type, payload } = msg;

    try {
      if (type === "init") {
        const eng = await initEngine();
        self.postMessage({ id, ok: true, data: eng.stats() });
        return;
      }

      const eng = await initEngine();
      if (type === "stats") {
        self.postMessage({ id, ok: true, data: eng.stats() });
      } else if (type === "search") {
        const result = await eng.search(payload || {});
        self.postMessage({ id, ok: true, data: result });
      } else if (type === "word") {
        const detail = eng.getWord(payload && payload.idOrWord !== undefined ? payload.idOrWord : payload);
        if (!detail) {
          self.postMessage({ id, ok: false, error: "Word not found" });
        } else {
          self.postMessage({ id, ok: true, data: detail });
        }
      } else if (type === "random") {
        const picked = eng.randomWord(payload || {});
        if (!picked) {
          self.postMessage({ id, ok: false, error: "No random word available" });
        } else {
          self.postMessage({ id, ok: true, data: picked });
        }
      } else {
        self.postMessage({ id, ok: false, error: `Unknown worker message type: ${type}` });
      }
    } catch (err) {
      self.postMessage({
        id,
        ok: false,
        error: err && err.message ? err.message : String(err),
      });
    }
  };
}
