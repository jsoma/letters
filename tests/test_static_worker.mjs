import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import { loadTokenizer } from "../dist/wordpiece.js";
import {
  StaticLexiconEngine,
  dotInt8Row,
  l2NormalizeVec,
  maybeDecompressGzip,
  parseBidirGraphBin,
  parseDomainsBin,
  parseGlossVecsBin,
} from "../dist/worker.js";
import {
  OPENROUTER_KEY_STORAGE,
  OPENROUTER_MODEL_STORAGE,
  buildOpenRouterPrompt,
  checkRegistryAvailability,
  normalizePackageName,
  parseOpenRouterAngles,
} from "../dist/app.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const DIST_DIR = path.join(REPO_ROOT, "dist");
const VENV_PYTHON = path.join(REPO_ROOT, ".venv", "bin", "python");

// ---------------------------------------------------------------------------
// Synthetic Binary Fixture Builders
// ---------------------------------------------------------------------------

function encodeGlossVecsBin(floatRows, dim) {
  const count = floatRows.length;
  const headerLen = 16;
  const scalesLen = count * 4;
  const dataLen = count * dim;
  const buf = new ArrayBuffer(headerLen + scalesLen + dataLen);
  const bytes = new Uint8Array(buf);
  const dv = new DataView(buf);

  bytes[0] = "L".charCodeAt(0);
  bytes[1] = "X".charCodeAt(0);
  bytes[2] = "V".charCodeAt(0);
  bytes[3] = "1".charCodeAt(0);
  dv.setUint32(4, count, true);
  dv.setUint32(8, dim, true);
  dv.setUint32(12, 0, true);

  const scales = new Float32Array(buf, headerLen, count);
  const qvecs = new Int8Array(buf, headerLen + scalesLen, count * dim);

  for (let i = 0; i < count; i++) {
    const row = l2NormalizeVec(floatRows[i]);
    let maxAbs = 1e-8;
    for (let j = 0; j < dim; j++) {
      const a = Math.abs(row[j]);
      if (a > maxAbs) maxAbs = a;
    }
    scales[i] = maxAbs;
    const inv = 127.0 / maxAbs;
    const base = i * dim;
    for (let j = 0; j < dim; j++) {
      const q = Math.max(-127, Math.min(127, Math.round(row[j] * inv)));
      qvecs[base + j] = q;
    }
  }
  return new Uint8Array(buf);
}

function encodeDomainsBin({ names, counts, dim, memberOffsets, memberIds, centroids }) {
  const meta = {
    names,
    counts,
    dim,
    member_offsets: memberOffsets,
    member_ids_len: memberIds.length,
  };
  const metaBytes = new TextEncoder().encode(JSON.stringify(meta));
  const alignedOffset = (4 + metaBytes.length + 3) & ~3;
  const membersBytesLen = memberIds.length * 4;
  const centroidsBytesLen = centroids.length * 4;

  const buf = new ArrayBuffer(alignedOffset + membersBytesLen + centroidsBytesLen);
  const out = new Uint8Array(buf);
  const dv = new DataView(buf);
  dv.setUint32(0, metaBytes.length, true);
  out.set(metaBytes, 4);
  new Uint32Array(buf, alignedOffset, memberIds.length).set(memberIds);
  new Float32Array(buf, alignedOffset + membersBytesLen, centroids.length).set(centroids);
  return out;
}

function encodeBidirGraphBin(n, indptr, indices, weights) {
  const nnz = indices.length;
  const buf = new ArrayBuffer(16 + (n + 1) * 4 + nnz * 4 + nnz * 4);
  const out = new Uint8Array(buf);
  const dv = new DataView(buf);

  out[0] = "L".charCodeAt(0);
  out[1] = "X".charCodeAt(0);
  out[2] = "G".charCodeAt(0);
  out[3] = "1".charCodeAt(0);
  dv.setUint32(4, n, true);
  dv.setUint32(8, nnz, true);
  dv.setUint32(12, 0, true);

  new Uint32Array(buf, 16, n + 1).set(indptr);
  new Uint32Array(buf, 16 + (n + 1) * 4, nnz).set(indices);
  new Float32Array(buf, 16 + (n + 1 + nnz) * 4, nnz).set(weights);
  return out;
}

async function gzipBytes(bytes) {
  const cs = new CompressionStream("gzip");
  const stream = new Blob([bytes]).stream().pipeThrough(cs);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Create a clean 8-dim synthetic fixture exercising all 6 zero-LLM levers + LLM angles.
 * Basis axes:
 *   0: accounting / bookkeeping
 *   1: tactile paper / bookbinding
 *   2: nautical / maritime
 *   3: botanical / moss / river
 *   4: corporate / finance jargon
 *   5: stone / masonry (secondary sense of "ledger": flat stone slab)
 *   6: typography / ink craft
 *   7: music / acoustics
 */
function buildSyntheticFixture() {
  const dim = 8;
  const entries = [
    // 0: seed word "ledger" (has 2 distinct senses!)
    {
      word: "ledger",
      pos: 0,
      ngrams: 1,
      zipf: 4.1,
      syllables: 2,
      domain: "accounting",
      glosses: [
        "A book for keeping accounting records.",
        "A flat stone slab laid horizontally over a grave or in masonry.",
      ],
      vec: [0.95, 0.25, 0.05, 0.0, 0.2, 0.0, 0.05, 0.0],
      neighbors: [4],
    },
    // 1: close accounting synonym
    {
      word: "journal",
      pos: 0,
      ngrams: 1,
      zipf: 4.7,
      syllables: 2,
      domain: "accounting",
      glosses: ["A chronological record of financial transactions."],
      vec: [0.96, 0.15, 0.0, 0.0, 0.22, 0.0, 0.05, 0.0],
      neighbors: [],
    },
    // 2: morphological prefix clone of "ledger"
    {
      word: "ledgerbook",
      pos: 0,
      ngrams: 1,
      zipf: 2.3,
      syllables: 3,
      domain: "accounting",
      glosses: ["A bound ledger book for accounts."],
      vec: [0.95, 0.2, 0.0, 0.0, 0.1, 0.0, 0.05, 0.0],
      neighbors: [],
    },
    // 3: tactile bookbinding craft noun
    {
      word: "vellum",
      pos: 0,
      ngrams: 1,
      zipf: 2.7,
      syllables: 2,
      domain: "bookbinding",
      glosses: ["Fine calfskin parchment used for binding manuscripts."],
      vec: [0.35, 0.9, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0],
      neighbors: [],
    },
    // 4: 1-hop Wiktionary neighbor of "ledger" (tactile + typography)
    {
      word: "folio",
      pos: 0,
      ngrams: 1,
      zipf: 3.1,
      syllables: 3,
      domain: "bookbinding",
      glosses: ["A folded sheet of paper forming two leaves in a bound book."],
      vec: [0.45, 0.72, 0.0, 0.0, 0.0, 0.0, 0.52, 0.0],
      neighbors: [0, 5],
    },
    // 5: 2-hop Wiktionary neighbor via folio -> colophon
    {
      word: "colophon",
      pos: 0,
      ngrams: 1,
      zipf: 2.1,
      syllables: 3,
      domain: "typography",
      glosses: ["A printer's emblem or inscription at the end of a book."],
      vec: [0.22, 0.45, 0.0, 0.0, 0.0, 0.0, 0.86, 0.0],
      neighbors: [4],
    },
    // 6: corporate jargon noun (target for steer_away / repel)
    {
      word: "synergy",
      pos: 0,
      ngrams: 1,
      zipf: 4.5,
      syllables: 3,
      domain: "corporate",
      glosses: ["Corporate alignment metric for business management."],
      vec: [0.35, 0.0, 0.0, 0.0, 0.93, 0.0, 0.0, 0.0],
      neighbors: [],
    },
    // 7: nautical noun (target for domain selection / steer_toward)
    {
      word: "sextant",
      pos: 0,
      ngrams: 1,
      zipf: 2.8,
      syllables: 2,
      domain: "nautical",
      glosses: ["A brass maritime instrument for measuring celestial angles."],
      vec: [0.25, 0.2, 0.92, 0.0, 0.0, 0.0, 0.0, 0.0],
      neighbors: [],
    },
    // 8: masonry stone slab (matches sense 2 of "ledger"!)
    {
      word: "ashlar",
      pos: 0,
      ngrams: 1,
      zipf: 1.9,
      syllables: 2,
      domain: "masonry",
      glosses: ["Finely dressed cut stone blocks used in flat masonry courses."],
      vec: [0.05, 0.1, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0],
      neighbors: [],
    },
    // 9: multi-word phrase (ngrams=2, pos="phrase")
    {
      word: "day book",
      pos: 4,
      ngrams: 2,
      zipf: 2.6,
      syllables: 2,
      domain: "bookbinding",
      glosses: ["A daily shop book recording work and receipts."],
      vec: [0.55, 0.65, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
      neighbors: [],
    },
    // 10: adjective
    {
      word: "parchmenty",
      pos: 1,
      ngrams: 1,
      zipf: 1.8,
      syllables: 3,
      domain: "bookbinding",
      glosses: ["Resembling dry parchment paper."],
      vec: [0.2, 0.94, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
      neighbors: [],
    },
    // 11: typography anchor 2 (for 2nd-best anchor scoring)
    {
      word: "linotype",
      pos: 0,
      ngrams: 1,
      zipf: 2.4,
      syllables: 3,
      domain: "typography",
      glosses: ["A hot-metal typesetting machine casting lines of lead type."],
      vec: [0.15, 0.3, 0.0, 0.0, 0.0, 0.0, 0.94, 0.0],
      neighbors: [],
    },
    // 12..15: same-stem family to test stem-diversity deferral & pagination stability
    {
      word: "craftwork",
      pos: 0,
      ngrams: 1,
      zipf: 2.9,
      syllables: 2,
      domain: "bookbinding",
      glosses: ["Handmade workshop craft goods."],
      vec: [0.4, 0.85, 0.0, 0.0, 0.0, 0.0, 0.15, 0.0],
      neighbors: [],
    },
    {
      word: "craftsman",
      pos: 0,
      ngrams: 1,
      zipf: 3.4,
      syllables: 2,
      domain: "bookbinding",
      glosses: ["A skilled artisan working by hand."],
      vec: [0.39, 0.85, 0.0, 0.0, 0.0, 0.0, 0.15, 0.0],
      neighbors: [],
    },
    {
      word: "craftroom",
      pos: 0,
      ngrams: 1,
      zipf: 2.5,
      syllables: 2,
      domain: "bookbinding",
      glosses: ["A room equipped for craft work."],
      vec: [0.38, 0.85, 0.0, 0.0, 0.0, 0.0, 0.15, 0.0],
      neighbors: [],
    },
    {
      word: "barge",
      pos: 0,
      ngrams: 1,
      zipf: 3.5,
      syllables: 1,
      domain: "nautical",
      glosses: ["A flat-bottomed river and canal freight boat."],
      vec: [0.22, 0.18, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
      neighbors: [],
    },
  ];

  const lexicon = {
    count: entries.length,
    pos_names: ["noun", "adj", "verb", "adv", "phrase"],
    words: entries.map((e) => e.word),
    pos: entries.map((e) => e.pos),
    ngrams: entries.map((e) => e.ngrams),
    zipf: entries.map((e) => e.zipf),
    syllables: entries.map((e) => e.syllables),
    domain: entries.map((e) => e.domain),
    glosses: entries.map((e) => e.glosses),
    neighbors: entries.map((e) => e.neighbors),
  };

  const glossVecsBin = encodeGlossVecsBin(
    entries.map((e) => Float32Array.from(e.vec)),
    dim
  );
  const glossVecs = parseGlossVecsBin(glossVecsBin);

  // Build domains binary: accounting (0,1,2), bookbinding (3,4,9,10,12,13,14), nautical (7,15), typography (5,11), masonry (8), corporate (6)
  const domDefs = [
    { name: "accounting", members: [0, 1, 2], centroid: [0.97, 0.18, 0, 0, 0.15, 0, 0.05, 0] },
    { name: "bookbinding", members: [3, 4, 9, 10, 12, 13, 14], centroid: [0.38, 0.9, 0, 0, 0, 0, 0.2, 0] },
    { name: "nautical", members: [7, 15], centroid: [0.23, 0.19, 0.95, 0, 0, 0, 0, 0] },
    { name: "typography", members: [5, 11], centroid: [0.18, 0.35, 0, 0, 0, 0, 0.92, 0] },
    { name: "masonry", members: [8], centroid: [0.05, 0.1, 0, 0, 0, 0.99, 0, 0] },
    { name: "corporate", members: [6], centroid: [0.3, 0, 0, 0, 0.95, 0, 0, 0] },
  ];
  const memberOffsets = [0];
  const memberIds = [];
  const centroids = new Float32Array(domDefs.length * dim);
  domDefs.forEach((d, idx) => {
    memberIds.push(...d.members);
    memberOffsets.push(memberIds.length);
    centroids.set(l2NormalizeVec(Float32Array.from(d.centroid)), idx * dim);
  });

  const domainsBin = encodeDomainsBin({
    names: domDefs.map((d) => d.name),
    counts: domDefs.map((d) => d.members.length),
    dim,
    memberOffsets,
    memberIds,
    centroids,
  });
  const domains = parseDomainsBin(domainsBin);

  // Build bidirectional CSR graph: 0 <-> 4 <-> 5
  const n = entries.length;
  const adj = Array.from({ length: n }, () => []);
  const addUndir = (u, v) => {
    adj[u].push(v);
    adj[v].push(u);
  };
  addUndir(0, 4);
  addUndir(4, 5);

  const indptr = [0];
  const gIndices = [];
  const gWeights = [];
  for (let u = 0; u < n; u++) {
    const nbrs = Array.from(new Set(adj[u])).sort((a, b) => a - b);
    for (const v of nbrs) {
      gIndices.push(v);
      const w = (adj[u].length + 15) ** -0.5 * (adj[v].length + 15) ** -0.5;
      gWeights.push(w);
    }
    indptr.push(gIndices.length);
  }
  const graphBin = encodeBidirGraphBin(n, indptr, gIndices, gWeights);
  const graph = parseBidirGraphBin(graphBin);

  const compass = {
    dim,
    axes: [
      { id: "tactile", label: "Tactile", vec: [0, 0.95, 0, 0, -0.3, 0, 0.1, 0] },
      { id: "nautical", label: "Nautical", vec: [0, 0, 1, 0, 0, 0, 0, 0] },
    ],
  };

  // Deterministic fake embedder mapping text cues to our 8-dim semantic basis
  const fakeEmbedder = {
    async embed(texts) {
      return texts.map((raw) => {
        const t = String(raw || "").toLowerCase();
        const v = new Float32Array(dim);
        if (t.includes("stone") || t.includes("masonry") || t.includes("grave")) v[5] += 1.0;
        if (t.includes("nautical") || t.includes("maritime") || t.includes("brass")) v[2] += 1.0;
        if (t.includes("corporate") || t.includes("business") || t.includes("crypto")) v[4] += 1.0;
        if (t.includes("paper") || t.includes("craft") || t.includes("leather") || t.includes("book")) v[1] += 1.0;
        if (t.includes("type") || t.includes("ink") || t.includes("print") || t.includes("colophon")) v[6] += 1.0;
        if (t.includes("accounting") || t.includes("record") || t.includes("financial")) v[0] += 1.0;
        if (v.every((x) => x === 0)) v[0] = 1.0;
        return l2NormalizeVec(v);
      });
    },
  };

  const engine = new StaticLexiconEngine({
    lexicon,
    glossVecs,
    domains,
    graph,
    compass,
    meta: { count: entries.length, dim, domains_count: domDefs.length },
    embedder: fakeEmbedder,
  });

  return { engine, glossVecsBin, domainsBin, graphBin, entries, dim };
}

// ---------------------------------------------------------------------------
// 1. WordPiece Tokenization Parity vs Python HuggingFace `tokenizers`
// ---------------------------------------------------------------------------

test("wordpiece.js achieves 100% exact token-ID match vs Python tokenizers on 25+ inputs", () => {
  const tokenizerPath = path.join(DIST_DIR, "model", "tokenizer.json");
  assert.ok(fs.existsSync(tokenizerPath), `Missing ${tokenizerPath}`);
  assert.ok(fs.existsSync(VENV_PYTHON), `Missing ${VENV_PYTHON}`);

  const tok = loadTokenizer(fs.readFileSync(tokenizerPath, "utf8"));

  const samples = [
    "ledger",
    "café",
    "CAFÉ",
    "naïve façade résumé",
    "crème brûlée",
    "old-world craft & co.",
    "don't stop: 100% pure (A+B=C)",
    "日本語 test",
    "em—dash and en–dash… “quoted” ‘single’",
    "supercalifragilisticexpialidocious",
    "A book for keeping financial accounts; a journal or register.",
    "$100 + €50 < £200 | ~approx^2",
    "constructor __proto__ toString valueOf",
    "   multiple   spaces\t\nand\r\nlines   ",
    "a".repeat(105),
    "coöperate über-cool Ångström",
    "tactile craft: leather, paper, wood, metal, cloth",
    "bookbinding, parchment, vellum, iron-gall ink",
    "",
    "   ",
    "123-456/789_0",
    "word ".repeat(80),
    "piñata jalapeño señor",
    "ﬁancé ﬀ",
    "e\u0301clair",
    "A flat stone slab laid horizontally over a grave.",
  ];

  const pyScript = `
import json, sys, tokenizers
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]).compile()
samples = json.loads(sys.argv[2])
encs = tok.encode_batch(samples, truncation=tokenizers.Truncation(max_length=64))
print(json.dumps([e.ids for e in encs]))
`;
  const pyOut = execFileSync(VENV_PYTHON, ["-c", pyScript, tokenizerPath, JSON.stringify(samples)], {
    encoding: "utf8",
  });
  const expectedIds = JSON.parse(pyOut);

  assert.equal(expectedIds.length, samples.length);
  for (let i = 0; i < samples.length; i++) {
    const enc = tok.encode(samples[i], 64);
    assert.ok(enc.inputIds instanceof BigInt64Array);
    assert.ok(enc.attentionMask instanceof BigInt64Array);
    assert.ok(enc.tokenTypeIds instanceof BigInt64Array);
    assert.deepEqual(enc.ids, expectedIds[i], `Token mismatch on sample[${i}]: ${samples[i]}`);
    assert.equal(enc.inputIds.length, expectedIds[i].length);
    assert.equal(enc.inputIds[0], 101n);
    assert.equal(enc.inputIds[enc.inputIds.length - 1], 102n);
  }

  // Verify encodeBatch padding & attentionMask
  const batch = tok.encodeBatch(["ledger", "old-world craft & co."], 64);
  assert.equal(batch.dims[0], 2);
  assert.equal(batch.dims[1], expectedIds[5].length);
  assert.equal(batch.attentionMask[0], 1n);
  assert.equal(batch.attentionMask[batch.dims[1] - 1], 0n); // padded tail of short row 0
  assert.equal(batch.inputIds[batch.dims[1] - 1], 0n); // [PAD] = 0
});

// ---------------------------------------------------------------------------
// 2. Binary Asset Decoding & Int8 Dot-Product Accuracy
// ---------------------------------------------------------------------------

test("binary int8 LXV1, gzipped domains.bin, and gzipped LXG1 graph decode accurately", async () => {
  const { glossVecsBin, domainsBin, graphBin, entries, dim } = buildSyntheticFixture();

  // Int8 decoding & dot-product accuracy vs exact float32 reference
  const parsedVecs = parseGlossVecsBin(glossVecsBin);
  assert.equal(parsedVecs.count, entries.length);
  assert.equal(parsedVecs.dim, dim);

  const q = l2NormalizeVec(Float32Array.from([0.4, 0.6, 0.2, 0.0, -0.3, 0.1, 0.5, 0.0]));
  for (let i = 0; i < entries.length; i++) {
    const exactRow = l2NormalizeVec(Float32Array.from(entries[i].vec));
    let exactDot = 0;
    for (let j = 0; j < dim; j++) exactDot += exactRow[j] * q[j];
    const int8Dot = dotInt8Row(parsedVecs.data, parsedVecs.scaleDiv127, dim, i, q);
    assert.ok(
      Math.abs(int8Dot - exactDot) < 0.015,
      `Row ${i} int8 dot error too large: got ${int8Dot}, expected ${exactDot}`
    );
  }

  // Gzip roundtrip + unaligned slice safety for domains.bin
  const domGz = await gzipBytes(domainsBin);
  const domInflated = await maybeDecompressGzip(domGz);
  const parsedDom = parseDomainsBin(domInflated);
  assert.equal(parsedDom.names.length, 6);
  assert.equal(parsedDom.names[1], "bookbinding");
  assert.equal(parsedDom.counts[1], 7);
  assert.equal(parsedDom.centroids.length, 6 * dim);

  // Also test raw (server auto-inflated) fallback
  const domRaw = await maybeDecompressGzip(domainsBin);
  assert.equal(parseDomainsBin(domRaw).names[0], "accounting");

  // Gzip roundtrip for bidir_graph.bin
  const graphGz = await gzipBytes(graphBin);
  const parsedGraph = parseBidirGraphBin(await maybeDecompressGzip(graphGz));
  assert.equal(parsedGraph.n, entries.length);
  assert.equal(parsedGraph.nnz, 4);
  assert.equal(parsedGraph.indptr[entries.length], 4);
});

// ---------------------------------------------------------------------------
// 3. Regex Pre-Filtering, Invalid Regex, and Time-Guard Timeout
// ---------------------------------------------------------------------------

test("regex pre-filter handles /pattern/i, invalid syntax, and time-guard timeout", async () => {
  const { engine } = buildSyntheticFixture();

  // Valid JS-style /pattern/i
  const valid = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    regex: "/^[a-z]{5,6}$/i",
    pos: ["noun"],
  });
  assert.equal(valid.regex_error, null);
  assert.ok(valid.total_matching > 0);
  for (const item of valid.items) {
    assert.match(item.word, /^[a-z]{5,6}$/i);
  }

  // Invalid regex
  const invalid = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    regex: "[unclosed",
  });
  assert.ok(typeof invalid.regex_error === "string" && invalid.regex_error.length > 0);
  assert.equal(invalid.total_matching, 0);
  assert.deepEqual(invalid.items, []);

  // ReDoS / budget-exceeded time guard using a synthetic long word and pathological pattern
  const longWord = "a".repeat(26) + "!";
  const redosFixture = buildSyntheticFixture();
  redosFixture.engine.words[1] = longWord;
  const timedOut = await redosFixture.engine.search({
    seeds: [],
    regex: "(a+)+$",
    regex_budget_ms: 15,
  });
  assert.ok(
    typeof timedOut.regex_error === "string" && timedOut.regex_error.toLowerCase().includes("timed out"),
    `Expected timeout error, got: ${JSON.stringify(timedOut)}`
  );
  assert.equal(timedOut.total_matching, 0);
});

// ---------------------------------------------------------------------------
// 4. Search Engine Parity: All 6 Zero-LLM Levers, Angles, Repel, POS, Pagination
// ---------------------------------------------------------------------------

test("search engine supports senses, steer_toward/away, compass, domains, PPR, repel, angles, POS union, and pagination", async () => {
  const { engine } = buildSyntheticFixture();

  // 4a. Sense selection: sense 1 of "ledger" ("flat stone slab") should surface "ashlar" at #1
  const sense0 = await engine.search({
    seeds: [{ text: "ledger", mode: "focus", sense_idx: 0 }],
    pos: ["noun"],
    lateral: 0.4,
  });
  assert.equal(sense0.focus_senses.word, "ledger");
  assert.equal(sense0.focus_senses.selected, 0);
  assert.equal(sense0.focus_senses.senses.length, 2);

  const sense1 = await engine.search({
    seeds: [{ text: "ledger", mode: "focus", sense_idx: 1 }],
    pos: ["noun"],
    lateral: 0.0,
  });
  assert.equal(sense1.focus_senses.selected, 1);
  assert.equal(sense1.items[0].word, "ashlar");

  // 4b. Typed steer_toward & steer_away
  const steered = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    steer_toward: "nautical maritime brass",
    steer_away: "corporate business",
    pos: ["noun"],
    lateral: 0.4,
  });
  const topWordsSteered = steered.items.slice(0, 3).map((i) => i.word);
  assert.ok(
    topWordsSteered.includes("sextant") || topWordsSteered.includes("barge"),
    `Expected nautical candidate near top, got ${topWordsSteered.join(", ")}`
  );

  // 4c. Compass preset ("tactile") boosts physical craft over corporate jargon
  const tactile = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    compass: "tactile",
    pos: ["noun"],
    lateral: 0.5,
  });
  const vellumRank = tactile.items.findIndex((i) => i.word === "vellum");
  const synergyRank = tactile.items.findIndex((i) => i.word === "synergy");
  assert.ok(vellumRank >= 0 && vellumRank < synergyRank, "tactile compass should rank vellum well above synergy");

  // 4d. Suggested domains exclude seed's own domain ("accounting"); explicit domain boosts members with origin="domain"
  assert.ok(
    !sense0.suggested_domains.some((d) => d.name.toLowerCase() === "accounting"),
    "suggested_domains must exclude seed's own domain"
  );
  const nautDomain = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    domains: ["nautical"],
    pos: ["noun"],
    lateral: 0.4,
  });
  const sextantItem = nautDomain.items.find((i) => i.word === "sextant");
  assert.ok(sextantItem);
  assert.equal(sextantItem.origin, "domain");

  // 4e. Bidirectional PPR links 1-hop ("folio") and 2-hop ("colophon") neighbors with origin="link"
  const pprRes = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun"],
    lateral: 0.65,
  });
  const folioItem = pprRes.items.find((i) => i.word === "folio");
  assert.ok(folioItem);
  assert.equal(folioItem.origin, "link");

  // 4f. Gentle averaged Rocchio repel demotes repelled axis without wrecking orthogonal candidates
  const baseNoRepel = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun"],
    lateral: 0.3,
  });
  const withRepel = await engine.search({
    seeds: [
      { text: "ledger", mode: "focus" },
      { text: "synergy", mode: "repel" },
    ],
    pos: ["noun"],
    lateral: 0.3,
  });
  assert.ok(!withRepel.items.some((i) => i.word === "synergy"), "Repelled seed itself must be excluded");
  // "journal" has a small corporate component (0.22), while "vellum" has 0 corporate component
  const jBefore = baseNoRepel.items.find((i) => i.word === "journal").score;
  const jAfter = withRepel.items.find((i) => i.word === "journal").score;
  assert.ok(jAfter < jBefore, "Repel should reduce score of positively-correlated entries");

  // 4g. Seed-compound hiding drops "ledgerbook" by default; disabling it reveals it with prefix penalty
  assert.ok(
    !baseNoRepel.items.some((i) => i.word === "ledgerbook"),
    "Seed compound ledgerbook should be hidden when hide_seed_compounds defaults to true"
  );
  const withCompounds = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun"],
    lateral: 0.3,
    hide_seed_compounds: false,
  });
  const cloneScore = withCompounds.items.find((i) => i.word === "ledgerbook").score;
  assert.ok(cloneScore < jBefore - 0.1, "Shared-prefix clone ledgerbook should be penalized");

  // 4h. LLM {label, query} angles score with angle centroid + 2nd-best anchor and tag origin="angle"
  const angleRes = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    angles: [{ label: "Letterpress Printing", query: "colophon, linotype, ink" }],
    pos: ["noun"],
    lateral: 0.7,
  });
  const colophon = angleRes.items.find((i) => i.word === "colophon");
  assert.ok(colophon);
  assert.equal(colophon.origin, "angle");

  // 4i. Nouns + Phrases union includes both single-word nouns and multi-word phrase "day book"
  const unionRes = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun", "phrase"],
    lateral: 0.5,
  });
  assert.ok(unionRes.items.some((i) => i.word === "day book"));
  assert.ok(unionRes.items.some((i) => i.word === "vellum"));
  assert.ok(!unionRes.items.some((i) => i.word === "parchmenty"), "adj should be excluded from noun+phrase");

  // 4j. Stem-diversity window pagination: page1 + page2 === full slice, zero duplicates
  const full = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun"],
    lateral: 0.5,
    offset: 0,
    limit: 12,
  });
  const p1 = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun"],
    lateral: 0.5,
    offset: 0,
    limit: 5,
  });
  const p2 = await engine.search({
    seeds: [{ text: "ledger", mode: "focus" }],
    pos: ["noun"],
    lateral: 0.5,
    offset: 5,
    limit: 7,
  });
  assert.deepEqual(
    [...p1.items.map((i) => i.id), ...p2.items.map((i) => i.id)],
    full.items.map((i) => i.id)
  );
  // Also confirm "craft*" family members are separated by stem-diversity cooldown
  const craftPositions = full.items
    .map((it, idx) => (it.word.startsWith("craft") ? idx : -1))
    .filter((idx) => idx >= 0);
  if (craftPositions.length >= 2) {
    assert.ok(
      craftPositions[1] - craftPositions[0] >= 2,
      `Expected same-stem craft* words to be deferred, positions=${craftPositions}`
    );
  }

  // 4k. getWord lookup by ID and by word
  const detailByWord = engine.getWord("folio");
  assert.equal(detailByWord.word, "folio");
  assert.ok(detailByWord.neighbors.some((n) => n.word === "colophon"));
  assert.ok(detailByWord.categories.includes("bookbinding"));
  assert.equal(engine.getWord(detailByWord.id).word, "folio");
  assert.equal(engine.getWord("nonexistent_word_xyz"), null);
});

// ---------------------------------------------------------------------------
// 5. OpenRouter Prompt, JSON Parser & Direct CORS Availability Checker
// ---------------------------------------------------------------------------

test("OpenRouter prompt builder, JSON angle parser, and CORS availability checker", async () => {
  assert.equal(OPENROUTER_KEY_STORAGE, "wordsearch_openrouter_key");
  assert.equal(OPENROUTER_MODEL_STORAGE, "wordsearch_openrouter_model");

  const prompt = buildOpenRouterPrompt(
    [
      { text: "ledger", mode: "focus" },
      { text: "printing", mode: "pin" },
      { text: "crypto", mode: "repel" },
    ],
    8
  );
  assert.match(prompt, /ledger, printing/);
  assert.match(prompt, /Avoid concepts related to: crypto/);
  assert.match(prompt, /concrete adjacent domains/);
  assert.ok(!/workshop craft|hand tools|raw materials/i.test(prompt), "Prompt should not be biased toward craft");

  // Parse markdown-fenced JSON with leading bullets, duplicates, and seed repetition
  const rawLlm = [
    "```json",
    JSON.stringify([
      { label: "1. Bookbinding Tools", query: "awl, bone folder, press, linen thread, vellum" },
      { label: "Ledger", query: "should be excluded because it repeats seed" },
      { label: "Bookbinding Tools", query: "duplicate label should be skipped" },
      { label: "Shipwright Joinery", query: "caulking iron, oakum, adze, trunnel, tar" },
    ]),
    "```",
  ].join("\n");
  const parsed = parseOpenRouterAngles(rawLlm, new Set(["ledger"]), 8);
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].label, "Bookbinding Tools");
  assert.match(parsed[0].query, /bone folder/);
  assert.equal(parsed[1].label, "Shipwright Joinery");

  // Also parse wrapped object {angles: [...]}
  const wrapped = parseOpenRouterAngles(
    'Here you go: {"angles": [{"label": "Type Foundry", "query": "punch, matrix, lead, galley"}]}',
    new Set(),
    8
  );
  assert.equal(wrapped.length, 1);
  assert.equal(wrapped[0].label, "Type Foundry");

  // Slug normalization
  assert.equal(normalizePackageName("Day Book!"), "day-book");
  assert.equal(normalizePackageName("  Iron--Gall  "), "iron-gall");

  // Bounded-concurrency PyPI & npm CORS availability check
  let inFlight = 0;
  let peakInFlight = 0;
  const mockFetch = async (url) => {
    inFlight += 1;
    if (inFlight > peakInFlight) peakInFlight = inFlight;
    await new Promise((r) => setTimeout(r, 15));
    inFlight -= 1;
    if (url.includes("pypi.org/pypi/taken-pkg/json")) return { status: 200 };
    if (url.includes("registry.npmjs.org/taken-pkg")) return { status: 404 };
    if (url.includes("err-pkg")) throw new Error("network down");
    return { status: 404 };
  };

  const avail = await checkRegistryAvailability(
    ["taken-pkg", "free-a", "free-b", "free-c", "err-pkg"],
    { fetchImpl: mockFetch, concurrency: 4, timeoutMs: 2000 }
  );
  assert.ok(peakInFlight <= 4, `Expected concurrency <= 4, saw peak ${peakInFlight}`);
  assert.equal(avail["taken-pkg"].pypi, "taken");
  assert.equal(avail["taken-pkg"].npm, "free");
  assert.equal(avail["free-a"].pypi, "free");
  assert.equal(avail["free-a"].npm, "free");
  assert.equal(avail["err-pkg"].pypi, "unknown");
  assert.equal(avail["err-pkg"].npm, "unknown");
});

// ---------------------------------------------------------------------------
// 6. Randomize Jump Target (`engine.randomWord`)
// ---------------------------------------------------------------------------

test("engine.randomWord returns curated in-vocab jump targets and respects exclude_words", () => {
  const { engine } = buildSyntheticFixture();

  // In buildSyntheticFixture, entry 4 ("folio") has 2 neighbors [0, 5] and matches strict criteria.
  // Give entry 3 ("vellum") 2 neighbors as well so the strict pool has exactly ["vellum", "folio"].
  engine.neighbors[3] = [0, 4];
  engine._randomPool = null;

  const picked1 = engine.randomWord();
  assert.ok(picked1);
  assert.ok(["vellum", "folio"].includes(picked1.word), `Unexpected pick: ${picked1.word}`);
  assert.equal(typeof picked1.id, "number");
  assert.ok(picked1.domain.length > 0);
  assert.ok(picked1.gloss.length > 0);

  // Excluding "folio" must always return "vellum"
  for (let i = 0; i < 15; i++) {
    const picked = engine.randomWord({ exclude_words: ["folio"] });
    assert.equal(picked.word, "vellum");
  }

  // Excluding "vellum" (case-insensitive) must always return "folio"
  for (let i = 0; i < 15; i++) {
    const picked = engine.randomWord({ exclude_words: ["VELLUM"] });
    assert.equal(picked.word, "folio");
  }

  // Excluding everything falls back gracefully rather than returning null
  const fallback = engine.randomWord({ exclude_words: ["vellum", "folio"] });
  assert.ok(fallback && ["vellum", "folio"].includes(fallback.word));
});
