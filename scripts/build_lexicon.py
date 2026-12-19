#!/usr/bin/env python3
"""Build the Wiktionary lexicon SQLite DB and local ONNX BGE-small embeddings.

Streams Kaikki English Wiktionary JSONL.gz, filters and merges entries into
~85k unigrams + ~15k 2-3 word phrases, builds data/lexicon.db, and computes
L2-normalized float16 CLS embeddings for both glosses and bare words.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import wordfreq
from tokenizers import Padding, Tokenizer, Truncation

DEFAULT_KAIKKI_URL = (
    "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz"
)
DEFAULT_MODEL_DIR = (
    "/home/dev/.cache/huggingface/hub/"
    "models--qdrant--bge-small-en-v1.5-onnx-q/snapshots/"
    "52398278842ec682c6f32300af41344b1c0b0bb2"
)

WORD_RE = re.compile(r"^[A-Za-z](?:[A-Za-z0-9' -]*[A-Za-z0-9])?$")
WHITESPACE_RE = re.compile(r"\s+")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")

UNIGRAM_POS = {"noun", "adj", "verb", "adv"}
PHRASE_POS = {"noun", "adj", "phrase", "idiom"}
POS_PRIORITY = {"noun": 4, "adj": 3, "verb": 2, "adv": 1}
PHRASE_POS_BONUS = {"noun": 1.0, "adj": 0.45, "phrase": 0.2, "idiom": 0.35}

FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "but", "nor", "for", "yet", "so",
    "in", "on", "at", "to", "of", "by", "as", "up", "off", "out", "into",
    "onto", "from", "with", "over", "under", "about", "after", "before",
    "between", "through", "during", "without", "within", "against", "among",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "can", "could", "may", "might", "must",
    "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its", "we", "us", "our", "ours",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "not", "only", "own", "same", "than", "too", "very",
    "just", "now", "then", "here", "there", "if", "while", "because",
}

SKIP_SENSE_TAGS = {
    "form-of",
    "alt-of",
    "misspelling",
    "obsolete-form",
    "abbreviation",
    "initialism",
    "acronym",
}

SLANG_VULGAR_TAGS = {
    "vulgar",
    "slang",
    "offensive",
    "derogatory",
    "pejorative",
    "ethnic-slur",
}

SKIP_GLOSS_PREFIXES = (
    "plural of ",
    "past participle of ",
    "simple past of ",
    "present participle of ",
    "third-person singular ",
    "alternative spelling of ",
    "alternative form of ",
    "alternative letter-case form of ",
    "alternative capitalization of ",
    "inflection of ",
    "misspelling of ",
    "obsolete form of ",
    "obsolete spelling of ",
    "archaic form of ",
    "archaic spelling of ",
    "dated form of ",
    "dated spelling of ",
    "abbreviation of ",
    "initialism of ",
    "acronym of ",
    "short for ",
    "clipping of ",
    "comparative form of ",
    "superlative form of ",
    "simple past and past participle of ",
    "eye dialect spelling of ",
    "pronunciation spelling of ",
    "nonstandard spelling of ",
    "rare spelling of ",
    "uncommon spelling of ",
    "former name of ",
    "ellipsis of ",
    "used other than figuratively or idiomatically",
    "used other than as an idiom",
    "see ",
)

META_CAT_PREFIXES = (
    "english ",
    "entries ",
    "pages ",
    "terms ",
    "requests ",
    "rhymes",
    "words ",
    "all ",
    "links ",
    "articles ",
    "disambiguation",
    "lists ",
    "surnames",
    "given names",
    "place names",
    "male given names",
    "female given names",
    "unisex given names",
    "non-lemma",
    "lemmas",
    "lexemes",
    "redirects",
    "abbreviations",
    "acronyms",
    "initialisms",
    "neologisms",
    "slang",
    "vulgarities",
    "euphemisms",
    "idioms",
    "proverbs",
    "phrases",
    "compounds",
    "calques",
    "loanwords",
    "eponyms",
    "toponyms",
    "demonyms",
    "retronyms",
    "back-formations",
    "portmanteaus",
    "contractions",
    "plurals",
    "singularia",
    "pluralia",
)

UMBRELLA_TOPICS = {
    "sciences",
    "human-sciences",
    "physical-sciences",
    "natural-sciences",
    "social-sciences",
    "applied-sciences",
    "formal-sciences",
    "lifestyle",
    "media",
    "society",
    "culture",
    "communication",
    "entertainment",
    "hobbies",
    "arts",
    "business",
    "technology",
    "engineering",
    "life",
    "nature",
    "people",
    "places",
    "time",
    "economics",
    "politics",
    "government",
}

STOP_NEIGHBORS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "make", "made", "use", "used",
    "using", "one", "two", "three", "type", "form", "kind", "sort", "part",
    "piece", "thing", "things", "person", "people", "someone", "something",
    "state", "act", "action", "process", "way", "manner", "time", "place",
    "area", "small", "large", "big", "little", "long", "short", "high", "low",
    "good", "bad", "new", "old", "first", "second", "other", "another", "such",
    "more", "most", "very", "also", "called", "known", "having", "relating",
    "pertaining", "consisting", "especially", "usually", "often", "formerly",
    "originally", "typically", "generally", "especially", "similar", "like",
    "same", "different", "various", "certain", "particular", "specific",
    "common", "general", "main", "major", "minor", "single", "double",
    "english", "latin", "greek", "french", "german", "word", "term", "name",
    "sense", "meaning", "example", "group", "set", "series", "number", "amount",
    "quality", "condition", "position", "point", "line", "side", "end", "top",
    "bottom", "front", "back", "body", "hand", "head", "water", "work", "give",
    "take", "get", "go", "come", "put", "keep", "hold", "turn", "move", "become",
    "cause", "show", "see", "look", "find", "say", "tell", "speak", "write",
    "read", "play", "run", "stand", "sit", "lie", "fall", "cut", "break",
}

MORPH_SUFFIXES = (
    "s", "es", "ed", "d", "ing", "er", "ers", "or", "ors", "ly", "al", "ic",
    "ical", "y", "ies", "ied", "ness", "ment", "tion", "ation", "ity", "ism",
    "ist", "ish", "less", "ful", "able", "ible", "ous", "ive",
)


def count_syllables(word: str) -> int:
    total = 0
    for part in re.split(r"[\s\-']+", word.lower()):
        alpha = re.sub(r"[^a-z]", "", part)
        if not alpha:
            continue
        if len(alpha) <= 3:
            total += 1
            continue
        groups = VOWEL_GROUP_RE.findall(alpha)
        cnt = len(groups)
        # Silent trailing e (not -le preceded by consonant)
        if alpha.endswith("e"):
            if alpha.endswith("le") and len(alpha) > 2 and alpha[-3] not in "aeiouy":
                pass
            elif not alpha.endswith(("ee", "ie", "ye", "oe")):
                cnt -= 1
        # Silent -ed unless preceded by t or d
        if alpha.endswith("ed") and len(alpha) > 3 and alpha[-3] not in "tdaeiouy":
            cnt -= 1
        # Hiatus patterns like io, ia, eo, ua often form two syllables (folio, media)
        for hiatus in ("io", "ia", "ua", "eo", "iu"):
            if hiatus in alpha and not alpha.endswith(("tion", "sion", "cious", "tious", "gion")):
                cnt += 1
                break
        total += max(1, cnt)
    return max(1, total)


def compute_zipf(word_lower: str, ngrams: int) -> float:
    z = float(wordfreq.zipf_frequency(word_lower, "en"))
    if ngrams >= 2 and z <= 0.0:
        toks = word_lower.split()
        tok_z = [float(wordfreq.zipf_frequency(t, "en")) for t in toks]
        min_z = min(tok_z) if tok_z else 0.0
        z = round(min(4.5, 0.85 * min_z), 3)
    return round(z, 3)


def clean_gloss(raw: str) -> str:
    g = WHITESPACE_RE.sub(" ", raw).strip()
    if len(g) > 220:
        # Truncate cleanly at a clause/word boundary
        cut = g[:217].rsplit(" ", 1)[0]
        g = cut.rstrip(" ,;:") + "..."
    return g


def is_skip_sense(sense: dict[str, Any], gloss: str) -> bool:
    if sense.get("form_of") or sense.get("alt_of"):
        return True
    tags = sense.get("tags")
    if tags:
        for t in tags:
            if t in SKIP_SENSE_TAGS:
                return True
    gl = gloss.lower()
    if gl.startswith(SKIP_GLOSS_PREFIXES):
        return True
    if len(gl) < 4:
        return True
    return False


def extract_clean_topics_and_cats(sense: dict[str, Any]) -> tuple[list[str], list[str]]:
    topics: list[str] = []
    raw_topics = sense.get("topics")
    if raw_topics:
        for t in raw_topics:
            if isinstance(t, str):
                tl = t.strip().lower()
                if tl and len(tl) <= 32:
                    topics.append(tl)

    cats: list[str] = []
    raw_cats = sense.get("categories")
    if raw_cats:
        for c in raw_cats:
            if not isinstance(c, dict):
                continue
            orig = c.get("orig") or ""
            if not orig.startswith("en:"):
                continue
            name = (c.get("name") or orig[3:]).strip()
            nl = name.lower()
            if not nl or len(nl) > 32:
                continue
            if any(nl.startswith(p) for p in META_CAT_PREFIXES):
                continue
            if ":" in nl:
                continue
            cats.append(nl)
    return topics, cats


def extract_rel_words(obj: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in (
        "synonyms",
        "related",
        "hypernyms",
        "hyponyms",
        "meronyms",
        "holonyms",
        "coordinate_terms",
    ):
        items = obj.get(key)
        if not items:
            continue
        for it in items:
            w = it.get("word") if isinstance(it, dict) else (it if isinstance(it, str) else None)
            if w:
                wl = WHITESPACE_RE.sub(" ", w).strip().lower()
                if 2 <= len(wl) <= 36:
                    out.append(wl)
    return out


def extract_sense_links(sense: dict[str, Any]) -> list[str]:
    out: list[str] = []
    links = sense.get("links")
    if not links:
        return out
    for lk in links:
        if not isinstance(lk, list) or not lk:
            continue
        display = lk[0] if len(lk) >= 1 and isinstance(lk[0], str) else ""
        target = lk[1] if len(lk) >= 2 and isinstance(lk[1], str) else ""
        cand = target.split("#", 1)[0].strip() if target and not target.startswith("#") else display.strip()
        if not cand:
            cand = display.strip()
        if not cand or ":" in cand:
            continue
        wl = WHITESPACE_RE.sub(" ", cand).strip().lower()
        if 2 <= len(wl) <= 36 and wl not in STOP_NEIGHBORS:
            out.append(wl)
    return out


def is_morph_clone(a: str, b: str) -> bool:
    if a == b:
        return True
    # Only check single-word clones aggressively
    if " " in a or " " in b:
        return a == b
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 4 and longer.startswith(shorter):
        rem = longer[len(shorter):]
        if rem in MORPH_SUFFIXES or (len(rem) <= 2 and rem.isalpha()):
            return True
    if len(shorter) >= 5 and shorter[:-1] == longer[: len(shorter) - 1]:
        rem = longer[len(shorter) - 1:]
        if rem in MORPH_SUFFIXES:
            return True
    return False


def pick_primary_domain(
    primary_topics: dict[str, float],
    primary_cats: dict[str, float],
    all_topics: dict[str, float],
    all_cats: dict[str, float],
) -> str:
    for pool in (primary_topics, primary_cats, all_topics, all_cats):
        specific = [
            (score, name) for name, score in pool.items() if name not in UMBRELLA_TOPICS
        ]
        if specific:
            specific.sort(key=lambda x: (-round(x[0], 4), x[1]))
            return specific[0][1]
    for pool in (primary_topics, all_topics, primary_cats, all_cats):
        if pool:
            return max(pool.items(), key=lambda x: (round(x[1], 4), x[0]))[0]
    return ""


def parse_kaikki(kaikki_path: Path) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    print(f"[parse] Streaming {kaikki_path} ...", flush=True)

    # word_lower -> aggregated bucket
    buckets: dict[str, dict[str, Any]] = {}
    lines_seen = 0
    entries_kept_raw = 0

    proc = subprocess.Popen(
        ["gzip", "-dc", str(kaikki_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1 << 20,
    )
    assert proc.stdout is not None

    for line in proc.stdout:
        lines_seen += 1
        if lines_seen % 300_000 == 0:
            print(
                f"[parse] {lines_seen:,} lines scanned, {len(buckets):,} unique words ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

        # Fast prefilter before json.loads
        if '"lang_code": "en"' not in line:
            continue

        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue

        if d.get("lang_code") != "en":
            continue

        word = d.get("word")
        if not isinstance(word, str):
            continue
        word = WHITESPACE_RE.sub(" ", word).strip()
        wlen = len(word)
        if wlen < 2 or wlen > 36:
            continue
        if not WORD_RE.match(word):
            continue
        # Skip all-caps acronyms (e.g., NASA, PICA, HTTP)
        alpha_chars = [ch for ch in word if ch.isalpha()]
        if not alpha_chars or all(ch.isupper() for ch in alpha_chars):
            continue

        tokens = word.split(" ")
        ngrams = len(tokens)
        if ngrams < 1 or ngrams > 3:
            continue

        raw_pos = d.get("pos") or ""
        if ngrams == 1:
            if raw_pos not in UNIGRAM_POS:
                continue
            norm_pos = raw_pos
        else:
            if raw_pos not in PHRASE_POS:
                continue
            norm_pos = "phrase"

        senses = d.get("senses")
        if not senses:
            continue

        valid_glosses: list[str] = []
        entry_topics_w: dict[str, float] = {}
        entry_cats_w: dict[str, float] = {}
        entry_rels_p1: list[str] = extract_rel_words(d)
        entry_rels_p2: list[str] = []
        vulgar_count = 0

        for s_idx, s in enumerate(senses):
            if not isinstance(s, dict):
                continue
            raw_glosses = s.get("glosses")
            if not raw_glosses:
                continue
            # Use most specific gloss string (last element if nested, or first if single)
            g_str = raw_glosses[-1] if isinstance(raw_glosses[-1], str) else raw_glosses[0]
            if not isinstance(g_str, str):
                continue
            g_clean = clean_gloss(g_str)
            if is_skip_sense(s, g_clean):
                continue
            valid_glosses.append(g_clean)
            stags = s.get("tags") or ()
            if any(t in SLANG_VULGAR_TAGS for t in stags):
                vulgar_count += 1

            # Weight earlier (primary) senses higher for domain selection
            w = 1.0 / (1.0 + 0.15 * len(valid_glosses))
            t_list, c_list = extract_clean_topics_and_cats(s)
            for t in t_list:
                entry_topics_w[t] = entry_topics_w.get(t, 0.0) + w
            for c in c_list:
                entry_cats_w[c] = entry_cats_w.get(c, 0.0) + w
            entry_rels_p1.extend(extract_rel_words(s))
            entry_rels_p2.extend(extract_sense_links(s))

        if not valid_glosses:
            continue

        entries_kept_raw += 1
        wl = word.lower()
        b = buckets.get(wl)
        if b is None:
            b = {
                "word": word,
                "word_lower": wl,
                "ngrams": ngrams,
                "pos_glosses": {},
                "pos_counts": Counter(),
                "raw_pos_set": set(),
                "pos_topics": {},
                "pos_cats": {},
                "topics": {},
                "cats": {},
                "rels_p1": [],
                "rels_p2": [],
                "sense_total": 0,
                "vulgar_total": 0,
            }
            buckets[wl] = b
        else:
            # Prefer lowercase headword if we previously saw a capitalized variant
            if not word[0].isupper() and b["word"][0].isupper():
                b["word"] = word

        b["pos_glosses"].setdefault(norm_pos, []).append(valid_glosses)
        b["pos_counts"][norm_pos] += len(valid_glosses)
        b["raw_pos_set"].add(raw_pos)
        b["sense_total"] += len(valid_glosses)
        b["vulgar_total"] += vulgar_count
        if entry_topics_w:
            pt = b["pos_topics"].setdefault(norm_pos, {})
            for t, val in entry_topics_w.items():
                pt[t] = pt.get(t, 0.0) + val
                b["topics"][t] = b["topics"].get(t, 0.0) + val
        if entry_cats_w:
            pc = b["pos_cats"].setdefault(norm_pos, {})
            for c, val in entry_cats_w.items():
                pc[c] = pc.get(c, 0.0) + val
                b["cats"][c] = b["cats"].get(c, 0.0) + val
        if entry_rels_p1:
            b["rels_p1"].extend(entry_rels_p1)
        if entry_rels_p2:
            b["rels_p2"].extend(entry_rels_p2)

    proc.wait()
    if proc.returncode != 0:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"gzip -dc failed (rc={proc.returncode}): {err}")

    print(
        f"[parse] Done in {time.perf_counter()-t0:.1f}s: {lines_seen:,} lines -> "
        f"{entries_kept_raw:,} valid raw entries -> {len(buckets):,} unique words.",
        flush=True,
    )
    return list(buckets.values())


def select_and_finalize(
    buckets: list[dict[str, Any]],
    max_unigrams: int = 85_000,
    max_phrases: int = 15_000,
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    print("[select] Scoring, filtering, and selecting vocabulary ...", flush=True)

    unigrams: list[dict[str, Any]] = []
    phrases: list[dict[str, Any]] = []

    for b in buckets:
        wl = b["word_lower"]
        ngrams = b["ngrams"]
        zipf = compute_zipf(wl, ngrams)

        if ngrams == 1:
            best_pos = max(
                b["pos_counts"].keys(),
                key=lambda p: (
                    b["pos_counts"][p] + 0.4 * POS_PRIORITY.get(p, 0),
                    POS_PRIORITY.get(p, 0),
                ),
            )
            domain = pick_primary_domain(
                b["pos_topics"].get(best_pos, {}),
                b["pos_cats"].get(best_pos, {}),
                b["topics"],
                b["cats"],
            )
            has_structured_topic = any(t not in UMBRELLA_TOPICS for t in b["topics"])
            # Keep all clean unigrams with zipf >= 1.5 OR (zipf >= 0.9 and a structured topic)
            if not (zipf >= 1.5 or (zipf >= 0.9 and has_structured_topic)):
                continue
            dom_bonus = 0.90 if has_structured_topic else (0.30 if domain else 0.0)
            score = zipf + dom_bonus + min(0.5, 0.08 * b["sense_total"])
        else:
            best_pos = "phrase"
            toks = wl.split(" ")
            # Reject phrases consisting purely of function words, single-letter tokens,
            # or starting/ending with a bare function word (for 2-word)
            if any(len(t) < 2 for t in toks):
                continue
            content_toks = [t for t in toks if t not in FUNCTION_WORDS]
            if not content_toks:
                continue
            if ngrams == 2 and (toks[0] in FUNCTION_WORDS or toks[1] in FUNCTION_WORDS):
                continue
            if ngrams == 3 and len(content_toks) < 2:
                continue
            if zipf < 1.8:
                continue

            domain = pick_primary_domain(
                b["pos_topics"].get(best_pos, {}),
                b["pos_cats"].get(best_pos, {}),
                b["topics"],
                b["cats"],
            )
            # wordfreq computes phrase zipf from unigram tokens, so cap zipf early
            # and reward real lexicographic/craft richness instead of bland word pairs.
            raw_pos_bonus = max(PHRASE_POS_BONUS.get(rp, 0.0) for rp in b["raw_pos_set"])
            has_structured_topic = any(t not in UMBRELLA_TOPICS for t in b["topics"])
            dom_bonus = (
                1.05
                if has_structured_topic
                else (0.55 if (domain and domain not in UMBRELLA_TOPICS) else (0.2 if domain else 0.0))
            )
            min_tok_z = min(float(wordfreq.zipf_frequency(t, "en")) for t in content_toks)
            if min_tok_z < 1.5 and not has_structured_topic:
                continue
            cap_pen = 1.2 if any(ch.isupper() for ch in b["word"]) else 0.0
            vulgar_pen = 1.6 if (b["vulgar_total"] >= b["sense_total"]) else 0.0
            rel_bonus = min(0.75, 0.25 * len(set(b["rels_p1"])))
            len_pen = 0.35 if len(wl) > 24 else 0.0
            score = (
                min(zipf, 3.0) * 0.50
                + 0.15 * min(min_tok_z, 3.0)
                + raw_pos_bonus
                + dom_bonus
                + min(1.0, 0.32 * b["sense_total"])
                + rel_bonus
                + (0.25 if ngrams == 2 else 0.0)
                - cap_pen
                - vulgar_pen
                - len_pen
            )

        # Merge up to 3 distinct concise glosses across etymologies/senses
        # First take the lead gloss of each etymology under best_pos, then secondary glosses,
        # then other POS glosses if still < 3.
        merged_glosses: list[str] = []
        seen_gl: set[str] = set()

        def add_g(g: str) -> None:
            k = g.lower().rstrip(".")
            if k not in seen_gl and len(merged_glosses) < 3:
                seen_gl.add(k)
                merged_glosses.append(g)

        etym_lists = b["pos_glosses"].get(best_pos, [])
        for gl_list in etym_lists:
            if gl_list:
                add_g(gl_list[0])
        for gl_list in etym_lists:
            for g in gl_list[1:]:
                add_g(g)
        if len(merged_glosses) < 3:
            for p in sorted(
                b["pos_glosses"].keys(),
                key=lambda x: -POS_PRIORITY.get(x, 0),
            ):
                if p == best_pos:
                    continue
                for gl_list in b["pos_glosses"][p]:
                    for g in gl_list:
                        add_g(g)

        if not merged_glosses:
            continue

        # Deduplicated clean categories/topics list (up to 10)
        cat_merged: dict[str, float] = dict(b["topics"])
        for c, val in b["cats"].items():
            cat_merged[c] = cat_merged.get(c, 0.0) + val
        clean_cats = [
            c
            for c, _ in sorted(
                cat_merged.items(),
                key=lambda x: (x[0] in UMBRELLA_TOPICS, -x[1], x[0]),
            )
        ][:10]

        rec = {
            "word": b["word"],
            "word_lower": wl,
            "pos": best_pos,
            "ngrams": ngrams,
            "zipf": zipf,
            "syllables": count_syllables(wl),
            "length": len(b["word"]),
            "gloss": merged_glosses[0],
            "glosses": merged_glosses,
            "domain": domain,
            "categories": clean_cats,
            "rels_p1": b["rels_p1"],
            "rels_p2": b["rels_p2"],
            "_score": score,
        }
        if ngrams == 1:
            unigrams.append(rec)
        else:
            phrases.append(rec)

    print(
        f"[select] Candidate pool: {len(unigrams):,} unigrams, {len(phrases):,} phrases.",
        flush=True,
    )

    unigrams.sort(key=lambda r: (-r["_score"], -r["zipf"], r["word_lower"]))
    phrases.sort(key=lambda r: (-r["_score"], -r["zipf"], r["word_lower"]))

    selected = unigrams[:max_unigrams] + phrases[:max_phrases]
    # Sort final table cleanly: higher zipf first, then alphabetical
    selected.sort(key=lambda r: (-r["zipf"], r["word_lower"]))

    selected_zipf = {r["word_lower"]: r["zipf"] for r in selected}

    # Filter neighbors to words in selected table, prioritizing P1 & craft/non-stop links
    for idx, r in enumerate(selected):
        r["id"] = idx
        wl = r["word_lower"]
        neighbors: list[str] = []
        seen_n: set[str] = set()

        # Priority 1: explicit Wiktionary semantic relations
        for cand in r["rels_p1"]:
            if cand in seen_n or cand not in selected_zipf:
                continue
            if cand in STOP_NEIGHBORS or is_morph_clone(wl, cand):
                continue
            seen_n.add(cand)
            neighbors.append(cand)
            if len(neighbors) >= 16:
                break

        # Priority 2: gloss wiki links, favoring rarer/more specific craft terms (zipf < 5.6)
        if len(neighbors) < 16 and r["rels_p2"]:
            p2_cands: list[tuple[float, str]] = []
            seen_p2: set[str] = set()
            for cand in r["rels_p2"]:
                if cand in seen_n or cand in seen_p2 or cand not in selected_zipf:
                    continue
                if cand in STOP_NEIGHBORS or is_morph_clone(wl, cand):
                    continue
                seen_p2.add(cand)
                cz = selected_zipf[cand]
                # Prefer specific domain/craft words (zipf ~ 1.5..4.8) over ultra-common words
                specificity = abs(cz - 3.2) + (2.0 if cz >= 5.5 else 0.0)
                p2_cands.append((specificity, cand))
            p2_cands.sort()
            for _, cand in p2_cands:
                neighbors.append(cand)
                if len(neighbors) >= 16:
                    break

        r["neighbors"] = neighbors
        # Free raw candidate lists
        del r["rels_p1"]
        del r["rels_p2"]
        del r["_score"]

    n_uni = sum(1 for r in selected if r["ngrams"] == 1)
    n_phr = sum(1 for r in selected if r["ngrams"] >= 2)
    n_dom = sum(1 for r in selected if r["domain"])
    n_nb = sum(1 for r in selected if r["neighbors"])
    print(
        f"[select] Finalized {len(selected):,} entries "
        f"({n_uni:,} unigrams, {n_phr:,} phrases; {n_dom:,} with domain; {n_nb:,} with neighbors) "
        f"in {time.perf_counter()-t0:.1f}s.",
        flush=True,
    )
    return selected


def write_sqlite(entries: list[dict[str, Any]], db_path: Path) -> None:
    t0 = time.perf_counter()
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")

    conn.execute(
        """
        CREATE TABLE entries (
            id INTEGER PRIMARY KEY,
            word TEXT NOT NULL,
            word_lower TEXT NOT NULL,
            pos TEXT NOT NULL,
            ngrams INTEGER NOT NULL,
            zipf REAL NOT NULL,
            syllables INTEGER NOT NULL,
            length INTEGER NOT NULL,
            gloss TEXT NOT NULL,
            glosses_json TEXT NOT NULL,
            domain TEXT NOT NULL,
            categories_json TEXT NOT NULL,
            neighbors_json TEXT NOT NULL
        );
        """
    )

    rows = [
        (
            r["id"],
            r["word"],
            r["word_lower"],
            r["pos"],
            r["ngrams"],
            r["zipf"],
            r["syllables"],
            r["length"],
            r["gloss"],
            json.dumps(r["glosses"], ensure_ascii=False),
            r["domain"],
            json.dumps(r["categories"], ensure_ascii=False),
            json.dumps(r["neighbors"], ensure_ascii=False),
        )
        for r in entries
    ]
    conn.executemany(
        """
        INSERT INTO entries (
            id, word, word_lower, pos, ngrams, zipf, syllables, length,
            gloss, glosses_json, domain, categories_json, neighbors_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        rows,
    )

    conn.execute("CREATE INDEX idx_entries_word_lower ON entries(word_lower);")
    conn.execute("CREATE INDEX idx_entries_pos ON entries(pos);")
    conn.execute("CREATE INDEX idx_entries_ngrams ON entries(ngrams);")
    conn.execute("CREATE INDEX idx_entries_zipf ON entries(zipf);")
    conn.execute("CREATE INDEX idx_entries_domain ON entries(domain);")
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()
    print(
        f"[sqlite] Wrote {len(rows):,} rows to {db_path} ({db_path.stat().st_size / 1e6:.1f} MB) "
        f"in {time.perf_counter()-t0:.1f}s.",
        flush=True,
    )


# --- Parallel ONNX embedding workers ---

_WORKER_TOK: Any = None
_WORKER_SESS: Any = None


def _init_onnx_worker(model_dir: str, intra_threads: int) -> None:
    global _WORKER_TOK, _WORKER_SESS
    os.environ["OMP_NUM_THREADS"] = str(intra_threads)
    _WORKER_TOK = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json")).compile()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _WORKER_SESS = ort.InferenceSession(
        os.path.join(model_dir, "model_optimized.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )


def _embed_chunk(args: tuple[list[str], int, int]) -> np.ndarray:
    texts, max_length, batch_size = args
    pad = Padding(pad_id=0, pad_token="[PAD]")
    trunc = Truncation(max_length=max_length)
    n = len(texts)
    out_arr = np.empty((n, 384), dtype=np.float16)

    for start in range(0, n, batch_size):
        batch = texts[start : start + batch_size]
        enc = _WORKER_TOK.encode_batch(batch, padding=pad, truncation=trunc)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        ttids = np.zeros_like(ids, dtype=np.int64)
        hidden = _WORKER_SESS.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": ttids},
        )[0]
        # BGE-small-en-v1.5 uses CLS pooling + L2 normalization
        cls = hidden[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        cls /= np.maximum(norms, 1e-12)
        out_arr[start : start + len(batch)] = cls.astype(np.float16)
    return out_arr


def embed_texts_parallel(
    texts: list[str],
    model_dir: str,
    max_length: int,
    batch_size: int,
    num_workers: int,
    intra_threads: int,
    label: str,
) -> np.ndarray:
    t0 = time.perf_counter()
    n = len(texts)
    # Sort by character length so dynamic batch padding minimizes wasted tokens
    order = sorted(range(n), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    # Split into fine chunks (~1024 texts) so workers stay balanced across short & long texts
    chunk_size = max(batch_size * 8, 512)
    chunks: list[tuple[list[str], int, int]] = [
        (sorted_texts[i : i + chunk_size], max_length, batch_size)
        for i in range(0, n, chunk_size)
    ]

    print(
        f"[embed:{label}] Embedding {n:,} texts (max_len={max_length}, bs={batch_size}, "
        f"workers={num_workers}x{intra_threads}t, chunks={len(chunks)}) ...",
        flush=True,
    )

    sorted_vecs = np.empty((n, 384), dtype=np.float16)
    done = 0
    next_log = 10_000

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_onnx_worker,
        initargs=(model_dir, intra_threads),
    ) as ex:
        offset = 0
        for res in ex.map(_embed_chunk, chunks):
            m = res.shape[0]
            sorted_vecs[offset : offset + m] = res
            offset += m
            done += m
            if done >= next_log or done == n:
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                rem = (n - done) / max(rate, 1e-6)
                print(
                    f"[embed:{label}] {done:,}/{n:,} ({100*done/n:.1f}%) "
                    f"elapsed={elapsed:.1f}s rate={rate:.1f}/s eta={rem:.1f}s",
                    flush=True,
                )
                next_log += 10_000

    # Scatter back to original entry ID order
    vecs = np.empty((n, 384), dtype=np.float16)
    order_arr = np.array(order, dtype=np.int64)
    vecs[order_arr] = sorted_vecs

    dt_s = time.perf_counter() - t0
    print(
        f"[embed:{label}] Completed {n:,} vectors in {dt_s:.1f}s ({n/dt_s:.1f} texts/s).",
        flush=True,
    )
    return vecs


def load_entries_from_db(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    cur = conn.execute(
        "SELECT id, word, pos, domain, gloss FROM entries ORDER BY id ASC;"
    )
    rows = [
        {"id": r[0], "word": r[1], "pos": r[2], "domain": r[3], "gloss": r[4]}
        for r in cur.fetchall()
    ]
    conn.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wiktionary lexicon and ONNX index.")
    parser.add_argument(
        "--kaikki-path",
        type=Path,
        default=Path("/tmp/kaikki-en.jsonl.gz"),
        help="Path to kaikki.org-dictionary-English.jsonl.gz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/dev/Development/name-explorer/data"),
        help="Output directory for lexicon.db, gloss_vecs.npy, word_vecs.npy, meta.json",
    )
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-unigrams", type=int, default=83_000)
    parser.add_argument("--max-phrases", type=int, default=17_000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--skip-embed", action="store_true")
    parser.add_argument("--only-embed", action="store_true")
    parser.add_argument("--delete-raw", action="store_true")
    args = parser.parse_args()

    t_total = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "lexicon.db"

    if not args.only_embed:
        if not args.kaikki_path.exists():
            print(f"[download] Fetching {DEFAULT_KAIKKI_URL} -> {args.kaikki_path}", flush=True)
            urllib.request.urlretrieve(DEFAULT_KAIKKI_URL, args.kaikki_path)
        buckets = parse_kaikki(args.kaikki_path)
        entries = select_and_finalize(
            buckets,
            max_unigrams=args.max_unigrams,
            max_phrases=args.max_phrases,
        )
        write_sqlite(entries, db_path)
        if args.delete_raw and args.kaikki_path.exists():
            args.kaikki_path.unlink()
            print(f"[cleanup] Deleted {args.kaikki_path}", flush=True)
    else:
        entries = load_entries_from_db(db_path)
        print(f"[load] Loaded {len(entries):,} entries from {db_path}", flush=True)

    if not args.skip_embed:
        gloss_texts = [
            f"{e['word']} ({e['domain'] or e['pos']}): {e['gloss']}" for e in entries
        ]
        word_texts = [e["word"] for e in entries]

        gloss_vecs = embed_texts_parallel(
            gloss_texts,
            model_dir=args.model_dir,
            max_length=64,
            batch_size=64,
            num_workers=args.workers,
            intra_threads=args.intra_threads,
            label="gloss",
        )
        gloss_path = args.out_dir / "gloss_vecs.npy"
        np.save(gloss_path, gloss_vecs)

        word_vecs = embed_texts_parallel(
            word_texts,
            model_dir=args.model_dir,
            max_length=16,
            batch_size=128,
            num_workers=args.workers,
            intra_threads=args.intra_threads,
            label="word",
        )
        word_path = args.out_dir / "word_vecs.npy"
        np.save(word_path, word_vecs)

        meta = {
            "count": len(entries),
            "dim": 384,
            "model_dir": args.model_dir,
            "pooling": "cls",
            "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        meta_path = args.out_dir / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[done] Saved gloss_vecs.npy ({gloss_path.stat().st_size/1e6:.1f} MB), "
            f"word_vecs.npy ({word_path.stat().st_size/1e6:.1f} MB), meta.json "
            f"in total {time.perf_counter()-t_total:.1f}s.",
            flush=True,
        )


if __name__ == "__main__":
    main()
