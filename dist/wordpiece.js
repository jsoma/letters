/**
 * Pure ES-module WordPiece tokenizer matching HuggingFace BERT/BGE uncased
 * (`BertNormalizer` + `BertPreTokenizer` + `WordPiece` + `[CLS]/[SEP]`).
 * Zero runtime dependencies.
 */

const CONTROL_RE = /[\p{Cc}\p{Cf}\p{Cn}\p{Co}]/u;
const WHITESPACE_RE = /[\s\p{Zs}]/u;
const UNICODE_PUNCT_RE = /\p{P}/u;
const COMBINING_MARKS_RE = /\p{Mn}/gu;

/**
 * Check whether a Unicode code point is a BERT CJK character.
 * Matches HuggingFace `tokenizers` BertNormalizer `is_chinese_char`.
 */
export function isChineseChar(cp) {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

/**
 * Check whether a single Unicode character is BERT punctuation.
 * Includes ASCII ranges 33..47, 58..64, 91..96, 123..126 plus Unicode category P.
 */
export function isBertPunctuation(ch) {
  if (!ch) return false;
  const cp = ch.codePointAt(0);
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return UNICODE_PUNCT_RE.test(ch);
}

function isBertWhitespace(ch, cp) {
  if (cp === 0x20 || cp === 0x09 || cp === 0x0a || cp === 0x0d) {
    return true;
  }
  return WHITESPACE_RE.test(ch);
}

function isBertControl(ch, cp) {
  if (cp === 0x09 || cp === 0x0a || cp === 0x0d) {
    return false;
  }
  return CONTROL_RE.test(ch);
}

/**
 * Apply BERT normalization: clean_text, handle_chinese_chars, strip_accents, lowercase.
 */
export function normalizeBertText(
  text,
  {
    cleanText = true,
    handleChineseChars = true,
    stripAccents = true,
    lowercase = true,
  } = {}
) {
  let out = "";
  for (const ch of String(text ?? "")) {
    const cp = ch.codePointAt(0);
    if (cleanText) {
      if (cp === 0 || cp === 0xfffd || isBertControl(ch, cp)) {
        continue;
      }
      if (isBertWhitespace(ch, cp)) {
        out += " ";
        continue;
      }
    }
    if (handleChineseChars && isChineseChar(cp)) {
      out += " " + ch + " ";
    } else {
      out += ch;
    }
  }

  if (lowercase) {
    out = out.toLowerCase();
  }
  if (stripAccents) {
    out = out.normalize("NFD").replace(COMBINING_MARKS_RE, "");
  }
  return out;
}

/**
 * BERT pre-tokenizer: split on whitespace, then isolate every BERT punctuation char.
 */
export function bertPreTokenize(normalizedText) {
  const tokens = [];
  const parts = normalizedText.trim().split(/\s+/);
  for (const part of parts) {
    if (!part) continue;
    let buf = "";
    for (const ch of part) {
      if (isBertPunctuation(ch)) {
        if (buf) {
          tokens.push(buf);
          buf = "";
        }
        tokens.push(ch);
      } else {
        buf += ch;
      }
    }
    if (buf) {
      tokens.push(buf);
    }
  }
  return tokens;
}

export class WordPieceTokenizer {
  /**
   * @param {object} config Parsed HuggingFace `tokenizer.json` object.
   */
  constructor(config) {
    if (!config || typeof config !== "object") {
      throw new Error("WordPieceTokenizer requires a parsed tokenizer.json object");
    }

    const model = config.model || {};
    const rawVocab = model.vocab;
    if (!rawVocab || typeof rawVocab !== "object") {
      throw new Error("tokenizer.json missing model.vocab");
    }

    /** @type {Map<string, number>} */
    this.vocab = new Map();
    for (const [token, id] of Object.entries(rawVocab)) {
      this.vocab.set(token, Number(id));
    }

    // Register added_tokens as well (special tokens like [PAD], [UNK], [CLS], [SEP])
    const added = Array.isArray(config.added_tokens) ? config.added_tokens : [];
    for (const item of added) {
      if (item && typeof item.content === "string" && typeof item.id === "number") {
        if (!this.vocab.has(item.content)) {
          this.vocab.set(item.content, item.id);
        }
      }
    }

    this.unkToken = typeof model.unk_token === "string" ? model.unk_token : "[UNK]";
    this.continuingSubwordPrefix =
      typeof model.continuing_subword_prefix === "string"
        ? model.continuing_subword_prefix
        : "##";
    this.maxInputCharsPerWord =
      typeof model.max_input_chars_per_word === "number" && model.max_input_chars_per_word > 0
        ? model.max_input_chars_per_word
        : 100;

    this.padId = this.vocab.get("[PAD]") ?? 0;
    this.unkId = this.vocab.get(this.unkToken) ?? 100;
    this.clsId = this.vocab.get("[CLS]") ?? 101;
    this.sepId = this.vocab.get("[SEP]") ?? 102;

    const norm = config.normalizer || {};
    const lowercase = norm.lowercase !== undefined ? Boolean(norm.lowercase) : true;
    const stripAccents =
      norm.strip_accents === null || norm.strip_accents === undefined
        ? lowercase
        : Boolean(norm.strip_accents);
    this.normalizerOptions = {
      cleanText: norm.clean_text !== undefined ? Boolean(norm.clean_text) : true,
      handleChineseChars:
        norm.handle_chinese_chars !== undefined ? Boolean(norm.handle_chinese_chars) : true,
      stripAccents,
      lowercase,
    };
  }

  /**
   * Split a single pre-tokenized word into WordPiece token IDs.
   * @param {string} word
   * @returns {number[]}
   */
  _wordPieceIds(word) {
    const chars = Array.from(word);
    if (chars.length === 0) return [];
    if (chars.length > this.maxInputCharsPerWord) {
      return [this.unkId];
    }

    const subIds = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let matchedId = undefined;
      while (start < end) {
        let substr = chars.slice(start, end).join("");
        if (start > 0) {
          substr = this.continuingSubwordPrefix + substr;
        }
        const id = this.vocab.get(substr);
        if (id !== undefined) {
          matchedId = id;
          break;
        }
        end -= 1;
      }
      if (matchedId === undefined) {
        return [this.unkId];
      }
      subIds.push(matchedId);
      start = end;
    }
    return subIds;
  }

  /**
   * Tokenize a single string into integer token IDs including [CLS] and [SEP].
   * @param {string} text
   * @param {number} [maxLength=64]
   * @returns {number[]}
   */
  encodeToIds(text, maxLength = 64) {
    const maxLen = Math.max(2, Math.trunc(maxLength));
    const maxContent = maxLen - 2;
    const normalized = normalizeBertText(text, this.normalizerOptions);
    const preTokens = bertPreTokenize(normalized);

    const ids = [this.clsId];
    for (const token of preTokens) {
      if (ids.length - 1 >= maxContent) break;
      const wpIds = this._wordPieceIds(token);
      for (const tid of wpIds) {
        if (ids.length - 1 >= maxContent) break;
        ids.push(tid);
      }
    }
    ids.push(this.sepId);
    return ids;
  }

  /**
   * Encode a single string into ONNX-ready BigInt64Array tensors.
   * @param {string} text
   * @param {number | { maxLength?: number }} [options=64]
   * @returns {{ inputIds: BigInt64Array, attentionMask: BigInt64Array, tokenTypeIds: BigInt64Array, ids: number[] }}
   */
  encode(text, options = 64) {
    const maxLength =
      typeof options === "number"
        ? options
        : options && typeof options.maxLength === "number"
          ? options.maxLength
          : 64;
    const ids = this.encodeToIds(text, maxLength);
    const len = ids.length;
    const inputIds = new BigInt64Array(len);
    const attentionMask = new BigInt64Array(len);
    const tokenTypeIds = new BigInt64Array(len);
    for (let i = 0; i < len; i++) {
      inputIds[i] = BigInt(ids[i]);
      attentionMask[i] = 1n;
      tokenTypeIds[i] = 0n;
    }
    return { inputIds, attentionMask, tokenTypeIds, ids };
  }

  /**
   * Encode a batch of strings, padded to the longest sequence in the batch.
   * @param {string[]} texts
   * @param {number | { maxLength?: number }} [options=64]
   * @returns {{ inputIds: BigInt64Array, attentionMask: BigInt64Array, tokenTypeIds: BigInt64Array, dims: [number, number] }}
   */
  encodeBatch(texts, options = 64) {
    const maxLength =
      typeof options === "number"
        ? options
        : options && typeof options.maxLength === "number"
          ? options.maxLength
          : 64;

    const batchSize = texts.length;
    if (batchSize === 0) {
      return {
        inputIds: new BigInt64Array(0),
        attentionMask: new BigInt64Array(0),
        tokenTypeIds: new BigInt64Array(0),
        dims: [0, 0],
      };
    }

    const encodedList = texts.map((t) => this.encodeToIds(t, maxLength));
    let seqLen = 0;
    for (const ids of encodedList) {
      if (ids.length > seqLen) seqLen = ids.length;
    }

    const total = batchSize * seqLen;
    const inputIds = new BigInt64Array(total);
    const attentionMask = new BigInt64Array(total);
    const tokenTypeIds = new BigInt64Array(total);
    const padBig = BigInt(this.padId);

    for (let b = 0; b < batchSize; b++) {
      const ids = encodedList[b];
      const base = b * seqLen;
      for (let j = 0; j < ids.length; j++) {
        inputIds[base + j] = BigInt(ids[j]);
        attentionMask[base + j] = 1n;
        tokenTypeIds[base + j] = 0n;
      }
      for (let j = ids.length; j < seqLen; j++) {
        inputIds[base + j] = padBig;
        attentionMask[base + j] = 0n;
        tokenTypeIds[base + j] = 0n;
      }
    }

    return { inputIds, attentionMask, tokenTypeIds, dims: [batchSize, seqLen] };
  }
}

/**
 * Convenience helper to construct a WordPieceTokenizer from a JSON string or parsed object.
 * @param {string | object} jsonOrObj
 * @returns {WordPieceTokenizer}
 */
export function loadTokenizer(jsonOrObj) {
  const cfg = typeof jsonOrObj === "string" ? JSON.parse(jsonOrObj) : jsonOrObj;
  return new WordPieceTokenizer(cfg);
}
