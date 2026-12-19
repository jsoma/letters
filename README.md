# a big bag of letters, shaken! shaken!

Pure static semantic name explorer over 100,000 English Wiktionary entries (83,000 unigrams, 16,073 bigrams, 927 trigrams). Runs completely in the browser with no backend server.

Live site: https://jsoma.github.io/letters/

## Publish

Deploy the `dist/` directory to any static host that allows files up to 40 MiB (GitHub Pages, Vercel, Netlify, S3; largest files are `dist/data/gloss_vecs.int8.bin` at 37.0 MiB and `dist/model/model_quantized.onnx` at 32.4 MiB, which exceed Cloudflare Pages' 25 MiB per-file limit without splitting or R2). All asset URLs are relative (`./data/...`, `./model/...`, `./vendor/ort/...`), so it works both at domain root (`/`) and under a subpath (`/wordsearch/`).

Run locally:

```bash
python3 -m http.server 8770 --directory dist
```

## Architecture

- **Web Worker search engine (`dist/worker.js` + `dist/wordpiece.js`):** exact regex-masked dot product over `int8`-quantized 384d vectors (`Xenova/bge-small-en-v1.5`), cached in the browser Cache API (`98.2 MiB` total static assets).
- **Zero-LLM exploration by default:**
  - Click any word to pivot; pin (`+`), repel (`-`), or star (`*`) into a persisted Shortlist.
  - **Randomize** jumps to an evocative noun somewhere in the lexicon.
  - **Sense chips** embed individual Wiktionary definitions via in-browser `onnxruntime-web` (single-threaded WASM, no COOP/COEP headers required).
  - **Typed steering (`more like` / `less like`)** and opt-in anchor-averaged **Compass** presets (`Tactile`, `Old-world`, `Poetic`, `Concrete`).
  - **Adjacent Domains** from 1,195 filtered Wiktionary domain centroids plus 2-step smoothed bidirectional Wiktionary PPR.
  - **Hide compounds** toggle filters out words/phrases containing the seed word.
  - **Live Google Font switcher (`Cmd+R` / `Ctrl+R`):** type any Google Font family name to swap typography live (All, Serif, Sans, or Mono) and persist it in `localStorage`.
- **Optional OpenRouter LLM angles (`Settings` gear):** stores an OpenRouter API key in `localStorage` and calls OpenRouter directly over CORS only when `LLM angles` is clicked.
- **Shortlist availability:** checks PyPI and npm directly from the browser over CORS.

## Rebuild static assets

```bash
uv sync --dev
.venv/bin/python scripts/build_lexicon.py
.venv/bin/python scripts/export_static.py
node --test tests/test_static_worker.mjs
```
