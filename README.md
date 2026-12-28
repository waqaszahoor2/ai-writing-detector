# TextCheck — AI Writing Detector

A free website that estimates how likely a report, paper, article or paragraph
was written with AI help — and shows its reasons paragraph by paragraph.

**Live site:** https://ai-writing-detector-waqas.vercel.app (update after deploy)

## What it does

- Paste text, or upload a **PDF, DOCX or TXT** file.
- Overall score with a plain band: **likely human / mixed / likely AI**.
- Every paragraph gets its own score, highlighting and reasons
  (AI-style words found, sentence pattern, model signals).
- Headings and reference lists are excluded from scoring.
- Downloadable HTML report.
- **Private by design:** everything runs in the browser. Text and files are
  never uploaded or stored.

## Honest limits

A score is a probability estimate, **not proof** of authorship. It cannot tell
which AI tool wrote a text. Non-native English is the biggest false-positive
risk for every detector, so the "likely AI" band starts above 65% and reasons
are always shown. Never use a score alone for marks, discipline or payment.

## How it works (three layers)

1. **Trained model (80%)** — TF-IDF (word 1–2 grams) + logistic regression,
   exported to `model.json` (~0.5 MB) and run in the browser.
2. **Writing statistics (10%)** — sentence-length variation (burstiness),
   vocabulary diversity, repetition, word length.
3. **Writing signs (10%)** — 162 AI-style words and 263 phrases/patterns
   adapted and expanded from Wikipedia's *Signs of AI writing* guide
   (`src/lexicon.json`). Clusters matter; a single word never decides.

## Training data and measured accuracy

- Dataset: a sample of
  [hardkazakh/gpt-vs-human-en](https://huggingface.co/datasets/hardkazakh/gpt-vs-human-en),
  the COLING 2025 machine-generated-text-detection English subset
  (sources: HC3, MAGE, M4GT — arXiv, Wikipedia, peer reviews, Reddit,
  WikiHow, ELI5, news, reviews…), licence **CC BY-SA 4.0**.
  Human texts vs GPT-3.5 Turbo / GPT-4 / GPT-4o output.
- Trained on **11,096 documents** from the train split (plus paragraph-sized
  chunks, 25,217 rows total), 16,000 TF-IDF features.
- Evaluated on the separate validation split with the exact browser engine
  (`training/evaluate.js`). Half A chose settings; half B (1,613 texts:
  767 human, 846 AI) is the reported held-out result:
  - AUC **0.982**
  - Human texts wrongly labelled "likely AI": **4 / 767 (0.5%)**
  - AI texts labelled "likely AI": **632 / 846 (75%)**, most of the rest
    "mixed", 6% missed as human
  - Paragraph-sized chunks: AUC **0.948**
- Full numbers: `training/metrics.json`. Reproduce with
  `training/download_data.py` then `training/train_model.py`
  (needs `scikit-learn`; data is downloaded, not redistributed here).

Known weakness: the training AI text is GPT-family. Newer models, heavy human
editing and paraphrasing are harder to catch, and English is the only
supported language.

## Project layout

```
index.html        checker + result screens, how-it-works popup
styles.css        paper-and-ink design, no gradients/glows/emoji
app.js            UI, file upload (PDF/DOCX/TXT), report download
src/detector.js   scoring engine (browser + Node, same code)
src/lexicon.json  AI words/phrases with weights + scoring config
model.json        trained TF-IDF + logistic regression weights
samples.json      demo paragraphs from the held-out test set
vendor/           pdf.js + mammoth.js (lazy-loaded only for file upload)
training/         data download, training, evaluation, metrics
tests/            node tests/test_detector.js
```

## Run locally

```bash
python3 -m http.server 8000
# open http://localhost:8000
node tests/test_detector.js
```

## Licences

Code: MIT. Dataset: CC BY-SA 4.0 (see above). Writing-signs patterns adapted
from Wikipedia (CC BY-SA). `vendor/` libraries keep their own licences
(pdf.js Apache-2.0, mammoth BSD-2-Clause).
