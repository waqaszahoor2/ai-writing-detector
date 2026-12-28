"""Train the AI-writing classifier and export it for the browser.

Model: TF-IDF (word unigrams+bigrams, sublinear tf) + logistic regression.
Data:  sample of hardkazakh/gpt-vs-human-en (COLING 2025 English subset,
       CC BY-SA 4.0; sources HC3 / MAGE / M4GT). See download_data.py.
       Train split -> training. Validation split -> evaluation only.
       Validation is halved: half A picks the regularisation strength,
       half B is the reported held-out result.

The deployed score combines this model with writing statistics and the
writing-signs lexicon (src/detector.js). Final metrics are computed by
running that exact JavaScript engine over the held-out texts, so the
numbers in metrics.json describe the live site, not a Python copy.
"""
import gzip
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "training", "data")
random.seed(42)


def load(name):
    rows = []
    with gzip.open(os.path.join(DATA, name), "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def chunks(text, lo=70, hi=140, max_chunks=2):
    sents = re.findall(r"[^.!?]+[.!?]+|[^.!?]+$", text.replace("\n", " "))
    out, buf, count = [], [], 0
    for s in sents:
        buf.append(s.strip())
        count += len(s.split())
        if count >= lo:
            out.append(" ".join(buf))
            buf, count = [], 0
            if len(out) >= max_chunks:
                break
    return [c for c in out if lo <= len(c.split()) <= hi + 60]


def auc_fpr(labels, scores, threshold=0.65):
    labels = np.array(labels)
    scores = np.array(scores)
    human = scores[labels == 0]
    ai = scores[labels == 1]
    return {
        "auc": round(float(roc_auc_score(labels, scores)), 4),
        "human_flagged_ai_rate": round(float((human > threshold).mean()), 4),
        "ai_flagged_ai_rate": round(float((ai > threshold).mean()), 4),
        "ai_missed_as_human_rate": round(float((ai < 0.40).mean()), 4),
        "human_median_score": round(float(np.median(human)), 3),
        "ai_median_score": round(float(np.median(ai)), 3),
    }


def node_scores(rows, tag):
    path = os.path.join(DATA, f"eval-{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    out = subprocess.run(
        ["node", os.path.join(ROOT, "training", "evaluate.js"), path],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    train = load("train.jsonl.gz")
    val = load("validation.jsonl.gz")
    random.shuffle(val)
    val_a, val_b = val[: len(val) // 2], val[len(val) // 2:]
    print("train", len(train), Counter(r["label"] for r in train))
    print("valA", len(val_a), "valB", len(val_b), Counter(r["label"] for r in val_b))

    # Training set: full documents + paragraph-sized chunks (the site scores
    # paragraphs, so the model must see paragraph-length text too).
    texts, labels, weights = [], [], []
    for row in train:
        texts.append(row["text"]); labels.append(row["label"]); weights.append(1.0)
        if len(row["text"].split()) > 180:
            for c in chunks(row["text"]):
                texts.append(c); labels.append(row["label"]); weights.append(0.7)
    print("training rows with chunks:", len(texts))

    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode",
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2), min_df=3, max_features=16000,
        sublinear_tf=True, norm="l2")
    X = vectorizer.fit_transform(texts)
    y = np.array(labels)
    print("features:", X.shape)

    best = None
    for C in (1.0, 4.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(X, y, sample_weight=np.array(weights))
        probs = clf.predict_proba(vectorizer.transform([r["text"] for r in val_a]))[:, 1]
        m = auc_fpr([r["label"] for r in val_a], probs)
        print(f"C={C} model-only valA:", m)
        # False positives hurt most: prefer low human-flag rate, then AUC.
        key = (m["human_flagged_ai_rate"], -m["auc"])
        if best is None or key < best[0]:
            best = (key, C, clf)
    _, best_c, clf = best
    print("chosen C:", best_c)

    vocab = {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}
    model = {
        "vocab": vocab,
        "idf": [round(float(v), 5) for v in vectorizer.idf_],
        "coef": [round(float(v), 5) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 5),
        "meta": {
            "algorithm": "TF-IDF (word 1-2 grams) + logistic regression",
            "regularisation_C": best_c,
            "features": len(vocab),
            "training_documents": len(train),
            "training_rows_with_paragraph_chunks": len(texts),
            "dataset": "hardkazakh/gpt-vs-human-en (COLING 2025 English subset: HC3, MAGE, M4GT)",
            "dataset_licence": "CC BY-SA 4.0",
            "ai_generators_in_data": "GPT-3.5 Turbo, GPT-4, GPT-4o",
        },
    }
    with open(os.path.join(ROOT, "model.json"), "w", encoding="utf-8") as f:
        json.dump(model, f, separators=(",", ":"))
    print("model.json bytes:", os.path.getsize(os.path.join(ROOT, "model.json")))

    # Held-out evaluation with the exact browser engine.
    results = {}
    for tag, rows in (("valA", val_a), ("valB", val_b)):
        scored = node_scores(rows, tag)
        labels_ = [s["label"] for s in scored]
        results[tag] = {
            "documents": len(rows),
            "human": sum(1 for s in scored if s["label"] == 0),
            "ai": sum(1 for s in scored if s["label"] == 1),
            "combined_score": auc_fpr(labels_, [s["score"] for s in scored]),
            "model_only": auc_fpr(labels_, [s["modelProb"] for s in scored]),
            "band_counts_human": dict(Counter(s["band"] for s in scored if s["label"] == 0)),
            "band_counts_ai": dict(Counter(s["band"] for s in scored if s["label"] == 1)),
        }
        print(tag, json.dumps(results[tag], indent=1))

    # Paragraph-chunk evaluation on valB (site scores paragraphs).
    chunk_rows = []
    for row in val_b:
        for c in chunks(row["text"], max_chunks=1):
            chunk_rows.append({"text": c, "label": row["label"],
                               "sub_source": row["sub_source"], "model": row["model"]})
    scored_chunks = node_scores(chunk_rows, "valB-chunks")
    results["valB_paragraph_chunks"] = {
        "chunks": len(chunk_rows),
        "combined_score": auc_fpr([s["label"] for s in scored_chunks],
                                  [s["score"] for s in scored_chunks]),
    }
    print("valB chunks", results["valB_paragraph_chunks"])

    # Human false-positive rate by domain (valB): academic domains matter most.
    scored_b = node_scores(val_b, "valB-again")
    by_domain = defaultdict(list)
    for s in scored_b:
        if s["label"] == 0:
            by_domain[s["sub_source"]].append(s["score"])
    results["valB_human_by_domain"] = {
        d: {"n": len(v), "flagged_ai_rate": round(float((np.array(v) > 0.65).mean()), 3),
            "median_score": round(float(np.median(v)), 3)}
        for d, v in sorted(by_domain.items()) if len(v) >= 25
    }
    print("human by domain", json.dumps(results["valB_human_by_domain"], indent=1))

    metrics = {
        "dataset": model["meta"],
        "train_label_counts": dict(Counter(r["label"] for r in train)),
        "train_domains": dict(Counter(r["sub_source"] for r in train).most_common()),
        "bands": {"likely_human_below": 0.40, "likely_ai_above": 0.65},
        "results": results,
        "note": ("Validation half A chose the regularisation strength; half B was not "
                 "used for any choice and is the reported held-out result. Scores are "
                 "the deployed combined score (model 0.80 + statistics 0.10 + signs 0.10; weights chosen on validation half A)."),
    }
    with open(os.path.join(ROOT, "training", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Demo samples from validation (never trained on), chosen by domain/length only.
    def pick(label, domains):
        cands = [r for r in val if r["label"] == label and r["sub_source"] in domains
                 and 150 <= len(r["text"].split()) <= 230]
        cands.sort(key=lambda r: abs(len(r["text"].split()) - 190))
        return cands[0]
    human_sample = pick(0, ("arxiv", "wikipedia", "peerread"))
    ai_sample = pick(1, ("arxiv", "wikipedia", "peerread"))
    samples = {
        "human": {"text": human_sample["text"], "source": human_sample["sub_source"]},
        "ai": {"text": ai_sample["text"], "source": ai_sample["sub_source"],
               "generator": ai_sample["model"]},
    }
    with open(os.path.join(ROOT, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print("samples:", human_sample["sub_source"], len(human_sample["text"].split()),
          "|", ai_sample["sub_source"], ai_sample["model"], len(ai_sample["text"].split()))


if __name__ == "__main__":
    sys.exit(main())
