/* AI Writing Detector — scoring engine.
   Three layers, combined with fixed weights (see lexicon.json config):
     1. Trained classifier: TF-IDF (word 1-2 grams) + logistic regression,
        trained offline in training/train_model.py and exported to model.json.
        Runs entirely in the browser; text never leaves the device.
     2. Writing statistics: sentence-length variation (burstiness), lexical
        diversity, repetition, word length, punctuation regularity.
     3. Writing signs: AI-vocabulary / phrase clusters and structural patterns
        adapted from Wikipedia: Signs of AI writing. This layer mainly
        explains the result; a single word never decides a verdict.
   The output is a probability estimate, never proof of authorship. */
(function (global) {
  "use strict";

  function clamp01(x) { return Math.max(0, Math.min(1, x)); }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  /* Tokenisation must match sklearn TfidfVectorizer(
       lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w\w+\b") */
  function tokens(text) {
    var clean = text.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    return clean.match(/[a-z0-9_]{2,}/g) || [];
  }

  function wordsOf(text) {
    return (text.match(/[A-Za-z][A-Za-z'-]*/g) || []);
  }

  function sentencesOf(text) {
    var parts = text.replace(/\s+/g, " ").match(/[^.!?]+[.!?]+["')\]]*|[^.!?]+$/g) || [];
    return parts.map(function (s) { return s.trim(); }).filter(function (s) {
      return wordsOf(s).length >= 3;
    });
  }

  /* ---- Layer 1: trained classifier ---- */
  function modelScore(text, model) {
    var toks = tokens(text);
    if (!toks.length) return { prob: 0.5, topTerms: [] };
    var counts = {};
    var i, term;
    for (i = 0; i < toks.length; i++) {
      term = toks[i];
      if (model.vocab[term] !== undefined) counts[term] = (counts[term] || 0) + 1;
      if (i + 1 < toks.length) {
        term = toks[i] + " " + toks[i + 1];
        if (model.vocab[term] !== undefined) counts[term] = (counts[term] || 0) + 1;
      }
    }
    var norm = 0, values = {};
    Object.keys(counts).forEach(function (t) {
      var idx = model.vocab[t];
      var v = (1 + Math.log(counts[t])) * model.idf[idx]; /* sublinear tf */
      values[t] = v;
      norm += v * v;
    });
    norm = Math.sqrt(norm) || 1;
    var logit = model.intercept;
    var contributions = [];
    Object.keys(values).forEach(function (t) {
      var idx = model.vocab[t];
      var c = (values[t] / norm) * model.coef[idx];
      logit += c;
      contributions.push({ term: t, contribution: c });
    });
    contributions.sort(function (a, b) { return b.contribution - a.contribution; });
    return {
      prob: sigmoid(logit),
      topTerms: contributions.filter(function (c) { return c.contribution > 0.02; }).slice(0, 6)
    };
  }

  /* ---- Layer 2: writing statistics ---- */
  function statsScore(text) {
    var words = wordsOf(text);
    var sents = sentencesOf(text);
    var n = words.length;
    if (n < 20 || sents.length < 2) {
      return { score: 0.5, details: { words: n, sentences: sents.length }, reasons: [] };
    }
    var lens = sents.map(function (s) { return wordsOf(s).length; });
    var mean = lens.reduce(function (a, b) { return a + b; }, 0) / lens.length;
    var variance = lens.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / lens.length;
    var sd = Math.sqrt(variance);
    var cv = mean > 0 ? sd / mean : 0; /* burstiness: humans vary more */

    var lower = words.map(function (w) { return w.toLowerCase(); });
    var uniq = {};
    lower.forEach(function (w) { uniq[w] = true; });
    var ttr = Object.keys(uniq).length / n;
    /* expected TTR falls with length; compare against a rough human curve */
    var expectedTtr = Math.min(0.85, 4.2 / Math.sqrt(n));
    var diversityGap = expectedTtr - ttr;

    var grams = {}, repeated = 0, totalGrams = 0;
    for (var i = 0; i + 3 < lower.length; i++) {
      var g = lower.slice(i, i + 4).join(" ");
      totalGrams++;
      if (grams[g]) repeated++;
      grams[g] = true;
    }
    var repeatRatio = totalGrams ? repeated / totalGrams : 0;

    var avgWordLen = words.reduce(function (a, w) { return a + w.length; }, 0) / n;
    var longWords = words.filter(function (w) { return w.length >= 8; }).length / n;
    var commasPerSentence = (text.match(/,/g) || []).length / sents.length;

    /* Each sub-score: 0 = human-like, 1 = machine-like. Kept conservative:
       simple non-native English also looks "regular", so no single statistic
       is allowed to dominate. */
    var burst = clamp01((0.55 - cv) / 0.45);
    var diversity = clamp01(0.5 + diversityGap * 2.2);
    var repetition = clamp01(repeatRatio * 6);
    var formality = clamp01((avgWordLen - 4.4) / 1.6) * 0.6 + clamp01((longWords - 0.12) / 0.18) * 0.4;
    var sentenceShape = clamp01(1 - Math.abs(mean - 19) / 14); /* AI centres ~19 words */

    var score = burst * 0.34 + diversity * 0.22 + repetition * 0.14 +
                formality * 0.15 + sentenceShape * 0.15;

    var reasons = [];
    if (cv < 0.35 && sents.length >= 4) {
      reasons.push("Sentence lengths are very uniform (average " + Math.round(mean) +
        " words, little variation). Human writing usually mixes short and long sentences.");
    }
    if (diversityGap > 0.08) {
      reasons.push("Vocabulary is narrower than typical human writing of this length.");
    }
    if (repeatRatio > 0.04) {
      reasons.push("Several four-word phrases repeat exactly.");
    }
    if (avgWordLen > 5.4) {
      reasons.push("Words are unusually long and formal on average (" +
        avgWordLen.toFixed(1) + " letters).");
    }
    return {
      score: clamp01(score),
      details: {
        words: n, sentences: sents.length, meanSentenceWords: Math.round(mean * 10) / 10,
        sentenceCv: Math.round(cv * 100) / 100, typeTokenRatio: Math.round(ttr * 1000) / 1000,
        repeatRatio: Math.round(repeatRatio * 1000) / 1000,
        avgWordLength: Math.round(avgWordLen * 10) / 10,
        commasPerSentence: Math.round(commasPerSentence * 10) / 10
      },
      reasons: reasons
    };
  }

  /* ---- Layer 3: writing signs (Wikipedia patterns + AI vocabulary) ---- */
  var ING_TAIL = /,\s+(highlighting|underscoring|showcasing|reflecting|emphasizing|demonstrating|illustrating|contributing|fostering|ensuring|signaling|marking|reinforcing|cementing|solidifying)\b[^.]*\./gi;
  var NOT_ONLY = /\bnot\s+(only|just|merely)\b[^.!?]{0,80}\bbut\s+(also\s+)?/gi;
  var RULE_OF_THREE = /\b[\w-]+,\s+[\w-]+,?\s+and\s+[\w-]+\b/gi;
  var TRANSITION_OPENERS = /(^|[.!?]\s+)(furthermore|moreover|additionally|consequently|nevertheless|nonetheless|in conclusion|in summary|overall|ultimately|notably|importantly),/gi;
  var BOLD_HEADER = /\*\*[^*]{2,40}\*\*\s*:/g;

  function signsScore(text, lexicon) {
    var lower = " " + text.toLowerCase().replace(/\s+/g, " ") + " ";
    var n = Math.max(wordsOf(text).length, 1);
    var hits = [];
    var weighted = 0;

    Object.keys(lexicon.phrases).forEach(function (phrase) {
      var w = lexicon.phrases[phrase];
      if (!w) return;
      var count = lower.split(phrase).length - 1;
      if (count > 0) {
        weighted += w * Math.min(count, 3);
        hits.push({ text: phrase, count: count, weight: w, kind: "phrase" });
      }
    });
    var wordCounts = {};
    (lower.match(/[a-z][a-z'-]*/g) || []).forEach(function (w) {
      wordCounts[w] = (wordCounts[w] || 0) + 1;
    });
    Object.keys(lexicon.words).forEach(function (word) {
      var count = wordCounts[word] || 0;
      if (count > 0) {
        /* Phrases already counted their words; keep word weight but cap repeats. */
        weighted += lexicon.words[word] * Math.min(count, 3) * 0.7;
        hits.push({ text: word, count: count, weight: lexicon.words[word], kind: "word" });
      }
    });

    var patterns = [];
    function countPattern(re, label, weightEach, cap) {
      var m = text.match(re);
      var c = m ? m.length : 0;
      if (c > 0) {
        weighted += weightEach * Math.min(c, cap);
        patterns.push({ text: label, count: c, weight: weightEach, kind: "pattern" });
      }
      return c;
    }
    countPattern(ING_TAIL, "sentence ending in an '-ing' tail (…, highlighting …)", 2.5, 4);
    countPattern(NOT_ONLY, "'not only / not just … but also' construction", 2.5, 3);
    var triples = countPattern(RULE_OF_THREE, "three-item lists (fast, reliable and scalable)", 0.8, 5);
    if (triples < 2) { /* one triple is normal human writing */
      weighted -= triples * 0.8;
      patterns = patterns.filter(function (p) { return p.text.indexOf("three-item") !== 0; });
    }
    countPattern(TRANSITION_OPENERS, "sentences opened with Furthermore / Moreover / Additionally …", 1.2, 5);
    countPattern(BOLD_HEADER, "bold inline headers (**Speed:** …)", 1.5, 4);
    var emDashes = (text.match(/—/g) || []).length;
    if (emDashes / n * 100 > 1.2) {
      weighted += 2;
      patterns.push({ text: "frequent em dashes (—)", count: emDashes, weight: 2, kind: "pattern" });
    }

    var density = weighted / n * 100; /* weighted signs per 100 words */
    var scale = (lexicon.config && lexicon.config.signsScale) || 5;
    var score = 1 - Math.exp(-density / scale);

    hits.sort(function (a, b) { return b.weight * b.count - a.weight * a.count; });
    return {
      score: clamp01(score),
      density: Math.round(density * 10) / 10,
      hits: hits.slice(0, 14),
      patterns: patterns
    };
  }

  /* ---- Paragraph handling ---- */
  function splitParagraphs(text) {
    var raw = text.split(/\n\s*\n|\r\n\s*\r\n/).map(function (p) { return p.trim(); })
      .filter(Boolean);
    if (raw.length === 1 && wordsOf(raw[0]).length > 220) {
      /* One big block: split into sentence groups of roughly 110 words. */
      var sents = sentencesOf(raw[0]);
      raw = [];
      var buf = [], count = 0;
      sents.forEach(function (s) {
        buf.push(s);
        count += wordsOf(s).length;
        if (count >= 110) { raw.push(buf.join(" ")); buf = []; count = 0; }
      });
      if (buf.length) raw.push(buf.join(" "));
    }
    /* Merge very short paragraphs into a neighbour; mark headings/references. */
    var out = [];
    var inReferences = false;
    raw.forEach(function (p) {
      var w = wordsOf(p).length;
      var isHeading = w <= 8 && !/[.!?]$/.test(p);
      if (/^(references|bibliography|works cited)\b/i.test(p)) inReferences = true;
      if (isHeading || inReferences) {
        out.push({ text: p, words: w, excluded: true,
                   excludeReason: inReferences ? "reference list" : "heading" });
        return;
      }
      if (w < 35 && out.length && !out[out.length - 1].excluded) {
        var prev = out[out.length - 1];
        prev.text += "\n" + p;
        prev.words += w;
        return;
      }
      out.push({ text: p, words: w, excluded: false });
    });
    return out;
  }

  function bandFor(score, config) {
    if (score < config.bands.humanBelow) return "human";
    if (score > config.bands.aiAbove) return "ai";
    return "mixed";
  }

  function analyzeParagraph(text, model, lexicon) {
    var config = lexicon.config;
    var m = modelScore(text, model);
    var st = statsScore(text);
    var sg = signsScore(text, lexicon);
    var score = config.weights.model * m.prob +
                config.weights.stats * st.score +
                config.weights.signs * sg.score;
    var reasons = [];
    if (sg.hits.length) {
      var top = sg.hits.slice(0, 6).map(function (h) {
        return "“" + h.text + "”" + (h.count > 1 ? " ×" + h.count : "");
      }).join(", ");
      reasons.push("AI-style words/phrases found: " + top + ".");
    }
    sg.patterns.forEach(function (p) {
      reasons.push("Pattern: " + p.text + (p.count > 1 ? " (" + p.count + " times)" : "") + ".");
    });
    st.reasons.forEach(function (r) { reasons.push(r); });
    if (m.prob > 0.75) {
      reasons.push("The trained model reads this wording as strongly machine-like" +
        (m.topTerms.length ? " (strongest signals: " +
          m.topTerms.slice(0, 4).map(function (t) { return "“" + t.term + "”"; }).join(", ") + ")" : "") + ".");
    } else if (m.prob < 0.25) {
      reasons.push("The trained model reads this wording as human-like.");
    }
    if (!reasons.length) reasons.push("No strong machine-writing signs in this paragraph.");
    return {
      text: text,
      words: wordsOf(text).length,
      score: clamp01(score),
      band: bandFor(score, config),
      modelProb: m.prob,
      statsScore: st.score,
      signsScore: sg.score,
      signsDensity: sg.density,
      hits: sg.hits,
      patterns: sg.patterns,
      stats: st.details,
      reasons: reasons
    };
  }

  function analyze(text, model, lexicon) {
    var config = lexicon.config;
    var paras = splitParagraphs(text);
    var scored = [], totalWords = 0, weightedSum = 0;
    var bandWords = { human: 0, mixed: 0, ai: 0 };
    paras.forEach(function (p) {
      if (p.excluded || p.words < 12) {
        scored.push({ text: p.text, words: p.words, excluded: true,
                      excludeReason: p.excludeReason || "too short to judge" });
        return;
      }
      var r = analyzeParagraph(p.text, model, lexicon);
      r.excluded = false;
      scored.push(r);
      totalWords += r.words;
      weightedSum += r.score * r.words;
      bandWords[r.band] += r.words;
    });
    var overall = totalWords ? weightedSum / totalWords : 0.5;
    var allWords = wordsOf(text).length;
    return {
      overall: clamp01(overall),
      band: bandFor(overall, config),
      totalWords: allWords,
      scoredWords: totalWords,
      confidence: totalWords >= config.minWordsConfident ? "normal" : "low",
      bandShares: {
        human: totalWords ? bandWords.human / totalWords : 0,
        mixed: totalWords ? bandWords.mixed / totalWords : 0,
        ai: totalWords ? bandWords.ai / totalWords : 0
      },
      paragraphs: scored,
      readingMinutes: Math.max(1, Math.round(allWords / 200))
    };
  }

  var api = {
    tokens: tokens, wordsOf: wordsOf, sentencesOf: sentencesOf,
    modelScore: modelScore, statsScore: statsScore, signsScore: signsScore,
    splitParagraphs: splitParagraphs, analyzeParagraph: analyzeParagraph,
    analyze: analyze, bandFor: bandFor
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.Detector = api;
})(typeof window !== "undefined" ? window : globalThis);
