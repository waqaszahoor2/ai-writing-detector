/* TextCheck UI. All checking happens locally: model.json + lexicon.json are
   downloaded once, then Detector.analyze runs in this tab. Uploaded files are
   read with pdf.js / mammoth.js in the browser and never sent anywhere. */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var model = null, lexicon = null, samples = null, lastResult = null, lastText = "";

  var BAND_LABEL = { human: "Likely human", mixed: "Mixed / uncertain", ai: "Likely AI" };
  var BAND_SUB = {
    human: "The writing patterns look human. That is an estimate, not a guarantee.",
    mixed: "Signals disagree, or only part of the text looks machine-written. Check the paragraphs below.",
    ai: "Strong machine-writing patterns across most of the text. Still an estimate, not proof."
  };

  function setStatus(msg, isError) {
    var el = $("statusLine");
    el.textContent = msg || "";
    el.className = "status" + (isError ? " error" : "");
  }

  function wordCount(text) {
    return (text.match(/[A-Za-z][A-Za-z'-]*/g) || []).length;
  }

  function updateCount() {
    var n = wordCount($("inputText").value);
    $("wordCount").textContent = n.toLocaleString() + (n === 1 ? " word" : " words") +
      (n > 0 && n < 150 ? " · under 150 words = low confidence" : "");
  }

  function loadAssets() {
    if (model && lexicon) return Promise.resolve();
    setStatus("Loading the model (one time, about 0.5 MB)…");
    return Promise.all([
      fetch("model.json").then(function (r) { if (!r.ok) throw new Error("model"); return r.json(); }),
      fetch("src/lexicon.json").then(function (r) { if (!r.ok) throw new Error("lexicon"); return r.json(); })
    ]).then(function (parts) {
      model = parts[0]; lexicon = parts[1];
      setStatus("");
    });
  }

  function loadSamples() {
    if (samples) return Promise.resolve(samples);
    return fetch("samples.json").then(function (r) { return r.json(); })
      .then(function (s) { samples = s; return s; });
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function showScreen(which) {
    $("checkerScreen").hidden = which !== "checker";
    $("resultScreen").hidden = which !== "result";
    window.scrollTo({ top: 0 });
  }

  function runCheck() {
    var text = $("inputText").value.trim();
    var n = wordCount(text);
    if (n < 40) {
      setStatus("Please add more text — at least 40 words. A single sentence cannot be judged fairly.", true);
      return;
    }
    if (n > 30000) {
      setStatus("That is over 30,000 words. Please check it in parts.", true);
      return;
    }
    var btn = $("checkButton");
    btn.disabled = true;
    btn.textContent = "Checking…";
    loadAssets().then(function () {
      /* Let the button state paint before the (fast) synchronous scoring. */
      return new Promise(function (resolve) { setTimeout(resolve, 30); });
    }).then(function () {
      lastText = text;
      lastResult = Detector.analyze(text, model, lexicon);
      renderResult(lastResult);
      showScreen("result");
    }).catch(function () {
      setStatus("The model could not be loaded. Check your connection and try again.", true);
    }).finally(function () {
      btn.disabled = false;
      btn.textContent = "Check text";
    });
  }

  function renderResult(r) {
    var pct = Math.round(r.overall * 100);
    $("overallScore").textContent = pct + "%";
    var bandEl = $("overallBand");
    bandEl.textContent = BAND_LABEL[r.band];
    bandEl.className = "result-band " + r.band;
    $("resultSub").textContent = BAND_SUB[r.band] +
      " Score = estimated probability the writing is AI-generated.";

    var bar = $("shareBar");
    bar.innerHTML = "";
    ["human", "mixed", "ai"].forEach(function (b) {
      if (r.bandShares[b] > 0) {
        var d = document.createElement("div");
        d.className = b;
        d.style.width = (r.bandShares[b] * 100) + "%";
        bar.appendChild(d);
      }
    });
    $("shareLegend").innerHTML = ["human", "mixed", "ai"].map(function (b) {
      return '<span><span class="dot ' + b + '"></span>' + BAND_LABEL[b] + ": " +
        Math.round(r.bandShares[b] * 100) + "% of words</span>";
    }).join("");

    $("confidenceLine").textContent = r.confidence === "low"
      ? "Low confidence: only " + r.scoredWords + " scored words. Under about 150 words, treat this as a rough hint only."
      : "";

    var scored = r.paragraphs.filter(function (p) { return !p.excluded; });
    var avgSigns = scored.length
      ? scored.reduce(function (a, p) { return a + p.signsDensity; }, 0) / scored.length : 0;
    $("statRow").innerHTML =
      "<span><strong>" + r.totalWords.toLocaleString() + "</strong> words</span>" +
      "<span><strong>" + scored.length + "</strong> paragraphs scored</span>" +
      "<span><strong>" + r.readingMinutes + " min</strong> reading time</span>" +
      "<span><strong>" + avgSigns.toFixed(1) + "</strong> AI-style signs per 100 words</span>";

    var list = $("paragraphList");
    list.innerHTML = "";
    r.paragraphs.forEach(function (p, i) {
      var row = document.createElement("div");
      row.className = "para" + (p.excluded ? " excluded" : "");
      if (p.excluded) {
        row.innerHTML =
          '<div class="margin-tag excluded">—<small>' + escapeHtml(p.excludeReason) + "</small></div>" +
          '<div><div class="para-text">' + escapeHtml(p.text) + "</div>" +
          '<div class="para-meta">Not scored</div></div>';
      } else {
        var pPct = Math.round(p.score * 100);
        row.innerHTML =
          '<div class="margin-tag ' + p.band + '">' + pPct + "%<small>" +
            BAND_LABEL[p.band].replace("Likely ", "").replace(" / uncertain", "") + "</small></div>" +
          '<div><div class="para-text">' + escapeHtml(p.text) + "</div>" +
          '<div class="para-meta">Paragraph ' + (i + 1) + " · " + p.words +
            ' words · tap for reasons</div>' +
          '<div class="para-reasons" hidden>' +
            "<h4>Why this score</h4><ul>" +
            p.reasons.map(function (x) { return "<li>" + escapeHtml(x) + "</li>"; }).join("") +
            "</ul>" +
            '<div class="layer-row">' +
              "<span>Trained model <strong>" + Math.round(p.modelProb * 100) + "%</strong></span>" +
              "<span>Writing statistics <strong>" + Math.round(p.statsScore * 100) + "%</strong></span>" +
              "<span>AI-style signs <strong>" + Math.round(p.signsScore * 100) + "%</strong> (" +
                p.signsDensity + " per 100 words)</span>" +
              "<span>Average sentence <strong>" + p.stats.meanSentenceWords + " words</strong></span>" +
            "</div></div></div>";
        row.style.cursor = "pointer";
        row.setAttribute("role", "button");
        row.setAttribute("tabindex", "0");
        row.setAttribute("aria-expanded", "false");
        var toggle = function () {
          var box = row.querySelector(".para-reasons");
          box.hidden = !box.hidden;
          row.setAttribute("aria-expanded", String(!box.hidden));
        };
        row.addEventListener("click", toggle);
        row.addEventListener("keydown", function (e) {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
        });
      }
      list.appendChild(row);
    });
  }

  function downloadReport() {
    if (!lastResult) return;
    var r = lastResult;
    var date = new Date().toLocaleString();
    var rows = r.paragraphs.map(function (p, i) {
      if (p.excluded) {
        return "<tr><td>—</td><td>Not scored (" + escapeHtml(p.excludeReason) + ")</td><td>" +
          escapeHtml(p.text) + "</td></tr>";
      }
      return "<tr><td><strong>" + Math.round(p.score * 100) + "%</strong><br>" + BAND_LABEL[p.band] +
        "</td><td>" + p.reasons.map(escapeHtml).join("<br>") +
        "<br><em>Model " + Math.round(p.modelProb * 100) + "% · Statistics " +
        Math.round(p.statsScore * 100) + "% · Signs " + Math.round(p.signsScore * 100) + "%</em></td><td>" +
        escapeHtml(p.text) + "</td></tr>";
    }).join("");
    var html = "<!DOCTYPE html><html><head><meta charset='utf-8'><title>TextCheck report</title>" +
      "<style>body{font-family:Arial,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#1a1d21}" +
      "table{border-collapse:collapse;width:100%}td{border:1px solid #ddd;padding:10px;vertical-align:top;font-size:14px}" +
      ".note{background:#fbf0d9;padding:12px;border-radius:8px}</style></head><body>" +
      "<h1>TextCheck report</h1><p>" + escapeHtml(date) + " · " + r.totalWords + " words</p>" +
      "<h2>Overall: " + Math.round(r.overall * 100) + "% — " + BAND_LABEL[r.band] + "</h2>" +
      "<p>Likely human " + Math.round(r.bandShares.human * 100) + "% of words · Mixed " +
      Math.round(r.bandShares.mixed * 100) + "% · Likely AI " + Math.round(r.bandShares.ai * 100) + "%</p>" +
      "<p class='note'>This is a probability estimate from writing patterns, not proof of authorship. " +
      "Do not use it alone for marks, discipline or payment decisions.</p>" +
      "<table><tr><td><strong>Score</strong></td><td><strong>Reasons</strong></td><td><strong>Paragraph</strong></td></tr>" +
      rows + "</table></body></html>";
    var blob = new Blob([html], { type: "text/html" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "textcheck-report.html";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000);
  }

  /* ---- File upload: TXT / DOCX (mammoth) / PDF (pdf.js), all local ---- */
  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = reject;
      document.head.appendChild(s);
    });
  }

  function extractPdf(file) {
    return import("./vendor/pdf.min.mjs").then(function (pdfjs) {
      pdfjs.GlobalWorkerOptions.workerSrc = "vendor/pdf.worker.min.mjs";
      return file.arrayBuffer().then(function (buf) {
        return pdfjs.getDocument({ data: buf }).promise;
      }).then(function (pdf) {
        var pages = [];
        var chain = Promise.resolve();
        for (var i = 1; i <= pdf.numPages; i++) {
          (function (pageNum) {
            chain = chain.then(function () {
              return pdf.getPage(pageNum).then(function (page) {
                return page.getTextContent();
              }).then(function (content) {
                var text = "", lastY = null;
                content.items.forEach(function (item) {
                  var y = item.transform ? item.transform[5] : null;
                  if (lastY !== null && y !== null && Math.abs(y - lastY) > 2) text += "\n";
                  text += item.str + " ";
                  lastY = y;
                });
                pages.push(text.trim());
              });
            });
          })(i);
        }
        return chain.then(function () { return pages.join("\n\n"); });
      });
    });
  }

  function handleFile(file) {
    if (!file) return;
    if (file.size > 15 * 1024 * 1024) {
      setStatus("File is larger than 15 MB. Please use a smaller file or paste the text.", true);
      return;
    }
    var name = file.name.toLowerCase();
    setStatus("Reading " + file.name + " in your browser…");
    var work;
    if (name.endsWith(".txt")) {
      work = file.text();
    } else if (name.endsWith(".docx")) {
      work = loadScript("vendor/mammoth.browser.min.js").then(function () {
        return file.arrayBuffer();
      }).then(function (buf) {
        return window.mammoth.extractRawText({ arrayBuffer: buf });
      }).then(function (res) { return res.value; });
    } else if (name.endsWith(".pdf")) {
      work = extractPdf(file);
    } else {
      setStatus("Only PDF, DOCX and TXT files are supported.", true);
      return;
    }
    work.then(function (text) {
      text = (text || "").trim();
      if (wordCount(text) < 10) {
        setStatus("Could not read enough text from that file. If it is a scanned PDF, paste the text instead.", true);
        return;
      }
      $("inputText").value = text;
      updateCount();
      setStatus("Loaded " + file.name + " (" + wordCount(text).toLocaleString() +
        " words). Press “Check text”. Tables and reference lists may add noise — you can delete them first.");
    }).catch(function () {
      setStatus("That file could not be read. Try pasting the text instead.", true);
    });
  }

  /* ---- Wiring ---- */
  $("inputText").addEventListener("input", updateCount);
  $("checkButton").addEventListener("click", runCheck);
  $("clearButton").addEventListener("click", function () {
    $("inputText").value = "";
    updateCount();
    setStatus("");
    $("inputText").focus();
  });
  $("fileInput").addEventListener("change", function (e) {
    handleFile(e.target.files[0]);
    e.target.value = "";
  });
  function useSample(kind) {
    loadSamples().then(function (s) {
      $("inputText").value = s[kind].text;
      updateCount();
      setStatus(kind === "human"
        ? "Human sample loaded (real human writing from the " + s.human.source + " test set, never used in training). Press “Check text”."
        : "AI sample loaded (generated by " + (s.ai.generator || "an AI model") + ", from the " + s.ai.source + " test set). Press “Check text”.");
    }).catch(function () { setStatus("Samples could not be loaded.", true); });
  }
  $("humanSample").addEventListener("click", function () { useSample("human"); });
  $("aiSample").addEventListener("click", function () { useSample("ai"); });
  $("backButton").addEventListener("click", function () { showScreen("checker"); });
  $("againButton").addEventListener("click", function () {
    $("inputText").value = "";
    updateCount();
    setStatus("");
    showScreen("checker");
  });
  $("homeLink").addEventListener("click", function (e) {
    e.preventDefault();
    showScreen("checker");
  });
  $("downloadButton").addEventListener("click", downloadReport);
  $("howButton").addEventListener("click", function () { $("howModal").hidden = false; });
  $("howClose").addEventListener("click", function () { $("howModal").hidden = true; });
  $("howModal").addEventListener("click", function (e) {
    if (e.target === $("howModal")) $("howModal").hidden = true;
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") $("howModal").hidden = true;
  });
  updateCount();
})();
