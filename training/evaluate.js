/* Scores a JSON list of {text,label,sub_source,model} with the exact browser
   engine (src/detector.js) so reported metrics match the deployed site. */
const fs = require("fs");
const path = require("path");
const Detector = require(path.join(__dirname, "..", "src", "detector.js"));

const root = path.join(__dirname, "..");
const model = JSON.parse(fs.readFileSync(path.join(root, "model.json"), "utf8"));
const lexicon = JSON.parse(fs.readFileSync(path.join(root, "src", "lexicon.json"), "utf8"));
const input = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

const out = input.map((row) => {
  const r = Detector.analyzeParagraph(row.text, model, lexicon);
  return {
    label: row.label,
    sub_source: row.sub_source || null,
    model_name: row.model || null,
    words: r.words,
    score: r.score,
    band: r.band,
    modelProb: r.modelProb,
    statsScore: r.statsScore,
    signsScore: r.signsScore,
    signsDensity: r.signsDensity,
  };
});
process.stdout.write(JSON.stringify(out));
