/* Run: node tests/test_detector.js */
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const Detector = require(path.join(__dirname, "..", "src", "detector.js"));
const root = path.join(__dirname, "..");
const model = JSON.parse(fs.readFileSync(path.join(root, "model.json"), "utf8"));
const lexicon = JSON.parse(fs.readFileSync(path.join(root, "src", "lexicon.json"), "utf8"));
const samples = JSON.parse(fs.readFileSync(path.join(root, "samples.json"), "utf8"));

let passed = 0;
function check(name, fn) {
  fn();
  passed++;
  console.log("PASS", name);
}

check("human sample scores likely human", () => {
  const r = Detector.analyze(samples.human.text, model, lexicon);
  assert.strictEqual(r.band, "human", `score=${r.overall}`);
});

check("AI sample scores likely AI", () => {
  const r = Detector.analyze(samples.ai.text, model, lexicon);
  assert.strictEqual(r.band, "ai", `score=${r.overall}`);
});

check("classic AI-style paragraph is flagged with reasons", () => {
  const text = "In today's fast-paced world, artificial intelligence plays a crucial role in " +
    "transforming the educational landscape. Furthermore, it is important to note that AI tools " +
    "not only enhance learning outcomes but also foster a more engaging experience for students. " +
    "By leveraging cutting-edge technology, educators can delve into valuable insights that " +
    "underscore the importance of data-driven decision-making. Moreover, these innovative " +
    "solutions serve as a testament to the enduring power of technology. In conclusion, this " +
    "integration is a significant step towards a comprehensive and robust learning ecosystem.";
  const r = Detector.analyze(text, model, lexicon);
  assert.strictEqual(r.band, "ai", `score=${r.overall}`);
  assert.ok(r.paragraphs[0].reasons.join(" ").includes("delve"));
});

check("headings and references are excluded", () => {
  const text = "Introduction\n\n" + samples.human.text +
    "\n\nReferences\n\nSmith, J. (2020). A paper. Journal of Examples, 1(1), 1-10.";
  const r = Detector.analyze(text, model, lexicon);
  assert.ok(r.paragraphs.some((p) => p.excluded && p.excludeReason === "heading"));
  assert.ok(r.paragraphs.some((p) => p.excluded && p.excludeReason === "reference list"));
});

check("short text is low confidence and unscored paragraphs do not crash", () => {
  const r = Detector.analyze("The cat sat on the mat. It was warm.", model, lexicon);
  assert.strictEqual(r.confidence, "low");
});

check("scores stay within 0..1", () => {
  for (const t of [samples.human.text, samples.ai.text, "word ".repeat(300)]) {
    const r = Detector.analyze(t, model, lexicon);
    assert.ok(r.overall >= 0 && r.overall <= 1);
  }
});

check("lexicon is comprehensive", () => {
  const words = Object.keys(lexicon.words).length;
  const phrases = Object.keys(lexicon.phrases).filter((p) => lexicon.phrases[p] > 0).length;
  assert.ok(words >= 100 && phrases >= 150, `words=${words} phrases=${phrases}`);
  console.log(`   lexicon: ${words} words, ${phrases} phrases`);
});

console.log(`\n${passed} tests passed`);
