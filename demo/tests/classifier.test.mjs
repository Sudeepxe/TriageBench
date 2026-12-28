// Run from the repository root: node --test demo/tests/classifier.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Classifier, tokenize } from "../site/classifier.js";

const modelDir = new URL(process.env.DEMO_MODEL_DIR ?? "../site/model/", import.meta.url);
const fixture = new URL(process.env.DEMO_PARITY ?? "./parity.json", import.meta.url);
const read = (name) => readFileSync(new URL(name, modelDir));
const model = JSON.parse(read("model.json"));
const bytes = read("weights.bin");
const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const classifier = new Classifier(model, read("vocab.txt").toString("utf8"), buffer);
const parity = JSON.parse(readFileSync(fixture));

test("words are split the way scikit-learn splits them", () => {
  assert.deepEqual(tokenize("A Table.setItemCount(x) bug_id 3.5M2"), ["table", "setitemcount", "bug_id", "5m2"]);
  assert.deepEqual(tokenize("!!! ?"), []);
});

test("JavaScript gives scikit-learn's probabilities", () => {
  assert.ok(parity.length >= 20);
  for (const { text, probabilities } of parity) {
    const answer = classifier.predict(text);
    answer.probabilities.forEach((p, i) => {
      assert.ok(Math.abs(p - probabilities[i]) < 0.002, `${model.classes[i]} for ${JSON.stringify(text.slice(0, 60))}`);
    });
  }
});

test("probabilities sum to one, even for empty and huge input", () => {
  for (const text of ["", "toolbar ".repeat(20000)]) {
    const total = classifier.predict(text).probabilities.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(total - 1) < 1e-9);
  }
});

test("mismatched model files are refused", () => {
  assert.throws(() => new Classifier(model, "one\ntwo\n", buffer), /do not match/);
});
