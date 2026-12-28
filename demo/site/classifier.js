// Arm 0 (TF-IDF + logistic regression) in plain JavaScript.
//
// It repeats what scikit-learn does at prediction time: lower-case the text,
// split it into words, count single words and word pairs, weight and normalise
// the counts, then apply one linear score per component and a softmax.
// tests/classifier.test.mjs checks it against scikit-learn's own answers.

const WORD = /[\p{L}\p{N}_]{2,}/gu; // scikit-learn's default: runs of 2+ word characters

export function tokenize(text) {
  return text.toLowerCase().match(WORD) ?? [];
}

export class Classifier {
  constructor(model, vocabText, weights) {
    const terms = vocabText.split("\n").slice(0, -1);
    const n = model.n_features;
    const k = model.classes.length;
    if (terms.length !== n || weights.byteLength !== 4 * n + 2 * n * k) {
      throw new Error("The model files do not match each other.");
    }
    this.info = model;
    this.classes = model.classes;
    this.index = new Map(terms.map((term, i) => [term, i]));
    this.idf = new Float32Array(weights, 0, n);
    this.coef = new Int16Array(weights, 4 * n, n * k);
  }

  /** Known n-grams in the text with their normalised TF-IDF weights. */
  features(text) {
    const words = tokenize(text);
    const counts = new Map();
    const add = (term) => {
      const i = this.index.get(term);
      if (i !== undefined) counts.set(i, { term, count: (counts.get(i)?.count ?? 0) + 1 });
    };
    words.forEach((word, i) => {
      add(word);
      if (i + 1 < words.length) add(`${word} ${words[i + 1]}`);
    });
    let sumOfSquares = 0;
    const found = [...counts].map(([i, { term, count }]) => {
      const value = (1 + Math.log(count)) * this.idf[i];
      sumOfSquares += value * value;
      return { i, term, value };
    });
    const norm = Math.sqrt(sumOfSquares) || 1;
    for (const feature of found) feature.value /= norm;
    return found;
  }

  weight(feature, classIndex) {
    return this.coef[feature * this.classes.length + classIndex] * this.info.scales[classIndex];
  }

  predict(text) {
    const found = this.features(text);
    const scores = this.info.intercepts.slice();
    for (const { i, value } of found) {
      for (let c = 0; c < scores.length; c++) scores[c] += value * this.weight(i, c);
    }
    const top = Math.max(...scores);
    const exp = scores.map((s) => Math.exp(s - top));
    const total = exp.reduce((a, b) => a + b, 0);
    const probabilities = exp.map((e) => e / total);
    const best = scores.indexOf(top);
    return { label: this.classes[best], best, probabilities, found };
  }

  /**
   * The n-grams that favour one component over the average component. Only
   * differences between components affect the answer, so the average is removed.
   */
  explain(found, classIndex, limit = 6) {
    const k = this.classes.length;
    return found
      .map(({ i, term, value }) => {
        let average = 0;
        for (let c = 0; c < k; c++) average += this.weight(i, c) / k;
        return { term, contribution: value * (this.weight(i, classIndex) - average) };
      })
      .filter((t) => t.contribution > 0)
      .sort((a, b) => b.contribution - a.contribution)
      .slice(0, limit);
  }
}

export function decodeBase64(text) {
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer;
}

export async function loadClassifier(base = "model/") {
  const get = async (name) => {
    const response = await fetch(base + name);
    if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
    return response;
  };
  const [model, vocab, weights] = await Promise.all([
    get("model.json").then((r) => r.json()),
    get("vocab.txt").then((r) => r.text()),
    get("weights.b64").then((r) => r.text()).then(decodeBase64),
  ]);
  return new Classifier(model, vocab, weights);
}
