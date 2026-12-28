import { bars, columns, describe, dotRows, el, lines, table } from "./charts.js";
import { loadClassifier } from "./classifier.js";

const $ = (id) => document.getElementById(id);
const SPLITS = { test_in_distribution: "Same period as training", test_temporal_shift: "2015 onward" };
const [SAME, LATER] = Object.keys(SPLITS);
const SPLIT_CHOICES = { [SAME]: "Same period", [LATER]: SPLITS[LATER] }; // short enough for a phone
const percent = (v) => (v > 0 && v < 0.01 ? "<1%" : `${Math.round(v * 100)}%`);
const shortName = (component) => component.replace(/\s*\(deprecated.*\)$/, " (deprecated)");

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

/** A row of radio buttons. Returns a function that reads the current choice. */
function choice(fieldset, options, onChange) {
  for (const [i, [value, name]] of Object.entries(options).entries()) {
    const input = el("input", { type: "radio", name: fieldset.id, value });
    input.checked = i === 0;
    input.addEventListener("change", onChange);
    fieldset.append(el("label", {}, input, el("span", {}, name)));
  }
  return () => fieldset.querySelector("input:checked").value;
}

// ---- Live routing ---------------------------------------------------------

let classifier;
let samples = [];

function currentText() {
  return `${$("summary").value}\n\n${$("description").value}`; // same join as combine_text() in Python
}

/** The chosen sample, as long as its text has not been edited. */
function currentSample() {
  const sample = samples.find((s) => s.id === $("sample").value);
  return sample && currentText() === normalise(sample) ? sample : undefined;
}
// Form fields turn Windows line endings into \n, which the model ignores anyway.
const normalise = (s) => `${s.summary}\n\n${s.description}`.replace(/\r\n?/g, "\n");

function timed(text) {
  classifier.predict(text);
  const runs = 20;
  const start = performance.now();
  let answer;
  for (let i = 0; i < runs; i++) answer = classifier.predict(text);
  return { answer, ms: (performance.now() - start) / runs };
}

function verdict(prediction, actual) {
  const right = prediction === actual;
  return el("span", { class: right ? "right" : "wrong" }, right ? " ✓ correct" : " ✗ wrong");
}

function route() {
  const panel = $("answer");
  if (!classifier) return;
  const text = currentText();
  if (!text.trim()) {
    panel.replaceChildren(el("p", { class: "muted" }, "Write a summary or pick a test issue first."));
    return;
  }
  const { answer, ms } = timed(text);
  if (!answer.found.length) {
    panel.replaceChildren(
      el("p", { class: "kicker" }, "No decision"),
      el("p", {}, "The model recognises none of these words, so any answer would be a guess. It learned from English bug reports about Eclipse."));
    return;
  }
  const ranked = answer.probabilities.map((p, i) => ({ p, name: shortName(classifier.classes[i]) }))
    .sort((a, b) => b.p - a.p).slice(0, 5);
  const list = el("div", { class: "bars" }, ...ranked.map(({ p, name }) => {
    const fill = el("div", { class: "fill" });
    fill.style.width = `${p * 100}%`;
    return el("div", { class: "bar" }, el("span", {}, name), el("div", { class: "track" }, fill),
      el("span", { class: "value" }, percent(p)));
  }));
  const parts = [
    el("p", { class: "kicker" }, "Send it to"),
    el("p", { class: "pick" }, shortName(answer.label)),
    list,
    el("p", { class: "kicker" }, `Words that point to ${shortName(answer.label)}`),
    el("ul", { class: "terms" }, ...classifier.explain(answer.found, answer.best).map((t) => el("li", {}, t.term))),
  ];
  const sample = currentSample();
  if (sample) {
    const stored = sample.qlora_prediction;
    parts.push(el("dl", { class: "truth" },
      el("dt", {}, "Where the issue really ended up"), el("dd", {}, shortName(sample.component)),
      el("dt", {}, "TF-IDF, live"), el("dd", {}, shortName(answer.label), verdict(answer.label, sample.component)),
      el("dt", {}, "QLoRA Qwen2.5-1.5B, stored result"),
      el("dd", {}, stored ? shortName(stored) : "No valid component", verdict(stored, sample.component))));
  }
  const time = ms < 0.05 ? "under 0.05" : ms.toFixed(ms < 1 ? 2 : 1);
  parts.push(el("p", { class: "muted" },
    `Computed in your browser in ${time} ms (average of 20 runs) from ${answer.found.length} known words and word pairs.`));
  panel.replaceChildren(...parts);
}

function fillSample() {
  const sample = samples.find((s) => s.id === $("sample").value);
  $("summary").value = sample?.summary ?? "";
  $("description").value = sample?.description ?? "";
  route();
}

async function startRouting() {
  $("issue-form").addEventListener("submit", (e) => {
    e.preventDefault();
    route();
  });
  $("sample").addEventListener("change", fillSample);
  $("random").addEventListener("click", () => {
    const others = samples.filter((s) => s.id !== $("sample").value);
    if (!others.length) return;
    $("sample").value = others[Math.floor(Math.random() * others.length)].id;
    fillSample();
  });
  try {
    [classifier, samples] = await Promise.all([loadClassifier(), getJson("model/samples.json")]);
  } catch (error) {
    console.error(error);
    const retry = el("button", { type: "button", class: "quiet" }, "Reload the page");
    retry.addEventListener("click", () => location.reload());
    $("model-status").textContent = "";
    $("answer").replaceChildren(
      el("p", {}, "The model could not be loaded. The measured results below still work."), retry);
    return;
  }
  for (const [split, name] of Object.entries(SPLITS)) {
    $("sample").append(el("optgroup", { label: `Test issue: ${name.toLowerCase()}` }, ...samples
      .filter((s) => s.split === split).map((s) => el("option", { value: s.id }, s.summary))));
  }
  const info = classifier.info;
  $("provenance").textContent =
    `The live model is Arm 0 of the benchmark, retrained with the published settings on ${info.n_train_examples.toLocaleString("en")} issues, because the original run did not save its model. ` +
    "The test issues in the list were drawn at random from short ones, without looking at any model's answer.";
  $("route").disabled = false;
  $("model-status").textContent = "Model ready";
  if (!currentText().trim()) {
    $("sample").value = samples[0].id;
    fillSample();
  }
}

// ---- Measured results -----------------------------------------------------

function showComparison({ arms }) {
  const names = { macro_f1: "Macro-F1", micro_f1: "Micro-F1" };
  const headings = {
    macro_f1: ["Averaged over components, no clear winner",
      "The three trained models overlap on macro-F1, which counts every component equally. Every trained model gets worse on issues filed from 2015 onward."],
    micro_f1: ["Counted per issue, DistilBERT beats TF-IDF",
      "Micro-F1 is plain accuracy, so large components such as UI dominate it. DistilBERT is ahead of TF-IDF on both sets of test issues."],
  };
  const draw = () => {
    const key = metric();
    [$("compare-title").textContent, $("compare-text").textContent] = headings[key];
    dotRows($("compare-chart"), {
      label: `${names[key]} for five models on two sets of test issues`,
      ticks: [0, 0.2, 0.4, 0.6, 0.8, 1],
      position: (v) => v,
      format: (v) => v.toFixed(1),
      rows: arms.map((arm) => ({
        name: arm.name,
        note: arm.tested_on,
        points: [SAME, LATER].map((split, i) => {
          const s = arm.scores[split][key];
          return { ...s, series: "ab"[i], text: s.value.toFixed(3),
            label: `${SPLITS[split].toLowerCase()}. ${arm.interval}: ${s.low.toFixed(3)} to ${s.high.toFixed(3)}` };
        }),
      })),
    });
  };
  const metric = choice($("metric-switch"), names, draw);
  draw();
  const cell = (s) => `${s.value.toFixed(3)} (${s.low.toFixed(3)}–${s.high.toFixed(3)})`;
  $("compare-table").append(table(
    ["Model", "Macro-F1, same period", "Macro-F1, 2015 onward", "Micro-F1, same period", "Micro-F1, 2015 onward", "Tested on"],
    arms.map((a) => [a.name, ...Object.keys(names).flatMap((k) => [SAME, LATER].map((s) => cell(a.scores[s][k]))), a.tested_on])));
}

function showMistakes(results, live) {
  const sources = { live: ["TF-IDF", live], qlora: ["QLoRA Qwen2.5-1.5B", results.qlora_confusion] };
  const available = Object.fromEntries(Object.entries(sources).filter(([, s]) => s[1]).map(([k, s]) => [k, s[0]]));
  const draw = () => {
    const [name, data] = sources[model()];
    const { n, per_class: perClass, confusion_matrix: matrix } = data[split()];
    const bySize = Object.keys(perClass).sort((a, b) => perClass[b].support - perClass[a].support);
    const shown = bySize.slice(0, 10);
    const rows = shown.map((actual) => {
      const total = perClass[actual].support;
      const cells = [...shown, null].map((predicted) => {
        const count = predicted ? matrix[actual][predicted] ?? 0
          : Object.entries(matrix[actual]).reduce((sum, [c, v]) => sum + (shown.includes(c) ? 0 : v), 0);
        const td = el("td", {}, count ? percent(count / total) : "");
        td.style.setProperty("--share", (count / total).toFixed(3));
        if (count / total > 0.7) td.className = "strong";
        describe(td, `${count.toLocaleString("en")} of ${total.toLocaleString("en")}`,
          `${shortName(actual)} issues sent to ${predicted ? shortName(predicted) : "another component"}`);
        return td;
      });
      return el("tr", {}, el("th", { scope: "row" }, shortName(actual)), ...cells);
    });
    $("matrix").replaceChildren(el("table", { class: "matrix" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Actual ↓ Sent to →"),
        ...shown.map((c) => el("th", { scope: "col" }, shortName(c))), el("th", { scope: "col" }, "Other"))),
      el("tbody", {}, ...rows)));
    $("matrix-caption").textContent = model() === "live"
      ? `The live model on all ${n.toLocaleString("en")} test issues, scored when it was exported. Macro-F1 ${data[split()].primary_macro_f1.toFixed(3)}, micro-F1 ${data[split()].full_micro_f1.toFixed(3)}. The ten most common components are shown.`
      : `Stored QLoRA answers on ${n} test issues, so small components have only a few examples each. The ten most common components are shown.`;
    $("matrix-table").replaceChildren(table(["Component", "Precision", "Recall", "F1", "Issues"],
      bySize.map((c) => [shortName(c), ...["precision", "recall", "f1"].map((k) => perClass[c][k].toFixed(2)),
        perClass[c].support.toLocaleString("en")])));
  };
  const model = choice($("matrix-model"), available, draw);
  const split = choice($("matrix-split"), SPLIT_CHOICES, draw);
  draw();
}

function showSpeed({ arms }) {
  const ms = (v) => `${v < 1 ? v.toFixed(2) : v < 10 ? v.toFixed(1) : Math.round(v)} ms`;
  dotRows($("speed-chart"), {
    label: "Median and 95th percentile latency for five models, logarithmic scale",
    ticks: [0.1, 1, 10, 100, 1000],
    position: (v) => (Math.log10(v) + 1) / 4,
    format: (v) => `${v.toLocaleString("en")} ms`,
    rows: arms.map((a) => ({
      name: a.name,
      note: `median ${ms(a.latency_ms.p50)}`,
      points: [
        { value: a.latency_ms.p95, hollow: true, text: ms(a.latency_ms.p95), label: "95th percentile" },
        { value: a.latency_ms.p50, series: "a", text: ms(a.latency_ms.p50), label: "median" },
      ],
    })),
  });
  $("speed-table").append(table(["Model", "Median", "95th percentile"],
    arms.map((a) => [a.name, ms(a.latency_ms.p50), ms(a.latency_ms.p95)])));
}

function showLabels({ arms, efficiency }) {
  const names = Object.fromEntries(arms.map((a) => [a.id, a.name]));
  const regime = (p) => (p.per_class === "full" ? "all data" : Number(p.per_class).toLocaleString("en"));
  const score = (s, seeds) => s.value.toFixed(3) + (seeds > 1 ? ` ± ${s.sd.toFixed(3)}` : "");
  const draw = () => lines($("labels-chart"), {
    label: "Macro-F1 by number of training examples for three models",
    categories: ["50", "200", "1,000", "All data"],
    ticks: [0, 0.2, 0.4, 0.6, 0.8],
    series: efficiency.map((arm, i) => ({
      id: "abc"[i],
      name: names[arm.id],
      points: arm.points.map((p) => ({ value: p.macro_f1[split()].value, text: score(p.macro_f1[split()], p.n_seeds),
        label: `${regime(p)}${p.per_class === "full" ? "" : " per component"}` })),
    })),
  });
  const split = choice($("labels-split"), SPLIT_CHOICES, draw);
  draw();
  $("labels-table").append(table(["Model and test issues", "50", "200", "1,000", "All"],
    efficiency.flatMap((arm) => [SAME, LATER].map((s) =>
      [`${names[arm.id]}, ${SPLITS[s].toLowerCase()}`, ...arm.points.map((p) => score(p.macro_f1[s], p.n_seeds))]))));
}

function showDataset({ dataset }) {
  const count = (v) => v.toLocaleString("en");
  const components = Object.entries(dataset.components);
  const years = Object.entries(dataset.per_year);
  $("dataset-text").textContent =
    `${count(dataset.n_issues)} issues from the Eclipse Platform tracker, each filed under one of ${components.length} components. ` +
    "Models see only the summary and description, as written when the issue was filed.";
  $("relabelled").textContent = dataset.relabelled_pct.toFixed(1);
  const boundary = Number(dataset.boundary.slice(0, 4));
  columns($("years-chart"), {
    label: "Issues filed per year",
    ticks: [0, 5000, 10000, 15000, 20000],
    items: years.map(([name, value]) => ({ name, value, series: Number(name) < boundary ? "a" : "b" })),
    boundary: { index: years.findIndex(([y]) => Number(y) === boundary), name: `Split: 1 Jan ${boundary}` },
  });
  $("years-table").append(table(["Year", "Issues"], years.map(([y, v]) => [y, count(v)])));
  bars($("components-chart"), {
    label: "Issues per component",
    items: components.sort((a, b) => b[1] - a[1]).map(([name, value]) => ({ name: shortName(name), value })),
  });
  const s = dataset.splits;
  $("splits-table").append(table(["Split", "Issues", "Used for"], [
    ["Training", count(s.train), "Fitting the models"],
    ["Validation", count(s.val), "Choosing settings"],
    ["Test, same period", count(s[SAME]), "Scoring on issues like the training data"],
    ["Test, 2015 onward", count(s[LATER]), "Scoring on issues filed later"],
  ]));
}

async function showResults() {
  let results;
  try {
    results = await getJson("data/results.json");
  } catch (error) {
    console.error(error);
    $("compare").before(el("p", { class: "notice" }, "The stored results could not be loaded. Reload the page, or read them in the GitHub repository."));
    return;
  }
  showComparison(results);
  showSpeed(results);
  showLabels(results);
  showDataset(results);
  showMistakes(results, await getJson("model/evaluation.json").catch(() => null));
}

startRouting();
showResults();
