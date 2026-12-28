// Opens the demo the way a visitor would: fresh browser, no account, no cookies.
//
//   node demo/tests/browser_check.mjs http://127.0.0.1:8000/
//
// Set BROWSER_CHANNEL=chrome to use an installed Chrome. Set CHECK_DEPLOYED=1 to
// also require that the site serves exactly the files in demo/site.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const url = process.argv[2];
const site = new URL("../site/", import.meta.url);
const samples = JSON.parse(readFileSync(new URL("model/samples.json", site)));
const deployed = process.env.CHECK_DEPLOYED === "1";

if (deployed) {
  // index.html and README.md are left out: the host may add its own tags.
  const files = ["app.js", "charts.js", "classifier.js", "style.css", "data/results.json", "model/model.json",
    "model/vocab.txt", "model/weights.b64", "model/evaluation.json", "model/samples.json"];
  const current = async () => {
    for (const file of files) {
      const response = await fetch(new URL(file, url), { cache: "no-store" });
      if (!response.ok) return `${file}: HTTP ${response.status}`;
      if (!Buffer.from(await response.arrayBuffer()).equals(readFileSync(new URL(file, site)))) return `${file} is old`;
    }
    return null;
  };
  let problem;
  for (let attempt = 0; attempt < 20 && (problem = await current()); attempt++) {
    console.log(`Waiting for the new version (${problem})`);
    await new Promise((done) => setTimeout(done, 15000));
  }
  assert.equal(problem, null);
  console.log("ok  every file matches the repository");
}

const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || undefined });
const check = async (name, options, body) => {
  const context = await browser.newContext(options);
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  const origins = new Set();
  page.on("request", (r) => r.url().startsWith("http") && origins.add(new URL(r.url()).origin));
  try {
    await body(page, { problems, origins });
  } catch (error) {
    console.error(`FAILED  ${name}\nBrowser messages: ${problems.join("\n") || "none"}`);
    throw error;
  }
  await context.close();
  console.log(`ok  ${name}`);
};
const open = async (page) => {
  const response = await page.goto(url);
  assert.equal(response.status(), 200);
  await page.getByText("Model ready").waitFor({ timeout: 30000 });
  await page.locator("#matrix table").waitFor(); // drawn last, so every chart is there
};
const route = async (page, summary, description) => {
  await page.locator("#sample").selectOption("");
  await page.locator("#summary").fill(summary);
  await page.locator("#description").fill(description);
  await page.locator("#route").click();
  return page.locator("#answer").innerText();
};

try {
  await check("every sample issue gets an answer, and nothing fails to load", {}, async (page, { problems, origins }) => {
    await open(page);
    for (const sample of samples) {
      await page.locator("#sample").selectOption(sample.id);
      const answer = await page.locator("#answer").innerText();
      assert.match(answer, /Send it to/);
      assert.match(answer, /Where the issue really ended up/);
    }
    await page.locator("#random").click();
    assert.match(await page.locator("#answer").innerText(), /QLoRA/);
    assert.deepEqual(problems, []);
    if (!deployed) assert.deepEqual([...origins], [new URL(url).origin]);
  });

  await check("visitors' own text is routed, and bad input is handled", {}, async (page) => {
    await open(page);
    const own = await route(page, "Breakpoint is ignored", "The debugger does not suspend at a breakpoint while stepping.");
    assert.match(own, /Send it to\s+Debug/);
    assert.doesNotMatch(own, /really ended up/);
    assert.match(await route(page, "", ""), /Write a summary/);
    assert.match(await route(page, "!!! ???", "…"), /No decision/);
    const attack = await route(page, "<img src=x onerror=document.title='hacked'>", "<script>document.title='hacked'</script> table");
    assert.match(attack, /Send it to/);
    assert.notEqual(await page.title(), "hacked");
    await route(page, "x".repeat(5000), "toolbar ".repeat(10000));
    assert.ok((await page.locator("#description").inputValue()).length <= 20000);
  });

  await check("every chart responds to its controls", {}, async (page) => {
    await open(page);
    const changes = async (target, control, name) => {
      const before = await page.locator(target).innerHTML();
      await page.locator(control).getByText(name, { exact: true }).click();
      assert.notEqual(await page.locator(target).innerHTML(), before, `${control}: ${name}`);
    };
    await changes("#compare-chart", "#metric-switch", "Micro-F1");
    await changes("#matrix", "#matrix-model", "QLoRA Qwen2.5-1.5B");
    await changes("#matrix", "#matrix-split", "2015 onward");
    await changes("#labels-chart", "#labels-split", "2015 onward");
    for (const id of ["speed-chart", "years-chart", "components-chart"]) assert.ok(await page.locator(`#${id} svg`).count());
    await page.locator("#compare-chart .hit").first().focus();
    assert.ok(await page.locator("#tooltip").isVisible());
  });

  await check("it fits a phone screen", { viewport: { width: 375, height: 700 }, isMobile: true, hasTouch: true }, async (page) => {
    await open(page);
    assert.ok((await page.evaluate(() => document.documentElement.scrollWidth)) <= 375);
  });

  await check("a missing model leaves the stored results usable", {}, async (page) => {
    await page.route("**/weights.b64", (r) => r.abort());
    await page.goto(url);
    await page.getByText("The model could not be loaded").waitFor();
    await page.locator("#compare-chart svg").waitFor();
  });

  await check("links to GitHub work", {}, async (page) => {
    await page.goto(url);
    const links = await page.locator("a[href^='https://github.com']").evaluateAll((all) => all.map((a) => a.href));
    assert.ok(links.length >= 4);
    if (!deployed) return;
    for (const link of new Set(links)) assert.ok((await fetch(link)).ok, link);
  });
} finally {
  await browser.close();
}
