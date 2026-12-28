# TriageBench demo

A static page that routes an issue with a real model in the visitor's browser and
shows the benchmark's stored results. No server, account or API key.
[Open the demo](https://sudeepxe12-triagebench.static.hf.space) · [Back to the project README](../README.md)

## What is real

| Part of the page | Source |
|---|---|
| TF-IDF answer, probabilities, words and timing | Computed live in the browser |
| QLoRA answers on sample issues | Stored predictions from `reports/results/arm4/` |
| Scores, latency, training-data curves, dataset | Copied from `reports/` by `build_results.py` |
| TF-IDF confusion matrix | The demo's own model, scored on both full test splits when it was exported |

Nothing is simulated. DistilBERT and the Qwen models are not run live: they need a
server, and their trained weights were not published.

## How it works

```mermaid
flowchart LR
    B["benchmark.yml<br/>raw dataset"] --> X["export_model.py<br/>retrain Arm 0"]
    X --> M["site/model/<br/>about 4 MB"]
    R["reports/"] --> D["build_results.py"]
    D --> J["site/data/results.json"]
    M --> S["Static page<br/>classifier.js"]
    J --> S
    S -->|"deploy-demo.yml"| H["Hugging Face<br/>static Space"]
```

The published Arm 0 run did not save its model, so `export_model.py` trains it
again with the same data, split and settings. Weights are rounded to 16-bit
integers to shrink the download, and `site/model/evaluation.json` scores the
rounded model. [Trained on 2026-12-28](https://github.com/Sudeepxe/TriageBench/actions/runs/52366460167),
it is as accurate as the published run, and rounding changed none of its 34,175
test answers:

| | Published Arm 0 | Demo model |
|---|---:|---:|
| Macro-F1, same period as training | 0.629 | 0.627 |
| Macro-F1, 2015 onward | 0.426 | 0.427 |
| Micro-F1, same period as training | 0.740 | 0.740 |
| Micro-F1, 2015 onward | 0.613 | 0.613 |

`site/classifier.js` repeats scikit-learn's steps: split the text into words, count
words and word pairs, apply TF-IDF weights, then a softmax over 21 components.

## Run it locally

```bash
python3 -m http.server 8000 --directory demo/site
```

Then open <http://localhost:8000>. Opening `index.html` as a file does not work,
because browsers block module and data loading from `file://`.

## Check it

```bash
python3 demo/build_results.py --check         # results match reports/
node --test demo/tests/classifier.test.mjs    # same probabilities as scikit-learn
node demo/tests/browser_check.mjs http://localhost:8000/    # needs Playwright
```

CI runs all three on every pull request.

## Change it

- **A result changed:** run `python3 demo/build_results.py`.
- **The model:** add the `benchmark` label to a pull request. The workflow retrains
  from the raw dataset in about 70 minutes and commits the new files. With a
  prepared dataset, `uv run python demo/export_model.py` does the same locally.
- **Deploy:** merge to `main`. `deploy-demo.yml` uploads `demo/site` and tests the
  public page.

## Hosting

The page runs on a Hugging Face static Space. These are free for every account, use
no compute and do not sleep. Hugging Face requires a paid plan to create Docker
and CPU Gradio Spaces
([documentation](https://huggingface.co/docs/hub/spaces-overview), checked
2026-12-28), which is another reason the model runs in the browser.

## Privacy and safety

- What a visitor types is never sent anywhere. The page's content security policy
  allows requests to its own address only.
- Text is limited to 255 characters for the summary and 20,000 for the description,
  and is always inserted as plain text.
- The 20 sample issues were drawn at random from short test issues, after excluding
  any with an email address, a link or a sign-off.
