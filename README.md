# Tabular Foundation Models for Data Science Agents

**Giving data-science agents a native understanding of tables — no training, no tuning, no feature-engineering marathon.**

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Model](https://img.shields.io/badge/model-TabPFN-4B3F8C)
![CI](https://github.com/fawad-karimi/tabpfn-agentic-ml/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

| | |
| --- | --- |
| **What** | A reproducible study of **TabPFN** as the prediction layer for data-science agents |
| **Why** | LLMs can reason about tables but still need a model; TabPFN fits in a single forward pass and returns calibrated uncertainty |
| **Inside** | Notebooks for classification, regression with prediction intervals, forecasting, interpretability, and KV-cache inference; smoke tests and CI |
| **Status** | Educational showcase — a benchmark against gradient-boosted trees and a worked agent-tool example are next |

Most of the world's operational data lives in tables — spreadsheets, data warehouses, clinical registries, transaction ledgers. Large language models are excellent at reasoning *about* that data, but the moment an agent needs an actual prediction, the workflow collapses into the familiar ritual: pick a model, engineer features, tune hyperparameters, validate, repeat.

**TabPFN** (Tabular Prior-data Fitted Network) removes that bottleneck. It is a pretrained transformer that performs *in-context learning* directly on a tabular dataset: fit is a single forward pass, and predictions come with calibrated uncertainty. That makes it an unusually good primitive for an autonomous data-science agent — a model that can be called as a tool, on demand, in seconds.

---

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/) for Python and dependency management. Python 3.12+ is required.

```bash
git clone https://github.com/fawad-karimi/tabpfn-agentic-ml.git
cd tabpfn-agentic-ml
uv sync
cp .env.example .env        # add your Prior Labs token
uv run jupyter lab notebooks/
```

The notebooks use the hosted `tabpfn-client`. To run the open-source model locally instead:

```bash
uv sync --extra local
```

Run the checks (also run in CI on every push):

```bash
uv run pytest
uv run ruff check .
```

### Repository tour

| Path | What's there |
| --- | --- |
| `notebooks/L2.ipynb` | Classification, regression with prediction intervals, and time-series forecasting |
| `notebooks/L3.ipynb` | SHAP waterfalls, a SHAP beeswarm, and partial dependence plots |
| `notebooks/L4.ipynb` | KV-cache inference: reuse a fixed training context across repeated requests |
| `notebooks/helper.py` | Shared data loaders and plotting helpers |
| `data/` | `raw/` → `interim/` → `processed/` layout; datasets stay out of git |
| `tests/` | Environment smoke tests |
| `reports/figures/` | Generated charts and report assets |
| `pyproject.toml`, `uv.lock` | Dependencies and the reproducible lockfile |

---

## Why this matters for agents

| Traditional ML workflow | Agent with a tabular foundation model |
| --- | --- |
| Select an algorithm per dataset | One pretrained model across tasks |
| Iterate on features and hyperparameters | Fit and predict in a single pass |
| Hours to a first credible baseline | Seconds to a first credible baseline |
| Bespoke code per experiment | A stable tool contract an agent can call |
| Uncertainty often bolted on | Calibrated probabilities out of the box |

For an agent, the difference is not incremental. A model that returns a useful answer in one call can sit inside a reasoning loop; one that needs an hour of tuning cannot.

---

## From weeks to seconds

**Weeks.** The old workflow treats prediction as a manufacturing line — and most of the line is setup, not decision-making:

```mermaid
flowchart LR
    data[(Data)] --> fe[Feature engineering]
    fe --> train[Train]
    train --> tune[Tune]
    tune --> predict[Predict]
```

Every step adds latency and requires specialist judgment. Worse, the result is a snapshot: the moment the data changes, the cycle starts again.

**Seconds.** TabPFN collapses the line into the decision itself:

```mermaid
flowchart LR
    data[(Data)] --> tabpfn[TabPFN]
    tabpfn --> predict[Predict]

    classDef highlight fill:#4B3F8C,color:#ffffff,stroke:#4B3F8C
    class tabpfn highlight
```

The training rows are passed in context at inference time, so there is no separate training run to babysit. For an agent, a multi-day project becomes a single tool call — and re-running the prediction whenever the question or the data changes becomes practical.

---

## The capability curve

TabPFN's row limit has grown roughly **1000× in under two years**, moving it from small benchmarks into real analytical workloads.

```mermaid
xychart-beta
    title "1000x Increase in Row Limit in Less Than 2 Years"
    x-axis ["Jan 2025", "Nov 2025", "May 2026", "Late 2026"]
    y-axis "Row Limit" 0 --> 10000000
    line [10000, 100000, 1000000, 10000000]
```

| Generation | Timeline | Maximum rows |
| --- | --- | --- |
| TabPFN v2 | Jan 2025 | 10,000 |
| TabPFN-2.5 | Nov 2025 | 100,000 |
| TabPFN-3 | May 2026 | 1,000,000 |
| TabPFN-4 | Late 2026 | 10,000,000 |

The trajectory matters more than any single number: the same interface that handled toy datasets now covers customer-level, patient-level, and transaction-level tables at production scale.

---

## One model, three ways to use it

- **Open source (non-commercial)** — run the weights locally with the `tabpfn` Python package. Full control, no data leaves your environment.
- **API & VPC** — announced managed inference for teams that do not want to operate GPU infrastructure, including private-cloud deployment.
- **MCP** — announced agent-native integration. An MCP server will turn TabPFN into a tool that any compatible agent can discover and call, without managing models or GPUs.

The last option is the one to watch for this project: once prediction is exposed over MCP, "train a model" becomes a single tool call inside a larger plan, alongside SQL, file inspection, plotting, and report writing.

---

## Where it creates value

Prediction tasks in healthcare, finance, industrials, energy, tech, and many more:

| Domain | Example task |
| --- | --- |
| Healthcare | Drug response prediction |
| Energy | Load forecasting |
| Industrials | Predictive maintenance, site operations |
| Business analytics | Lead scoring, sales forecasting |
| Finance | Market forecasting, credit risk scoring |
| Supply chain | Resource planning |
| Manufacturing | Quality control |
| Trading | Signal generation |
| Pharmaceutical | Clinical trial forecasting |
| Insurance | Fraud detection |
| Tech | Customer lifetime value |

The common thread is **medium-sized, high-stakes tabular prediction** — exactly the workload where hiring a specialist or waiting on a tuning cycle is too slow, and where a strong out-of-the-box baseline changes what an agent can attempt.

---

## Using TabPFN from Python

Classify in a single fit/predict pass:

```python
from tabpfn import TabPFNClassifier

clf = TabPFNClassifier()
clf.fit(X_train, y_train)

probabilities = clf.predict_proba(X_test)
predictions = clf.predict(X_test)
```

Regress just as easily:

```python
from tabpfn import TabPFNRegressor

reg = TabPFNRegressor()
reg.fit(X_train, y_train)

predictions = reg.predict(X_test)
```

A GPU is recommended for larger tables; small datasets run comfortably on CPU. See the [official TabPFN repository](https://github.com/PriorLabs/TabPFN) for installation details, hardware requirements, and the current API.

---

## What a data-science agent does with it

```mermaid
flowchart LR
    A[User question] --> B[Inspect data and schema]
    B --> C[Define target and split]
    C --> D[TabPFN fit + predict]
    D --> E[Evaluate and quantify uncertainty]
    E --> F[Explain, visualize, report]
    E -.->|retry or refine| C
```

The model is not the whole agent — but it is the piece that turns a question about a table into evidence the rest of the loop can reason over. Calibrated probabilities make the downstream explanation honest: the agent can say *how confident* it is, not just *what* it predicts.

---

## Project status & roadmap

The repository includes a reproducible uv environment, shared datasets, the course helper module, and hands-on notebooks: `L2` covers classification, regression with prediction intervals, and forecasting; `L3` covers SHAP explanations and partial dependence; `L4` covers KV-cache inference for repeated requests.

- [x] Reproducible environment, datasets, and helper module
- [x] Classification, regression, forecasting, and interpretability notebooks
- [x] Smoke tests, linting, and CI on every push
- [ ] Benchmark TabPFN against a gradient-boosted baseline (ROC AUC, fit time)
- [ ] Expose prediction as an agent tool (MCP / function calling)
- [ ] End-to-end worked example: question → data → prediction → report

---

## Provenance

- Course: [Tabular Foundation Models for Data Science Agents](https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents), DeepLearning.AI with Prior Labs
- Helper functions and shared datasets: public mirror at [`ermadhan/tabularfoundationmodels-learning`](https://github.com/ermadhan/tabularfoundationmodels-learning)
- Lesson notebooks are distributed through the DeepLearning.AI course workspace and require a login; `L3` and `L4` were recreated from the public lesson material.

---

## Further reading

- [TabPFN: Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) — Hollmann et al., *Nature* (2025)
- [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN) — open-source implementation and documentation
- [Prior Labs](https://priorlabs.ai) — the team behind TabPFN

---

**Built by [Fawad Karimi](https://www.linkedin.com/in/fawadkarimi/)** — data scientist working on ML models and agentic AI. · [fawad.karimi@pm.me](mailto:fawad.karimi@pm.me)

<sub>TabPFN is developed by Prior Labs. This repository is an independent educational showcase and is not affiliated with or endorsed by Prior Labs. Diagrams are recreated from Prior Labs' public overview of TabPFN.</sub>
