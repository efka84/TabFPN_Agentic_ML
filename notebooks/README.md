# Notebooks

| Notebook | Lesson | Topic |
| --- | --- | --- |
| `L2.ipynb` | Classification, Regression & Forecasting with TabPFN | Heart-disease classification, house-price regression with prediction intervals, and electricity-price forecasting |
| `L3.ipynb` | Interpreting TabPFN predictions | SHAP waterfalls, a SHAP beeswarm, and partial dependence plots |

`L2.ipynb` is the course notebook. `L3.ipynb` was recreated from the public lesson transcript after the original notebook proved inaccessible behind the course workspace login.

## Setup

From the repository root:

```bash
uv sync
uv run jupyter lab notebooks/L2.ipynb
```

`helper.py` provides the course data loaders and plotting helpers. The datasets live in `data/raw/ro_shared_data/`; the helper resolves that path relative to the repository root.

## Authentication

The notebooks use `tabpfn-client`, which needs a Prior Labs access token. Either authenticate interactively through `init_tabpfn()` or set:

```bash
cp .env.example .env
# then fill in TABPFN_TOKEN
```

You can also export it directly:

```bash
export TABPFN_TOKEN="your-token"
```

To run the open-source model instead, install the optional extra:

```bash
uv sync --extra local
```

## Provenance

- Course: [Tabular Foundation Models for Data Science Agents](https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents), DeepLearning.AI with Prior Labs
- Helper functions and shared datasets: public mirror at [`ermadhan/tabularfoundationmodels-learning`](https://github.com/ermadhan/tabularfoundationmodels-learning)
- The official lesson notebooks are distributed through the DeepLearning.AI course workspace and require a login.
