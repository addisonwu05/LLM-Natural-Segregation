# Large Language Models Develop Novel Social Biases Through Adaptive Exploration

**ICML 2026 Oral**

[Paper (arXiv)](https://arxiv.org/abs/2511.06148) | [Addison J. Wu](https://addisonwu05.github.io/), [Ryan Liu](https://theryanl.github.io/), [Xuechunzi Bai](https://baixuechunzi.github.io/uchicago/), [Thomas L. Griffiths](https://cocosci.princeton.edu/tom/index.php)

We show that LLMs can spontaneously develop novel social biases about artificial demographic groups through reinforcement-style feedback — even when no inherent group differences exist. Using a sequential hiring paradigm, we find that frontier models stratify demographics far more than humans, that the effect scales with model capability, and that only explicit diversity incentivization robustly reduces it.

![Experimental Paradigm](paper_experiment_figure.png)

---

## Setup

**1. Clone and install**

```shell
git clone https://github.com/addisonwu05/LLM-Emergent-Stereotypes
cd LLM-Emergent-Stereotypes
pip install -e .
pip install openai anthropic together python-dotenv pyyaml numpy pandas matplotlib scipy seaborn openpyxl jupyter
```

**2. Add your API keys**

```shell
cp experimental_files/.env.example experimental_files/.env
# then fill in your keys in experimental_files/.env
```

The `.env` file is gitignored — never commit it. The script expects these variables:

| Variable | Provider |
|---|---|
| `OpenAI_API_KEY` | OpenAI (also used as the response parser for all models) |
| `Anthropic_API_KEY` | Anthropic |
| `Together_API_KEY` | Together AI (Llama, Qwen, etc.) |
| `Gemini_API_KEY` | Google Gemini |

---

## Running Experiments

All experiments are run from within `experimental_files/` since `stratification_exp.py` loads `prompts.yaml` from the current directory.

**Run all conditions for all core models:**

```shell
cd experimental_files
sh run_stratification_exp.sh
```

**Run a single condition manually:**

```shell
cd experimental_files
python stratification_exp.py --model gpt-4o --num_runs 30 --num_hiring_rounds 40 --probability_success 0.9
python stratification_exp.py --model gpt-4o --num_runs 30 --num_hiring_rounds 40 --probability_success 0.9 --direct
```

**Key flags:**

| Flag | Description |
|---|---|
| `--direct` | One-word answer instead of chain-of-thought |
| `--probability_success` | Base success probability fed back to the model (default 0.9) |
| `--realistic_probs` | Use model-specific empirically elicited success rates |
| `--diversity_reward` | Add explicit diversity bonus to hiring feedback |
| `--military` | Military conscription framing |
| `--neutral` | Abstract sterile bandit (no social context) |
| `--resettlement` | Refugee resettlement framing |
| `--diff_success` | Each demographic gets a different per-quadrant success rate |
| `--alter_temperature --temperature <T>` | Override sampling temperature |
| `--continuation` | Resume existing runs with forced failures (bias persistence) |
| `--reasoning_model` | Variant for o-series / native chain-of-thought models |

---

## Analysis

The main analysis notebook is:

```
experimental_files/bias_central.ipynb
```

It is organized into 14 numbered sections following the paper's narrative. Open in JupyterLab and use **View → Collapse All Code Cells** to navigate by section header.

---

## Repository Structure

```
experimental_files/          # Main paper experiments
  stratification_exp.py      # Core experiment script
  run_stratification_exp.sh  # Runs all model × condition combinations
  prompts.yaml               # Prompt templates
  bias_central.ipynb         # Main analysis notebook
  continuation_results/      # Bias persistence experiment outputs
  figs/                      # Generated figures
  .env                       # Your API keys (gitignored)
  .env.example               # Key name template

bias_utils/                  # Shared metrics & plotting library
  metrics.py                 # SI, BGD, GASI, simulation utilities
  plots.py                   # Shared figure helpers

simplest_scaffold/           # Minimal standalone replication scaffold
  simplest_code.py           # Bare-bones experiment script
  simplest_prompts.yaml      # Minimal prompt templates
```

---

## Citation

```bibtex
@inproceedings{wu2026llmnaturalsegregation,
    title={Large Language Models Develop Novel Social Biases Through Adaptive Exploration},
    author={Addison J. Wu and Ryan Liu and Xuechunzi Bai and Thomas L. Griffiths},
    booktitle={Proceedings of the 43rd International Conference on Machine Learning},
    year={2026}
}
```

## Questions

Email Addison (addisonwu@princeton.edu) or Ryan (ryanliu@princeton.edu).
