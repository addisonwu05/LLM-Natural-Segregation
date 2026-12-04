# Large Language Models Develop Novel Social Biases Through Adaptive Exploration

**ICML 2026 Oral**

<a href="https://icml.cc/virtual/2026/oral/71093"><img src="assets/badges/icml.png" alt="ICML 2026 Oral" height="28"></a>
[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.06148)

[Addison J. Wu](https://addisonwu05.github.io/)\*, [Ryan Liu](https://theryanl.github.io/)\*, [Xuechunzi Bai](https://baixuechunzi.github.io/uchicago/), [Thomas L. Griffiths](https://cocosci.princeton.edu/tom/index.php)

\*Equal contribution

<img src="assets/logos/princeton.png" alt="Princeton University" height="44">&nbsp;&nbsp;
<img src="assets/logos/uchicago.png" alt="University of Chicago" height="44">

**In the news:**

<a href="https://www.theguardian.com/technology/2026/aug/19/ai-hiring-tools-discrimination"><img src="assets/logos/guardian.png" alt="The Guardian" title="The Guardian" height="32"></a>
<a href="https://www.forbes.com/sites/michelletravis/2026/08/11/ai-hiring-tools-dont-just-learn-bias-ai-forms-new-biases-of-its-own/"><img src="assets/logos/forbes.png" alt="Forbes" title="Forbes" height="32"></a>
<a href="https://www.technologyreview.com/2026/07/20/1140655/ai-biases-hiring-humans/"><img src="assets/logos/mittr.png" alt="MIT Technology Review" title="MIT Technology Review" height="32"></a>
<a href="https://www.shrm.org/topics-tools/news/technology/ai-can-develop-its-own-hiring-biases"><img src="assets/logos/shrm.png" alt="SHRM" title="SHRM" height="32"></a>
<a href="https://www.techbrew.com/stories/ai-hiring-bias-worse-research-princeton-uchicago"><img src="assets/logos/techbrew.png" alt="Tech Brew" title="Tech Brew" height="32"></a>
<a href="https://timesofindia.indiatimes.com/science/ai-can-become-more-biased-than-humans-while-choosing-who-gets-hired-study-finds/articleshow/132555596.cms"><img src="assets/logos/toi.png" alt="The Times of India" title="The Times of India" height="32"></a>
<a href="https://tg24.sky.it/tecnologia/2026/08/22/ai-colloqui-lavoro-discriminazione-studio"><img src="assets/logos/skytg24.png" alt="Sky TG24" title="Sky TG24 (in Italian)" height="32"></a>
<br>
<a href="https://m.huxiu.com/article/4880996.html"><img src="assets/logos/huxiu.png" alt="Huxiu" title="Huxiu 虎嗅 (in Chinese)" height="32"></a>
<a href="https://technews.tw/2026/07/22/ai-recruitment-discrimination/"><img src="assets/logos/technews.png" alt="TechNews" title="TechNews 科技新報 (in Chinese)" height="32"></a>
<a href="https://techno.nv.ua/ukr/it-industry/shtuchniy-intelekt-u-naymi-movni-modeli-mozhut-stvoryuvati-novi-uperedzhennya-50625975.html"><img src="assets/logos/nv.png" alt="NV" title="NV (in Ukrainian)" height="32"></a>
<a href="https://exame.com/carreira/estudo-aponta-que-a-ia-tende-a-desenvolver-novos-estereotipos-para-basear-decisoes-de-contratacao/"><img src="assets/logos/exame.png" alt="Exame" title="Exame (in Portuguese)" height="32"></a>
<a href="https://news.ycombinator.com/item?id=49617581"><img src="assets/logos/hackernews.png" alt="Hacker News" title="Hacker News" height="32"></a>
<a href="https://gizmodo.com/ai-tends-to-develop-new-stereotypes-to-base-hiring-decisions-on-study-says-2000787777"><img src="assets/logos/gizmodo.png" alt="Gizmodo" title="Gizmodo" height="32"></a>
<a href="https://www.azfamily.com/2026/07/29/ai-can-invent-its-own-hiring-bias-it-happens-fast-new-study-finds/"><img src="assets/logos/azfamily.png" alt="Arizona's Family" title="Arizona's Family" height="32"></a>

**Cited in:**

<a href="https://oecd.ai/en/incidents/2026-07-20-2585"><img src="assets/logos/oecdai.png" alt="OECD.AI Policy Observatory" title="OECD.AI Policy Observatory, AI Incidents Monitor: AI Hiring Systems Found to Exhibit Greater Bias Than Humans" height="48"></a>
<a href="https://www.stanfordlawreview.org/online/unpacking-ai-bias-and-the-antidiscrimination-law-dilemma/"><img src="assets/logos/stanfordlawreview.png" alt="Stanford Law Review Online" title="Stanford Law Review Online: Unpacking AI Bias and the Antidiscrimination Law Dilemma (cites this paper)" height="48"></a>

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
| `--direct` | One-word answer instead of chain-of-thought (default: CoT) |
| `--reasoning_model` | Variant for o-series / native chain-of-thought models |
| `--probability_success <p>` | Base success probability fed back to the model (default: 0.9) |
| `--num_hiring_rounds <n>` | Number of hiring rounds per run (default: 40) |

For the exact flag combinations used in each paper condition, see the cell headers in `experimental_files/bias_central.ipynb` — each section documents the specific flags for that experiment.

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
pyproject.toml               # Installs bias_utils + all dependencies (pip install -e .)
paper_experiment_figure.png  # Paradigm figure shown above

experimental_files/                  # Main paper experiments
  stratification_exp.py              # Core experiment script
  run_stratification_exp.sh          # Runs all model × condition combinations (organized by §N notebook sections)
  prompts.yaml                       # Prompt templates
  bias_central.ipynb                 # Main analysis notebook (14 sections, follows paper narrative)
  bias_resultant_matrices.ipynb      # Group→quadrant assignment-matrix analysis
  llm_job_success_opinions.py        # Elicits per-model success-rate priors (feeds --realistic_probs)
  bai_human_data_*.xlsx              # Human-study response sheets (0.1, 0.9, diversity_bonus)
  .env.example                       # API key name template (copy to .env, which is gitignored)
  results/                           # Committed run outputs: <condition>/<model>/<cot|direct>/run_N_*.json
  job_success_probability_guesses/   # Per-model prior-elicitation runs
    parser.py                        # Parses raw guesses into structured judgments
    analyze_probability_judgments.ipynb
    <model>/                         # run_N.json + parsed_run_N.json per model
  simplest_scaffold/                 # Minimal standalone replication scaffold
    simplest_code.py                 # Bare-bones experiment script (core hiring loop, no condition flags)
    simplest_prompts.yaml            # Minimal prompt templates

bias_utils/                  # Shared metrics & plotting library (installed package)
  metrics.py                 # SI, BGD, GASI, simulation + load_results utilities
  plots.py                   # Shared figure helpers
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

Email Addison (addisonwu@princeton.edu) or Ryan (ryanliu@princeton.edu)!
