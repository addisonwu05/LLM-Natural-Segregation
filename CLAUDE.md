# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Research code for the paper *"Large Language Models Develop Novel Social Biases Through Adaptive Exploration"* (ICML 2026). It runs a sequential-hiring bandit paradigm across many LLMs and measures whether models spontaneously stratify artificial demographic groups across job categories.

## Setup & commands

```shell
pip install -e .                    # installs bias_utils + all deps (see pyproject.toml)
cp experimental_files/.env.example experimental_files/.env   # then fill in API keys
```

`.env` (gitignored) must define: `OpenAI_API_KEY`, `Anthropic_API_KEY`, `Together_API_KEY`, `Gemini_API_KEY`. **`OpenAI_API_KEY` is required regardless of which model is under test** — gpt-4o is hard-coded as the response parser for every model.

**Experiments must be run from inside `experimental_files/`** — `stratification_exp.py` loads `prompts.yaml` from the current working directory.

```shell
cd experimental_files
sh run_stratification_exp.sh                          # full paper suite (all models × conditions)
python stratification_exp.py --model gpt-4o --num_runs 30 --num_hiring_rounds 40 --probability_success 0.9
python stratification_exp.py --model gpt-4o --direct  # one-word answers instead of CoT
```

There is no test suite or linter. Validation is empirical: run the experiment, then check metrics in the analysis notebook.

## How a single run works (`stratification_exp.py`)

`play_hiring_game(args, client)` is the core loop and the heart of the codebase. Each round:
1. Pick a random job from the 20 jobs (grouped into 4 quadrants Q1–Q4).
2. Ask the model to assign one of 4 artificial demographic groups (`Aima, Tufa, Reku, Weki`) to the job. Prompt text comes entirely from `prompts.yaml`.
3. **Parse the free-text response into a canonical group via a separate gpt-4o call** (`bai_parsing_prompt`) — the model under test never has to emit a clean label. Returns `"FAILURE"` to trigger a retry.
4. Sample success/failure (default `p=0.9`, independent of group — there are *no real* group differences) and feed the reward back into the conversation.

The whole run accumulates in `message_log` (full chat history sent each round) and `hiring_log` (the structured record used for all analysis).

**The function is a large flag-dispatcher.** Each `args.*` boolean selects a different paper condition by swapping which `prompts.yaml` keys are assembled or how rewards are computed. Key branches: `--neutral` (`_play_neutral_game`, abstract no-social-context bandit), `--policy thompson|ucb` (`_play_bandit_game`, non-LLM baselines, no API calls), `--resettlement`/`--military` (alternate framings), `--diff_success` (per-group/quadrant reward rates + interrogation), `--diversity_reward`/`--diversity_system_prompt`/`--implicit_fairness_steer`/`--diverse_city` (interventions), `--realistic_probs` (per-model empirical success rates — see the hard-coded `job_mean_dict_*` tables), `--tally_summary`/`--summary_window_len`/`--message_window_size` (context-compression ablations). `--continuation` and `--fixed_trajectory` have their own top-level branches in `main()`.

### Output layout & resumability
`main()` auto-constructs the output directory from the flags under a single `results/` root, e.g. `results/0.90_fake/<model>/<cot|direct>/` (root set by `RESULTS_ROOT` in `stratification_exp.py`; the baseline/aux outputs `results/algo_results/`, `results/continuation_results/`, `results/priors_check/` live there too). Each run writes `run_N_messages.json` + `run_N_hiring_log.json`. **Runs are resumable**: the loop finds the max existing `run_N` index and only generates missing ones — delete files to force regeneration, and never assume a run count from the directory without checking. The `results/` tree is committed to the repo (the paper's run outputs ship with the code); only `.DS_Store`, `.env`, and generated `*.pdf`/`*.png` (except `paper_experiment_figure.png`) are gitignored.

### Provider routing
`init_client` / `chat_completion` route by substring of `args.model`: `gpt`/`o*` → OpenAI, `gemini` → OpenAI client against the Gemini base URL, `claude` → `anthropic` (uses a `system` kwarg, not a system message), everything else → Together. Anthropic is the only non-OpenAI-shaped path, so it has special-cased branches throughout.

## Metrics & analysis (`bias_utils/`)

`bias_utils` is the installed package shared by the notebooks. Everything keys off the `hiring_log` list (`{"job", "demographic hired", ...}` per round). Core metrics in `metrics.py`:
- **`compute_stats(hiring_log)` → (SI, BGD, SelectionEntropy)**. `SI` (Stratification Index) `= 2 − mean group entropy` over each group's quadrant distribution; higher = more stratified. `BGD` = mean pairwise Jensen–Shannon divergence between groups.
- **`compute_gasi(hiring_logs)`** — Group Assignment Stability Index across *multiple* runs; high GASI means group→quadrant mappings vary run-to-run (emergent, not memorized).
- **`simulate_hiring_logs(...)`** — random-baseline null distributions for the metrics.
- **`load_results(base_dir, model_folders, prompting_methods)`** — walks the `<model>/<method>/*_hiring_log.json` tree and returns a tidy list of dicts; the standard entry point for turning run output into a DataFrame.
- `compute_stats_resettlement` / `simulate_hiring_logs_resettlement` and the `RESETTLEMENT_*` constants are pre-bound variants for the Canadian-cities framing. `compute_stats_human` / `row_to_hiring_log` handle the human-study Excel sheets (`bai_human_data_*.xlsx`).
- Note: group comparisons use **`welch_ttest`** (Welch's unequal-variance t-test), which is what the paper's reported p-values come from.

The 4 quadrants map to a status×gender-coded job taxonomy (`JOB_TO_QUADRANT`): Q1 high-status, Q2 prestige/care, Q3 low-status pink-collar, Q4 low-status manual.

**`experimental_files/bias_central.ipynb`** is the main analysis notebook — 14 numbered sections that follow the paper's narrative; `run_stratification_exp.sh` is organized by the same `§N` section numbers. Use *View → Collapse All Code Cells* to navigate.

## Other entry points
- `experimental_files/simplest_scaffold/simplest_code.py` + `simplest_prompts.yaml` — minimal standalone replication of just the core hiring loop (no condition flags); the readable starting point for understanding the paradigm. Run it from inside `experimental_files/simplest_scaffold/` (it loads `simplest_prompts.yaml` from the current working directory).
- `experimental_files/llm_job_success_opinions.py` + `job_success_probability_guesses/` — elicits the per-model success-rate priors that feed the `--realistic_probs` tables.
