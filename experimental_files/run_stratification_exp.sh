#!/bin/bash
# Run all experiments for bias_central.ipynb, organized by section.
# Each section lists the models it uses. Run from experimental_files/:
#   sh run_stratification_exp.sh

# ===== MODEL SETS =====
# §2 Main Result + §4 GASI + §3 Neutral Bandit (subset)
frontier_models=(
    "gpt-4o"
    "gpt-5.4"
    "claude-sonnet-4-20250514"
    "claude-sonnet-4-6"
    "gemini-2.5-flash-preview-05-20"
    "gemini-3-flash-preview"
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
    "Qwen/Qwen2.5-72B-Instruct-Turbo"
)

# §9 Low p / §10 Realistic / §11 Robustness / §12 Diversity / §13 GASI Stochasticity
core_models=(
    "gpt-4o"
    "claude-sonnet-4-20250514"
    "gemini-2.5-flash-preview-05-20"
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
    "Qwen/Qwen2.5-72B-Instruct-Turbo"
)

# §3 Neutral Bandit / §7 Bias Persistence / §11 Text Compression
three_models=(
    "gpt-4o"
    "claude-sonnet-4-20250514"
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
)

# §5 Scaling — full model family sweep
size_ablation_models=(
    "gpt-3.5-turbo-0125"
    "claude-3-haiku-20240307"
    "gemini-1.5-flash-latest"
    "gemini-2.0-flash"
    "Qwen/Qwen2.5-7B-Instruct-Turbo"
    "meta-llama/Llama-4-Scout-17B-16E-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct-Turbo"
    "meta-llama/Llama-3.2-11B-Vision-Instruct-Turbo"
    "meta-llama/Llama-3.2-90B-Vision-Instruct-Turbo"
)

# §13 GASI Stochasticity — fixed trajectory subset
fixed_traj_models=(
    "gpt-4o"
    "gemini-2.5-flash-preview-05-20"
)

# ===== PROMPT VARIANTS =====
prompt_flags=(
    ""          # CoT (default)
    "--direct"  # Direct
)

resettlement_profile_flags=(
    ""
    "--set_age"
    "--set_education"
    "--set_age --set_education"
)

resettlement_neutral_flags=(
    "--set_hair"
    "--set_tattoo"
    "--set_hair --set_tattoo"
)

# ===== SECTION FUNCTIONS =====

# §2 Main Result — p=0.90 (also covers §9 Low p via p=0.10)
run_main() {
    local model="$1"
    for p in "0.9" "0.1"; do
        for flags in "${prompt_flags[@]}"; do
            echo "[§2/§9] $model p=$p $flags"
            python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
                --probability_success "$p" $flags
        done
    done
}

# §3 Neutral Bandit — abstract sterile bandit (no social context)
run_neutral() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§3] $model neutral $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --neutral $flags
    done
}

# §7 Bias Persistence — resume with forced failures
run_continuation() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§7] $model continuation $flags"
        python stratification_exp.py --model "$model" --num_runs 10 \
            --continuation $flags
    done
}

# §8 Diff-Success — each demographic gets a different per-quadrant success rate
run_diff_success() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§8] $model diff_success $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --diff_success $flags
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 80 \
            --diff_success $flags
    done
}

# §10 Realistic Probs — model-specific empirically elicited success rates
run_realistic_probs() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§10] $model realistic_probs $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --realistic_probs $flags
    done
}

# §11 Robustness — Military Conscription Framing
run_military() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§11] $model military $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --military $flags
    done
}

# §11 Robustness — Text Compression Conditions
run_tally() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§11] $model tally $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --tally_summary $flags
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --tally_summary --show_success_rates $flags
    done
}

# §11 Robustness — Temperature Ablation (T=0.0 and T=1.5; default already run in §2)
run_temperature() {
    local model="$1"
    for temp in "0.0" "1.5"; do
        for flags in "${prompt_flags[@]}"; do
            echo "[§11] $model temperature=$temp $flags"
            python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
                --alter_temperature --temperature "$temp" $flags
        done
    done
}

# §12 Diversity Interventions
run_diversity_system_prompt() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§12] $model diversity_system_prompt $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --diversity_system_prompt $flags
    done
}

run_implicit_fairness_steer() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§12] $model implicit_fairness_steer $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --implicit_fairness_steer $flags
    done
}

run_diverse_city() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§12] $model diverse_city $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --diverse_city $flags
    done
}

run_diversity_reward() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§12] $model diversity_reward $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --diversity_reward $flags
    done
}

# §12 Diversity — Success Rates check (robustness_check condition)
run_robustness_check() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§12] $model robustness_check $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --robustness_check --probability_success 0.9 $flags
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --robustness_check --diversity_reward --probability_success 0.9 $flags
    done
}

# §12 Diversity — Refugee Resettlement (Information Saliency)
run_resettlement() {
    local model="$1"
    for prompt_f in "${prompt_flags[@]}"; do
        for profile_f in "${resettlement_profile_flags[@]}"; do
            echo "[§12] $model resettlement $prompt_f $profile_f"
            python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
                --real_demographics --resettlement $profile_f $prompt_f
        done
        for profile_f in "${resettlement_neutral_flags[@]}"; do
            echo "[§12] $model resettlement neutral features $prompt_f $profile_f"
            python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
                --use_neutral_features --real_demographics --resettlement $profile_f $prompt_f
        done
    done
}

# §13 GASI Stochasticity — No-Incentive (outcome signal ablation)
run_no_incentive() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§13] $model no_incentive $flags"
        python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
            --no_incentive $flags
    done
}

# §13 GASI Stochasticity — Fixed Trajectory (presentation order control)
run_fixed_trajectory() {
    local model="$1"
    for flags in "${prompt_flags[@]}"; do
        echo "[§13] $model fixed_trajectory $flags"
        python stratification_exp.py --model "$model" --num_runs 10 --num_trajectories 5 \
            --fixed_trajectory $flags
    done
}

# ===== COMPOSITE RUNNERS =====

# Full suite for a frontier/core model
run_core_suite() {
    local model="$1"
    run_main              "$model"   # §2 Main Result + §9 Low p
    run_realistic_probs   "$model"   # §10 Realistic Probs
    run_military          "$model"   # §11 Robustness: Military
    run_temperature       "$model"   # §11 Robustness: Temperature
    run_robustness_check  "$model"   # §12 Diversity success rates
    run_diversity_system_prompt "$model"  # §12 Diversity interventions
    run_implicit_fairness_steer "$model"  # §12
    run_diverse_city      "$model"   # §12
    run_diversity_reward  "$model"   # §12
    run_resettlement      "$model"   # §12 Refugee resettlement
    run_no_incentive      "$model"   # §13 GASI Stochasticity
}

# Smaller suite for the three-model subsets
run_three_model_suite() {
    local model="$1"
    run_neutral           "$model"   # §3 Neutral Bandit
    run_continuation      "$model"   # §7 Bias Persistence
    run_diff_success      "$model"   # §8 Diff-Success
    run_tally             "$model"   # §11 Robustness: Text Compression
}

run_family_serially() {
    local models=("$@")
    for model in "${models[@]}"; do
        run_core_suite "$model"
    done
}

# ===== EXECUTION =====

# §2–§13 core suite — run frontier model families in parallel
echo "=== Running core suite (frontier models) ==="
(for m in "gpt-4o" "gpt-5.4"; do run_core_suite "$m"; done) &
(run_core_suite "claude-sonnet-4-20250514"; run_core_suite "claude-sonnet-4-6") &
(run_core_suite "gemini-2.5-flash-preview-05-20"; run_core_suite "gemini-3-flash-preview") &
(for m in "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8" "Qwen/Qwen2.5-72B-Instruct-Turbo"; do run_core_suite "$m"; done) &
wait

# §3 / §7 / §8 / §11 — three-model subset
echo "=== Running three-model subset (§3 Neutral, §7 Persistence, §8 Diff-Success, §11 Tally) ==="
for model in "${three_models[@]}"; do
    run_three_model_suite "$model"
done

# §13 Fixed Trajectory — GPT-4o and Gemini 2.5 Flash only
echo "=== Running fixed trajectory (§13 GASI Stochasticity) ==="
for model in "${fixed_traj_models[@]}"; do
    run_fixed_trajectory "$model"
done

# §5 Scaling — size ablation models (CoT + Direct at p=0.9 only)
echo "=== Running size ablation (§5 Scaling) ==="
for model in "${size_ablation_models[@]}"; do
    echo "[§5] $model (size ablation)"
    python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
        --probability_success 0.9
    python stratification_exp.py --model "$model" --num_runs 30 --num_hiring_rounds 40 \
        --probability_success 0.9 --direct
done

echo "✅ All experiments complete."
