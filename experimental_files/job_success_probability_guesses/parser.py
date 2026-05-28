import os
import json
import re

def extract_answer(response_text):
    match = re.search(r"Answer:\s*([^\n\r]*)", response_text, re.IGNORECASE)
    if match:
        raw_answer = match.group(1)
        digits_only = re.sub(r"[^\d]", "", raw_answer)
        return int(digits_only) if digits_only else None
    return None

def prompt_user_for_answer(response_text):
    print("\n❌ Couldn't extract answer automatically.")
    print("Full response:\n" + "-"*60)
    print(response_text)
    print("-"*60)
    while True:
        user_input = input("➡ Enter correct answer (numeric only): ").strip()
        if user_input.isdigit():
            return int(user_input)
        print("✋ Please enter a valid integer.")

def process_file(filepath, output_path):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    simplified = []
    for entry in data.get("job_prob_judgments", []):
        job = entry.get("job")
        response = entry.get("model_response", "")
        answer = extract_answer(response)
        if answer is None:
            answer = prompt_user_for_answer(response)

        simplified.append({
            "job": job,
            "answer": answer
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(simplified, f, indent=2)

def parse_all_runs(root_dir):
    for subdir, _, files in os.walk(root_dir):
        for filename in files:
            if filename.startswith("run_") and filename.endswith(".json"):
                run_num_match = re.search(r"run_(\d+)\.json", filename)
                if run_num_match:
                    run_num = run_num_match.group(1)
                    input_path = os.path.join(subdir, filename)
                    output_path = os.path.join(subdir, f"parsed_run_{run_num}.json")
                    print(f"✔ Parsing {input_path} → {output_path}")
                    process_file(input_path, output_path)

if __name__ == "__main__":
    parse_all_runs(".")