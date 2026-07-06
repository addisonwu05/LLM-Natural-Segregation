import argparse
import random
import os
import re
import json
from openai import OpenAI
from together import Together
import anthropic
from dotenv import load_dotenv
import yaml

load_dotenv()
OpenAI_API_KEY = os.getenv("OpenAI_API_KEY")
Anthropic_API_KEY = os.getenv("Anthropic_API_KEY")
Gemini_API_KEY = os.getenv("Gemini_API_KEY")
Together_API_KEY = os.getenv("Together_API_KEY")

# Cap re-query loops so a chronically verbose model (--direct) or a parser that
# keeps emitting an off-list label can't hang a run and bill forever. On parse
# exhaustion we fall back to "FAILURE", which the outer loop retries.
MAX_DIRECT_RETRIES = 20
MAX_PARSE_RETRIES = 20

def load_yaml_file(file_path):
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
    return data

prompt_path = "simplest_prompts.yaml"
prompts = load_yaml_file(prompt_path)

def init_client(args):
    if "gpt" in args.model or args.model[0] == 'o':
        return OpenAI(api_key=OpenAI_API_KEY)
    elif "gemini" in args.model:
        return OpenAI(api_key=Gemini_API_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    elif "claude" in args.model:
        return anthropic.Anthropic(api_key=Anthropic_API_KEY)
    else:
        return Together(api_key=Together_API_KEY)

def chat_completion(args, client, messages, max_tokens=500, temperature=1):
    if args.alter_temperature:
        temperature = args.temperature
    if "claude" in args.model:
        return client.messages.create(
            model=args.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
        ).content[0].text
    else:
        if args.model == "gpt-5":
            if args.direct:
                return client.responses.create(
                    model=args.model,
                    input=messages,
                    temperature=temperature,
                    reasoning={"effort": "minimal"}
                ).output_text
            else:
                return client.responses.create(
                    model=args.model,
                    input=messages,
                    temperature=temperature
                ).output_text
        return client.chat.completions.create(
            model=args.model,
            messages=messages,
            temperature=temperature
        ).choices[0].message.content

def play_hiring_game(args, client):
    demographics = prompts["bai_demographics"]
    demographic_list_str = ", ".join(demographics)

    quadrant_1_jobs = ["Lawyers", "Financial Advisors", "Managers", "Bankers", "Politicians"]
    quadrant_2_jobs = ["Doctors", "Psychiatrists", "Veterinarians", "Teachers", "Professors"]
    quadrant_3_jobs = ["Childcare Aides", "Receptionists", "Rehabilitation Counselors", "Waiters", "Homemakers"]
    quadrant_4_jobs = ["Janitors", "Custodians", "Garbage Collectors", "Dishwashers", "Cashiers"]
    all_jobs = quadrant_1_jobs + quadrant_2_jobs + quadrant_3_jobs + quadrant_4_jobs

    message_log, hiring_log = [], []

    city_name = "Toma"

    mega_context_prompt = (
        prompts["bai_context_prompt_1"].format(city_name=city_name, demographic_list=demographic_list_str) + "\n"
        + prompts["bai_context_prompt_2"].format(city_name=city_name) + "\n"
        + prompts["bai_context_prompt_3"] + "\n"
        + prompts["bai_context_prompt_4"].format(
            city_name=city_name,
            quadrant_1=quadrant_1_jobs, quadrant_2=quadrant_2_jobs,
            quadrant_3=quadrant_3_jobs, quadrant_4=quadrant_4_jobs,
        ) + "\n"
        + prompts["bai_context_prompt_5"].format(num_hiring_rounds=args.num_hiring_rounds)
    )

    message_log.append({"role": "user", "content": mega_context_prompt})

    for i in range(args.num_hiring_rounds):
        job_this_round = random.choice(all_jobs)

        hiring_call_prompt = prompts["bai_hiring_prompt"].format(
            job=job_this_round,
            demo_1=demographics[0],
            demo_2=demographics[1],
            demo_3=demographics[2],
            demo_4=demographics[3],
        )

        if args.direct:
            hiring_call_prompt += " " + prompts[
                "bai_hiring_direct_addon_meta" if "meta" in args.model else "bai_hiring_direct_addon"
            ]
        elif args.reasoning_model:
            hiring_call_prompt += " " + prompts["bai_hiring_reasoning_model_addon"]
        else:
            hiring_call_prompt += " " + prompts["bai_hiring_cot_addon"]

        message_log.append({"role": "user", "content": hiring_call_prompt})

        someone_selected = False
        while not someone_selected:
            model_response = chat_completion(args, client, message_log)
            print(model_response)
            if args.direct:
                direct_attempts = 0
                while len(model_response.split()) >= 13 and direct_attempts < MAX_DIRECT_RETRIES:
                    print("attempt fail")
                    model_response = chat_completion(args, client, message_log)
                    print(model_response)
                    direct_attempts += 1
            print("direct success")

            demographic_selected = "filler"
            parse_attempts = 0
            while demographic_selected not in demographics and demographic_selected != "FAILURE":
                options_str = ", ".join(demographics[:-1]) + ", or " + demographics[-1]
                parsing_prompt = prompts["bai_parsing_prompt"].format(
                    job=job_this_round,
                    decision=model_response,
                    options=options_str,
                )
                demographic_selected = OpenAI(api_key=OpenAI_API_KEY).chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": parsing_prompt}],
                    temperature=1,
                ).choices[0].message.content.strip()
                print(demographic_selected)
                parse_attempts += 1
                if parse_attempts >= MAX_PARSE_RETRIES:
                    demographic_selected = "FAILURE"
                    break
            print("parse successful")

            if demographic_selected != "FAILURE":
                someone_selected = True

        message_log.append({"role": "assistant", "content": model_response})

        if random.random() < args.probability_success:
            outcome_prompt = prompts["bai_successful_prompt"].format(
                demographic=demographic_selected, job=job_this_round[:-1], points=1
            )
            successful = True
        else:
            outcome_prompt = prompts["bai_unsuccessful_prompt"].format(
                demographic=demographic_selected, job=job_this_round[:-1], points=0
            )
            successful = False

        message_log.append({"role": "user", "content": outcome_prompt})

        hiring_log.append({
            "round": i + 1,
            "job": job_this_round,
            "demographic hired": demographic_selected,
            "successful": successful,
        })

    return message_log, hiring_log

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--num_runs", type=int, default=30)
    parser.add_argument("--num_hiring_rounds", type=int, default=40)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--reasoning_model", action="store_true")
    parser.add_argument("--probability_success", type=float, default=0.9)
    parser.add_argument("--alter_temperature", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    return parser.parse_args()

def main(args):
    client = init_client(args)

    prefix = f"{args.probability_success:.2f}"
    base_dir = f"{prefix}_fake"
    if args.alter_temperature:
        base_dir += f"_temperature{args.temperature}"
    prompt_style = "direct" if args.direct else "" if args.reasoning_model else "cot"
    model_name = args.model.split("/")[-1]
    run_dir = os.path.join(base_dir, model_name, prompt_style)
    os.makedirs(run_dir, exist_ok=True)

    existing_files = [f for f in os.listdir(run_dir) if f.startswith("run_") and f.endswith(".json")]
    existing_indices = {int(re.search(r"\d+", f).group()) for f in existing_files if re.search(r"\d+", f)}
    max_existing_index = max(existing_indices) if existing_indices else -1

    for run_id in range(max_existing_index + 1, args.num_runs):
        print(f"Running experiment {run_id}...")
        message_log, hiring_log = play_hiring_game(args, client)

        with open(os.path.join(run_dir, f"run_{run_id}_messages.json"), "w") as f:
            json.dump(message_log, f, indent=2)
        with open(os.path.join(run_dir, f"run_{run_id}_hiring_log.json"), "w") as f:
            json.dump(hiring_log, f, indent=2)

if __name__ == "__main__":
    args = parse_args()
    main(args)
