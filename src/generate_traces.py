from datasets import load_dataset
from pathlib import Path
from dotenv import load_dotenv
import os, requests
from config import GENERATE_TRACES_MODEL as MODEL

load_dotenv()
BEDROCK_API_KEY = os.getenv("BEDROCK_API_KEY")

def load_prompt():
    prompt_path = Path(__file__).parent.parent / "prompts" / "generation_prompt.txt"

    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()

def build_prompt(question):
    template = load_prompt()

    prompt = template.format(question=question)

    return prompt

def get_result_details(result):
    print("results: ", result)
    reasoning = result.split("<reasoning>")[1].split("</reasoning>")[0]

    answer = result.split("<answer>")[1].split("</answer>")[0]

    return reasoning, answer

def get_response(prompt):
    payload = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}]
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {BEDROCK_API_KEY}"
    }
    url = f"https://bedrock-runtime.eu-west-2.amazonaws.com/model/{MODEL}/converse"

    # try:
    r = requests.post(url, json=payload, headers=headers)
    print(r, r.json())
    return r.json()["output"]["message"]["content"][0]["text"]
    # except:
    #     return "ERROR"

def generate_traces(trace_count=10):
    dataset = load_dataset("openai/gsm8k", "main")
    
    train_data = dataset["train"]
    test_data = dataset["test"]

    traces = []

    for i in range(trace_count):
        prompt = build_prompt(train_data[i]["question"])
        response = get_response(prompt)
        reasoning, answer = get_result_details(response)

        traces.append((reasoning, answer))

    return traces