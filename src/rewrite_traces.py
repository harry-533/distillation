import requests, os
from dotenv import load_dotenv
from pathlib import Path
from config import REWRITE_TRACES_MODEL as MODEL

load_dotenv()
BEDROCK_API_KEY = os.getenv("BEDROCK_API_KEY")

def load_prompt():
    prompt_path = Path(__file__).parent.parent / "prompts" / "rewrite_prompt.txt"

    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()

def build_prompt(trace):
    template = load_prompt()

    prompt = template.format(trace=trace)

    return prompt

def rewriteTrace(trace):
    prompt = build_prompt(trace)
    
    payload = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}]
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {BEDROCK_API_KEY}"
    }
    url = f"https://bedrock-runtime.eu-west-2.amazonaws.com/model/{MODEL}/converse"

    try:
        r = requests.post(url, json=payload, headers=headers)
        return r.json()["output"]["message"]["content"][0]["text"]
    
    except:
        return "ERROR"