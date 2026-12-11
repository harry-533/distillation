
import boto3
from botocore.exceptions import ClientError
from pathlib import Path
from config import REWRITE_TRACES_MODEL as MODEL
from src.bedrock_client import rewrite_response


client = boto3.client(
    "bedrock-runtime",
    region_name="eu-west-1"
)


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

    try:
        response = client.converse(
            modelId=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [{"text": prompt}]
                }
            ],
            inferenceConfig={
                "maxTokens": 2048,
                "temperature": 0.2
            }
        )

        content = response["output"]["message"]["content"]

        answer = next(
            block["text"]
            for block in content
            if "text" in block
        )

        return answer.strip()

    except ClientError as e:
        print("Bedrock error:", e.response["Error"])
        raise

prompt = build_prompt(trace)
response = rewrite_response()