
import boto3
import re
from datasets import load_dataset
from pathlib import Path
from botocore.exceptions import ClientError
from config import GENERATE_TRACES_MODEL as MODEL
import json

# Uses the AWS credentials configured through `aws configure`
client = boto3.client(
    "bedrock-runtime",
    region_name="eu-west-1"
)


def load_prompt():
    prompt_path = Path(__file__).parent.parent / "prompts" / "generation_prompt.txt"

    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()


def build_prompt(question):
    template = load_prompt()
    prompt = template.format(question=question)

    return prompt


def get_result_details(result):

    reasoning_match = re.search(
        r"<reasoning>(.*?)</reasoning>",
        result,
        re.DOTALL
    )

    answer_match = re.search(
        r"<answer>(.*?)</answer>",
        result,
        re.DOTALL
    )

    if not answer_match:
        raise ValueError(
            f"Model response did not contain an <answer> tag:\n{result}"
        )

    reasoning = (
        reasoning_match.group(1).strip()
        if reasoning_match
        else ""
    )

    answer = answer_match.group(1).strip()

    return reasoning, answer


def get_response(prompt):

    try:
        request_body = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_completion_tokens": 4096,
            "reasoning_effort": "high",
            "temperature": 0.2,
            "stream": False
        }

        response = client.invoke_model(
            modelId=MODEL,
            body=json.dumps(request_body)
        )

        result = json.loads(response["body"].read())

        generated_text = result["choices"][0]["message"]["content"]

        print("\nRAW GENERATED RESPONSE:")
        print(generated_text)

        return generated_text

    except ClientError as e:
        print("Bedrock error:", e.response["Error"])
        raise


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
