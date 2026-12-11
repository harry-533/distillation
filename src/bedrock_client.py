import json, time, boto3
from botocore.exceptions import ClientError, BotoCoreError
from config import (AWS_REGION, GENERATE_TRACES_MODEL, REWRITE_TRACES_MODEL, MAX_NEW_TOKENS, TEMPERATURE)


client = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)

def get_response(prompt, model_id, max_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, reasoning_effort=None, max_retries=5):
    request_body = {
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_completion_tokens": max_tokens,
        "temperature": temperature,
        "stream": False
    }

    if reasoning_effort is not None:
        request_body["reasoning_effort"] = reasoning_effort

    for attempt in range(max_retries):
        try:
            response = client.invoke_model(
                modelId=model_id,
                body=json.dumps(request_body),
                contentType="application/json",
                accept="application/json"
            )

            result = json.loads(response["body"].read())
            generated_text = result["choices"][0]["message"]["content"]

            if not generated_text:
                raise ValueError("The model returned an empty response.")

            return generated_text

        except ClientError as error:
            error_code = error.response["Error"]["Code"]

            retryable_errors = {
                "ThrottlingException",
                "ServiceUnavailableException",
                "InternalServerException",
                "ModelNotReadyException"
            }

            if error_code not in retryable_errors:
                raise

            if attempt == max_retries - 1:
                raise

            wait_time = 2 ** attempt

            print(f"Bedrock temporarily unavailable ({error_code}). Retrying in {wait_time} seconds...")

            time.sleep(wait_time)

        except (BotoCoreError, ValueError, KeyError) as error:
            if attempt == max_retries - 1:
                raise

            wait_time = 2 ** attempt

            print(f"Request failed: {error}. Retrying in {wait_time} seconds...")

            time.sleep(wait_time)


def generate_response(prompt, reasoning_effort=None):
    return get_response(
        prompt=prompt,
        model_id=GENERATE_TRACES_MODEL,
        reasoning_effort=reasoning_effort
    )


def rewrite_response(prompt, reasoning_effort=None):
    return get_response(
        prompt=prompt,
        model_id=REWRITE_TRACES_MODEL,
        reasoning_effort=reasoning_effort
    )


def answer_forcing_response(prompt, reasoning_effort="low"):
    return get_response(
        prompt=prompt,
        model_id=REWRITE_TRACES_MODEL,
        max_tokens=32,
        temperature=0,
        reasoning_effort=reasoning_effort
    )
