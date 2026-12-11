
import boto3
from botocore.exceptions import ClientError

client = boto3.client(
    "bedrock-runtime",
    region_name="eu-west-1"
)

try:
    response = client.converse(
        modelId="openai.gpt-oss-120b-1:0",
        messages=[
            {
                "role": "user",
                "content": [
                    {"text": "Explain knowledge distillation in two sentences."}
                ]
            }
        ],
        inferenceConfig={
            "maxTokens": 150,
            "temperature": 0.2
        }
    )

    content = response["output"]["message"]["content"]

    answer = next(
        block["text"]
        for block in content
        if "text" in block
    )

    print("\nSUCCESS! Bedrock inference is working.")
    print(answer)

except ClientError as e:
    print("\nBEDROCK REQUEST FAILED")
    print(e.response["Error"])
