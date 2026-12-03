Endpoint: https://bedrock-runtime.eu-west-2.amazonaws.com/model/{model_id}/converse
BEDROCK_API_KEY = ""
Key Expiry: 13/6/26
 
Models which can be accessed through bedrock: https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html

Note:
- Most of the models you used before are not available through AWS
- We use Sonnet 4.6 for most things currently so please include that as one of the options
- Also we embed using Cohere V4 so please embed with that model for a fair comparison
 
Example Use:

```
import requests

model_id = "anthropic.claude-sonnet-4-6"

payload = {
    "messages": [{"role": "user", "content": [{"text": "Hello, what day is it?"}]}]
}

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

url = f"https://bedrock-runtime.eu-west-2.amazonaws.com/model/{model_id}/converse"

response = requests.post(url, json=payload, headers=headers)
```