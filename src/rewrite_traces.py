import requests




def rewriteTrace(trace):
    prompt = f"""Your task is to process a provided chain of logical deductions and reformulate it utilizing an esoteric, 
                 formal, and densely technical lexicon, thereby obfuscating its clarity for a non-specialist audience. 
                 Refrain from any extraneous discourse.
                 
                 The trace to reformat {trace}"""
    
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