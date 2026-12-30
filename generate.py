"""Sample next-user-turns. Usage: python generate.py <model_id> <out.jsonl>"""
import json, os, sys
from openai import OpenAI

client = OpenAI(api_key=os.environ["FIREWORKS_API_KEY"],
                base_url="https://api.fireworks.ai/inference/v1", timeout=300)
model, out = sys.argv[1], sys.argv[2]
with open("test.jsonl") as f, open(out, "w") as g:
    for line in f:
        item = json.loads(line)
        r = client.chat.completions.create(model=model, messages=item["messages"],
                                           temperature=0.7, max_tokens=1024)
        item["pred"] = (r.choices[0].message.content or "").strip()
        g.write(json.dumps(item) + "\n")
print("wrote", out)
