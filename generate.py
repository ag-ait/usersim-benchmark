"""Sample next-user-turns. Usage: python generate.py <model_id> <out.jsonl>"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

client = OpenAI(api_key=os.environ["FIREWORKS_API_KEY"], max_retries=8,
                base_url="https://api.fireworks.ai/inference/v1", timeout=120)
model, out = sys.argv[1], sys.argv[2]

def predict(item):
    r = client.chat.completions.create(model=model, messages=item["messages"],
                                       temperature=0.7, max_tokens=1024)
    item["pred"] = (r.choices[0].message.content or "").strip()
    return item

items = [json.loads(line) for line in open("test.jsonl")]
with ThreadPoolExecutor(max_workers=8) as pool, open(out, "w") as g:   # 8 calls at a time
    for n, item in enumerate(pool.map(predict, items), 1):
        g.write(json.dumps(item) + "\n")
        g.flush()
        if n % 25 == 0:
            print(f"{out}: {n}/{len(items)}", flush=True)
print("wrote", out)