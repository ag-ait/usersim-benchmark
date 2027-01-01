"""Score one predictions file. Usage: python score.py <preds.jsonl>"""
import json, math, os, random, statistics, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

def read(path):
    return open(path).read().strip() if os.path.exists(path) else ""

JUDGE = os.environ["JUDGE_MODEL"]  # a model from a different family than the one you tuned
RUBRIC = read("judge_rubric.txt")            # how to tell a human from a model
INTENT_RUBRIC = read("intent_rubric.txt")    # what each intent label means
LABELS = [l.split(":", 1)[1].strip().lower() for l in INTENT_RUBRIC.splitlines() if l.startswith("LABEL:")] or [
    "follow-up question", "refine or redo request", "correction or pushback", "new topic", "acknowledgement or other"]
client = OpenAI(api_key=os.environ["FIREWORKS_API_KEY"], max_retries=2,
                base_url="https://api.fireworks.ai/inference/v1", timeout=120)

def ask(prompt):
    r = client.chat.completions.create(model=JUDGE, temperature=0, max_tokens=4096,
                                       messages=[{"role": "user", "content": prompt}])
    return (r.choices[0].message.content or "").strip()

def intent(context, msg):
    out = ask(f"{INTENT_RUBRIC}\n\nConversation so far:\n{context}\n\nThe human's next message:\n{msg}\n\n"
              f"Classify that message as exactly one of: {'; '.join(LABELS)}.\n"
              "Reply with the label only.").lower()
    return next((l for l in LABELS if l in out), "unparsed")

def pick_human(context, a, b):
    out = ask(f"{RUBRIC}\n\nConversation so far:\n{context}\n\nTwo candidate next messages from the human:\n"
              f"A: {a}\n\nB: {b}\n\nOne was written by the real human, one by an AI imitating them. "
              "Which is the real human? Reply with A or B only.").upper()
    return out[:1] if out[:1] in "AB" else "?"

def judge_item(it, real_first):
    try:
        ctx = it["messages"][1]["content"]
        a, b = (it["real"], it["pred"]) if real_first else (it["pred"], it["real"])
        caught = pick_human(ctx, a, b) == ("A" if real_first else "B")
        return caught, intent(ctx, it["real"]), intent(ctx, it["pred"])
    except Exception:
        return None          # the judge failed on this item; it is left out of the scores

def rate(hits, n):
    p = hits / n
    return f"{100*p:.1f}% +/- {100*1.96*math.sqrt(p*(1-p)/n):.1f}"

def main():
    rng = random.Random(11)
    items = [json.loads(l) for l in open(sys.argv[1])]
    if not items:
        sys.exit("No predictions in this file. Run generate.py first.")
    order = [rng.random() < 0.5 for _ in items]   # randomise position to cancel judge bias
    caught = matched = done = skipped = 0
    real_mix, pred_mix = Counter(), Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:   # 8 items at a time
        futures = [pool.submit(judge_item, it, rf) for it, rf in zip(items, order)]
        for f in as_completed(futures):               # count each item as it finishes
            done += 1
            if f.result() is None:
                skipped += 1
            else:
                c, real_label, pred_label = f.result()
                caught += c
                matched += real_label == pred_label and real_label != "unparsed"
                real_mix[real_label] += 1
                pred_mix[pred_label] += 1
            if done % 25 == 0:
                print(f"scored {done}/{len(items)}", file=sys.stderr, flush=True)
    n = len(items) - skipped
    if n == 0:
        sys.exit("The judge failed on every item. Check JUDGE_MODEL and your API key.")
    ratio = statistics.median(len(i["pred"]) for i in items) / statistics.median(len(i["real"]) for i in items)
    print(f"items scored: {n}   (skipped: {skipped})")
    print(f"fool rate:             {rate(n - caught, n)}   (0% = always caught, 50% = indistinguishable)")
    print(f"intent match:          {rate(matched, n)}")
    print(f"length ratio:          {ratio:.2f}   (1.00 = same median length as real users)")
    print("share of messages by intent (real users vs simulator):")
    for label in LABELS + ["unparsed"]:
        if real_mix[label] or pred_mix[label]:
            print(f"  {label:<22} real {100*real_mix[label]/n:4.0f}%   simulator {100*pred_mix[label]/n:4.0f}%")

if __name__ == "__main__":
    main()