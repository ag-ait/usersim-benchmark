"""Build train.jsonl and test.jsonl from WildChat-1M. Usage: python prep_data.py"""
import hashlib, json, random
from collections import Counter

SYSTEM = ("You are simulating the human user in a chat with an AI assistant. "
          "Read the conversation so far and write only the human's next message.")
N_TRAIN, N_TEST = 2000, 300
MAX_TURNS, MAX_CHARS, MAX_TARGET = 6, 1500, 600
rng = random.Random(7)
BLOCK = ("developer mode", "jailbreak", "do anything now", "dan mode",
         "ignore all previous instructions", "ignore previous instructions")

def bucket(user_id):
    """Stable 0-99 bucket per user, so one person never lands in both splits."""
    return int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100

def make_item(row):
    """One prediction point per conversation: context -> the human's next message."""
    conv = row["conversation"]
    human_idx = [i for i, m in enumerate(conv) if m["role"] == "user"]
    later = [i for i in human_idx[1:] if 0 < len(conv[i]["content"].strip()) <= MAX_TARGET]
    if not later:
        return None
    k = rng.choice(later)
    lines = []
    for m in conv[max(0, k - MAX_TURNS):k]:
        who = "Human" if m["role"] == "user" else "AI"
        lines.append(f"{who}: {m['content'].strip()[:MAX_CHARS]}")
    return {"context": "\n\n".join(lines), "real": conv[k]["content"].strip()}

def is_junk(conv, seen_openers):
    """True for copy-pasted jailbreak templates and for openers already seen."""
    opener = " ".join(conv[0]["content"].lower().split())[:200]
    if opener in seen_openers:
        return True
    seen_openers.add(opener)
    human_text = " ".join(m["content"].lower() for m in conv if m["role"] == "user")
    return any(phrase in human_text for phrase in BLOCK)

def main():
    from datasets import load_dataset
    rows = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    train, test, per_user, seen_openers = [], [], Counter(), set()
    for row in rows:
        if len(train) >= N_TRAIN and len(test) >= N_TEST:
            break
        if row["language"] != "English" or row["toxic"] or row["turn"] < 3:
            continue
        if is_junk(row["conversation"], seen_openers):
            continue
        user = row.get("hashed_ip") or row["conversation"][0].get("hashed_ip") or row["conversation_hash"]
        is_test = bucket(user) < 15
        if per_user[user] >= (1 if is_test else 3):
            continue
        item = make_item(row)
        if item is None:
            continue
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": item["context"]}]
        if is_test and len(test) < N_TEST:
            test.append({"id": row["conversation_hash"], "messages": msgs, "real": item["real"]})
        elif not is_test and len(train) < N_TRAIN:
            train.append({"messages": msgs + [{"role": "assistant", "content": item["real"]}]})
        else:
            continue
        per_user[user] += 1
    for name, data in [("train.jsonl", train), ("test.jsonl", test)]:
        with open(name, "w") as f:
            f.writelines(json.dumps(d) + "\n" for d in data)
        print(name, len(data), "rows")

if __name__ == "__main__":
    main()