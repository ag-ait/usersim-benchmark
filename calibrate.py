"""Check the intent judge against your own labels.
Usage: python calibrate.py label   (you label 40 messages)
       python calibrate.py check   (the judge labels the same 40; shows agreement)"""
import json, os, random, sys
from score import intent, LABELS

SAVE = "my_labels.json"

def sample():
    """40 messages: 20 real, 10 untuned guesses, 10 tuned guesses. Source is hidden while you label."""
    base = [json.loads(l) for l in open("base_1.jsonl")]
    tuned = [json.loads(l) for l in open("tuned_1.jsonl")]
    rng = random.Random(5)
    idx = [i for i in range(len(base)) if base[i]["pred"] and tuned[i]["pred"]]
    rng.shuffle(idx)
    rows = []
    for n, i in enumerate(idx[:40]):
        msg = base[i]["real"] if n < 20 else base[i]["pred"] if n < 30 else tuned[i]["pred"]
        rows.append({"context": base[i]["messages"][1]["content"], "message": msg})
    rng.shuffle(rows)
    return rows

def label():
    rows = sample()
    mine = json.load(open(SAVE)) if os.path.exists(SAVE) else []
    for n in range(len(mine), len(rows)):
        print("\n" + "=" * 60)
        print(f"MESSAGE {n + 1} of {len(rows)}")
        print("CHAT ENDS:", rows[n]["context"][-400:])
        print("\nNEXT MESSAGE:", rows[n]["message"][:600])
        print()
        for k, name in enumerate(LABELS, 1):
            print(f"  {k}. {name}")
        while True:
            choice = input("Your label (number): ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(LABELS):
                break
        mine.append(LABELS[int(choice) - 1])
        json.dump(mine, open(SAVE, "w"))       # saved after every answer; rerun to continue
    print(f"\nDone. {len(mine)} labels saved to {SAVE}.")

def check():
    rows, mine = sample(), json.load(open(SAVE))
    agree, misses = 0, []
    for n, (row, my_label) in enumerate(zip(rows, mine), 1):
        judge_label = intent(row["context"], row["message"])
        agree += judge_label == my_label
        if judge_label != my_label:
            misses.append((row["message"][:200], my_label, judge_label))
        print(f"checked {n}/{len(mine)}", file=sys.stderr, flush=True)
    print(f"\nThe judge agreed with you on {agree} of {len(mine)} ({100 * agree / len(mine):.0f}%).")
    for msg, my_label, judge_label in misses:
        print("-" * 60)
        print("MESSAGE:", msg)
        print("YOU:    ", my_label)
        print("JUDGE:  ", judge_label)

if __name__ == "__main__":
    {"label": label, "check": check}[sys.argv[1]]()