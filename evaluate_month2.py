"""Lab 6, Task 3: one month later. Same model, new tickets. What changed?

Run:  python evaluate_month2.py

Needs, in this folder: model.joblib (your Lab 4 model, the one Lab 5 used),
tickets.csv (the batch from Weeks 2 to 4) and month2_tickets.csv.

Every ticket is put in a lane with the same policy as Lab 5:
  predicted HR                  -> escalate
  otherwise, confidence >= T    -> auto
  otherwise                     -> assist
"""
import csv
import os

import joblib

THRESHOLD = 0.6        # <- set this to the threshold you used in Lab 5

HERE = os.path.dirname(os.path.abspath(__file__))


def data(name):
    return os.path.join(HERE, name)


def lane_for(predicted, confidence):
    if predicted == "HR":
        return "escalate"
    if confidence >= THRESHOLD:
        return "auto"
    return "assist"


model = joblib.load(data("model.joblib"))


def run(rows):
    """Predict every ticket. Returns one (row, predicted, confidence, lane) each."""
    texts = []
    for row in rows:
        texts.append(row["subject"] + " " + row["body"])
    predictions = model.predict(texts)
    confidences = model.predict_proba(texts).max(axis=1)
    results = []
    # zip() walks the three lists side by side: each ticket with its own answer.
    for row, predicted, confidence in zip(rows, predictions, confidences):
        results.append((row, predicted, float(confidence), lane_for(predicted, confidence)))
    return results


def report(name, results):
    n = len(results)
    correct = 0
    total_confidence = 0
    lanes = {"auto": 0, "assist": 0, "escalate": 0}
    for row, predicted, confidence, lane in results:
        if predicted == row["team"]:
            correct = correct + 1
        total_confidence = total_confidence + confidence
        lanes[lane] = lanes[lane] + 1
    print(f"{name:<20} n={n:<4} accuracy={correct / n:>6.1%}"
          f"  mean conf={total_confidence / n:.2f}"
          f"  | auto {lanes['auto'] / n:>4.0%}"
          f"  assist {lanes['assist'] / n:>4.0%}"
          f"  escalate {lanes['escalate'] / n:>4.0%}")


# --- Part 1: before and after, in aggregate ------------------------------------
print("=== the batch the system was built on (Weeks 2 to 4) ===")
old = []
for row in csv.DictReader(open(data("tickets.csv"), encoding="utf-8")):
    # Month 2 has no Unclear tickets, so leave them out here too.
    # Compare like with like.
    if row["team"] != "Unclear":
        old.append(row)
report("original batch", run(old))

print("\n=== one month later ===")
month2 = list(csv.DictReader(open(data("month2_tickets.csv"), encoding="utf-8")))
results = run(month2)
report("month 2, all", results)

# --- Part 2: the tickets the model is least sure about --------------------------
print("\nthe 15 month-2 tickets with the lowest confidence:")
lowest = sorted(results, key=lambda result: result[2])[:15]
for row, predicted, confidence, lane in lowest:
    print(f"  conf={confidence:.2f}  {lane:<8} predicted={predicted:<10}"
          f" true={row['team']:<10} | {row['subject'][:45]}")

# --- Part 3: split month 2 in two -----------------------------------------------
print("\nsplit by whether the ticket mentions 'polaris':")
polaris = []
usual = []
for result in results:
    row = result[0]
    if "polaris" in (row["subject"] + " " + row["body"]).lower():
        polaris.append(result)
    else:
        usual.append(result)
report("  polaris", polaris)
report("  business as usual", usual)

print("\nThe word 'polaris' was handed to you here. In real life nobody tells you")
print("the word. Task 3 asks how you would have found this group without it.")
