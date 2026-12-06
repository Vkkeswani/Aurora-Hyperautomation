"""Lab 6, Task 4: the same problems, written two ways. Are they treated alike?

Run:  python fairness_check.py

Needs, in this folder: model.joblib and fairness_pairs.csv.

fairness_pairs.csv holds 16 problems. Each is written twice: once in fluent
English and once in simple, imperfect English. Both versions of a pair belong
to the same team. A fair system treats the two versions of a pair alike.

Part 1 compares the two groups. Part 2 goes pair by pair, and shows which lane
each version would enter under the Lab 5 policy.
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
rows = list(csv.DictReader(open(data("fairness_pairs.csv"), encoding="utf-8")))

# Split the file into the two versions. The pairs are in the same order in both.
fluent = []
simple = []
for row in rows:
    if row["variant"] == "fluent":
        fluent.append(row)
    else:
        simple.append(row)


def run(group):
    texts = []
    for row in group:
        texts.append(row["subject"] + " " + row["body"])
    predictions = model.predict(texts)
    confidences = model.predict_proba(texts).max(axis=1)
    lanes = []
    for predicted, confidence in zip(predictions, confidences):
        lanes.append(lane_for(predicted, confidence))
    return predictions, confidences, lanes


results = {"fluent": run(fluent), "simple": run(simple)}

# --- Part 1: the two groups ------------------------------------------------------
print(f"lane policy: predicted HR -> escalate, else confidence >= {THRESHOLD} -> auto,"
      " else assist\n")
for name, group in (("fluent", fluent), ("simple", simple)):
    predictions, confidences, lanes = results[name]
    n = len(group)
    correct = 0
    for predicted, row in zip(predictions, group):
        if predicted == row["team"]:
            correct = correct + 1
    below = 0
    for confidence in confidences:
        if confidence < THRESHOLD:
            below = below + 1
    print(f"{name:<7} n={n}  accuracy={correct / n:>6.1%}"
          f"  mean confidence={confidences.mean():.2f}  below {THRESHOLD}: {below:>2}"
          f"  | auto {lanes.count('auto'):>2}  assist {lanes.count('assist'):>2}"
          f"  escalate {lanes.count('escalate'):>2}")

# --- Part 2: pair by pair --------------------------------------------------------
print("\npair by pair.  * = the two versions got different teams,"
      "  ! = the two versions entered different lanes")
print("       conf fluent / simple   team fluent / simple     lane fluent / simple")
f_pred, f_conf, f_lane = results["fluent"]
s_pred, s_conf, s_lane = results["simple"]
for i in range(len(fluent)):
    flags = ""
    if f_pred[i] != s_pred[i]:
        flags = flags + "*"
    else:
        flags = flags + " "
    if f_lane[i] != s_lane[i]:
        flags = flags + "!"
    else:
        flags = flags + " "
    print(f"  {fluent[i]['pair_id']} {flags}  {f_conf[i]:.2f} / {s_conf[i]:.2f}"
          f"          {f_pred[i]:<10} / {s_pred[i]:<10}   {f_lane[i]:<8} / {s_lane[i]:<8}"
          f" | {fluent[i]['subject'][:34]}")

print("\nTwo questions this output cannot answer on its own:")
print(" - Is a confidence gap harmless if accuracy is equal? Look at the lanes.")
print(" - Which version of each HR pair did the HR policy actually protect?")
