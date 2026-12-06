"""Task 5: from predictions to decisions.

Run:  python confidence_thresholds.py      (run train_model.py first)

Part 1 tries six thresholds. At each one, a ticket is routed automatically only
if the model's confidence is at least the threshold. Everything else goes to
the review queue.
Part 2 lists the tickets that fall below 0.6.
Part 3 is the probe: six tickets about things Aurora's history has never seen.
"""
import csv
import os

import joblib

HERE = os.path.dirname(os.path.abspath(__file__))


def data(name):
    return os.path.join(HERE, name)


def read_texts(rows):
    texts = []
    for row in rows:
        texts.append(row["subject"] + " " + row["body"])
    return texts


model = joblib.load(data("model.joblib"))
batch = list(csv.DictReader(open(data("tickets.csv"), encoding="utf-8")))
texts = read_texts(batch)

predictions = model.predict(texts)
# predict_proba gives one probability per team for each ticket. The largest of
# them, .max(axis=1), is the confidence in the team the model chose.
confidences = model.predict_proba(texts).max(axis=1)
n = len(batch)

# --- Part 1: the sweep --------------------------------------------------------
print(f"mean confidence on the batch: {confidences.mean():.2f}\n")
print("threshold | auto-routed | accuracy on routed | to review queue")
for threshold in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
    routed = 0
    routed_correct = 0
    for predicted, row, confidence in zip(predictions, batch, confidences):
        if confidence >= threshold:
            routed = routed + 1
            if predicted == row["team"]:
                routed_correct = routed_correct + 1
    if routed > 0:
        accuracy = routed_correct / routed
    else:
        accuracy = 0
    print(f"   {threshold:.1f}    |  {routed:>3} ({routed / n:>4.0%}) |"
          f"       {accuracy:.1%}       | {n - routed}")

# --- Part 2: what sits below 0.6 ----------------------------------------------
print("\nlow-confidence tickets at threshold 0.6:")
for predicted, row, confidence in zip(predictions, batch, confidences):
    if confidence < 0.6:
        print(f"  conf={confidence:.2f}  {row['ticket_id']}  predicted={predicted:<10}"
              f" true={row['team']:<10} | {row['subject'][:45]}")

# --- Part 3: the novel-vocabulary probe ----------------------------------------
print("\n--- novel-vocabulary probe (tickets about things history never saw) ---")
probe = list(csv.DictReader(open(data("novel_probe.csv"), encoding="utf-8")))
probe_texts = read_texts(probe)
probe_predictions = model.predict(probe_texts)
probe_confidences = model.predict_proba(probe_texts).max(axis=1)
for row, predicted, confidence in zip(probe, probe_predictions, probe_confidences):
    print(f"  conf={confidence:.2f}  {row['ticket_id']}  predicted={predicted:<10}"
          f" true={row['team']:<10} | {row['subject'][:45]}")
print(f"\nmean confidence on the probe: {probe_confidences.mean():.2f}")
print("compare it with the batch mean at the top, then answer Task 5's questions.")
