"""Task 3: the trained model meets the 139-ticket batch from Labs 2 and 3.

Run:  python evaluate_batch.py          (run train_model.py first)
"""
import csv
import os
import time

import joblib

HERE = os.path.dirname(os.path.abspath(__file__))


def data(name):
    return os.path.join(HERE, name)


model = joblib.load(data("model.joblib"))
batch = list(csv.DictReader(open(data("tickets.csv"), encoding="utf-8")))

texts = []
for row in batch:
    texts.append(row["subject"] + " " + row["body"])

start = time.time()
predictions = model.predict(texts)
ms_per_ticket = (time.time() - start) / len(batch) * 1000

# zip() walks two lists side by side: each prediction with its own ticket.
correct = 0
for predicted, row in zip(predictions, batch):
    if predicted == row["team"]:
        correct = correct + 1

n = len(batch)
print(f"batch accuracy: {correct}/{n} = {correct / n:.1%}")
print(f"latency:        {ms_per_ticket:.2f} ms per ticket")

print("\nerrors:")
for predicted, row in zip(predictions, batch):
    if predicted != row["team"]:
        print(f"  {row['ticket_id']}  true={row['team']:<10} predicted={predicted:<10}"
              f" | {row['subject'][:50]}")

with open(data("ml_predictions.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["ticket_id", "team", "predicted"])
    for predicted, row in zip(predictions, batch):
        writer.writerow([row["ticket_id"], row["team"], predicted])

print("\nwrote ml_predictions.csv")
print("now fill the comparison table: Lab 2 rules | Lab 3 LLM | this")
