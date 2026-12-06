"""Task 2: train the ticket router on Aurora's own history.

Run:  python train_model.py

Reading this file is optional, but it is short and worth it. It uses nothing
beyond lists, loops and function calls.

Two experiments. Each is ONE marked line below. Change it, run the script again,
write down both accuracies, then change the line back.
  1. Single words only, no two-word phrases:  ngram_range=(1, 1)
  2. Much less training data:                  TRAIN_SIZE = 200, then 50
"""
import csv
import os
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Every file this script needs sits in the same folder as the script, so it
# works whichever folder you run it from.
HERE = os.path.dirname(os.path.abspath(__file__))


def data(name):
    return os.path.join(HERE, name)


history = list(csv.DictReader(open(data("history.csv"), encoding="utf-8")))

# The text of each ticket, and the team it finally ended up with.
texts = []
teams = []
for row in history:
    texts.append(row["subject"] + " " + row["body"])
    teams.append(row["team"])

# Lock away 20 % that training never sees. random_state fixes WHICH 20 %, so
# everyone who runs this unchanged gets exactly the same numbers.
train_texts, test_texts, train_teams, test_teams = train_test_split(
    texts, teams, test_size=0.2, random_state=59, stratify=teams)

# How many of the 1,200 training tickets the model may learn from. The 300
# held-out tickets stay exactly the same whatever you set here, so the honest
# number is always measured on the same questions and stays comparable.
TRAIN_SIZE = 1200                              # <- EXPERIMENT 2
train_texts = train_texts[:TRAIN_SIZE]
train_teams = train_teams[:TRAIN_SIZE]

# Two steps chained into one model: turn text into TF-IDF numbers, then choose
# a team from those numbers.
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),  # <- EXPERIMENT 1
    ("clf", LogisticRegression(max_iter=1000)),
])

start = time.time()
model.fit(train_texts, train_teams)
print(f"trained on {len(train_texts)} tickets in {time.time() - start:.1f} s")

print(f"accuracy on training data: {model.score(train_texts, train_teams):.1%}"
      "   <- flattering, never report this")
print(f"accuracy on held-out data: {model.score(test_texts, test_teams):.1%}"
      "   <- the honest number")

# One row per true team, one column per predicted team.
team_names = sorted(set(teams))
matrix = confusion_matrix(test_teams, model.predict(test_texts), labels=team_names)

# The labels do most of the teaching here. "rows = true, columns = predicted"
# is correct and tells you nothing, so the table says which is which in words,
# and then reads one cell out loud underneath it.
print("\nconfusion matrix")
print("  each ROW    = the team the ticket really belonged to")
print("  each COLUMN = the team the model sent it to\n")
print(" " * 12 + "model sent it to:")
header = f"{'really was:':>12}"
for team in team_names:
    header = header + f"{team:>12}"
print(header)
for team, counts in zip(team_names, matrix):   # zip walks both lists together
    line = f"{team:>12}"
    for count in counts:
        line = line + f"{count:>12}"
    print(line)

# One cell, spelled out, so nobody has to guess which way round it is. Pick the
# biggest mistake on the table: the largest count that is not on the diagonal.
worst = None
for r, row_team in enumerate(team_names):
    for c, col_team in enumerate(team_names):
        if r != c and (worst is None or matrix[r][c] > worst[0]):
            worst = (matrix[r][c], row_team, col_team)
count, really, sent_to = worst
tickets = "ticket" if count == 1 else "tickets"
print(f"\nreading one cell: row {really}, column {sent_to} holds {count}.")
print(f"  {count} {tickets} that really belonged to {really} "
      f"went to {sent_to} instead.")

joblib.dump(model, data("model.joblib"))
print("\nwrote model.joblib")
