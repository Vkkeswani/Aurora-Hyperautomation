"""Task 4: answer Elin's question. Why did this ticket go where it went?

Run:  python explain_model.py LAB2-007      (explain one ticket)
      python explain_model.py --global      (the top words for each team)

How the explanation works, in words. The model holds a weight for every word
and phrase it knows, one weight per team. For one ticket, multiply each word's
weight by how strongly that word appears in the ticket. The largest results
are the words that pushed the ticket towards the team it was sent to. That is
the whole explanation: no story, just the arithmetic the model actually did.
"""
import csv
import os
import sys

import joblib

HERE = os.path.dirname(os.path.abspath(__file__))


def data(name):
    return os.path.join(HERE, name)


model = joblib.load(data("model.joblib"))
tfidf = model.named_steps["tfidf"]        # the step that turns text into numbers
clf = model.named_steps["clf"]            # the step that chooses a team
words = tfidf.get_feature_names_out()     # every word and phrase the model knows


def explain_global():
    """Print the eight words with the largest weight for each team."""
    for team_number, team in enumerate(clf.classes_):
        weights = clf.coef_[team_number]              # one weight per known word
        pairs = []
        for weight, word in zip(weights, words):
            pairs.append((weight, word))
        pairs.sort(reverse=True)                      # largest weight first
        top = []
        for weight, word in pairs[:8]:
            top.append(word)
        print(f"{team}: " + ", ".join(top))


def explain_ticket(ticket_id):
    batch = {}
    for row in csv.DictReader(open(data("tickets.csv"), encoding="utf-8")):
        batch[row["ticket_id"]] = row
    if ticket_id not in batch:
        sys.exit(f"unknown ticket id {ticket_id}")

    ticket = batch[ticket_id]
    text = ticket["subject"] + " " + ticket["body"]

    predicted = model.predict([text])[0]
    confidence = model.predict_proba([text]).max()
    team_number = list(clf.classes_).index(predicted)

    # How strongly each known word appears in this ticket. Almost all are 0.
    strengths = tfidf.transform([text]).toarray()[0]
    weights = clf.coef_[team_number]

    # A word's contribution = its strength in this ticket x its weight for the team.
    pairs = []
    for strength, weight, word in zip(strengths, weights, words):
        pairs.append((strength * weight, word))
    pairs.sort(reverse=True)                          # largest contribution first

    print(f'{ticket_id} "{ticket["subject"]}"')
    print(f"predicted: {predicted} (confidence {confidence:.2f}), true: {ticket['team']}")
    print("top contributing features:")
    for contribution, word in pairs[:6]:
        if contribution > 0:
            print(f"  {word!r}: {contribution:+.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python explain_model.py <ticket_id | --global>")
    if sys.argv[1] == "--global":
        explain_global()
    else:
        explain_ticket(sys.argv[1])
