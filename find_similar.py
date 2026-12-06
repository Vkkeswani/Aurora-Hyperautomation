"""Task 4 (step 2): semantic search over tickets and FAQ.

Run:  python find_similar.py LAB2-104          (similar tickets + best FAQ for a ticket)
      python find_similar.py "my screen is broken"    (free-text query)

Reading this file is optional, but it is short and worth it. Where a line is
compact, the plain loop that does the same thing is written above it as a
comment. If the compact version looks like nonsense, read the comment instead:
they do exactly the same work.
"""
import csv
import json
import sys

from llm import embed, cosine


def load_embeddings(path):
    """Read a .jsonl file into {id: embedding}.

    One JSON object per line, each with an "id" and an "embedding".

    Same as:
        result = {}
        for line in open(path):
            row = json.loads(line)
            result[row["id"]] = row["embedding"]
        return result
    """
    result = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        result[row["id"]] = row["embedding"]
    return result


def load_csv(path, id_column):
    """Read a CSV into {id: whole row}, so we can look a row up by its id."""
    rows = {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        rows[row[id_column]] = row
    return rows


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python find_similar.py <ticket_id or free text>")
    query = sys.argv[1]

    tickets = load_csv("tickets.csv", "ticket_id")
    faqs = load_csv("faq.csv", "faq_id")
    ticket_vectors = load_embeddings("embeddings_tickets.jsonl")
    faq_vectors = load_embeddings("embeddings_faq.jsonl")

    # The argument is either a ticket id we already have an embedding for, or
    # free text we have to embed now.
    if query in ticket_vectors:
        query_vector = ticket_vectors[query]
        query_text = tickets[query]["subject"]
    else:
        query_vector = embed(query)
        query_text = query

    print(f'query: "{query_text}"\n')

    # --- most similar tickets -------------------------------------------------
    # Score every other ticket, then sort so the highest score comes first.
    #
    # Each entry is a (score, ticket_id) pair. Sorting pairs compares the first
    # item first, so this sorts by score. That is a Python habit worth knowing:
    # put the thing you want to sort by at the front of the pair.
    scored = []
    for ticket_id, vector in ticket_vectors.items():
        if ticket_id == query:
            continue                      # do not match a ticket with itself
        scored.append((cosine(query_vector, vector), ticket_id))
    scored.sort(reverse=True)             # highest score first

    print("--- most similar tickets ---")
    for score, ticket_id in scored[:3]:
        ticket = tickets[ticket_id]
        subject = ticket["subject"][:60]
        print(f"  {score:.3f}  {ticket_id}  [{ticket['team']}]  {subject}")

    # --- best FAQ match -------------------------------------------------------
    # The same idea, but we only want the single best one.
    best_score = -1.0
    best_faq_id = None
    for faq_id, vector in faq_vectors.items():
        score = cosine(query_vector, vector)
        if score > best_score:
            best_score = score
            best_faq_id = faq_id

    best_faq = faqs[best_faq_id]
    answer_start = best_faq["answer"][:100]
    print("\n--- best FAQ match ---")
    print(f"  {best_score:.3f}  {best_faq_id}  {best_faq['title']}")
    print(f'         "{answer_start}..."')

    # Worth doing yourself: print the top THREE FAQs rather than one, and look
    # at how close their scores are. Task 4 asks you what that means for an
    # "attach the closest FAQ to the reply" feature.


if __name__ == "__main__":
    main()
