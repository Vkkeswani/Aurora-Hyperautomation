"""Task 2: the LLM as ticket router, measured against the answer key.

Run:  python classify_tickets.py            (all 139 tickets, well under a minute
                                             on a recent laptop, a few minutes
                                             on an older one)
      python classify_tickets.py 20         (first 20 only, for prompt tuning)
"""
import csv, sys, time
from llm import ask, MODEL

TEAMS = ["IT", "Facilities", "HR", "Finance", "Unclear"]

# ---------------------------------------------------------------- your prompt
# This baseline prompt is deliberately minimal, and it does badly. That is not a
# bug and you have not broken anything: measuring HOW badly, and working out
# why, is Task 2. Look at which teams it names and which it never names. Then
# improve it (role, constraints, saying what each team handles, an example) and
# document what changed what.
PROMPT = """You are a ticket-routing assistant for the Aurora University service desk.

Classify the ticket into the team responsible for resolving the issue.

Use these keyword rules:

Finance:
invoice, cost centre, purchase, expense, salary, payment, payslip, paid, charge, balance, bank, reimbursement.

IT:
password, file, shared drive, monitor, laptop, computer, codes, screen, software, install, VPN, credentials, cable, login, two-factor, authentication, network, display.

HR:
sick, ill, pension, conflict, leave, earn, days off, child, absence, employee, employment, holiday.

Facilities:
projector, access, floor, room, ceiling, indoor, door, building, heating, lighting, furniture, physical access card.

Rules:
- Classify based on the main issue, not just individual keywords.
- Shared drives, laptops, screens, VPN and software problems are IT.
- Physical building access and access cards are Facilities.
- Computer or system access is IT.
- Salary payments and payslips are Finance.
- Employment conditions and leave are HR.
- If the responsible team is genuinely unclear, return Unclear.
- A classroom projector problem is Facilities, not IT.
- Room temperature, heating and cooling problems are Facilities.
- If the subject and body are empty, or contain only forwarded email headers without a clear issue, return Unclear.
- Choose exactly one team.

Answer with one word only from:
IT, Facilities, HR, Finance, Unclear.

Subject: {subject}

Body: {body}

Team:
"""
# -----------------------------------------------------------------------------

def normalize(reply):
    """Turn whatever the model said into one of the allowed labels.

    Returns two things: the label, and True if the reply needed tidying up.
    That second value is "format drift", and counting it is part of Task 2.

    The model is asked for one word. It often gives one word and a full stop,
    sometimes a whole sentence. This function copes with both.
    """
    text = reply.strip()
    if text == "":
        first_word = ""
    else:
        text = text.strip(".")              # drop a trailing full stop
        first_word = text.split()[0]        # keep only the first word
        first_word = first_word.capitalize()   # "it" -> "It"

    # capitalize() gives "It" and "Hr", but the team names are "IT" and "HR".
    if first_word in ("It", "Hr"):
        first_word = first_word.upper()

    if first_word in TEAMS:
        # It is a real team. Was the reply already clean, or did we tidy it?
        was_clean = reply.strip() in TEAMS
        return first_word, not was_clean

    # Last resort: the reply was a sentence. Look for a team name anywhere in it.
    for team in TEAMS:
        if team.lower() in reply.lower():
            return team, True

    return "Unclear", True

def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    tickets = list(csv.DictReader(open("history.csv", encoding="utf-8")))[:limit]

    results = []
    drift_count = 0
    started = time.time()

    for i, t in enumerate(tickets, 1):
        reply = ask(PROMPT.format(subject=t["subject"], body=t["body"]))
        label, drifted = normalize(reply)
        if drifted:
            drift_count = drift_count + 1
        # {**t, ...} means: a copy of the ticket, plus these two extra fields.
        results.append({**t, "predicted": label, "raw_reply": reply})
        print(f"[{i}/{len(tickets)}] {t['ticket_id']}  true={t['team']:<10} predicted={label:<10}"
              + ("  <-- DRIFT: " + repr(reply[:40]) if drifted else ""))
    elapsed = time.time() - started

    # Same as:
    #   correct = 0
    #   for r in results:
    #       if r["predicted"] == r["team"]:
    #           correct = correct + 1
    correct = sum(1 for r in results if r["predicted"] == r["team"])
    unclear = sum(1 for r in results if r["predicted"] == "Unclear")
    n = len(results)
    print("\n================ results ================")
    print(f"model:            {MODEL}")
    print(f"tickets:          {n}")
    print(f"accuracy:         {correct}/{n} = {correct/n:.1%}")
    print(f"sent to review:   {unclear} ({unclear/n:.1%})   (predicted Unclear)")
    print(f"format drift:     {drift_count} ({drift_count/n:.1%})")
    print(f"time:             {elapsed:.0f} s total, {elapsed/n:.1f} s per ticket")
    print("=========================================")
    print("wrong predictions:")
    for r in results:
        if r["predicted"] != r["team"]:
            print(f"  {r['ticket_id']}  true={r['team']:<10} predicted={r['predicted']:<10} | {r['subject'][:50]}")

    with open("predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("\nwrote predictions.csv")

if __name__ == "__main__":
    main()
