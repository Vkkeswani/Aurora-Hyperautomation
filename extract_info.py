"""Task 3: structured extraction with defensive parsing.

Run:  python extract_info.py 25      (first 25 tickets; extraction is slower)
"""
import csv, json, sys
from llm import ask

PROMPT = """Extract information from this service desk ticket.
Reply with ONLY a JSON object, no other text, with exactly these fields:
  "team": one of IT, Facilities, HR, Finance, Unclear
  "urgency": one of low, medium, high
  "sentiment": one of calm, frustrated, angry
  "room": a room identifier mentioned in the ticket, else null
  "reference_id": an order/invoice/expense reference mentioned, else null
  "deadline": a stated time constraint, else null

Subject: {subject}
Body: {body}"""

def validate(data: dict, text: str) -> list[str]:
    """Defensive parsing: return a list of problems (empty = clean)."""
    problems = []
    for field in ("team", "urgency", "sentiment", "room", "reference_id", "deadline"):
        if field not in data:
            problems.append(f"missing field {field}")
    if data.get("urgency") not in ("low", "medium", "high", None):
        problems.append(f"bad urgency {data.get('urgency')!r}")
    if data.get("sentiment") not in ("calm", "frustrated", "angry", None):
        problems.append(f"bad sentiment {data.get('sentiment')!r}")
    # hallucination check: extracted strings must literally appear in the ticket
    for field in ("room", "reference_id"):
        value = data.get(field)
        if value and str(value).lower() not in text.lower():
            problems.append(f"HALLUCINATION? {field}={value!r} not found in ticket text")
    return problems

def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    tickets = list(csv.DictReader(open("tickets.csv", encoding="utf-8")))[:limit]

    parse_fail, dirty, out = 0, 0, []
    for i, t in enumerate(tickets, 1):
        text = t["subject"] + " " + t["body"]
        reply = ask(PROMPT.format(subject=t["subject"], body=t["body"]))
        try:
            start, end = reply.index("{"), reply.rindex("}") + 1   # tolerate chatter around the JSON
            data = json.loads(reply[start:end])
        except (ValueError, json.JSONDecodeError):
            parse_fail += 1
            print(f"[{i}] {t['ticket_id']}  PARSE FAILURE: {reply[:60]!r}")
            continue
        problems = validate(data, text)
        dirty += bool(problems)
        out.append({"ticket_id": t["ticket_id"], **data, "problems": problems})
        flag = "  !! " + "; ".join(problems) if problems else ""
        print(f"[{i}] {t['ticket_id']}  {data.get('team'):<10} urgency={data.get('urgency'):<7}"
              f" sentiment={data.get('sentiment'):<10}{flag}")

    n = len(tickets)
    print("\n================ results ================")
    print(f"tickets:            {n}")
    print(f"JSON parse failures: {parse_fail} ({parse_fail/n:.1%})")
    print(f"validation problems: {dirty} ({dirty/n:.1%})")
    print("=========================================")
    with open("extracted.jsonl", "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    print("wrote extracted.jsonl")

if __name__ == "__main__":
    main()
