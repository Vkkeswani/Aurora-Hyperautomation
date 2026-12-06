"""Lab 5, Task 5: measure the whole system from its own decision log.

Run:  python analyze_run.py path/to/decision_log.csv

The decision log is the file your n8n workflow writes. It needs at least these
columns: ticket_id, lane, predicted_team. The lane is auto, assist or escalate.

The answer key is tickets_lab2.csv. The script looks for it in the same folder
as the decision log first (your .n8n-files folder, if you followed the lab),
then in the folder this script is in.
"""
import csv
import os
import sys

WEEKLY_TICKETS = 443      # tickets a week, from the Lab 1 baseline
TRIAGE_MINUTES = 4.1      # minutes a person spends triaging one ticket, Lab 1
ROUTED_PER_WEEK = 288     # of those, tickets the desk routed to a team, Lab 1
HUMAN_MISROUTE = 0.08     # share of routed tickets the desk sent wrong, Lab 1

if len(sys.argv) < 2:
    sys.exit("usage: python analyze_run.py path/to/decision_log.csv")

log_path = sys.argv[1]
if not os.path.exists(log_path):
    sys.exit(f"\nNo file at {log_path}\n"
             "  Give the full path to the decision_log.csv your workflow wrote.\n")

# Find the answer key.
here = os.path.dirname(os.path.abspath(__file__))
key_path = None
for folder in (os.path.dirname(os.path.abspath(log_path)), here):
    candidate = os.path.join(folder, "tickets_lab2.csv")
    if os.path.exists(candidate):
        key_path = candidate
        break
if key_path is None:
    sys.exit("\nCannot find tickets_lab2.csv, the answer key.\n"
             "  Put a copy next to your decision log or next to this script.\n")

# utf-8-sig, not utf-8: n8n starts every CSV it writes with an invisible
# marker character, which would otherwise end up glued to the first column name.
answer = {}
for row in csv.DictReader(open(key_path, encoding="utf-8-sig")):
    answer[row["ticket_id"]] = row["team"]

log = list(csv.DictReader(open(log_path, encoding="utf-8-sig")))
lanes = {"auto": [], "assist": [], "escalate": []}
for row in log:
    lane = row.get("lane", "").strip().lower()
    if lane not in lanes:
        sys.exit(f"\nTicket {row.get('ticket_id')} has lane {lane!r}.\n"
                 "  Every row needs a lane of auto, assist or escalate.\n")
    lanes[lane].append(row)

n = len(log)
print(f"tickets in the decision log: {n}   tickets in the answer key: {len(answer)}")

# The one check that matters before any other number: did everything arrive?
logged = set()
for row in log:
    logged.add(row["ticket_id"])
missing = sorted(set(answer) - logged)
duplicates = n - len(logged)
if missing:
    print(f"\nWARNING: {len(missing)} tickets never reached the log: {missing[:8]}")
    print("  A ticket may never simply vanish. Find the lane that loses them.")
if duplicates:
    print(f"\nWARNING: {duplicates} tickets appear in the log more than once.")
    print("  Did the workflow run twice into the same file, or does a lane split?")

# How each lane did.
print()
auto = lanes["auto"]
correct = 0
for row in auto:
    if row["predicted_team"] == answer.get(row["ticket_id"]):
        correct = correct + 1
if auto:
    print(f"auto lane:     {len(auto):>3} ({len(auto) / n:.0%})"
          f"   correct on auto: {correct}/{len(auto)} = {correct / len(auto):.1%}")
else:
    print("auto lane:       0")
for lane in ("assist", "escalate"):
    count = len(lanes[lane])
    print(f"{lane + ' lane:':<14} {count:>3} ({count / n:.0%})")

# What that means for people, per week.
human_share = (len(lanes["assist"]) + len(lanes["escalate"])) / n
human_tickets = WEEKLY_TICKETS * human_share
human_hours = human_tickets * TRIAGE_MINUTES / 60
baseline_hours = WEEKLY_TICKETS * TRIAGE_MINUTES / 60
print(f"\nprojected over a week of {WEEKLY_TICKETS} tickets:")
print(f"  tickets a person must look at: {human_tickets:.0f}"
      f" = {human_hours:.1f} h of triage   (Lab 1 baseline: {baseline_hours:.0f} h)")
if auto:
    wrong_per_week = WEEKLY_TICKETS * (len(auto) / n) * (1 - correct / len(auto))
    print(f"  auto-routed tickets sent to the wrong team: {wrong_per_week:.1f}"
          f"   (Lab 1: people misrouted about {ROUTED_PER_WEEK * HUMAN_MISROUTE:.0f})")
print("\nThese are projections from one batch of 139 tickets. Task 6 asks which number"
      "\nyou would watch once the system runs on real tickets.")
