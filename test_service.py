"""Lab 5, Task 1: check that the model service answers.

Run this in a SECOND terminal, while model_service.py runs in the first:
  python test_service.py
"""
import requests

# 127.0.0.1, not localhost: on Windows, localhost often means the IPv6
# address first, and the service listens on IPv4 only.
BASE = "http://127.0.0.1:8600"

try:
    health = requests.get(BASE + "/health", timeout=5)
except requests.exceptions.ConnectionError:
    raise SystemExit("\nNothing answers on port 8600.\n"
                     "  Start the service first, in another terminal:\n"
                     "  python model_service.py\n")
print("health:", health.status_code, health.json())
print()

# Three tickets you already know: an easy one, the paraphrase your Lab 2 rules
# could not route, and a malformed one.
tickets = [
    ("Invoice not paid", "A supplier says invoice INV-20477 is overdue."),
    ("Locked out since the update", "Nothing accepts my credentials since yesterday."),
    ("Fwd: Fwd: RE:", "see below"),
]
for subject, body in tickets:
    answer = requests.post(BASE + "/classify",
                           json={"subject": subject, "body": body}, timeout=10)
    print(f"{subject:<30} -> {answer.json()}")
