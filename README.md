# Aurora ticket routing: artifacts

This folder has everything I used for the report including the data, the trained classifier, the Python scripts, two n8n workflows and the saved results.

Run every command from this folder.

## What the system does

The final workflow (`aurora-intelligent.json`) reads the 139 tickets in `tickets_lab2.csv`. For each ticket it asks the classifier for a team and a confidence, and then:

1. If the predicted team is HR, the ticket goes to a person (escalate). It never reaches the language model.
2. Else if the confidence is 0.6 or higher, the ticket is routed automatically (auto).
3. Otherwise a person reviews it, and the language model (llama3.2:3b) writes a draft reply (assist).

The saved run has 120 auto, 7 assist and 12 escalate.

## Run the demo (about 10 minutes)

You need Python 3, n8n and Ollama. Ollama is only used to write the drafts in the assist lane.

1. Install the packages: `python3 -m pip install -r requirements.txt`
2. Start the model service and leave it running: `python3 model_service.py`
3. In a second terminal, test it: `python3 test_service.py` (it should print health: 200 and three predictions).
4. Install the language model: `ollama pull llama3.2:3b`
5. Start n8n with `npx n8n`, open http://localhost:5678 and import `aurora-intelligent.json`.
6. In the imported workflow, replace `/REPLACE/WITH/YOUR/FOLDER` with the full path of this folder. It appears in the nodes Read CSV, Write decision log, Write review queue and Settings. The input file is `tickets_lab2.csv`. Set the threshold in Settings to 0.6. Do not use `~` in the paths. If n8n only allows files in `~/.n8n-files`, copy `tickets_lab2.csv` there and use that full path.
7. Execute the workflow. You should get 139 rows in the decision log and 7 in the review queue. The workflow overwrites the saved `decision_log.csv` and `review_queue.csv`, so **point the output nodes to another folder if you want to keep them**.
8. Check the result: `python3 analyze_run.py decision_log.csv` (if the log is in `~/.n8n-files`, give the full path). Expected: 120 auto (120/120 correct), 7 assist, 12 escalate, and 61 tickets a week for a person, which is 4.1 hours.

The earlier rule-based workflow is `aurora-backbone.json`. Import it the same way. It reads `heldout-tickets.csv`. In the node Read/Write Files from Disk1, change the output file name (for example to `rules_decision_log.csv`), otherwise it overwrites `decision_log.csv`.

## Reproduce the numbers in the report

These scripts have no options. Each experiment means changing one line, and you should change it back afterwards. `train_model.py` always writes `model.joblib`, so keep a copy of the supplied one.

- Main classifier (96.7%): run `python3 train_model.py`. It trains on 1,200 tickets and gets 96.7% on the 300 held-out tickets. (Ensure that it reads history.csv `history = list(csv.DictReader(open(data("history.csv"), encoding="utf-8"))`))
- 581 distinct tickets (95.7%, Appendix H): in `train_model.py`, line 33, change `history.csv` to `distinct_history.csv` and run it. It trains on 464 tickets and gets 95.7% on 117.
- Less training data: in `train_model.py`, line 33, change `distinct_history.csv` to `history.csv`, line 50, change `TRAIN_SIZE = 1200` to 200, then to 50.
- Single words only: in `train_model.py`, line 57, change `ngram_range=(1, 2)` to `(1, 1)`.
- After any experiment, change the line back and put the supplied `model.joblib` back. To check it, run `python3 evaluate_month2.py`. The first result line must show `accuracy=100.0%` and `auto 88% assist 3% escalate 9%`. Anything else means `model.joblib` has been overwritten. Therefore, ensure to retrain the model on `history.csv` to get deterministic results.
- Table A without Ollama: `python3 -c "import pandas as pd; d=pd.read_csv('heldout-tickets.csv'); print({c:int((d[c]==d.team).sum()) for c in ['rules_predicted','llm_predicted','classifier_predicted']})"` should print 195, 280 and 290 (out of 300).
- Rules on all 1,500 history tickets (65%, Table A): import `aurora-backbone.json` and change the input file in the first node from `heldout-tickets.csv` to `history.csv`. Change the output file name as described above. The node Summarize should count 980 correct tickets out of 1,500. Of the other 520, 374 are sent to review (count the rows with `routed_to` Review in the output file) and 146 are routed wrongly.
- Rules on the 139 tickets (136/139, Section 2.1): same workflow, but the input file is `tickets_lab2.csv`. Summarize should count 136 correct, and the other 3 are sent to review.
- Classifier trained only on the 139 tickets (66.8%, Table A): in a copy of `train_model.py` (it overwrites `model.joblib`, so use a copy of the folder), train on `tickets_lab2.csv` and test on all 1,500 tickets in `history.csv`. The held-out accuracy it prints should be 66.8% (1,002 of 1,500).
- Repeated text (233 of the 300 held-out tickets, Section 2.4): a held-out ticket in `heldout-tickets.csv` counts as a repeat if a ticket in the other 1,200 rows of `history.csv` has the same subject and body, ignoring capital letters. 233 are repeats and 67 are not. For each method, compare its predicted column with `team` separately for the two groups.
- Lanes on the held-out tickets (7 wrong out of 252, Section 3.2): in `heldout-tickets.csv`, tickets with `classifier_predicted` HR are escalated (48). Of the others, those with `classifier_confidence` of 0.6 or more are auto (252), and 7 of them have a `classifier_predicted` that differs from `team`.
- Other scripts: `python3 evaluate_batch.py` gives 136/139. `python3 confidence_thresholds.py` gives 129 auto-routed and 10 to review at 0.6. `python3 evaluate_month2.py` shows the Polaris tickets (40 tickets, mean confidence 0.49, 70% to assist). `python3 fairness_check.py` shows 4 of 16 simple versions in assist and 0 of 16 fluent versions. `python3 explain_model.py LAB2-007` shows the words behind one prediction.

Scripts that need Ollama:

- `classify_tickets.py` runs the keyword prompt (Run 2) through the language model. It reads the file named in line 96 (`history.csv`) and writes `predictions.csv`. Without an argument it classifies all 1,500 tickets in `history.csv`, which takes a long time. `python3 classify_tickets.py 20` does only the first 20. **It overwrites `predictions.csv`, which holds my saved run of all 1,500 tickets (1,403 correct, 93.5%), so copy that file first.** If you change line 96 to `tickets.csv` you get 137/139 on the 139 tickets, and the wrong ones are LAB2-020 and LAB2-094. The first prompt (Run 1) is in Appendix B of the report.
- `extract_info.py 25` extracts information from 25 tickets and writes `extracted.jsonl`.
- `temperature_test.py` sends one prompt three times at temperature 0 and three times at 1.5.
- `find_similar.py LAB2-104` finds similar tickets and the closest FAQ entry. A ticket id works with the saved embeddings. A free-text query, for example `python3 find_similar.py "my screen is broken"`, needs Ollama with `nomic-embed-text`.

## Files

Data:
- `history.csv`: 1,500 historical tickets. The classifier is trained on this file (80/20 split, `random_state=59`: 1,200 for training and 300 held out).
- `distinct_history.csv`: the 581 tickets left when repeated subject and body are removed (Appendix H).
- `heldout-tickets.csv`: the 300 held-out tickets with the saved predictions of the rules, the language model and the classifier. This is Table A.
- `tickets.csv` and `tickets_lab2.csv`: the same 139 tickets with the answer key. They are only used for evaluation, never for training.
- `month2_tickets.csv`: 250 tickets for the drift test (40 mention Polaris).
- `fairness_pairs.csv`: 16 problems, each written in fluent and in simple English.
- `novel_probe.csv`: 6 tickets with new words.
- `aurora_week_log.csv` and `timing_observations.csv`: the baseline week (443 tickets) and the 12 triage timings.
- `faq.csv`, `embeddings_tickets.jsonl`, `embeddings_faq.jsonl`: the FAQ and the saved embeddings used by `find_similar.py`.

Model and workflows:
- `model.joblib`: the trained classifier (TF-IDF and logistic regression).
- `aurora-intelligent.json`: the final workflow.
- `aurora-backbone.json`: the rule-based workflow.

Saved results:
- `decision_log.csv` and `review_queue.csv`: the final run (139 decisions, 7 assist tickets with drafts).
- `predictions.csv`: the language model on all 1,500 history tickets.
- `extracted.jsonl`: the extraction on 25 tickets.

Other scripts: `model_service.py` (the service n8n calls), `test_service.py`, `analyze_run.py`, `llm.py` (helper for the Ollama scripts, not run directly).

## Notes

I ran everything on macOS with Python 3.14.0 and scikit-learn 1.9.1. Use scikit-learn 1.9.1 to load `model.joblib`. `requirements.txt` lists the packages (scikit-learn, joblib, requests, pandas).

The classifier results and the lane counts should be exactly the same on your machine. The wording of the drafts and the language model results can differ a little between Ollama versions.

`review_queue.csv` is my saved final run. The wording of the drafts changes every time you run the workflow, so the draft counts in Section 3.3 refer to this saved file.

**Everything runs on your own computer. No ticket text is sent to an outside service.**
