# Corpus review (Amendment 18, H1-H20)

`python3 review/app.py [port]` serves http://127.0.0.1:8765. It reads `questions_hard.json`, `gold_hard.json` and
`results/amend18_capability.txt` (never writes them) and writes only `review/feedback_a18.json`:

    {"H1-0": {"verdict": "pertinent" | "not_pertinent" | null, "comment": "...", "updated": "<UTC>"}, ...}

`review/provenance.json` labels each template `human` or `AI`; the page groups by that label (edit the file to relabel).
