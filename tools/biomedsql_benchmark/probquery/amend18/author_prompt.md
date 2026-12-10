# Brief for the blind author (Amendment 18, Part A1)

You write candidate question templates for a benchmark of probabilistic
queries over a small uncertain database. You work blind: you see only what is
in the folder `/private/tmp/a18_author/`, and nothing else on this machine.

## What you may open (and nothing else)

Everything in `/private/tmp/a18_author/`:

* `schema.txt` - the twelve tables of the database and their columns;
* `schema_mesh_E.txt` - the same, with the MeSH hierarchy table `mesh_parent`;
* `mesh_description.txt` - how the MeSH tables were built;
* `style_examples.txt` - five existing question texts, as a style example;
* `gold.py` - the database class `DB`, the event algebra (`row`, `any_`,
  `all_`, `not_`, `at_least_two`, `Unit`, `exact`, `monte_carlo`) and its
  docstring (the templates of the existing set were cut out);
* `hard_algebra.py` - the extra primitive `at_least(k, *events)`, an exact BDD
  computation `exact_bdd(unit, prob)`, an enumeration `exact_enum(unit, prob)`
  and a Monte Carlo `monte_carlo(unit, prob, rng, n)`;
* `data/` - the tables as parquet files (read them with pandas).

## What you must not open

Do not read, list, search or run anything outside `/private/tmp/a18_author/`.
In particular none of: `datalog_agent.py`, `provsql_agent.py`,
`sql_agent.py`, `arms.py`; anything under a `results/` or `results/prompts/`
folder; any NeuroLang documentation or the `doc/` folder; `PROTOCOL.md`; any
`questions*.json`, `gold*.json`, `questions.py`, `gold_mesh.py`. Do not search
the file system for them (no `find /`, no `grep -r` outside the folder). Make
no network call and no call to any language model. In your final report, list
every file you opened or listed, with the command that did it. That list is
checked against this restriction.

## The task

Write about 20 candidate templates, `H1` to `H20`. Each is a question that has
one numeric answer (a probability, or an expected number), in the style of
`style_examples.txt`, over the uncertain tables
(`test_evidence`, `dataset_reliable`, `indication_success`, `snp_causal`: each
row an independent event that holds with probability `prob`; the other tables
are certain).

Every candidate uses at least one of the seven levers below, and each lever
gets at least 3 candidates:

1. **Shared lineage.** Sub-events share rows, so multiplying probabilities is
   wrong. Example: every target of drug X has evidence for AD in a reliable
   dataset; several targets share `dataset_reliable` rows.
2. **Large lineage.** 25 to 80 uncertain rows.
3. **Recursion.** The question reaches MeSH descendants through the
   `mesh_parent` table only (the table that lists each heading's parents),
   never through a closure table.
4. **Negation and quantifier alternation.** Example: evidence in no blood
   dataset, and in at least two brain datasets.
5. **Conditionals whose events overlap.** P(A | B) where A and B share rows.
6. **Comparison.** Example: the probability that drug X succeeds for more
   indications under heading H than drug Y.
7. **Paraphrase.** No table names and no template phrasing in the question.
   Independence is stated once, in the schema given to the agent that answers,
   not in the question: so do not add an independence sentence to a question.

Each question must be answerable as one number and unambiguous to a careful
reader who sees only the schema and your question. Say in the question what a
careful reader needs (for example whether "more" means strictly more, whether
a heading includes itself); do not rely on a convention that is not in the
schema. Paraphrase concepts; never use a table or column name (`test_evidence`,
`indication_success`, `mesh_parent`, ...) in a question. The question may name
diseases by their full name and a MeSH heading in quotes.

## What to write (in `/private/tmp/a18_author/`)

1. `questions_hard.py`:
   * `TEXT`: a dict from `"H1"`..`"H20"` to the question, a format string with
     named placeholders;
   * `LEVER`: a dict from template to `(levers, sentence)`: the lever numbers
     it uses and one sentence naming how it uses them;
   * `candidates(db, template)`: all instances of the template, as a sorted
     list of parameter dicts (the names are the placeholders of `TEXT`);
   * `text(template, params)`: the question for an instance (no sentence
     about independence).
2. `gold_hard.py`:
   * `HardDB(DB)`: `DB` of `gold.py` plus what the MeSH templates need, read
     from `data/mesh_parent.parquet` (and, if you want it, the closure
     `data/mesh_ancestor.parquet`, which your gold may use);
   * `TEMPLATES`: a dict from template to `f(db, **params)` returning a list
     of `Unit`s, as in `gold.py`: the answer is the sum of `P(unit)` over the
     list (a list of one unit for a probability; one unit per drug/gene for an
     expected number). Build events with `row`, `any_`, `all_`, `not_`,
     `at_least_two` and `at_least`.
3. `author_report.md`: the template list (lever, one sentence, two example
   questions), how many acceptable instances each template has (see below),
   and the list of files you opened.

Acceptable instance: the whole lineage has 2 to 80 uncertain rows and
the answer lies in [0.02, 0.98] (use `exact_bdd`). Make sure every template
has at least 15 acceptable instances in `candidates`; a template with fewer
should be redesigned. The lineage of a unit is `hard_algebra.lineage_of`.

Check your own gold: for every template and for 20 instances each, compare
`exact_bdd` and `exact_enum` where the lineage is at most 20 rows (they must
agree to 1e-9). The gold must follow the question exactly as worded.

Run Python as:

    cd /private/tmp/a18_author && PYTHONPATH=. /usr/local/bin/uv run --no-project \
        --with dd --with numpy --with pandas --with pyarrow --with networkx python <script>

Spread the templates over the diseases (AD, PD, ALS, FTD, LBD, PSP), drugs and
headings; do not reuse one gene or drug for all instances. Keep the module
code short and readable.
