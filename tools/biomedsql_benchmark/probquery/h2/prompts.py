"""The prompts of the checker experiment. One language per request; the three guides have the same sections."""

TABLES = """\
Four tables are uncertain. Each of their rows is an independent random event that holds with the probability in its \
column prob; a row that is not in the table never holds.
- test_evidence(dataset, gene, disease, prob): the QTL dataset has evidence that the gene mediates the disease.
- dataset_reliable(dataset, prob): the QTL dataset is reliable. Every dataset has one row.
- indication_success(drug, mesh_heading, prob): the drug succeeds for the indication, a MeSH disease heading.
- snp_causal(snp, gene, disease, prob): the variant is a causal SNP of the gene for the disease.
Three tables are certain.
- drug_target(drug, gene): the drug targets the gene.
- drug_approved(drug): the drug is approved.
- dataset_organ(dataset, organ): the one organ of the dataset, such as 'brain', 'blood' or 'liver'.
The diseases are AD (Alzheimer's disease), PD (Parkinson's disease), PSP (progressive supranuclear palsy), ALS \
(amyotrophic lateral sclerosis), LBD (Lewy body dementia) and FTD (frontotemporal dementia). The columns before prob \
identify a row: no two rows of a table agree on all of them."""

MESH = {
    "table": "- mesh_parent(child, parent), certain: the MeSH heading child is directly under the heading parent. A "
             "heading can have several parents.",
    "ontology": "- rdfs:subClassOf(c, p) and rdfs:label(c, heading), certain: the MeSH hierarchy. The class c is "
                "directly under the class p, and a class can have several parents. A class is named by an IRI, "
                "<http://probquery.example/mesh/...> with the heading in it, spaces as %20, and rdfs:label gives its "
                "heading as written in indication_success.",
}

GUIDE = {
    "sql": """\
The program is one SQL query (DuckDB). Its answer is the last column of its one row.
Probabilities. The column prob is a number like any other: the query computes the answer from it by arithmetic. \
For independent events with probabilities p1, ..., pn, all of them hold with probability p1 * ... * pn, and at least \
one of them holds with probability 1 - (1 - p1) * ... * (1 - pn).
Aggregates. EXP(SUM(LN(x))) and PRODUCT(x) are the product of x over the rows of a group, so \
1 - EXP(SUM(LN(1 - prob))) is the probability that at least one of the rows of the group holds, when the rows are \
independent. An aggregate over no rows is NULL; COALESCE(x, 0) is 0 when x is NULL. SUM(x) FILTER (WHERE c) sums the \
rows where c is true.
Conditions. The probability of A given B is P(A and B) / P(B). The expected number of things that hold is the sum of \
their probabilities.
Joins and sets. A join pairs the rows that agree on its condition. DISTINCT and UNION merge equal rows. WITH names a \
subquery, and WITH RECURSIVE lets it read its own rows until no new row appears.
Example. The probability that gene G1 has evidence for AD in some liver dataset:
SELECT 1 - EXP(SUM(LN(1 - e.prob))) FROM test_evidence e JOIN dataset_organ o ON o.dataset = e.dataset
WHERE e.gene = 'G1' AND e.disease = 'AD' AND o.organ = 'liver'""",
    "provsql": """\
The program is one SQL query (PostgreSQL with the ProvSQL extension). Its answer is the last column of its one row.
Probabilities. Each row of an uncertain table carries a token, the event that the row holds. ProvSQL gives every row \
of a result the token of its own event, and provenance() is the token of the current row. probability_evaluate(t) is \
the exact probability of the event t.
Events. A join is the conjunction of the events of the rows that it pairs. DISTINCT, GROUP BY and UNION merge rows \
into one, whose event is the disjunction of theirs. EXCEPT is "the left row and not the right one", and NOT EXISTS is \
read in the same way. A row of a certain table is always true. Events that share rows are combined exactly.
Conditions. probability_evaluate(a | b) is the probability of a given b, where a and b are tokens; a token can be \
read from a subquery as a column. expected(COUNT(*)) is the expected number of rows of the subquery that hold.
Joins and sets. A join pairs the rows that agree on its condition, and SELECT DISTINCT 1 keeps one row, which holds \
if any of the rows holds. WITH names a subquery, and WITH RECURSIVE lets it read its own rows until no new row appears.
Example. The probability that gene G1 has evidence for AD in some liver dataset:
SELECT probability_evaluate(provenance()) FROM (SELECT DISTINCT 1 FROM test_evidence e
JOIN dataset_organ o ON o.dataset = e.dataset WHERE e.gene = 'G1' AND e.disease = 'AD' AND o.organ = 'liver') x""",
    "neurolang": """\
The program is a list of NeuroLang rules (a Datalog). Its answer is the value of the predicate ans.
Probabilities. Each table is a predicate with the columns above in their order; an uncertain table is written \
without its column prob, and its rows are random events. PROB[event] = p gives p the exact probability of the event.
Events. A rule head :- body holds if its body does. In a body a comma (or &) is "and", | is "or" and ~ is "not". \
exists(x; body) says that some x satisfies the body. A variable of a rule body that is not in its head, a variable \
inside PROB that is not outside of it, and each _ are also read as "some value". Several rules with one head are \
alternatives. Events that share rows are combined exactly.
Conditions. PROB[a // b] = p is the probability of a given b. PROB[COUNT(x) >= k // a] = p is the probability that at \
least k values of x satisfy a. EXPECT[COUNT(x) // a] = n is the expected number of values of x that satisfy a, and \
EXPECT[1 // a] = n is the expected number of values of all the variables of a.
Joins and sets. A variable that occurs twice has one value, which joins the predicates. Quoted words are constants, \
== and != compare, and a rule can read its own head, which is applied until nothing new appears.
Example. The probability that gene G1 has evidence for AD in some liver dataset:
ans(p) :- PROB[exists(d; test_evidence(d, 'G1', 'AD'), dataset_organ(d, 'liver'))] = p""",
}

TASK = """\
You check programs. Somebody asked a question about an uncertain database, and a program was written to answer it. \
Some programs compute what the question asks, and others contain an error. Decide which case this one is.

The program is right if its value is the quantity that the question asks for on every database with these tables, not \
only on the present one. It is wrong if the value can differ. Judge what is computed, not the style, the speed or the \
names. A program that gives no row or NULL where nothing can hold counts as giving 0, and no probability equals 1.

You cannot run the program, and you do not see its value. Read the question and the program, and compare them \
condition by condition.

Answer with a JSON object with three fields:
- error: if you find one, the difference between the program and the question, in one sentence that names the clause \
at fault; otherwise an empty string.
- p_wrong: the probability, from 0 to 100, that the program is wrong.
- verdict: "right" or "wrong"."""

SCHEMA = {
    "type": "object",
    "properties": {"error": {"type": "string"}, "p_wrong": {"type": "integer"},
                   "verdict": {"type": "string", "enum": ["right", "wrong"]}},
    "required": ["error", "p_wrong", "verdict"], "additionalProperties": False,
}


def messages(lang, question, program, mesh=False):
    """(system, user) of one reading. The system text is the same for every item of a language."""
    tables = TABLES + ("\n" + MESH["ontology" if lang == "neurolang" else "table"])
    system = "\n\n".join([TASK, "# Database\n" + tables, "# Language of the program\n" + GUIDE[lang]])
    return system, f"# Question\n{question}\n\n# Program\n{program}"


if __name__ == "__main__":
    for k, v in GUIDE.items():
        print(k, len(v.split()), len(v))
