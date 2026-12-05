// Where the syntax of the languages is documented: the pages of the
// documentation, and what to tell about the keyword under the cursor.
import { tokens } from "./highlight.js";

export const DOCS_URL = "https://neurolang.github.io/";

export const PAGES = [
  ["Datalog tutorial", "tutorial_datalog.html"],
  ["SQUALL tutorial (deprecated)", "tutorial_squall.html"],
  ["The query assistant", "query_assistant.html"],
  ["Concepts", "concepts.html"],
  ["All the documentation", ""],
];

const DATALOG = "tutorial_datalog.html";
// The keywords and operators of Datalog, with the section of the tutorial that
// explains them (a test checks the headings exist).
export const TOPICS = {
  PROB: ["PROB[query] = p is the probability of a query over a probabilistic choice", `${DATALOG}#prob-marginal-probability`],
  COUNT: ["PROB[COUNT(x) >= k | event] = p is the probability that the event holds for at least k values of x", `${DATALOG}#prob-count-probability-of-a-count`],
  EXPECT: ["EXPECT[f | event] = e is the expected value of f summed over the answers of a probabilistic event; EXPECT[COUNT(x) | event] = n the expected number of values of x", `${DATALOG}#expect-expected-values`],
  EXPECT_NORM: ["EXPECT_NORM[f | event] = e is that expected value divided by the sum of the probabilities of the answers", `${DATALOG}#expect-expected-values`],
  MARG: ["MARG[query] = p is the marginal probability of a conjunction", `${DATALOG}#marg-marginal-probability-of-a-conjunction`],
  SUCC: ["SUCC is the success probability of a query", `${DATALOG}#succ-success-probability`],
  REL_RISK: ["REL_RISK[a // b] = r is the relative risk P(a | b) / P(a | not b) of the event a given the event b", `${DATALOG}#rel-risk-relative-risk`],
  RESAMPLE: ["RESAMPLE[boot](p(x)) = b is the relation p of each bootstrap resample b of the probabilistic relations", `${DATALOG}#confidence-intervals-by-resampling`],
  AGGREGATE: ["AGGREGATE[group](body @ f(x)) = r summarises x with count, sum, mean, percentile…", `${DATALOG}#aggregation`],
  exists: ["exists(x; p(x)) is an existential predicate", `${DATALOG}#existential-predicates`],
  EXISTS: ["EXISTS is an existential predicate", `${DATALOG}#existential-predicates`],
  ans: ["ans(…) is the query: its rows are the result", `${DATALOG}#the-query-predicate-ans`],
  ":-": ["head :- body: the head holds when the body does", `${DATALOG}#rules-and-the-operator`],
  "~": ["~ is negation", `${DATALOG}#negation`],
  "//": ["a // b conditions the probability of a on b", `${DATALOG}#prob-marginal-probability`],
};
const SQUALL_TOPIC = ["A keyword of SQUALL, the controlled English", "tutorial_squall.html"];

// The [text, link] to show about the keyword or operator at *position* of *text*, if any.
export function topicAt(text, position, squall = false) {
  let offset = 0;
  for (const line of text.split("\n")) {
    if (position <= offset + line.length) {
      const column = position - offset;
      let start = 0;
      for (const [kind, fragment] of tokens(line, squall)) {
        const end = start + fragment.length;
        if (start <= column && column <= end && (kind === "keyword" || kind === "operator")) {
          const topic = squall ? SQUALL_TOPIC : TOPICS[fragment];
          if (topic) return { word: fragment, text: topic[0], url: DOCS_URL + topic[1] };
        }
        start = end;
      }
      return null;
    }
    offset += line.length + 1;
  }
  return null;
}

// The name of the predicate (a word applied: ``name(``) at *position* of *text*, or null.
export function predicateNameAt(text, position, squall = false) {
  if (squall) return null;
  let offset = 0;
  for (const line of text.split("\n")) {
    if (position <= offset + line.length) {
      const column = position - offset;
      let start = 0;
      for (const [kind, fragment] of tokens(line, squall)) {
        const end = start + fragment.length;
        if (start <= column && column <= end && kind === "predicate") return fragment;
        start = end;
      }
      return null;
    }
    offset += line.length + 1;
  }
  return null;
}

// What the rules of *text*, the code box, say of the predicate *name* that is not run yet: a predicate
// as the engine lists them, of the kind "in the box", or null if no rule of the box defines it.
export function boxPredicate(text, name) {
  const head = new RegExp(`^\\s*${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\(([^)]*)\\)\\s*(:-|←)`);
  const rules = text.split(/\n(?=\S)/).map((statement) => statement.trim()).filter((statement) => head.test(statement));
  if (!rules.length) return null;
  const [, columns] = head.exec(rules[0]);
  return {
    name, kind: "in the box", signature: `${name}(${columns.trim()})`, arguments: [], rules,
    description: "Defined by the rules of the code box, which have not been run yet.",
  };
}
