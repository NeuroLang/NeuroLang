import functools
import json
import os
import re
from typing import Tuple

from lark import Lark, Transformer
from operator import add, eq, ge, gt, le, lt, mul, ne, pow, sub, truediv

from nl_core.datalog import Conjunction, Fact, Implication, Negation, Union
from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.expressions import AggregationApplication
from nl_expr.expressions import (
    Command,
    Constant,
    Expression,
    FunctionApplication,
    Lambda,
    Query,
    Statement,
    Symbol,
)
from nl_expr.config import config
from nl_expr.exceptions import NeuroLangFrontendException, ParserError
from nl_expr.expression_pattern_matching import add_match
from nl_expr.expression_walker import PatternWalker
from nl_expr.logic import TRUE, Disjunction, ExistentialPredicate
from nl_expr.logic.expression_processing import (
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_core.probabilistic.expressions import (
    PROB,
    Condition,
    Expectation,
    contains_expectation,
    expectation,
    ProbabilisticChoice,
    ProbabilisticFact,
    EventStatistic,
    Probability,
    ProbabilityNode,
    ProbabilityOfCount,
    RelativeRisk,
)
from nl_core.probabilistic.shattering import SWAPPED
from ...utils.interactive_parsing import LarkCompleter
from ..resampling import RESAMPLE_MARKER
from .keywords import AGGREGATION_FUNCS, COUNT
from .sugar import TranslateProbability
from .sugar.tuples import tuple_term
from .lark_errors import lark_errors_as_neurolang


ANS = "ans"


def query_symbol(name=None):
    """
    Return the head symbol of a query: ``ans``, or ``ans[name]`` of the
    query ``ans[name](...) :- ...`` that is named, which a program holds
    several of.
    """
    return Symbol(ANS if name is None else f"{ANS}[{name}]")


def is_query_head(head):
    """Return whether *head* is the head of a query, named or not."""
    functor = getattr(head, "functor", None)
    return isinstance(functor, Symbol) and (
        functor.name == ANS or (
            functor.name.startswith(f"{ANS}[") and functor.name.endswith("]")
        )
    )


def query_name(head):
    """
    Return the name of the query of *head*, that of ``ans[name](...)``;
    ``ans`` for a query that is not named.
    """
    name = head.functor.name
    return name[len(ANS) + 1:-1] if name != ANS else ANS


GRAMMAR = u"""
start: expressions
expressions : (expression)+

?expression : rule
            | constraint
            | fact
            | probabilistic_rule
            | probabilistic_fact
            | probabilistic_choice_rule
            | probabilistic_choice_fact
            | prob_head_rule
            | marg_head_rule
            | succ_head_rule
            | statement
            | statement_function
            | command

agg_assign : "AGGREGATE" "[" agg_group_vars "]" "(" conjunction "@" agg_fn_call ")" "=" argument -> agg_assign_vars
           | "AGGREGATE" "[" "(" ")" "]" "(" conjunction "@" agg_fn_call ")" "=" argument -> agg_assign_empty
           | "AGGREGATE" "[" "]" "(" conjunction "@" agg_fn_call ")" "=" argument -> agg_assign_empty

agg_group_vars : cmd_identifier ("," cmd_identifier)*

agg_fn_call : cmd_identifier "(" argument ")"

probabilistic_rule : head_predicate PROBA_OP arithmetic_operation IMPLICATION (condition | body)

rule : (head | query) IMPLICATION (condition | body | agg_assign)
IMPLICATION : ":-" | "\N{LEFTWARDS ARROW}"

// PROB[pred] :- body  —  declare a probabilistic rule
prob_head_rule : "PROB" "[" (predicate | bare_disjunction) "]" IMPLICATION (condition | body)
               | "PROB" "[" (predicate | bare_disjunction) PROB_SEP bracketed_conjunction "]" IMPLICATION (condition | body)

query : "ans" "(" [ arguments ] ")"
      | "ans" "[" cmd_identifier "]" "(" [ arguments ] ")" -> named_query

condition : composite_predicate PROB_SEP composite_predicate
?composite_predicate : predicate

constraint : body RIGHT_IMPLICATION head
RIGHT_IMPLICATION : "-:" | "\N{RIGHTWARDS ARROW}"

existential_predicate : exists "(" existential_body ")"
?existential_body : arguments (";" | SUCH_THAT_WORD) body_literal ("," body_literal)*
SUCH_THAT_WORD : "st"

?head : head_predicate
      | identifier -> head_predicate
head_predicate : (identifier | iri_identifier) "(" [ arguments ] ")"

// "|" (or "\N{LOGICAL OR}") is a disjunction; "," binds tighter than it.
?body : disjunction
?disjunction : conjunction (OR_SYMBOL conjunction)*
OR_SYMBOL : "|" | "\N{LOGICAL OR}"
// A comparison is a formula of its own: a(x), x > 1
conjunction : body_literal (("," | "&" | AND_SYMBOL) body_literal)*
?body_literal : predicate | comparison
AND_SYMBOL : "\N{LOGICAL AND}"

negated_predicate : ("~" | NEG_UNICODE ) predicate
NEG_UNICODE : "\u00AC"
// After "((f(x)" a "," or ")" cannot tell a parenthesised body formula
// from a parenthesised argument or tuple of a comparison (an LALR
// reduce/reduce collision): the priority reads it as a body formula, so
// write "(f(x) < 3)" rather than "((f(x)) < 3)".
predicate.2 : id_application
          | int_ext_identifier -> id_application
          | iri_identifier "(" [ arguments ] ")" -> id_application
          | negated_predicate
          | existential_predicate
          | "(" disjunction ")"
          | logical_constant
          | prob_body_predicate
          | expect_body_predicate
          | expect_norm_body_predicate
          | rel_risk_body_predicate
          | resample_body_predicate
          | marg_body_predicate
          | succ_body_predicate

// PROB[pred] = var  or  PROB[pred // cond] = var  —  probability query inside a rule body
// PROB[COUNT(x) >= k // event] = var  —  the probability that the event holds for at
// least k values of x (any comparison); "// COUNT(x) >= j // event" may follow, what is
// known of the same count
// "//" is the one separator of the probabilistic predicates, "|" being a
// disjunction.
prob_body_predicate : "PROB" "[" bracketed_conjunction "]" "=" argument
                    | "PROB" "[" bracketed_conjunction PROB_SEP bracketed_conjunction "]" "=" argument
                    | "PROB" "[" bracketed_conjunction PROB_SEP counted_event "]" "=" argument -> count_after_event
                    | "PROB" "[" counted_event [PROB_SEP (bracketed_conjunction | counted_event)] "]" "=" argument -> count_body_predicate
counted_event : count_function COMPARISON_OPERATOR argument PROB_SEP bracketed_conjunction
              | argument COMPARISON_OPERATOR count_function PROB_SEP bracketed_conjunction -> swapped_counted_event

// EXPECT[f // event] = e  —  the expected value of f summed over the answers
// of the event, EXPECT[f // event // knowing] = e conditioned as PROB is;
// EXPECT_NORM divides by the sum of their probabilities.
expect_body_predicate : "EXPECT" "[" expect_function PROB_SEP bracketed_conjunction [PROB_SEP bracketed_conjunction] "]" "=" argument
expect_norm_body_predicate : "EXPECT_NORM" "[" expect_function PROB_SEP bracketed_conjunction [PROB_SEP bracketed_conjunction] "]" "=" argument

// COUNT(x), the number of distinct values of x: the constant COUNT applied
?expect_function : argument | count_function
count_function : "COUNT" "(" arguments ")"

// REL_RISK[a // b] = r  —  the relative risk P(a | b) / P(a | not b), from
// the probabilities of a, b and of a and b together, per group
rel_risk_body_predicate : "REL_RISK" "[" bracketed_conjunction PROB_SEP bracketed_conjunction "]" "=" argument
                        | "REL_RISK" "[" bare_disjunction "]" "=" argument

// Inside PROB[...] and MARG[...], a formula may be in parentheses, as in
// a rule's condition: PROB[(a(x), (x < y)) // (b(x), c(x))] = p. A
// disjunction must be, PROB[(a(x) | b(x))] = p: "|" also reads as "given"
?bracketed_conjunction : conjunction | bare_disjunction
bare_disjunction : conjunction (OR_SYMBOL conjunction)+

// RESAMPLE[boot](pred(x)) = b  —  pred(x) on each replicate b of the resampling boot
// RESAMPLE[boot, 20](pred(x)) = b  —  on the replicates of a subsample of 20 outcomes
resample_body_predicate : "RESAMPLE" "[" cmd_identifier ("," integer)? "]" "(" id_application ")" "=" argument

// MARG[pred] = var  —  marginal probability query inside a rule body
// MARG[pred1, pred2] = var  —  conjunction inside MARG (same semantics as PROB)
marg_body_predicate : "MARG" "[" bracketed_conjunction "]" "=" argument
                    | "MARG" "[" bracketed_conjunction PROB_SEP bracketed_conjunction "]" "=" argument

// SUCC[...] = var  —  success probability query (skipped in execution)
succ_body_predicate : "SUCC" "[" SUCC_INNER "]" "=" argument
SUCC_INNER : /[a-zA-Z_*+.,()&@\\/ \t-]+/

// Separator of the conditional form, in a rule body and inside PROB/MARG
PROB_SEP : "//"

// MARG head rule  —  declare a marginal probability rule
marg_head_rule : "MARG" "[" bracketed_conjunction "]" IMPLICATION (condition | body)
               | "MARG" "[" bracketed_conjunction PROB_SEP bracketed_conjunction "]" IMPLICATION (condition | body)

// SUCC head rule  —  success probability rule (skipped in execution)
succ_head_rule : "SUCC" "[" SUCC_INNER "]" IMPLICATION (condition | body)

id_application : int_ext_identifier "(" [ arguments ] ")"

comparison : argument COMPARISON_OPERATOR argument
COMPARISON_OPERATOR : "==" | "<" | "<=" | ">=" | ">" | "!="

statement : identifier STATEMENT_OP arithmetic_operation
statement_function : identifier "(" [ arguments ] ")" STATEMENT_OP argument
STATEMENT_OP : ":="

probabilistic_fact : ( arithmetic_operation | int_ext_identifier ) PROBA_OP constant_predicate
PROBA_OP : "::"

probabilistic_choice_fact : ( arithmetic_operation | int_ext_identifier ) CHOICE_OP constant_predicate
probabilistic_choice_rule : head_predicate CHOICE_OP arithmetic_operation IMPLICATION (condition | body)
CHOICE_OP : "^" | ":~:"

command : "." cmd_identifier "(" [ cmd_args ] ")"
cmd_args : cmd_arg ("," cmd_arg)*
?cmd_arg : pos_item
         | keyword_item

keyword_item : identifier "=" pos_item
pos_item : arithmetic_operation

?function_application : "(" lambda_expression ")" "(" [ arguments ] ")" -> lambda_application
                     | id_application

signed_int_ext_identifier : int_ext_identifier     -> signed_int_ext_identifier
                          | "-" int_ext_identifier -> minus_signed_id
?int_ext_identifier : identifier
                    | ext_identifier
                    | lambda_expression

lambda_expression : "lambda" arguments ":" argument

arguments : argument ("," argument)*
argument : arithmetic_operation | DOTS
DOTS : "..."

arithmetic_operation : term                          -> sing_op
                     | arithmetic_operation "+" term -> plus_op
                     | arithmetic_operation "-" term -> minus_op
                     // "x - y > 1" in a body: after "x" a formula may end
                     | (id_application | int_ext_identifier) "-" term -> minus_op
term : factor          -> sing_term
     | term "*" factor -> mul_term
     | term "/" factor -> div_term
factor : exponent             -> sing_factor
       | factor POW exponent -> pow_factor
POW : "**"
?exponent : literal | function_application | signed_int_ext_identifier | "(" argument ")"

fact : head_predicate
constant_predicate : identifier "(" (literal | ext_identifier) ("," (literal | ext_identifier))* ")"
                   | identifier "(" ")"
                   | identifier

?literal : number | text | iri | tuple_literal | logical_constant

// After "((y" the parser reads a parenthesised formula and cannot turn back at
// a "==" following the ")": `_mark_left_tuples` writes TUPLE_LPAR for the "("
// of a tuple on the left of "==" or "!=".
tuple_literal : ("(" | TUPLE_LPAR) argument ("," argument)+ ")"
TUPLE_LPAR : "\u2985"

ext_identifier : "@" identifier
identifier : cmd_identifier | identifier_regexp
identifier_regexp : IDENTIFIER_REGEXP
IDENTIFIER_REGEXP : "`" /[0-9a-zA-Z\\/#%._:-]+/ "`"
cmd_identifier : CMD_IDENTIFIER
CMD_IDENTIFIER : /\\b(?!\\bexists\\b)(?!\\b\\u2203\\b)(?!\\bEXISTS\\b)(?!\\bst\\b)(?!\\bans\\b)(?!\\bnot\\s+[a-zA-Z_])(?!\\bAGGREGATE\\b)(?!\\bTrue\\b)(?!\\bFalse\\b)[a-zA-Z_][a-zA-Z0-9_]*(?:\\:[a-zA-Z_][a-zA-Z0-9_-]*(?=\\s*\\())?\\b/

exists : EXISTS_WORD | EXISTS_SYMBOL
EXISTS_WORD : "exists" | "EXISTS"
EXISTS_SYMBOL : "\u2203"

text : TEXT
TEXT : DOUBLE_QUOTE /[^"\\n]*/ DOUBLE_QUOTE
     | SINGLE_QUOTE /[^'\\n]*/ SINGLE_QUOTE

// An IRI, as in SPARQL and Turtle: <http://example.org/a>; as the functor
// of an atom, the predicate named by the IRI.
iri : IRI
iri_identifier : IRI
IRI : /<[a-zA-Z][a-zA-Z0-9+.-]*:[^<>"{}|^`\\\\\\s]*>/
DOUBLE_QUOTE : "\\""
SINGLE_QUOTE : "'"

?number : integer | float
?integer : INT     -> pos_int
         | "-" INT -> neg_int
?float : FLOAT     -> pos_float
       | "-" FLOAT -> neg_float

logical_constant : FALSE | TRUE
TRUE             : "True" | "\u22A4"
FALSE            : "False" | "\u22A5"

WHITESPACE : /[\t ]+/
//NEWLINE : /[(\\u000C)? (\\r)? \\n]+/

%import common.INT
%import common.FLOAT
%import common.NEWLINE

%ignore WHITESPACE
%ignore NEWLINE
"""


OPERATOR = {
    "+": add,
    "-": sub,
    "==": eq,
    ">=": ge,
    ">": gt,
    "<=": le,
    "<": lt,
    "*": mul,
    "!=": ne,
    "**": pow,
    "/": truediv,
}


def _grammar_cache_file():
    """
    The file holding the compiled tables of the grammar, or None when
    the cache is off or its directory is not private to the user.

    Lark unpickles the file, so it must not be a file others could have
    written: the directory is created with mode 0700 and must belong to
    the user and be writable by nobody else.
    """
    if not config.get_parser_grammar_cache():
        return None
    directory = config.get_parser_grammar_cache_dir() or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        "neurolang"
    )
    try:
        os.makedirs(directory, mode=0o700, exist_ok=True)
        status = os.stat(directory)
    except OSError:
        return None
    if status.st_uid != os.getuid() or status.st_mode & 0o022:
        return None
    return os.path.join(directory, "datalog_grammar.lark")


@functools.lru_cache(maxsize=None)
def compiled_grammar():
    """
    Compile the Datalog grammar on first use (it takes ~0.3 s), or load
    its tables from the cache file of :func:`_grammar_cache_file`.

    The nodes of its trees have their lines, which attach a ``%%``
    documentation block to the statement it precedes.
    """
    options = dict(parser='lalr', propagate_positions=True)
    cache = _grammar_cache_file()
    if cache is None or os.path.exists(cache):
        return Lark(GRAMMAR, cache=cache or False, **options)
    # Lark writes the file as it compiles: write it aside and move it in
    # place, so that a process loading it never reads half of it.
    aside = f"{cache}.{os.getpid()}"
    try:
        return Lark(GRAMMAR, cache=aside, **options)
    finally:
        if os.path.exists(aside):
            os.replace(aside, cache)


def __getattr__(name):
    # Lazily expose the compiled grammar as the ``COMPILED_GRAMMAR``
    # module attribute, kept for backwards compatibility.
    if name == "COMPILED_GRAMMAR":
        return compiled_grammar()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ExternalSymbol(Symbol):
    def __repr__(self):
        return "@S{{{}: {}}}".format(self.name, self.__type_repr__)


class DatalogTransformer(Transformer):

    def __init__(self, locals=None, globals=None):
        super().__init__()

        if locals is None:
            locals = {}
        if globals is None:
            globals = {}

        self.locals = locals
        self.globals = globals
        # the variables written "_", each a fresh symbol
        self.anonymous = set()

    def _hide_anonymous(self, formula):
        """``∃`` the anonymous variables of a formula: in a negation or a
        disjunct, ``_`` is quantified there, ``~p(x, _)`` is ``~∃y p(x, y)``.
        """
        for v in extract_logic_free_variables(formula):
            if v in self.anonymous:
                formula = ExistentialPredicate(v, formula)
        return formula

    def start(self, ast):
        return ast[0]

    def expressions(self, ast):
        if isinstance(ast[0], Expression):
            all_formulas = []
            for item in ast:
                if isinstance(item, Union):
                    all_formulas.extend(item.formulas)
                elif isinstance(item, Expression):
                    all_formulas.append(item)
            return Union(tuple(all_formulas))
        else:
            ast = ast[0]
        return Union(ast)

    def probabilistic_rule(self, ast):
        head = ast[0]
        probability = ast[2]
        body = ast[4]
        return Implication(
            ProbabilisticFact(probability, head),
            body,
        )

    def prob_head_rule(self, ast):
        # PROB[pred] :- body              → [pred, IMPLICATION_token, body]
        # PROB[pred // cond] :- body      → [pred, SEP_token, cond, IMPLICATION_token, body]
        if len(ast) >= 4:
            # Conditional form: PROB[pred // cond] :- body
            pred = ast[0]
            cond_body = ast[2]
            body = ast[4] if len(ast) > 4 else ast[3]
            prob_vars = tuple(
                v for v in extract_logic_free_variables(pred)
            )
            prob_head = self._add_prob_arg_to_predicate(pred, prob_vars)
            return Implication(prob_head, Condition(pred, cond_body))
        else:
            # Simple form: PROB[pred] :- body
            pred = ast[0]
            body = ast[2]
            prob_vars = tuple(
                v for v in extract_logic_free_variables(pred)
            )
            prob_head = self._add_prob_arg_to_predicate(pred, prob_vars)
            return Implication(prob_head, body)

    @staticmethod
    def _add_prob_arg_to_predicate(pred, prob_vars):
        """Add PROB(prob_vars) as an extra argument to a predicate."""
        if isinstance(pred, FunctionApplication) and hasattr(pred, 'args'):
            return pred.functor(*pred.args, FunctionApplication(PROB, prob_vars))
        return pred

    def marg_head_rule(self, ast):
        # MARG[pred] :- body         → [conjunction, IMPLICATION_token, body]
        # MARG[pred // cond] :- body → [conjunction, SEP_token, cond, IMPLICATION_token, body]
        if len(ast) >= 4:
            conjunction = ast[0]
            cond_body = ast[2]
            body = ast[4] if len(ast) > 4 else ast[3]
            prob_vars = tuple(
                v for v in extract_logic_free_variables(conjunction)
            )
            prob_head = self._add_prob_arg_to_conjunction(
                conjunction, prob_vars, unwrap=True
            )
            return Implication(prob_head, Condition(conjunction, cond_body))
        else:
            conjunction = ast[0]
            body = ast[2]
            prob_vars = tuple(
                v for v in extract_logic_free_variables(conjunction)
            )
            prob_head = self._add_prob_arg_to_conjunction(
                conjunction, prob_vars, unwrap=False
            )
            return Implication(prob_head, body)

    @staticmethod
    def _add_prob_arg_to_conjunction(conjunction, prob_vars, unwrap=True):
        """Add PROB(prob_vars) as an extra argument to each atom in a conjunction.

        When *unwrap* is True and the conjunction has a single atom, return
        the augmented atom directly (not wrapped in Conjunction). Otherwise
        return Conjunction with PROB appended to each atom.
        """
        prob_arg = FunctionApplication(PROB, prob_vars)
        if isinstance(conjunction, Conjunction):
            augmented = tuple(
                a.functor(*a.args, prob_arg)
                if isinstance(a, FunctionApplication) and hasattr(a, 'args')
                else a
                for a in conjunction.formulas
            )
            if unwrap and len(augmented) == 1:
                return augmented[0]
            return Conjunction(augmented)
        elif isinstance(conjunction, FunctionApplication) and hasattr(conjunction, 'args'):
            return conjunction.functor(*conjunction.args, prob_arg)
        return conjunction

    def succ_head_rule(self, ast):
        # SUCC[...] :- body → skipped (no-op)
        return Constant(True)

    def agg_assign_vars(self, ast):
        # "AGGREGATE" "[" agg_group_vars "]" "(" conjunction "@" agg_fn_call ")" "=" argument
        # Children: [group_vars, conjunction, agg_fn_call, argument]
        group_vars, conjunction, agg_fn_call, result_var = ast
        return (group_vars, conjunction, agg_fn_call, result_var)

    def agg_assign_empty(self, ast):
        # "AGGREGATE" "[" ("(" ")")? "]" "(" conjunction "@" agg_fn_call ")" "=" argument
        # Children: [conjunction, agg_fn_call, argument] (no group_vars)
        conjunction, agg_fn_call, result_var = ast
        return ((), conjunction, agg_fn_call, result_var)

    def agg_group_vars(self, ast):
        # CMD_IDENTIFIER ("," CMD_IDENTIFIER)*
        # Children are the Symbol tokens from each CMD_IDENTIFIER
        # Return them as a tuple
        return tuple(ast)

    def agg_fn_call(self, ast):
        # CMD_IDENTIFIER "(" argument ")"
        # Children: [cmd_identifier_symbol, argument_expression]
        fn_sym = ast[0]     # Symbol, e.g. Symbol("count")
        arg_expr = ast[1]   # argument expression, e.g. Symbol("s")
        return fn_sym(arg_expr)

    def rule(self, ast):
        head = ast[0]
        body_or_cond = ast[2]

        if isinstance(body_or_cond, tuple):
            group_vars, conjunction, agg_fn_call, result_var = body_or_cond
            result = self._build_aggregate_rule(
                head, group_vars, conjunction, agg_fn_call, result_var
            )
            return self._ans_main_rule_as_query(head, result)

        if isinstance(body_or_cond, Conjunction) and any(
            isinstance(f, EventStatistic) for f in body_or_cond.formulas
        ):
            return self._ans_main_rule_as_query(
                head, Implication(head, body_or_cond)
            )

        if is_query_head(head):
            return Query(ast[0], body_or_cond)
        else:
            return Implication(ast[0], body_or_cond)

    @staticmethod
    def _ans_main_rule_as_query(head, result):
        """
        PROB and AGGREGATE body desugaring produce an Implication for the
        main formula, alone or last in a Union. Wrap it as Query when the
        head is ans so that execute_datalog_program can dispatch it as a
        query. A query head cannot hold an aggregation, nor can a query
        body an EXPECT, which only rules rewrite, so a main formula
        ``ans(t, count(s)) :- body`` becomes ``fresh(t, count(s)) :- body``
        queried as ``ans(t, n) :- fresh(t, n)``. The ``PROB`` of a query
        body are translated here, by `TranslateProbability`.
        """
        if not is_query_head(head):
            return result
        if isinstance(result, Implication):
            result = Union((result,))
        formulas = list(result.formulas)
        main = formulas[-1]
        if not isinstance(main, Implication):
            return result
        if any(
            isinstance(f, ProbabilityNode)
            for f in getattr(main.antecedent, "formulas", ())
        ):
            formulas[-1:] = TranslateProbability().walk(main)
            main = formulas[-1]
        aggregation = any(
            isinstance(arg, AggregationApplication)
            for arg in main.consequent.args
        )
        if aggregation or any(
            isinstance(f, Expectation)
            for f in getattr(main.antecedent, "formulas", ())
        ):
            answer = head.functor(*(
                Symbol.fresh()
                if isinstance(arg, AggregationApplication) else arg
                for arg in head.args
            ))
            fresh_pred_sym = Symbol.fresh()
            formulas[-1] = Implication(
                fresh_pred_sym(*main.consequent.args), main.antecedent
            )
            formulas.append(
                Query(answer, Conjunction((fresh_pred_sym(*answer.args),)))
            )
        else:
            formulas[-1] = Query(main.consequent, main.antecedent)
        return Union(tuple(formulas))

    def _build_aggregate_rule(self, head, group_vars, conjunction, agg_fn_call, result_var):
        fresh_pred_sym = Symbol.fresh()

        fresh_rules = []
        if isinstance(conjunction, Conjunction):
            regular = conjunction.formulas
            if any(isinstance(f, Expectation) for f in regular):
                raise NeuroLangFrontendException(
                    "EXPECT cannot be inside an AGGREGATE: compute it in a "
                    "rule of its own, m(g, e) :- EXPECT[x // a(g, x)] = e, "
                    "and aggregate that rule: "
                    "AGGREGATE[g](m(g, e) @ sum(e)) = n."
                )
            if any(
                isinstance(f, (ProbabilityOfCount, RelativeRisk))
                for f in regular
            ):
                raise NeuroLangFrontendException(
                    "PROB[COUNT(...)] and REL_RISK[...] cannot be inside an "
                    "AGGREGATE: aggregate the values of a rule that holds it"
                )

        head_args = list(head.args) if hasattr(head, 'args') and head.args else []

        if group_vars:
            aggregation = AggregationApplication(agg_fn_call.functor, agg_fn_call.args)
            new_args = []
            for arg in head_args:
                if (isinstance(arg, Symbol)
                        and result_var is not None
                        and isinstance(result_var, Symbol)
                        and arg.name == result_var.name):
                    new_args.append(aggregation)
                else:
                    new_args.append(arg)
            new_head = head.functor(*new_args)
            return Implication(new_head, conjunction)
        else:
            fresh_head = fresh_pred_sym(agg_fn_call)
            fresh_rules.append(Implication(fresh_head, conjunction))

            main_args = []
            for arg in head_args:
                if (isinstance(arg, Symbol)
                        and result_var is not None
                        and isinstance(result_var, Symbol)
                        and arg.name == result_var.name):
                    continue
                main_args.append(arg)

            fresh_query_atom = fresh_pred_sym(result_var)
            main_body = Conjunction((fresh_query_atom,))
            main_head = head.functor(*main_args, result_var)
            main_rule = Implication(main_head, main_body)

            return Union(tuple(fresh_rules + [main_rule]))

    @staticmethod
    def _refuse_expectation_in_prob(*events):
        if any(e is not None and contains_expectation(e) for e in events):
            raise NeuroLangFrontendException(
                "EXPECT cannot be inside PROB or MARG, which take a "
                "probabilistic event: compute the expectation in a rule of "
                "its own, m(e) :- EXPECT[x // a(x)] = e, and use m in the "
                "rule."
            )

    @staticmethod
    def _refuse_aggregate_count_in_prob(*events):
        if any(
            isinstance(arg, FunctionApplication)
            and arg.functor == Symbol("count")
            for event in events if event is not None
            for atom in extract_logic_atoms(event)
            for arg in atom.args
        ):
            raise NeuroLangFrontendException(
                "count is the aggregate of a rule head: for the number of "
                "values of x for which an event holds, write COUNT(x), as "
                "in PROB[COUNT(x) >= 2 // a(x)] = p"
            )

    def bare_disjunction(self, ast):
        raise ParserError(
            "a disjunction inside PROB, MARG, EXPECT, EXPECT_NORM or REL_RISK "
            "goes in parentheses in a rule body, as in "
            "PROB[(a(x) | b(x))] = p, and is not supported in a rule head; a "
            "condition is written with //, as in PROB[a(x) // b(x)] = p",
            line=ast[1].line, column=ast[1].column,
        )

    def prob_body_predicate(self, ast):
        # PROB[pred] = var              → ast = [predicate, argument] (2 elements)
        # PROB[pred // body] = var      → ast = [predicate, SEP_token, body, argument] (4)
        if len(ast) == 4:
            pred = ast[0]
            cond_body = ast[2]   # ast[1] is the separator token
            result_var = ast[3]
        else:
            pred = ast[0]
            cond_body = None
            result_var = ast[1]
        self._refuse_expectation_in_prob(pred, cond_body)
        self._refuse_aggregate_count_in_prob(pred, cond_body)
        return Probability(
            pred, TRUE if cond_body is None else cond_body, result_var
        )

    def count_after_event(self, ast):
        raise NeuroLangFrontendException(
            "a count after // needs a count of the same event before it, as "
            "in PROB[COUNT(x) >= 2 // a(x) // COUNT(x) >= 1 // a(x)] = p; that "
            "a(x) holds for some x is known with exists, as in "
            "PROB[b(y) // exists(x; a(x))] = p"
        )

    def count_function(self, ast):
        # COUNT(x) → [[x]]
        if len(ast[0]) != 1:
            raise NeuroLangFrontendException(
                "COUNT(x) counts the values of a single variable, "
                f"not of {len(ast[0])}"
            )
        return COUNT(*ast[0])

    def counted_event(self, ast):
        # COUNT(x) θ k // event → [COUNT(x), θ, k, SEP, event]
        count, comparison, k, _, event = ast
        return Condition(Constant(OPERATOR[comparison.value])(count, k), event)

    def swapped_counted_event(self, ast):
        # k θ COUNT(x) // event → [k, θ, COUNT(x), SEP, event]
        k, comparison, count, _, event = ast
        comparison = Constant(OPERATOR[comparison.value])
        return Condition(
            SWAPPED.get(comparison, comparison)(count, k), event
        )

    def count_body_predicate(self, ast):
        # PROB[counted // known] = p → [counted, SEP, known, p], SEP and
        # known None without the second "//"
        counted, _, known, result = ast
        self._refuse_aggregate_count_in_prob(counted.conditioning, known)
        return ProbabilityOfCount(
            *counted.unapply(), TRUE if known is None else known, result
        )

    def rel_risk_body_predicate(self, ast):
        # REL_RISK[a // b] = r → [a, SEP, b, r]
        self._refuse_expectation_in_prob(ast[0], ast[2])
        return RelativeRisk(ast[0], ast[2], ast[3])

    def expect_body_predicate(self, ast, normalised=False):
        # EXPECT[f // event // known] = e → [f, SEP, event, SEP, known, e],
        # SEP and known None without "//". The anonymous variables of the
        # event are projected, as in a negation, and summed in none.
        f, _, event, _, known, result = ast
        if extract_logic_free_variables(f) & self.anonymous:
            raise NeuroLangFrontendException(
                "EXPECT[f // event]: an _ in f is a variable that the event "
                "cannot bind; name it in the event and in f, as in "
                "EXPECT[v // a(x, v)]"
            )
        return expectation(
            f, self._hide_anonymous(event), result, known,
            normalised=normalised,
        )

    def expect_norm_body_predicate(self, ast):
        return self.expect_body_predicate(ast, normalised=True)

    def resample_body_predicate(self, ast):
        # RESAMPLE[boot](pred(x)) = b     → ast = [boot, pred(x), b]
        # RESAMPLE[boot, k](pred(x)) = b  → ast = [boot, k, pred(x), b]
        name, *size, atom, replicate = ast
        return FunctionApplication(
            RESAMPLE_MARKER, (name, atom, replicate, *size)
        )

    def marg_body_predicate(self, ast):
        # MARG[pred] = var              → ast = [conjunction, argument] (2 elements)
        # MARG[pred // body] = var      → ast = [conjunction, SEP_token, body, argument] (4)
        # the probability of PROB
        self._refuse_expectation_in_prob(ast[0], *ast[2:3])
        return Probability(ast[0], ast[2] if len(ast) == 4 else TRUE, ast[-1])

    def succ_body_predicate(self, ast):
        # SUCC[...] = var → skipped (no-op in execution)
        # Return a __SUCC__ marker that conjunction discards
        return FunctionApplication(
            Symbol("__SUCC__"),
            (ast[1],)
        )

    def cond_prob_predicate(self, ast):
        left = ast[0]
        right = ast[2]
        return Condition(left, right)

    def condition(self, ast):
        conditioned = ast[0]
        condition = ast[2]
        return Condition(conditioned, condition)

    def constraint(self, ast):
        return RightImplication(ast[0], ast[2])

    def conjunction(self, ast):
        conj = []
        for c in ast:
            if isinstance(c, Expression):
                if (isinstance(c, FunctionApplication)
                        and isinstance(c.functor, Symbol)
                        and c.functor.name == "__SUCC__"):
                    # SUCC markers are no-ops — discard at conjunction level
                    continue
                if isinstance(c, Conjunction):
                    # A parenthesised conjunction: (a(x), b(x))
                    conj.extend(c.formulas)
                else:
                    conj.append(c)
        if len(conj) == 0:
            return Constant(True)
        if len(conj) == 1 and isinstance(conj[0], Disjunction):
            # A parenthesised disjunction alone: (a(x) | b(x))
            return conj[0]
        return Conjunction(conj)

    def disjunction(self, ast):
        return Disjunction(tuple(
            self._hide_anonymous(
                c.formulas[0]
                if isinstance(c, Conjunction) and len(c.formulas) == 1 else c
            )
            for c in ast if isinstance(c, Expression)
        ))

    def existential_predicate(self, ast):
        ast1 = ast[1].children
        # Every predicate of the body: atoms and comparisons, but also
        # negations and nested existentials, which are not function
        # applications. The variables and the separator are left out.
        exp = [i for i in ast1[1:] if isinstance(i, Expression)]

        if len(exp) == 1:
            exp = exp[0]
        else:
            exp = Conjunction(tuple(exp))

        for arg in ast1[0]:
            exp = ExistentialPredicate(arg, exp)

        return exp

    def negated_predicate(self, ast):
        formula = ast[-1]  # after the "¬" token, if any
        if isinstance(formula, Conjunction) and len(formula.formulas) == 1:
            # A formula in parentheses: ~(a(x))
            formula = formula.formulas[0]
        return Negation(self._hide_anonymous(formula))

    def logical_constant(self, ast):
        return Constant(ast[0].type == "TRUE")

    def comparison(self, ast):
        operator = Constant(OPERATOR[ast[1].value])
        return operator(ast[0], ast[2])

    def predicate(self, ast):
        if not isinstance(ast, Expression):
            if isinstance(ast, list):
                if len(ast) == 1:
                    ast = ast[0]
                else:
                    ast = ast[0](*ast[1])
        return ast

    @staticmethod
    def _wrap_aggregation_args(arguments):
        """Replace FunctionApplication nodes whose functor is an
        aggregation function name with AggregationApplication."""
        result = []
        for arg in arguments:
            if (isinstance(arg, FunctionApplication)
                    and isinstance(arg.functor, Symbol)
                    and arg.functor.name in AGGREGATION_FUNCS):
                result.append(
                    AggregationApplication(arg.functor, arg.args)
                )
            elif (isinstance(arg, FunctionApplication)
                    and isinstance(arg.functor, FunctionApplication)
                    and isinstance(arg.functor.functor, Symbol)
                    and arg.functor.functor.name in AGGREGATION_FUNCS):
                result.append(
                    AggregationApplication(arg.functor, arg.args)
                )
            else:
                result.append(arg)
        return result

    @staticmethod
    def _expand_implicit_prob(arguments):
        """
        Return the head *arguments* with a bare ``PROB`` made explicit.

        ``PROB`` alone stands for the probability of the other head
        terms: ``p(x, PROB, y)`` is ``p(x, PROB(x, y), y)``.
        """
        if PROB not in arguments:
            return arguments
        ix_prob = arguments.index(PROB)
        others = arguments[:ix_prob] + arguments[ix_prob + 1:]
        return (
            arguments[:ix_prob] + [PROB(*others)] + arguments[ix_prob + 1:]
        )

    def head_predicate(self, ast):
        if len(ast) > 1 and ast[1] is not None:
            arguments = list(ast[1])
            arguments = self._wrap_aggregation_args(arguments)
            arguments = self._expand_implicit_prob(arguments)
            ast = ast[0](*arguments)
        else:
            ast = ast[0]()
        return ast

    def query(self, ast):
        return self._query_head(query_symbol(), ast[0])

    def named_query(self, ast):
        return self._query_head(query_symbol(ast[0].name), ast[1])

    def _query_head(self, symbol, arguments_raw):
        if arguments_raw is None:
            return symbol()
        arguments = list(arguments_raw) if arguments_raw else []
        arguments = self._wrap_aggregation_args(arguments)
        arguments = self._expand_implicit_prob(arguments)
        return symbol(*arguments)

    def statement(self, ast):
        return Statement(ast[0], ast[2])

    def statement_function(self, ast):
        return Statement(
            ast[0],
            Lambda(ast[1], ast[3])
        )

    def probabilistic_fact(self, ast):
        return Implication(
            ProbabilisticFact(ast[0], ast[2]),
            Constant(True),
        )

    def probabilistic_choice_fact(self, ast):
        return Implication(
            ProbabilisticChoice(ast[0], ast[2]),
            Constant(True),
        )

    def probabilistic_choice_rule(self, ast):
        head = ast[0]
        probability = ast[2]
        body = ast[4]
        return Implication(
            ProbabilisticChoice(probability, head),
            body,
        )

    def command(self, ast):
        if ast[1] is None:
            cmd = Command(ast[0], (), ())
        else:
            # only args, only kwargs or both
            name = ast[0]
            args, kwargs = ast[1]
            cmd = Command(name, args, kwargs)
        return cmd

    def cmd_args(self, ast):
        args = ()
        kwargs = ()
        for a in ast:
            if isinstance(a, tuple):
                kwargs = kwargs + (a,)
            else:
                args = args + (a,)
        return args, kwargs

    def keyword_args(self, ast):
        return tuple(ast)

    def keyword_item(self, ast):
        key = ast[0]
        return (key, ast[1])

    def pos_args(self, ast):
        return tuple(ast)

    def pos_item(self, ast):
        return ast[0]

    def lambda_application(self, ast):
        if not isinstance(ast[0], Expression):
            f = Symbol(ast[0])
        else:
            f = ast[0]

        return FunctionApplication(f, args=ast[1])

    def id_application(self, ast):
        if not isinstance(ast[0], Expression):
            f = Symbol(ast[0])
        else:
            f = ast[0]

        return FunctionApplication(f, args=ast[1] if len(ast) > 1 else None)

    def minus_signed_id(self, ast):
        return Constant(mul)(Constant(-1), ast[0])

    def signed_int_ext_identifier(self, ast):
        return ast[0]

    def lambda_expression(self, ast):
        return Lambda(ast[0], ast[1])

    def arguments(self, ast):
        return tuple(ast)

    def argument(self, ast):
        ast = ast[0]
        if isinstance(ast, Expression):
            if isinstance(ast, Symbol) and ast.name == "_":
                fresh = Symbol.fresh()
                self.anonymous.add(fresh)
                return fresh
            return ast
        else:
            return Symbol.fresh()

    def minus_op(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]

            else:
                return ast[0]

        op_str = "-"
        op = Constant(OPERATOR[op_str])
        return op(*ast)

    def plus_op(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]
            else:
                return ast[0]

        op_str = "+"
        op = Constant(OPERATOR[op_str])
        return op(*ast)

    def sing_op(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]

            else:
                return ast[0]
        return 0

    def term(self, ast):
        if isinstance(ast, Expression):
            return ast
        elif len(ast) == 1:
            return ast[0]

    def div_term(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]
            else:
                return 0

        op_str = "/"
        op = Constant(OPERATOR[op_str])

        return op(ast[0], ast[1])

    def mul_term(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]
            else:
                return 0

        op_str = "*"
        op = Constant(OPERATOR[op_str])

        return op(ast[0], ast[1])

    def sing_term(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]
            else:
                return 0
        else:
            return 0

    def factor(self, ast):
        if isinstance(ast[0], Expression):
            return ast[0]
        elif len(ast) == 1:
            return 0
        else:
            return 0

    def pow_factor(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]
            else:
                return 0
        else:
            return Constant(pow)(ast[0], ast[2])

    def sing_factor(self, ast):
        if len(ast) == 1:
            if isinstance(ast[0], Expression):
                return ast[0]
            else:
                return 0
        else:
            return 0

    def fact(self, ast):
        args = ast[0].args
        if not all(isinstance(a, (Constant, ExternalSymbol)) for a in args):
            written = ", ".join(
                a.name if isinstance(a, Symbol)
                else repr(getattr(a, "value", a))
                for a in args
            )
            raise NeuroLangFrontendException(
                f"{ast[0].functor.name}({written}) is read as a fact, which "
                "has only constants: is a ',' or ':-' missing?"
            )
        return Fact(ast[0])

    def constant_predicate(self, ast):
        predicate_name = ast[0]
        del ast[0]
        return predicate_name(*ast)

    def ext_identifier(self, ast):
        ast = ast[0]
        return ExternalSymbol[ast.type](ast.name)

    def identifier(self, ast):
        ast = ast[0]
        if not isinstance(ast, Symbol):
            return Symbol(ast)

        return ast

    def identifier_regexp(self, ast):
        return (ast[0]).value.replace('`', '')

    def cmd_identifier(self, ast):
        return Symbol((ast[0]).value)

    def text(self, ast):
        return Constant(ast[0][1:-1])

    def iri(self, ast):
        return Constant(ast[0][1:-1])

    def iri_identifier(self, ast):
        return Symbol(ast[0][1:-1])

    def tuple_literal(self, ast):
        # Filter out Lark terminal tokens (commas, parens) which are str/Token
        # instances. Actual values are already transformed to Constant/Symbol
        # by other grammar rules, so no string value slips through here.
        return tuple_term([a for a in ast if not isinstance(a, str)])

    def pos_int(self, ast):
        return Constant(int((ast[0]).value))

    def neg_int(self, ast):
        return Constant(0 - int((ast[0]).value))

    def pos_float(self, ast):
        return Constant(float((ast[0]).value))

    def neg_float(self, ast):
        return Constant(0 - float((ast[0]).value))

    def _default(self, ast):
        return ast


_IRI = re.compile(r'<[a-zA-Z][a-zA-Z0-9+.-]*:[^<>"{}|^`\\\s]*>')


def strip_comment(line):
    """
    Return *line* without its ``%`` comment, if any.

    A ``%`` within a string or an IRI does not start a comment.
    """
    in_single = False
    in_double = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == "'" and not in_double:
            in_single = not in_single
        elif c == '"' and not in_single:
            in_double = not in_double
        elif c == '<' and not in_single and not in_double:
            iri = _IRI.match(line, i)
            if iri:
                i = iri.end()
                continue
        elif c == '%' and not in_single and not in_double:
            return line[:i]
        i += 1
    return line


_BARE_FACT = re.compile(r"\s*[A-Za-z_]\w*\.")


def _preprocess(code):
    """Strip % comments and trailing Prolog-style dots before Lark parsing.

    LLMs sometimes emit Prolog-style trailing dots (``.``) and ``%``
    line comments.  Lark would choke on both.
    """
    lines = code.split('\n')
    processed = []
    for line in lines:
        line = strip_comment(line)
        # Strip trailing Prolog-style dot
        stripped = line.rstrip()
        if _BARE_FACT.fullmatch(stripped):
            # A fact without arguments, ``event.``, is ``event()``
            line = stripped[:-1] + "()"
        elif stripped.endswith('.') and stripped != '.':
            line = stripped[:-1]
        else:
            line = stripped
        processed.append(line)
    return '\n'.join(processed)


# The command a ``%%`` documentation block is read as.
DOCUMENT_COMMAND = Symbol("document")

_DOC_LINE = re.compile(r"\s*%%(?P<text>.*)")
_DOC_ARGUMENT = re.compile(
    r"\s*(?P<name>[A-Za-z_]\w*)\s*(?::\s*(?P<sort>[A-Za-z_][\w-]*)\s*)?"
)


def _doc_blocks(code):
    """
    Return the ``%%`` documentation blocks of *code*, by the line they
    document.

    A block is a run of lines starting with ``%%``, each without the
    ``%%`` and the space after it; it documents the statement starting
    on the line right after it, numbered from 1. A block followed by a
    blank line, a ``%`` comment or the end of the code documents
    nothing: it is a comment.
    """
    blocks = {}
    block = []
    for number, line in enumerate(code.split('\n'), start=1):
        doc = _DOC_LINE.match(line)
        if doc:
            text = doc.group("text").rstrip()
            block.append(text[1:] if text.startswith(" ") else text)
            continue
        if block and strip_comment(line).strip():
            blocks[number] = block
        block = []
    return blocks


class _DocumentedHead(PatternWalker):
    """
    Return the name and the arity of the predicate a statement defines,
    or None: a query, a command and a constraint define none. A
    statement ``x := ...`` defines ``x``, of no arity.
    """

    @add_match(Union)
    def union(self, union):
        heads = (self.walk(formula) for formula in union.formulas)
        return next((head for head in heads if head is not None), None)

    @add_match(Implication(ProbabilisticFact(..., FunctionApplication), ...))
    def probabilistic_fact(self, implication):
        return self.walk(
            Implication(implication.consequent.body, Constant(True))
        )

    @add_match(
        Implication(ProbabilisticChoice(..., FunctionApplication), ...)
    )
    def probabilistic_choice(self, implication):
        return self.walk(
            Implication(implication.consequent.body, Constant(True))
        )

    @add_match(Implication(FunctionApplication(Symbol, ...), ...))
    def rule(self, implication):
        head = implication.consequent
        return head.functor.name, len(head.args)

    @add_match(Statement(Symbol, ...))
    def statement(self, statement):
        return statement.lhs.name, None

    @add_match(Expression)
    def other(self, expression):
        return None


def _doc_signature(lines, name, arity, line):
    """
    Return the arguments of the signature *lines* start with, or None.

    The signature is the first line when it reads ``name(a, b: sort)``
    for the predicate *name*; it must give its *arity* arguments, if
    known. *line* is the number of that line, for the errors.
    """
    signature = re.fullmatch(
        rf"\s*{re.escape(name)}\s*\((?P<args>[^()]*)\)\s*", lines[0]
    )
    if signature is None:
        return None
    texts = signature.group("args").split(",")
    if len(texts) == 1 and not texts[0].strip():
        texts = []
    arguments = []
    for text in texts:
        argument = _DOC_ARGUMENT.fullmatch(text)
        if argument is None:
            raise ParserError(
                f"The documentation of {name} gives the argument "
                f"{text.strip()!r}: write name or name: sort",
                line=line,
            )
        arguments.append(
            (argument.group("name"), argument.group("sort") or "")
        )
    if arity is not None and len(arguments) != arity:
        raise ParserError(
            f"The documentation of {name} gives {len(arguments)} "
            f"arguments, its statement has {arity}",
            line=line,
        )
    return tuple(arguments)


def documentation_command(name, description, arguments=(), replace=False):
    """
    Return the command documenting the predicate *name*: its
    *description* and its *arguments*, ``(name, sort)`` pairs, the sort
    ``""`` when not given; with *replace*, in place of the description it
    had.
    """
    return Command(DOCUMENT_COMMAND, (
        Symbol(name), Constant[str](description),
        Constant[Tuple](
            tuple(tuple(a) for a in arguments),
            auto_infer_type=False, verify_type=False,
        ),
    ), ((Symbol("replace"), Constant[bool](True)),) if replace else ())


def _documentation(expression, lines, line):
    """
    Return the commands documenting the statement *expression* with the
    ``%%`` *lines*, which end before the *line* it starts on.
    """
    head = _DocumentedHead().walk(expression)
    if head is None:
        return ()
    name, arity = head
    arguments = _doc_signature(lines, name, arity, line - len(lines))
    if arguments is not None:
        lines = lines[1:]
    description = "\n".join(lines).strip()
    if not description and not arguments:
        return ()
    return (documentation_command(name, description, arguments or ()),)


def _transform(tree, docs):
    """
    Return the expressions of the parse *tree*, each statement preceded
    by the command documenting it when *docs* has a block for its line.
    """
    transformer = DatalogTransformer()
    if not docs:
        return transformer.transform(tree)
    formulas = []
    for statement in tree.children[0].children:
        expression = transformer.transform(statement)
        lines = docs.get(statement.meta.line)
        if lines:
            formulas.extend(
                _documentation(expression, lines, statement.meta.line)
            )
        formulas.append(expression)
    return transformer.expressions(formulas)


# Strings and quoted names are read whole, their brackets are not of the code
_BRACKETS = re.compile(
    r"""'[^'\n]*'|"[^"\n]*"|`[^`\n]*`|[(\[,\])]|""" + _IRI.pattern
)
_EQUALITY = re.compile(r"\s*[=!]=")
# What precedes the "(" of the arguments of a call rather than of a tuple
# "st", the "such that" of an existential, is not the name of a call
_CALLED = re.compile(r"(?:(?!\bst\b)\b\w+|[`>)\]])\s*$")


def _mark_left_tuples(code):
    """
    Return *code* with the ``TUPLE_LPAR`` terminal of the grammar in place of
    the ``(`` of each tuple on the left of ``==`` or ``!=``.
    """
    mark = compiled_grammar().get_terminal("TUPLE_LPAR").pattern.value
    marked = list(code)
    opened = []  # the position of each open bracket and whether it has a ","
    for token in _BRACKETS.finditer(code):
        if token[0] in ("(", "["):
            opened.append([token.start(), False])
        elif token[0] == "," and opened:
            opened[-1][1] = True
        elif token[0] in (")", "]") and opened:
            start, comma = opened.pop()
            if (
                comma
                and _EQUALITY.match(code, token.end())
                and not _CALLED.search(code, 0, start)
            ):
                marked[start] = mark
    return "".join(marked)


def parser(code, locals=None, globals=None, interactive=False):
    """
    Return the expressions of the Datalog program *code*.

    A ``%%`` block documenting a statement (see :func:`_doc_blocks`) is
    read as a ``.document`` command before it (see
    :func:`documentation_command`).
    """
    with lark_errors_as_neurolang():
        if (interactive):
            completer = LarkCompleter(compiled_grammar())
            res = completer.complete(_mark_left_tuples(code.strip()))
            return res.token_options
        else:
            docs = _doc_blocks(code)
            code = _mark_left_tuples(_preprocess(code))
            # Keep leading blank lines so error positions match the input.
            jp = compiled_grammar().parse(code.rstrip())
            return _transform(jp, docs)


def parse_rules():
    curdir = os.path.dirname(os.path.realpath(__file__))
    rules_file = os.path.join(
        curdir,
        "rules.json"
    )

    # Opening JSON file
    with open(rules_file, 'r') as f:
        # json.load() returns JSON object as a dictionary
        rules_dico = json.load(f)
    return rules_dico
