"""
The probability of a Boolean provenance circuit as ProvSQL computes it by
default (Sen, Maniu and Senellart, "ProvSQL: A General System for Keeping
Track of the Provenance and Probability of Data", ICDE 2026, §V-D):

1. a read-once circuit, whose conjuncts and disjuncts have disjoint
   variables, in one pass (Sen, Deshpande and Getoor, PVLDB 3(1), 2010);
2. otherwise, a circuit of treewidth at most
   ``[PROBABILISTIC_SOLVER] max_compilation_treewidth`` as the d-DNNF of
   its tree decomposition (Amarilli, Capelli, Monet and Senellart,
   "Connecting Knowledge Compilation Classes and Width Parameters",
   Theory Comput. Syst. 64(5), 2020, §5.1), in time linear in the circuit
   and singly exponential in its treewidth;
3. otherwise, the d-DNNF that ``[PROBABILISTIC_SOLVER] knowledge_compiler``
   (d4 by default: Lagniez and Marquis, IJCAI 2017) compiles from the
   circuit's Tseitin CNF.

The probability of a d-DNNF is a sum at its (deterministic) disjunctions
and a product at its (decomposable) conjunctions (Darwiche and Marquis, "A
Knowledge Compilation Map", JAIR 17, 2002); the d-DNNF of step 2 is kept
as the probabilities of its gates, as it is built.

A circuit is a logic expression of ``Conjunction``, ``Disjunction`` and
``Negation`` over the ``Symbol`` of its variables, ``Conjunction(())``
being true and ``Disjunction(())`` false. Its nodes are visited in
topological order, each once, rather than by recursion, as its depth can
exceed Python's recursion limit.
"""
import heapq
import os
import shlex
import subprocess
import tempfile
from collections import defaultdict
from functools import partial
from math import prod
from pathlib import Path

from nl_expr.config import config
from nl_expr.expression_walker import PatternWalker, add_match
from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Disjunction, Negation

from .exceptions import NotCompiledError


def probability(circuit, probabilities):
    """
    Probability of *circuit* whose variables are independent and true with
    the probabilities that the mapping *probabilities* gives.

    Raises
    ------
    NotCompiledError
        if the circuit is not read-once, has a treewidth over the limit
        and the knowledge compiler is not configured or fails.
    """
    nodes = _topological_order(circuit)
    try:
        return _evaluate(nodes, IndependentProbability(probabilities))
    except NotCompiledError:
        pass
    gates = {_key(node): i for i, node in enumerate(nodes)}
    inputs = [
        tuple(gates[_key(child)] for child in _children(node))
        for node in nodes
    ]
    result = _tree_decomposition_probability(nodes, inputs, probabilities)
    if result is None:
        result = _compiled_probability(nodes, inputs, probabilities)
    return result


class IndependentProbability(PatternWalker):
    """Probability of a node of a read-once circuit from those of its
    children, in ``self.values``."""

    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.values = dict()

    def children(self, expression):
        if (
            sum(len(child._symbols) for child in _children(expression))
            != len(expression._symbols)
        ):
            raise NotCompiledError("The circuit is not read-once")
        return [self.values[_key(child)] for child in _children(expression)]

    @add_match(Symbol)
    def symbol(self, expression):
        return self.probabilities[expression]

    @add_match(Negation)
    def negation(self, expression):
        return 1 - self.children(expression)[0]

    @add_match(Conjunction)
    def conjunction(self, expression):
        return prod(self.children(expression))

    @add_match(Disjunction)
    def disjunction(self, expression):
        return 1 - prod(1 - p for p in self.children(expression))


def _children(expression):
    if isinstance(expression, Negation):
        return (expression.formula,)
    return getattr(expression, "formulas", ())


def _key(expression):
    """A variable is a node of the circuit by its name, another by its
    identity: comparing two of these compares their subcircuits."""
    if isinstance(expression, Symbol):
        return expression
    return id(expression)


def _topological_order(circuit):
    """The distinct nodes of *circuit*, children first."""
    order, seen, stack = [], set(), [(circuit, False)]
    while stack:
        node, expanded = stack.pop()
        if _key(node) in seen:
            continue
        if expanded:
            seen.add(_key(node))
            order.append(node)
        else:
            stack.append((node, True))
            stack.extend((child, False) for child in _children(node))
    return order


def _evaluate(nodes, walker):
    for node in nodes:
        walker.values[_key(node)] = walker.walk(node)
    return walker.values[_key(nodes[-1])]


def _is_strong(node, value):
    """Whether *value* of an input of *node* determines that of *node*
    (Amarilli et al., Definition 5.1)."""
    if isinstance(node, Conjunction):
        return not value
    if isinstance(node, Disjunction):
        return value
    return isinstance(node, Negation)


def _tree_decomposition_probability(nodes, inputs, probabilities):
    """Probability of the circuit of gates *nodes*, with *inputs*, by the
    d-DNNF of its tree decomposition, or None if its treewidth exceeds the
    limit (Amarilli et al., §5.1)."""
    bags, children, root = _friendly_tree_decomposition(
        inputs,
        config.getint("PROBABILISTIC_SOLVER", "max_compilation_treewidth")
    )
    if bags is None:
        return None
    output = len(nodes) - 1

    def justified(valuation):
        """The gates of *valuation*, if an almost-evaluation (Definition
        5.2), justified by the value of an input (Definition 5.3)."""
        result = set()
        for gate, value in valuation.items():
            for i in inputs[gate]:
                if i in valuation and _is_strong(nodes[gate], valuation[i]):
                    negation = isinstance(nodes[gate], Negation)
                    if value != (valuation[i] ^ negation):
                        return None
                    result.add(gate)
        return result

    # The gates G_b^{ν,S} of a bag b, by (ν, innocent gates b \ S).
    tables = [None] * len(bags)
    responsible = {
        next(iter(bags[b])): b for b in range(len(bags))
        if not children[b] and len(bags[b]) == 1
    }
    for b in _bottom_up(children, root):
        bag = bags[b]
        if not children[b]:
            tables[b] = _leaf_table(nodes, bag, responsible, b, probabilities)
            continue
        partial = {(frozenset(), frozenset()): 1.}
        for child in children[b]:
            partial = _join(
                partial, tables[child], bag, bags[child], justified
            )
            tables[child] = None
        table = defaultdict(float)
        for (valuation, innocent), p in partial.items():
            valuation = dict(valuation)
            justified_gates = justified(valuation)
            if justified_gates is None:
                continue
            innocent = frozenset(
                g for g in bag
                if g in innocent or g in justified_gates or
                not _is_strong(nodes[g], valuation[g])
            )
            table[(frozenset(valuation.items()), innocent)] += p
        tables[b] = table
    return tables[root].get(
        (frozenset({(output, True)}), frozenset({output})), 0.
    )


def _leaf_table(nodes, bag, responsible, b, probabilities):
    """The gates of a leaf bag: a variable or the negation of a variable
    for the bag responsible for it, true otherwise."""
    if not bag:
        return {(frozenset(), frozenset()): 1.}
    gate = next(iter(bag))
    weights = {True: 1., False: 1.}
    if responsible.get(gate) == b and isinstance(nodes[gate], Symbol):
        p = probabilities[nodes[gate]]
        weights = {True: p, False: 1 - p}
    return {
        (
            frozenset({(gate, value)}),
            frozenset() if _is_strong(nodes[gate], value) else frozenset(bag)
        ): weight
        for value, weight in weights.items()
    }


def _join(partial, table, bag, child_bag, justified):
    """Conjunctions of the gates of the children of *bag* that agree on
    their gates and whose suspicious gates are in *bag* (Definitions 5.4
    and 5.5), by their valuation of *bag* and gates innocent in one of
    them: those of a child are joined to those of the previous children
    on the gates of *bag* that they share."""
    shared = {g for g, _ in next(iter(partial), ((),))[0]} & child_bag
    previous = defaultdict(list)
    for (valuation, innocent), p in partial.items():
        previous[frozenset(gv for gv in valuation if gv[0] in shared)].append(
            (valuation, innocent, p)
        )
    result = defaultdict(float)
    for (child_valuation, child_innocent), q in table.items():
        if not child_bag - child_innocent <= bag:
            continue
        restricted = frozenset(gv for gv in child_valuation if gv[0] in bag)
        key = frozenset(gv for gv in restricted if gv[0] in shared)
        for valuation, innocent, p in previous[key]:
            union = valuation | restricted
            if justified(dict(union)) is not None:
                result[(union, innocent | (child_innocent & bag))] += p * q
    return result


def _bottom_up(children, root):
    order, stack = [], [root]
    while stack:
        b = stack.pop()
        order.append(b)
        stack.extend(children[b])
    return reversed(order)


def _friendly_tree_decomposition(inputs, max_width):
    """
    A tree decomposition of the circuit's graph, of the gates and their
    inputs, by the min-degree heuristic eliminating the output gate last,
    made friendly to it (Lemma 2.2, but not binary as a bag joins its
    children one at a time): the root bag has the output gate alone, the
    leaves at most one gate, and the gates of another bag are in its
    children. Nones if the heuristic finds no tree decomposition of width
    at most *max_width*.
    """
    neighbours = defaultdict(set)
    for gate, gate_inputs in enumerate(inputs):
        neighbours[gate]
        for i in gate_inputs:
            neighbours[gate].add(i)
            neighbours[i].add(gate)
    output = len(inputs) - 1
    heap = [(g == output, len(n), g) for g, n in neighbours.items()]
    heapq.heapify(heap)
    rank, bags = {}, []
    while heap:
        _, degree, gate = heapq.heappop(heap)
        if gate in rank or degree != len(neighbours[gate]):
            continue
        if degree > max_width:
            return None, None, None
        rank[gate] = len(bags)
        adjacent = neighbours.pop(gate)
        bags.append({gate} | adjacent)
        for g in adjacent:
            neighbours[g] |= adjacent - {g}
            neighbours[g].discard(gate)
            heapq.heappush(heap, (g == output, len(neighbours[g]), g))
    children = [[] for _ in bags]
    for b, bag in enumerate(bags[:-1]):
        children[min(rank[g] for g in bag if rank[g] > b)].append(b)
    for b in range(len(bags)):
        if children[b] or len(bags[b]) > 1:
            below = set().union(*(bags[c] for c in children[b]))
            for gate in bags[b] - below:
                children[b].append(len(bags))
                bags.append({gate})
                children.append([])
    return bags, children, rank[output]


def _compiled_probability(nodes, inputs, probabilities):
    """Probability of the circuit by the d-DNNF that the knowledge compiler
    compiles from its Tseitin CNF: a variable per gate, equivalent to the
    gate of its inputs, the output's true."""
    command = config.get("PROBABILISTIC_SOLVER", "knowledge_compiler")
    if not command.strip():
        raise NotCompiledError("No knowledge compiler is configured")
    timeout = config.getfloat(
        "PROBABILISTIC_SOLVER", "knowledge_compiler_timeout"
    )
    max_memory = config.getint(
        "PROBABILISTIC_SOLVER", "knowledge_compiler_max_memory"
    )
    clauses = [[len(nodes)]]
    for gate, (node, gate_inputs) in enumerate(zip(nodes, inputs), 1):
        literals = [i + 1 for i in gate_inputs]
        if isinstance(node, Negation):
            clauses += [[gate, literals[0]], [-gate, -literals[0]]]
        elif not isinstance(node, Symbol):
            sign = 1 if isinstance(node, Conjunction) else -1
            clauses += [[-sign * gate, sign * i] for i in literals]
            clauses.append([sign * gate] + [-sign * i for i in literals])
    with tempfile.TemporaryDirectory() as directory:
        cnf, nnf = (
            Path(directory) / f"circuit.{suffix}" for suffix in ("cnf", "nnf")
        )
        cnf.write_text(
            f"p cnf {len(nodes)} {len(clauses)}\n" +
            "".join(" ".join(map(str, c)) + " 0\n" for c in clauses)
        )
        try:
            subprocess.run(
                [
                    token.format(cnf=cnf, nnf=nnf)
                    for token in shlex.split(command)
                ],
                check=True, capture_output=True, timeout=timeout or None,
                preexec_fn=(
                    partial(_limit_memory, max_memory * 2 ** 20)
                    if max_memory and os.name == "posix" else None
                ),
            )
            lines = nnf.read_text().split("\n")
        except (OSError, subprocess.SubprocessError) as error:
            raise NotCompiledError(f"Knowledge compilation failed: {error}")

    def literal(lit):
        """The probability of a literal of a variable of the circuit; one
        for the variable of another gate, which the variables determine."""
        node = nodes[abs(lit) - 1]
        if not isinstance(node, Symbol):
            return 1.
        return probabilities[node] if lit > 0 else 1 - probabilities[node]

    return _nnf_probability(
        [line.split() for line in lines if line.strip()], literal
    )


def _limit_memory(size):
    """Limit the address space of the compiler's process to *size* bytes,
    past which its allocations fail; macOS does not enforce it, but the
    timeout still applies."""
    import resource
    try:
        resource.setrlimit(resource.RLIMIT_AS, (size, size))
    except (ValueError, OSError):
        pass


def _nnf_probability(lines, literal):
    """Probability of a d-DNNF in c2d's NNF format, whose nodes are in
    topological order, or in d4's, of nodes and then edges labelled by
    literals; empty if unsatisfiable."""
    if not lines:
        return 0.
    if lines[0][0] == "nnf":
        values = []
        for kind, *numbers in lines[1:]:
            numbers = list(map(int, numbers))
            if kind == "L":
                values.append(literal(numbers[0]))
            elif kind == "A":
                values.append(prod(values[c] for c in numbers[1:]))
            else:
                values.append(sum(values[c] for c in numbers[2:]))
        return values[-1]
    kinds, edges = {}, defaultdict(list)
    for line in lines:
        if line[0] in "aotf":
            kinds[line[1]] = line[0]
        else:
            edges[line[0]].append(
                (line[1], prod(literal(int(lit)) for lit in line[2:-1]))
            )
    values, stack = {}, [("1", False)]
    while stack:
        node, expanded = stack.pop()
        if node in values:
            continue
        if not expanded:
            stack.append((node, True))
            stack.extend((child, False) for child, _ in edges[node])
            continue
        terms = [values[child] * weight for child, weight in edges[node]]
        values[node] = (
            prod(terms) if kinds[node] in "at" else sum(terms)
        )
    return values["1"]
