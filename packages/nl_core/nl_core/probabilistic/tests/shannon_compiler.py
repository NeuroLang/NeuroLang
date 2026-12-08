"""
The knowledge compiler of the tests: ``shannon_compiler.py CNF NNF`` writes
to NNF, in c2d's format, the d-DNNF of the DIMACS CNF by Shannon expansion
on the first variable of its first clause.
"""
import sys


def compile_cnf(clauses, nodes):
    """The node of the d-DNNF of *clauses*, appended to *nodes* after
    those of its children."""
    if any(len(clause) == 0 for clause in clauses):
        nodes.append("O 0 0")
    elif not clauses:
        nodes.append("A 0")
    else:
        variable = abs(clauses[0][0])
        branches = []
        for literal in (variable, -variable):
            nodes.append(f"L {literal}")
            leaf = len(nodes) - 1
            rest = compile_cnf([
                tuple(lit for lit in clause if lit != -literal)
                for clause in clauses if literal not in clause
            ], nodes)
            nodes.append(f"A 2 {leaf} {rest}")
            branches.append(len(nodes) - 1)
        nodes.append(f"O {variable} 2 {branches[0]} {branches[1]}")
    return len(nodes) - 1


if __name__ == "__main__":
    cnf, nnf = sys.argv[1:]
    with open(cnf) as f:
        lines = [line.split() for line in f if line.strip()]
    variables = int(next(line for line in lines if line[0] == "p")[2])
    clauses = [
        tuple(map(int, line[:-1])) for line in lines if line[0] not in "cp"
    ]
    nodes = []
    compile_cnf(clauses, nodes)
    with open(nnf, "w") as f:
        f.write(f"nnf {len(nodes)} 0 {variables}\n" + "\n".join(nodes) + "\n")
