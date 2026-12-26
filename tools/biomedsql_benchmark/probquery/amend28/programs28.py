"""Amendment 28: the reference programs as an agent would write them, with the areas and networks by name. Six events on
sets of regions; the closed forms are those of n5/programs_n5.py, and events.py computes them again on its own."""
import programs_n5 as g  # of the engine's folder


def member(r, name):
    if name.endswith(" network"):
        return f"region_network({r}, '{name.removesuffix(' network')}')"
    return f"region_label({r}, '{name}')"


def program(kind, c, a, b=None):
    known = f"selected_study(s) & concept_of(s, '{c}')"
    A = f"region_active(s, r1) & {member('r1', a)}"
    B = b and f"region_active(s, r2) & {member('r2', b)}"
    rule = f"b_active(s) :- {B} & selected_study(s).\n" if kind == "onlyfirst" else ""
    q = {"any": f"{A} // {known}", "both": f"{A} & {B} // {known}", "either": f"(({A}) | ({B})) // {known}",
         "onlyfirst": f"{A} & ~b_active(s) // {known}", "given": f"{B} // {known} & {A}",
         "reverse": f"concept_of(s, '{c}') // selected_study(s) & {A}"}[kind]
    return f"{rule}ans(p) :- PROB[{q}] = p."


def by_sets(kind, c, A, B):
    """The reference program of Amendment 27, with the regions listed as facts."""
    return g.program(kind, c, A, B)
