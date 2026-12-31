"""
Declarative engine registry for the neurolang-query CLI.

Engines are declared in :file:`engines/engines.yaml`, into whose entries
the files :file:`engines/<engine>/*.yaml` (their example queries and the
query assistant's guidance) are merged with OmegaConf.  Each engine may
define:

* **Python initialisation scripts** (``python_init``): a module name, or
  a list of them, whose ``init_engine(nl, mask, data_dir, **options)``
  run in order, each given all the keyword arguments of
  ``python_init_options`` (an ``init_engine`` takes ``**options`` for
  those of the others);
* optional **Datalog initialisation code** (``datalog_init``) evaluated
  after the Python script;
* optional **CSV/TSV relations** (``relations``) loaded as extensional
  predicates after the Datalog init.  Each relation entry may carry
  optional ``name`` and ``description`` fields for predicate metadata
  used by the ``--list-predicates`` command.  The ``file`` value may be
  a URL (``http://`` / ``https://``) for automatic download;
* ``downloads`` — files to fetch (with optional archive extraction);
* ``templates`` — neuroimaging templates (brain masks, anatomical
  templates) downloaded via **nilearn** or **TemplateFlow** (if the
  ``templateflow`` package is installed).  Each template may optionally
  register a ``voxel(i, j, k)`` predicate from its non-zero mask::

      templates:
        mni_brain:
          source: nilearn
          variant: brain_mask
          predicate: voxel
        t1_ref:
          source: templateflow
          template: MNI152NLin2009cAsym
          resolution: 1

* ``ontologies`` — OWL/RDF ontologies to load from URLs or local paths;
* ``builtins`` — list of known function names (``exp``, ``log``,
  ``startswith``, etc.) to register as callable symbols;
* ``probabilistic_choice`` — uniform probabilistic choices declared as
  ``name: {source: other_predicate}``.
* ``resamplings`` — replicates of a probabilistic choice for confidence
  intervals, ``name: {choice: selected_study, n: 1000, scheme: bayesian,
  seed: 0}``, used as ``RESAMPLE[name](pred(x)) = b`` (see
  :meth:`~neurolang.frontend.NeurolangPDL.add_resampling`).
* ``atlases`` — brain atlases downloaded via nilearn (e.g. ``destrieux``,
  ``schaefer``, ``difumo``) and registered as predicates with
  :class:`~neurolang.regions.ExplicitVBR` regions.  Deterministic atlases
  are :class:`~neurolang.atlases.Atlas` objects, fetched as
  ``.load_atlas(name, kind=...)`` fetches them, added by ``add_atlas_set``
  and recorded in the engine's ``atlases``; probabilistic atlases
  are thresholded (default 0.5) to create binary region masks.
* ``extends`` — one engine name, or a list of them, whose configuration
  is inherited (see :func:`resolve_engine_config`); engines marked
  ``abstract: true`` only serve as bases and cannot be built or listed;
* ``materialised`` — deterministic predicates of the engine's rules
  solved once, when it is built, and stored as relations in place of
  their rules (see :func:`_phase_materialised`); inherited parent first;
* ``solver_mixins`` — classes, as ``"module:Class"`` strings, put
  before the solver of the engine's :class:`NeurolangPDL`, e.g.
  pattern-matching mixins adding Datalog commands ``.name(...)``; inherited parent first;
* ``text_embeddings`` — semantic search over document texts (e.g. PubMed
  abstracts) with SPECTER2, registered as a function
  ``f(query, doc) -> similarity``, with ``f_cutoff(query)`` the 95th
  percentile of the similarities to the query, or ``inf`` if the mean of
  its 20 largest is below ``similarity_gate`` (0.75 by default); see
  :mod:`neurolang_apps.utils.text_embeddings`::

      text_embeddings:
        study_abstracts:
          ids_from: study
          source: pubmed          # or {file: ...} or {predicate: ...}
          function: query_similarity
          similarity_gate: 0.75

Usage
-----
::

    from pathlib import Path
    from neurolang.utils.engine_registry import (
        build_engine,
        show_engines,
        list_engine_names,
        get_engine_config,
    )

    # Load engine from the built-in YAML
    nl = build_engine("neurosynth", data_dir=Path("data"))

    # Load engine from a custom YAML file
    nl = build_engine("my_engine", yaml_path=Path("my_engines.yaml"),
                      data_dir=Path("data"))

    # Print available engines with descriptions
    show_engines()

    # List engine names from a custom YAML
    for name in list_engine_names(yaml_path=Path("my_engines.yaml")):
        print(name)
"""

from __future__ import annotations

import contextlib
import copy
import functools
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING, Any, Callable, Dict, Iterable, List, NamedTuple, Optional,
    Tuple,
)

import nibabel as nib

import numpy as np
import yaml
from omegaconf import DictConfig, OmegaConf

from neurolang.utils import euclidean_join_settings
from neurolang_apps.utils import engine_cache
from neurolang.utils.nilearn_compat import fetch_files as _fetch_files
from neurolang.utils.nilearn_compat import (
    nilearn_datasets as _nilearn_datasets,
)
from neurolang.utils.nilearn_compat import nilearn_image as _nilearn_image

if TYPE_CHECKING:
    import pandas as pd

    from neurolang.frontend import NeurolangPDL

_ENGINES_DIR = Path(__file__).parent / "engines"
ENGINES_YAML = _ENGINES_DIR / "engines.yaml"


def _builtin_startswith(prefix: str, s: str) -> bool:
    """Return True if *s* starts with *prefix*."""
    return s.startswith(prefix)


def _builtin_lcase(s: Any) -> str:
    """Return *s* in lower case, as SPARQL's ``LCASE``."""
    return str(s).lower()


def _builtin_ucase(s: Any) -> str:
    """Return *s* in upper case, as SPARQL's ``UCASE``."""
    return str(s).upper()


def _builtin_strlen(s: Any) -> int:
    """Return the number of characters of *s*, as SPARQL's ``STRLEN``."""
    return len(str(s))


def _builtin_strstarts(s: Any, prefix: Any) -> bool:
    """Return True if *s* starts with *prefix*, as SPARQL's ``STRSTARTS``."""
    return str(s).startswith(str(prefix))


def _builtin_strends(s: Any, suffix: Any) -> bool:
    """Return True if *s* ends with *suffix*, as SPARQL's ``STRENDS``."""
    return str(s).endswith(str(suffix))


def _builtin_str_contains(s: Any, part: Any) -> bool:
    """Return True if *part* is in *s*, as SPARQL's ``CONTAINS``."""
    return str(part) in str(s)


def _builtin_regex(s: Any, pattern: Any) -> bool:
    """
    Return True if *pattern* matches in *s*, as SPARQL's ``REGEX``.

    Flags are written in the pattern, e.g. ``(?i)`` for SPARQL's ``"i"``.
    """
    return re.search(str(pattern), str(s)) is not None


def _builtin_round(x: Any) -> float:
    """Return *x* rounded to an integer, halves away from 0, as ``ROUND``."""
    x = float(x)
    return float(np.sign(x) * np.floor(abs(x) + 0.5))


def _builtin_floor(x: Any) -> float:
    """Return the largest integer not above *x*, as SPARQL's ``FLOOR``."""
    return float(np.floor(float(x)))


def _builtin_ceil(x: Any) -> float:
    """Return the smallest integer not below *x*, as SPARQL's ``CEIL``."""
    return float(np.ceil(float(x)))


def _builtin_int(x: Any) -> int:
    """Return *x* as an integer, as SPARQL's ``xsd:integer`` cast."""
    return int(float(x))


def _builtin_float(x: Any) -> float:
    """Return *x* as a float, as SPARQL's ``xsd:double`` cast."""
    return float(x)


def _builtin_str(x: Any) -> str:
    """Return *x* as a string, as SPARQL's ``STR``."""
    return str(x)


def _builtin_t_pvalue(t: Any, df: Any) -> float:
    """Return the two-sided p-value of the statistic *t* of Student's t
    distribution with *df* degrees of freedom (a t-test's, e.g. Student's,
    of n1 + n2 - 2)."""
    from scipy.stats import t as student

    return float(2 * student.sf(abs(float(t)), float(df)))


def _builtin_fdr_threshold(p_values: Iterable, alpha: float) -> float:
    """Return the p-value at or under which the tests of *p_values* are
    significant at the false discovery rate *alpha*, by the procedure of
    Benjamini and Hochberg: the largest p(i) with p(i) <= alpha i / m, of
    the m p-values sorted; 0 when none is (an aggregation: in the head of
    a rule, over a group's p-values)."""
    p = np.sort(np.asarray(list(p_values), dtype=float))
    passing = p <= float(alpha) * np.arange(1, len(p) + 1) / len(p)
    return float(p[passing].max()) if passing.any() else 0.0


@dataclass(frozen=True, eq=False)
class _AdjustedTable:
    """The p-values of a group and their adjusted p-values, as
    ``fdr_adjust`` returns them.  It is compared and hashed by identity:
    a column of it, as in the body of a rule, is hashed row by row, and
    its arrays are not hashable."""

    p_values: np.ndarray
    adjusted: np.ndarray


def _builtin_fdr_adjust(p_values: Iterable):
    """Return the Benjamini-Hochberg adjusted p-values of *p_values*, the
    m p-values of a group, as a table of the distinct p-values and their
    adjusted p-values, both sorted: the adjusted p-value min over j >= i
    of min(1, m p(j) / j) of the sorted p(i) (Benjamini and Hochberg,
    1995, doi:10.1111/j.2517-6161.1995.tb02031.x), where tied p-values
    have the largest rank among them (an aggregation: in the head of a
    rule, over a group's p-values; ``fdr_adjusted`` looks a p-value up in
    it)."""
    p = np.sort(np.asarray(list(p_values), dtype=float))
    distinct, first = np.unique(p, return_index=True)
    ranks = np.append(first[1:], len(p))
    adjusted = np.minimum.accumulate(
        np.minimum(1.0, len(p) * distinct / ranks)[::-1])[::-1]
    return _AdjustedTable(distinct, adjusted)


def _builtin_fdr_adjusted(table: Any, p: Any):
    """Return the adjusted p-value of *p*, a number or a column
    (``columnwise``), in *table*, the table of ``fdr_adjust`` of the group
    that contains it: on a column, each row is looked up in its own
    table.  A test is significant at the false discovery rate alpha when
    this is at most alpha, as when ``fdr_threshold`` keeps it."""
    import pandas as pd

    p = np.asarray(p, dtype=float)
    tables = table if isinstance(table, pd.Series) else pd.Series([table])
    codes, uniques = pd.factorize(tables.map(id))
    flat = np.broadcast_to(p, codes.shape)
    q = np.empty(codes.shape)
    for code in range(len(uniques)):
        rows = codes == code
        group = tables[rows].iloc[0]
        i = np.searchsorted(group.p_values, flat[rows])
        found = i < len(group.p_values)
        if not found.all() or (group.p_values[i] != flat[rows]).any():
            raise ValueError(
                "fdr_adjusted: a p-value is not one of its group's")
        q[rows] = group.adjusted[i]
    return q.reshape(p.shape) if p.shape else float(q[0])


_builtin_fdr_adjusted.columnwise = True


def _builtin_hypergeometric_pvalue(
    x: Any, total: Any, successes: Any, draws: Any
):
    """Return the one-sided p-value P(X >= *x*) of the hypergeometric
    distribution of the number X of the *draws* studies, drawn without
    replacement out of *total*, that are among the *successes*: the
    exact test of Fisher, the null of a permutation test of labels.

    The counts are rounded to the nearest integer, so that a product of
    a proportion and a number of studies can be passed as is.  The
    arguments may be columns (``columnwise``): the distribution is
    evaluated once for each distinct tuple of counts."""
    import pandas as pd
    from scipy.stats import hypergeom

    counts = np.broadcast_arrays(*(
        np.rint(np.asarray(c, dtype=float)).astype(np.int64)
        for c in (x, total, successes, draws)))
    shape = counts[0].shape
    counts = [c.ravel() for c in counts]
    key = np.zeros(len(counts[0]), dtype=np.int64)
    for c in counts:
        codes, uniques = pd.factorize(c)
        key = key * len(uniques) + codes
    codes, uniques = pd.factorize(key)
    first = np.empty(len(uniques), dtype=np.intp)
    first[codes[::-1]] = np.arange(len(codes))[::-1]
    p = hypergeom.sf(counts[0][first] - 1, *(c[first] for c in counts[1:]))
    p = p[codes].reshape(shape)
    return p if shape else float(p)


_builtin_hypergeometric_pvalue.columnwise = True


def _builtin_pvalue_zscore(p: Any):
    """Return the z-score of the one-sided p-value *p*, a number or a
    column (``columnwise``): the normal quantile of 1 - p, exact in the
    far tail (infinite for a p-value that underflowed to 0, -inf for
    p = 1, NaN for a value outside [0, 1])."""
    from scipy.special import ndtri

    z = -ndtri(np.asarray(p, dtype=float))
    return z if z.shape else float(z)


_builtin_pvalue_zscore.columnwise = True


def _columnwise_ufunc(ufunc):
    """Return *ufunc* as a plain function that takes a number or a column
    (NeuroLang does not call a ufunc such as ``np.log`` in a rule)."""

    def call(x: Any):
        return ufunc(x)

    call.columnwise = True
    call.__name__, call.__doc__ = ufunc.__name__, ufunc.__doc__
    return call


def _constant(column, name):
    """Return the value of *name*, which arrives as a column in the body
    of a rule, and is the same on all its rows."""
    values = np.unique(np.ravel(column))
    if len(values) != 1:
        raise ValueError(f"{name} must be constant, got {values}")
    return float(values[0])


def _builtin_gpd_fit(maxima: Iterable, fraction: float, largest: float,
                     min_exceedances: float):
    """Return (u, sigma, xi, rate) of the generalized Pareto tail of
    *maxima*, the statistics of a permutation test: u is their 1 -
    *fraction* quantile, and sigma and xi are fitted by maximum likelihood
    to the excesses over u, with rate the fraction of the maxima above it
    (an aggregation: in the head of a rule, over the maxima).  When the
    support of the fit ends before *largest*, the largest statistic of the
    data, it is fitted again with a support that ends beyond it, so that
    no p-value is 0 (the constraint of Peschel et al., 2026, with a simple
    scale-free margin, not their rule): on the boundary the problem has a
    single parameter, xi.  With fewer than *min_exceedances* excesses
    the tail is not fitted: u is infinite, and ``gpd_pvalue`` gives the
    empirical p-value, as it does when a maximum is not finite.  An
    infinite *largest* (a p-value that underflowed) is left out of the
    fit."""
    from scipy.optimize import minimize
    from scipy.stats import genpareto

    m = np.asarray(list(maxima), dtype=float)
    fraction, largest, min_exceedances = (
        _constant(a, n) for a, n in (
            (fraction, "fraction"), (largest, "largest"),
            (min_exceedances, "min_exceedances")))
    u = float(np.quantile(m, 1 - fraction))
    y = m[m > u] - u
    unfitted = (float("inf"), 1.0, 0.0, 0.0)
    if not np.isfinite(m).all() or len(y) < min_exceedances:
        return unfitted
    rate = len(y) / len(m)
    xi, _, sigma = genpareto.fit(y, floc=0)
    top = max(largest if np.isfinite(largest) else m.max(), m.max()) - u
    reach = top * (1 + 1 / len(y))
    if xi < 0 and -sigma / xi <= reach:
        # sigma = -xi reach, xi = -exp(t): the end of the support is reach.
        best = minimize(
            lambda t: -genpareto.logpdf(
                y, -np.exp(t[0]), scale=np.exp(t[0]) * reach).sum(),
            [np.log(-xi)], method="Nelder-Mead")
        if not best.success:
            return unfitted
        xi = -float(np.exp(best.x[0]))
        sigma = -xi * reach
    return u, float(sigma), float(xi), rate


def _builtin_gpd_pvalue(fit: Any, statistic: Any, p_emp: Any) -> float:
    """Return the p-value of *statistic* by the hybrid of Winkler et al.
    (2016): the generalized Pareto tail *fit*, the (u, sigma, xi, rate) of
    ``gpd_fit``, gives rate times the survival of the excess
    statistic - u when the statistic is above u, and *p_emp*, the
    empirical p-value, is kept elsewhere and when the tail was not fitted
    (u infinite).  The statistic is -log of the p-value of a voxel, and the
    maximum over the voxels is at least as likely to reach it as the voxel
    itself, so the p-value is not below exp(-statistic), and never 0: it
    is at least the smallest normal float, for an infinite statistic."""
    from scipy.stats import genpareto

    u, sigma, xi, rate = fit
    if float(statistic) <= u:
        return float(p_emp)
    p = rate * genpareto.sf(float(statistic) - u, xi, scale=sigma)
    return float(max(p, np.exp(-float(statistic)), np.finfo(float).tiny))


BUILTIN_SYMBOLS: Dict[str, object] = {
    "exp": _columnwise_ufunc(np.exp),
    "t_pvalue": _builtin_t_pvalue,
    "fdr_threshold": _builtin_fdr_threshold,
    "fdr_adjust": _builtin_fdr_adjust,
    "fdr_adjusted": _builtin_fdr_adjusted,
    "hypergeometric_pvalue": _builtin_hypergeometric_pvalue,
    "pvalue_zscore": _builtin_pvalue_zscore,
    "gpd_fit": _builtin_gpd_fit,
    "gpd_pvalue": _builtin_gpd_pvalue,
    "log": _columnwise_ufunc(np.log),
    "startswith": _builtin_startswith,
    # String and numeric functions of SPARQL, e.g. for RDF engines.
    "lcase": _builtin_lcase,
    "ucase": _builtin_ucase,
    "strlen": _builtin_strlen,
    "strstarts": _builtin_strstarts,
    "strends": _builtin_strends,
    "str_contains": _builtin_str_contains,
    "regex": _builtin_regex,
    "round": _builtin_round,
    "abs": _columnwise_ufunc(np.abs),
    "floor": _builtin_floor,
    "ceil": _builtin_ceil,
    "int": _builtin_int,
    "float": _builtin_float,
    "str": _builtin_str,
}


def _merge_predicate_metadata(
    predicates: Dict[str, Dict[str, Any]],
    name: str,
    description: str = "",
    default_desc: str = "",
) -> None:
    """
    Insert or update a predicate entry's description in *predicates*.

    If *name* is not yet in *predicates*, a new ``{"description": ...,
    "columns": []}`` entry is added.  If it already exists and has no
    description, *description* (falling back to *default_desc*) is set.
    """
    if name not in predicates:
        predicates[name] = {
            "description": description or default_desc,
            "columns": [],
        }
    elif description and not predicates[name].get("description"):
        predicates[name]["description"] = description


@functools.lru_cache(maxsize=None)
def _composed_config(path: Path) -> DictConfig:
    """
    Return the engines of the file *path* merged with the files
    ``<engine>/*.yaml`` next to it, each into the entry of its engine.
    """
    config = OmegaConf.load(path)
    return OmegaConf.merge(config, *(
        {"engines": {name: OmegaConf.load(part)}}
        for name in config.get("engines", {})
        for part in sorted(path.parent.glob(f"{name}/*.yaml"))
    ))


def _load_yaml_config(yaml_path: Optional[Path] = None) -> dict:
    """Load engine YAML from *yaml_path* or the built-in engines files."""
    if yaml_path is not None:
        with open(yaml_path) as f:
            return yaml.safe_load(f)
    return OmegaConf.to_container(
        _composed_config(ENGINES_YAML), resolve=True
    )


def _resolve_relation_file(
    rel_cfg: dict,
    engine_name: str,
    data_dir: Path,
    base_dir: Optional[Path] = None,
) -> Path:
    """
    Return a local path for a relation entry's ``file`` field.

    If the ``file`` value is a URL it is downloaded via nilearn's
    ``_fetch_files`` (with caching and optional archive extraction)
    to ``{data_dir}/{engine_name}/``, checked against its ``md5`` if the
    entry gives one.

    Local paths are resolved relative to *base_dir* (defaults to the
    built-in ``engines/`` directory).
    """
    raw = rel_cfg["file"]
    extract_member = rel_cfg.get("extract")

    if raw.startswith(("http://", "https://")):
        dl_dir = str(data_dir / engine_name)
        name = Path(raw).name
        opts = {"md5sum": rel_cfg["md5"]} if rel_cfg.get("md5") else {}
        if extract_member:
            opts["uncompress"] = True
            # If extract specifies a member name, use that as the target file
            if isinstance(extract_member, list):
                name = extract_member[0]
            elif extract_member is not True:
                name = extract_member
        result = _fetch_files(dl_dir, [(name, raw, opts)], verbose=0)
        return Path(result[0])
    else:
        resolved = (base_dir or _ENGINES_DIR) / raw
        if extract_member:
            dl_dir = str(resolved.parent)
            name = resolved.name
            opts = {"uncompress": True}
            result = _fetch_files(dl_dir, [(name, str(resolved), opts)], verbose=0)
            return Path(result[0])
        return resolved


# Top-level keys whose texts or lists are concatenated (parent first,
# duplicates dropped) when inherited; every other list is replaced.
_CONCATENATED_KEYS = frozenset({
    "datalog_init", "builtins", "downloads", "ontologies",
    "assistant_examples", "solver_mixins",
    "python_init", "acknowledgements",
    "assistant_guidance", "materialised",
})
# Keys whose value is a list, or a single item standing for a list of one.
_LIST_KEYS = frozenset({"python_init"})
# Keys describing the engine itself, never inherited.
_NON_INHERITED_KEYS = frozenset({"extends", "abstract"})


def _extends(raw: Optional[Dict[str, Any]]) -> List[str]:
    """The engines that the engine configuration *raw* extends."""
    bases = (raw or {}).get("extends", [])
    return [bases] if isinstance(bases, str) else bases


def _concatenate(inherited, value):
    """Return *value* after *inherited*, if both are texts or lists."""
    if not (inherited and value):
        return value
    if isinstance(value, str):
        return inherited.rstrip("\n") + "\n" + value
    return list(inherited) + [v for v in value if v not in inherited]


def _without_nulls(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Return *mapping* without its entries set to ``None``, recursively."""
    return {
        k: _without_nulls(v) if isinstance(v, dict) else v
        for k, v in mapping.items() if v is not None
    }


def _merge_engine_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge engine *configs*, each over the previous ones.

    * mappings (``atlases``, ``predicates``, ...) are merged recursively
      by :meth:`OmegaConf.merge`, and an entry set to ``null`` removes the
      inherited one;
    * the values of :data:`_CONCATENATED_KEYS` are concatenated (see
      :func:`_concatenate`);
    * any other value replaces the inherited one.
    """
    configs = [
        {
            k: [v] if k in _LIST_KEYS and isinstance(v, str) else v
            for k, v in c.items() if k not in _NON_INHERITED_KEYS
        }
        for c in configs
    ]
    merged = OmegaConf.to_container(OmegaConf.merge(*configs))
    for key in _CONCATENATED_KEYS:
        values = [c[key] for c in configs if key in c]
        if values:
            merged[key] = functools.reduce(_concatenate, values)
    return _without_nulls(merged)


def _linearized(
    engines: Dict[str, Dict[str, Any]],
    name: str,
    _stack: Tuple[str, ...] = (),
) -> List[str]:
    """
    Return *name* after its bases, depth first in the order of their
    ``extends``, each engine once: a base two of them extend is merged
    once, where it is first reached.
    """
    if name in _stack:
        chain = " -> ".join(_stack + (name,))
        raise ValueError(f"Cyclic engine inheritance: {chain}")
    if name not in engines:
        available = ", ".join(engines.keys())
        raise ValueError(
            f"Unknown engine: {name!r}. Available engines: {available}"
        )
    order = []
    for base in _extends(engines[name]):
        for engine in _linearized(engines, base, _stack + (name,)):
            if engine not in order:
                order.append(engine)
    return order + [name]


def resolve_engine_config(
    engines: Dict[str, Dict[str, Any]],
    name: str,
) -> Dict[str, Any]:
    """
    Return the configuration of *name* with all ``extends`` resolved: the
    configurations of its bases and its own, merged in the order of
    :func:`_linearized`.

    Parameters
    ----------
    engines :
        The raw ``engines`` mapping of an engine YAML file.
    name :
        Engine (or abstract base) to resolve.

    Raises
    ------
    ValueError
        If *name* or one of its bases is unknown, or the ``extends``
        chain is cyclic.

    """
    return _with_kernel_radius(_merge_engine_configs(*(
        engines[engine] or {} for engine in _linearized(engines, name)
    )))


def _with_kernel_radius(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return *config* with its ``kernel_radius_mm``, if it has one, written
    where its texts say ``{kernel_radius_mm}`` (the descriptions, the
    guidance and the examples of the assistant), and as the ``radius_mm``
    of the activations of its atlases that do not set theirs.
    """
    radius = config.get("kernel_radius_mm")
    if radius is None:
        return config
    for atlas in (config.get("atlases") or {}).values():
        if isinstance(atlas.get("activated"), dict):
            atlas["activated"].setdefault("radius_mm", radius)

    def fill(value):
        if isinstance(value, str):
            return value.replace("{kernel_radius_mm}", f"{radius:g}")
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        if isinstance(value, list):
            return [fill(v) for v in value]
        return value

    return fill(config)


def kernel_radius_voxels(cfg: Dict[str, Any], mask) -> float:
    """
    Return the ``kernel_radius_mm`` of the engine configuration *cfg* in
    voxels of the grid of *mask*, whose voxels are cubes.
    """
    return cfg["kernel_radius_mm"] / abs(float(mask.affine[0, 0]))


@functools.lru_cache(maxsize=None)
def _resolved_config(path: Path, name: str) -> Dict[str, Any]:
    """
    Return the configuration of the engine *name* of the engines file
    *path*, composed with its files and its ``extends`` resolved.

    It is kept for the next calls: copy it before modifying it.
    """
    config = OmegaConf.to_container(_composed_config(path), resolve=True)
    return resolve_engine_config(config["engines"], name)


def _is_abstract(engines: Dict[str, Dict[str, Any]], name: str) -> bool:
    return bool((engines[name] or {}).get("abstract", False))


def list_engine_names(yaml_path: Optional[Path] = None) -> List[str]:
    """
    Return the names of all registered, non-abstract engines.

    Parameters
    ----------
    yaml_path :
        Path to an engine YAML file.  Defaults to the built-in
        ``engines/engines.yaml``.

    """
    engines = _load_yaml_config(yaml_path).get("engines", {})
    return sorted(n for n in engines if not _is_abstract(engines, n))


def get_engine_config(
    name: str, yaml_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Return the YAML configuration dict for a single engine.

    Inherited (``extends``) configuration is already merged in.

    Parameters
    ----------
    name :
        Engine name (key in the YAML ``engines`` dict).
    yaml_path :
        Path to an engine YAML file.  Defaults to the built-in
        ``engines/engines.yaml``.

    Raises
    ------
    ValueError
        If *name* is not a registered, non-abstract engine.

    """
    engines = _load_yaml_config(yaml_path).get("engines", {})
    if name in engines and _is_abstract(engines, name):
        raise ValueError(
            f"Engine {name!r} is abstract and can only be extended"
        )
    if yaml_path is None:
        return copy.deepcopy(_resolved_config(ENGINES_YAML, name))
    return resolve_engine_config(engines, name)


def embeddings_owner(
    name: str, entry: str, yaml_path: Optional[Path] = None
) -> str:
    """
    Return the engine whose ``embeddings`` directory holds the caches of
    the ``text_embeddings`` entry *entry* of the engine *name*: the most
    basic non-abstract engine of its ``extends`` chain, itself included,
    whose resolved entry is the same.
    """
    engines = _load_yaml_config(yaml_path).get("engines", {})

    def resolved(engine):
        config = resolve_engine_config(engines, engine)
        return (config.get("text_embeddings") or {}).get(entry)

    mine = resolved(name)
    return next(
        engine for engine in _linearized(engines, name)
        if not _is_abstract(engines, engine) and resolved(engine) == mine
    )


def show_engines(yaml_path: Optional[Path] = None) -> None:
    """
    Print a formatted description of all available engines.

    Parameters
    ----------
    yaml_path :
        Path to an engine YAML file.  Defaults to the built-in
        ``engines/engines.yaml``.

    """
    engines = _load_yaml_config(yaml_path).get("engines", {})
    print("Available engines:\n")
    for name in list_engine_names(yaml_path):
        cfg = resolve_engine_config(engines, name)
        desc = cfg.get("description", "").replace("\n", " ").strip()
        print(f"  {name}")
        if desc:
            print(f"      {desc}")
        print()


def get_predicates(
    name: str, yaml_path: Optional[Path] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Return the predicate metadata dict for an engine from its YAML config.

    Combines the ``predicates`` section with metadata harvested from the
    ``relations`` section (each relation entry may carry ``name`` and
    ``description`` fields).

    Parameters
    ----------
    name :
        Engine name.
    yaml_path :
        Path to an engine YAML file.  Defaults to the built-in
        ``engines/engines.yaml``.

    """
    cfg = get_engine_config(name, yaml_path)
    predicates = _declared_predicates(cfg)

    for rel_key, rel_cfg in cfg.get("relations", {}).items():
        if isinstance(rel_cfg, str):
            continue
        _merge_predicate_metadata(
            predicates,
            rel_cfg.get("name", rel_key),
            rel_cfg.get("description", ""),
        )

    for ch_name, ch_cfg in (
        *cfg.get("probabilistic_choice", {}).items(),
        *cfg.get("resamplings", {}).items(),
    ):
        _merge_predicate_metadata(
            predicates,
            ch_name,
            ch_cfg.get("description", ""),
        )

    for atl_name, atl_params in cfg.get("atlases", {}).items():
        pred_name = atl_params.get("predicate_name", atl_name)
        _merge_predicate_metadata(
            predicates,
            pred_name,
            atl_params.get("description", ""),
            default_desc=f"{atl_name} atlas regions",
        )
        # Probabilistic atlases also register a probability predicate
        kind = atl_params.get("kind", atl_name)
        if _ATLAS_REGISTRY.get(kind, {}).get("probabilistic"):
            prob_name = atl_params.get(
                "prob_predicate_name", f"{pred_name}_prob"
            )
            prob_desc = atl_params.get(
                "prob_description",
                f"Raw probabilities for {atl_name} atlas components",
            )
            _merge_predicate_metadata(predicates, prob_name, prob_desc)

    for tpl_name, tpl_params in cfg.get("templates", {}).items():
        pred_name = tpl_params.get("predicate")
        if pred_name:
            _merge_predicate_metadata(
                predicates,
                pred_name,
                tpl_params.get("description", ""),
                default_desc=f"Voxels inside the {tpl_name} template mask",
            )

    return predicates


class Argument(NamedTuple):
    """
    An argument of a predicate: an entity of a *sort* over *columns*.

    A voxel is one argument of sort ``voxel`` over the columns ``i, j,
    k``; *type* names the type of the values of its columns.
    """

    sort: str
    columns: Tuple[str, ...]
    type: str = ""


class Sort(NamedTuple):
    """
    A sort of entities an engine declares once, in its ``sorts`` section.

    Its entities span *columns*, whose values are of the *type*; a sort of
    N > 1 columns spans N columns of its predicates' arguments.

    The *space* of a sort of points tells what its columns are: ``voxel``
    for the indices ``(i, j, k)`` of a grid, ``mm`` for coordinates
    ``(x, y, z)`` in millimetres in the space of the engine's template,
    ``""`` otherwise. The *grid* of a sort of voxels is the grid it
    indexes: that of the engine's template (see :func:`build_engine`)
    when ``""`` or ``template``, else that of the atlas of this name.
    The *atlas* of a sort of region labels is the atlases they name the
    regions of, ones the engine loads: ``.view`` paints the regions of a
    result on the grid of the first (see :func:`atlas_label_values`).
    """

    name: str
    columns: Tuple[str, ...]
    type: str = ""
    description: str = ""
    space: str = ""
    grid: str = ""
    atlas: Tuple[str, ...] = ()


SORT_SPACES = ("voxel", "mm")

# The grid of the engine's template, which the voxels of a sort index
# unless it names another grid.
TEMPLATE_GRID = "template"


def engine_grid_names(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    """
    Return the names of the grids of the engine *cfg*.

    They are the template's and those of the atlases it loads.
    """
    return (TEMPLATE_GRID, *(cfg.get("atlases") or {}))


def _sort_grid(name: str, info: Dict[str, Any], grids) -> str:
    """
    Return the grid the sort *name* declared by *info* indexes, or "".

    Only a sort of ``space: voxel`` names a grid, one of *grids*.
    """
    grid = str(info.get("grid", ""))
    if grid and info.get("space") != "voxel":
        raise ValueError(
            f"sort {name!r} names the grid {grid!r}; only a sort of "
            "space: voxel indexes a grid"
        )
    if grid and grid not in grids:
        raise ValueError(
            f"sort {name!r} names the grid {grid!r}; the grids of the "
            f"engine are {', '.join(grids)}"
        )
    return grid


def _sort_atlas(name: str, info: Dict[str, Any], atlases) -> Tuple[str, ...]:
    """
    Return the atlases whose regions the sort *name* declared by *info*
    labels, or ().

    Only a sort of one column and no space labels the regions of atlases,
    of *atlases*: one, ``atlas: tian``, or several, ``atlas: [schaefer400,
    tian]``.
    """
    atlas = info.get("atlas") or ()
    atlas = (atlas,) if isinstance(atlas, str) else tuple(map(str, atlas))
    if atlas and (info.get("space") or len(info.get("columns", ())) != 1):
        raise ValueError(
            f"sort {name!r} names the atlas {', '.join(atlas)}; only a sort "
            "of one column and no space labels the regions of an atlas"
        )
    unknown = [a for a in atlas if a not in atlases]
    if unknown:
        raise ValueError(
            f"sort {name!r} names the atlas {', '.join(unknown)}; the "
            f"atlases of the engine are {', '.join(atlases) or 'none'}"
        )
    return atlas


def _declared_sort(
    name: str, info: Dict[str, Any], grids=(TEMPLATE_GRID,)
) -> Sort:
    """
    Return the sort *name* declared by *info*, checking its space.

    Its grid, if any, is one of *grids*, and its atlas one of them but
    the template's.
    """
    space = str(info.get("space", ""))
    if space and space not in SORT_SPACES:
        raise ValueError(
            f"sort {name!r} declares the space {space!r}; a space is "
            f"one of {', '.join(SORT_SPACES)}"
        )
    return Sort(
        name, tuple(info["columns"]), str(info.get("type", "")),
        str(info.get("description", "")).strip(), space,
        _sort_grid(name, info, grids),
        _sort_atlas(
            name, info, tuple(g for g in grids if g != TEMPLATE_GRID)
        ),
    )


def _declared_sorts(cfg: Dict[str, Any]) -> Dict[str, Sort]:
    """Return the sorts the engine *cfg* declares, by name."""
    grids = engine_grid_names(cfg)
    return {
        name: _declared_sort(name, info, grids)
        for name, info in (cfg.get("sorts") or {}).items()
    }


def get_sorts(name: str, yaml_path: Optional[Path] = None) -> Dict[str, Sort]:
    """Return the sorts an engine declares, by name."""
    return _declared_sorts(get_engine_config(name, yaml_path))


def _resolved_argument(
    name: str, argument: Any, sorts: Dict[str, Sort]
) -> Dict[str, Any]:
    """
    Return the *argument* of the predicate *name* with its columns and type.

    A sort's name alone, or ``{sort: …}`` without columns, references a
    declared sort, whose columns and type it takes; declared columns or
    type override the sort's.
    """
    if isinstance(argument, str):
        argument = {"sort": argument}
    sort = sorts.get(argument["sort"])
    if sort is None and "columns" not in argument:
        raise ValueError(
            f"predicate {name!r} references the sort {argument['sort']!r}, "
            f"which the engine does not declare"
        )
    if sort is None:
        return dict(argument)
    return {"columns": list(sort.columns), "type": sort.type, **argument}


def _declared_predicate(
    name: str, info: Dict[str, Any], sorts: Dict[str, Sort]
) -> Dict[str, Any]:
    """
    Return the metadata *info* of *name* completed from its arguments.

    When *info* declares ``arguments``, each a sort of *sorts* or a
    ``{sort, columns, type}``, its ``arguments`` are completed with
    their columns and type, its ``columns`` are theirs in order, its
    ``arity`` their number of columns and its ``entities`` their number;
    declared ``columns`` or ``arity`` must agree with them.
    """
    info = dict(info or {})
    if not info.get("arguments"):
        return info
    arguments = [
        _resolved_argument(name, argument, sorts)
        for argument in info["arguments"]
    ]
    columns = [
        column for argument in arguments for column in argument["columns"]
    ]
    if list(info.get("columns", columns)) != columns:
        raise ValueError(
            f"predicate {name!r} declares the columns {info['columns']} "
            f"but its arguments span {columns}"
        )
    if info.get("arity", len(columns)) != len(columns):
        raise ValueError(
            f"predicate {name!r} declares the arity {info['arity']} "
            f"but its arguments span {len(columns)} columns"
        )
    info.update(
        arguments=arguments, columns=columns, arity=len(columns),
        entities=len(arguments),
    )
    return info


def _declared_predicates(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return the ``predicates`` of the engine *cfg*, completed."""
    sorts = _declared_sorts(cfg)
    return {
        name: _declared_predicate(name, info, sorts)
        for name, info in (cfg.get("predicates") or {}).items()
    }


def _check_widths(pname: str, arguments, widths: Dict[str, int]) -> None:
    """
    Check each of the *arguments* of *pname* spans its sort's width.

    *widths* holds the number of columns of each sort met so far.
    """
    for argument in arguments:
        width = widths.setdefault(argument.sort, len(argument.columns))
        if width != len(argument.columns):
            raise ValueError(
                f"sort {argument.sort!r} spans {width} columns elsewhere "
                f"but {len(argument.columns)} in {pname!r}"
            )


def get_signatures(
    name: str, yaml_path: Optional[Path] = None
) -> Dict[str, Tuple[Argument, ...]]:
    """
    Return the arguments of the predicates of an engine, by predicate.

    Only the predicates declaring their ``arguments`` are returned. A
    sort spans the same number of columns wherever it appears, and as
    many as the engine declares for it, or a :class:`ValueError` is
    raised.
    """
    signatures = {}
    widths = {
        sort.name: len(sort.columns)
        for sort in get_sorts(name, yaml_path).values()
    }
    for pname, info in get_predicates(name, yaml_path).items():
        arguments = tuple(
            Argument(
                arg["sort"], tuple(arg["columns"]), str(arg.get("type", ""))
            )
            for arg in info.get("arguments") or ()
        )
        _check_widths(pname, arguments, widths)
        if arguments:
            signatures[pname] = arguments
    return signatures


def get_euclidean_join_settings(
    name: str, yaml_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Return the settings of the Euclidean join an engine changes.

    They are the ``euclidean_join`` mapping of the engine, merged with that
    of the engines it extends: settings of
    :class:`~neurolang.utils.euclidean_join_settings.JoinSettings`, as
    ``kdtree_chunk_pairs``.
    """
    cfg = get_engine_config(name, yaml_path)
    return dict(cfg.get("euclidean_join") or {})


def get_acknowledgements(
    name: str, yaml_path: Optional[Path] = None
) -> List[str]:
    """Return the acknowledgements of the data of an engine (its own and
    those of the engines it extends): a text per source, with its
    citation."""
    cfg = get_engine_config(name, yaml_path)
    return [" ".join(str(text).split())
            for text in cfg.get("acknowledgements") or ()]


def get_probabilistic_predicates(
    name: str, yaml_path: Optional[Path] = None
) -> frozenset:
    """Return the predicates of an engine declared with a probability."""
    return frozenset(
        pname for pname, info in get_predicates(name, yaml_path).items()
        if info.get("probability")
    )


# ---------------------------------------------------------------------------
# Template loading
# ---------------------------------------------------------------------------

_NILEARN_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "brain_mask": {
        "func": "load_mni152_brain_mask",
        "kind": "mask",
    },
    "gm_mask": {
        "func": "load_mni152_gm_mask",
        "kind": "mask",
    },
    "wm_mask": {
        "func": "load_mni152_wm_mask",
        "kind": "mask",
    },
    "template": {
        "func": "load_mni152_template",
        "kind": "anatomical",
    },
    "gm_template": {
        "func": "load_mni152_gm_template",
        "kind": "anatomical",
    },
    "wm_template": {
        "func": "load_mni152_wm_template",
        "kind": "anatomical",
    },
}


def _register_template_predicate(nl, img, pred_name):
    """Register ``pred_name(i, j, k)`` from all non-zero voxels of *img*."""
    data = np.asanyarray(img.dataobj)
    mask = data > 0
    if not mask.any():
        mask = data > data.min()  # fallback for masks with negative values
    coords = np.argwhere(mask)
    nl.add_tuple_set(coords, name=pred_name)


def _fetch_nilearn_template(
    nl, tpl_name: str, params: dict, data_dir: Path
) -> None:
    """
    Download a template via nilearn and optionally register a voxel predicate.

    Parameters
    ----------
    nl :
        Engine instance.
    tpl_name :
        YAML key for this template entry.
    params :
        Template config with keys:

        * ``variant`` — one of the keys in ``_NILEARN_TEMPLATES``
        * ``resolution`` — mm resolution (1 or 2, default 2; only for
          anatomical variants)
        * ``predicate`` — optional name for a ``(i, j, k)`` voxel set
          from non-zero mask voxels
    data_dir :
        Data cache directory.  Note that nilearn's ``load_mni152_*``
        functions use their own global cache (``~/nilearn_data``) rather
        than this path.
    """
    variant = params.get("variant", "brain_mask")
    info = _NILEARN_TEMPLATES.get(variant)
    if info is None:
        raise ValueError(
            f"Unknown nilearn template variant {variant!r}. "
            f"Available: {', '.join(sorted(_NILEARN_TEMPLATES))}"
        )

    kwargs: Dict[str, Any] = {}
    if info["kind"] == "anatomical":
        kwargs["resolution"] = params.get("resolution", 2)
    elif variant in ("brain_mask", "gm_mask", "wm_mask"):
        kwargs["resolution"] = params.get("resolution")

    img = getattr(_nilearn_datasets(), info["func"])(**kwargs)

    pred_name = params.get("predicate")
    if pred_name:
        _register_template_predicate(nl, img, pred_name)


def _fetch_templateflow_template(
    nl, tpl_name: str, params: dict
) -> None:
    """
    Download a template via TemplateFlow.

    Optionally registers a voxel predicate.
    Requires the ``templateflow`` Python package.

    """
    try:
        from templateflow import api as tflow
    except ImportError:
        raise ImportError(
            "The 'templateflow' source requires the `templateflow` package. "
            "Install it with: pip install templateflow"
        )

    tpl_id = params.get("template")
    if not tpl_id:
        raise ValueError(
            f"TemplateFlow entry {tpl_name!r} is missing the required "
            f"'template' field (e.g. 'MNI152NLin2009cAsym')."
        )

    resolution = params.get("resolution")
    suffix = params.get("suffix", "T1w")

    kwargs: Dict[str, Any] = dict(suffix=suffix)
    if resolution is not None:
        kwargs["resolution"] = resolution

    # templateflow.api.get() returns a Path to the downloaded file
    tpl_path = tflow.get(tpl_id, **kwargs)
    if tpl_path is None:
        raise FileNotFoundError(
            f"TemplateFlow template {tpl_id!r} (suffix={suffix}, "
            f"resolution={resolution}) could not be resolved."
        )

    pred_name = params.get("predicate")
    if pred_name:
        img = nib.load(str(tpl_path))
        _register_template_predicate(nl, img, pred_name)


def _load_template(
    nl, tpl_name: str, params: dict, data_dir: Path
) -> None:
    """
    Download a neuroimaging template and optionally register a voxel predicate.

    Dispatches to the backend named by *params['source']* (``nilearn`` or
    ``templateflow``).

    """
    source = params.get("source", "nilearn")
    if source == "nilearn":
        _fetch_nilearn_template(nl, tpl_name, params, data_dir)
    elif source == "templateflow":
        _fetch_templateflow_template(nl, tpl_name, params)
    else:
        raise ValueError(
            f"Unknown template source {source!r}. "
            f"Supported: 'nilearn', 'templateflow'."
        )


# ---------------------------------------------------------------------------
# Atlas helpers
# ---------------------------------------------------------------------------

def _fetch_atlas_difumo(**kwargs):
    return _nilearn_datasets().fetch_atlas_difumo(**kwargs)


def _atlas_fetcher(kind: str) -> Callable[..., Any]:
    """The fetcher of the deterministic atlas *kind*, as ``.load_atlas(name,
    kind=...)`` fetches it (:data:`neurolang.atlases.FETCHERS`), imported
    when called: ``neurolang.atlases`` imports pandas."""

    def fetch(**kwargs):
        from neurolang.atlases import FETCHERS

        return FETCHERS[kind](**kwargs)

    return fetch


_ATLAS_REGISTRY = {
    **{
        kind: {"fetch": _atlas_fetcher(kind), "probabilistic": False}
        for kind in ("destrieux", "schaefer", "tian")
    },
    "difumo": {
        "fetch": _fetch_atlas_difumo,
        "probabilistic": True,
    },
}


def _register_grid(nl, name: str, img) -> None:
    """
    Register the grid of the image *img* as the grid *name* of *nl*.

    The voxel indices of a sort naming the grid (``grid: name``) index
    it: ``.save`` writes them with its shape and affine.
    """
    if getattr(nl, "grids", None) is None:
        nl.grids = {}
    nl.grids[name] = img


def _register_colours(nl, name: str, colours) -> None:
    """Register the colours of the atlas *name* of *nl*, ``(value,
    "#rrggbb")`` pairs, those its authors gave its regions."""
    if getattr(nl, "atlas_colours", None) is None:
        nl.atlas_colours = {}
    nl.atlas_colours[name] = {int(value): colour for value, colour in colours}


def atlas_colours(nl, name: str) -> Dict[int, str]:
    """
    Return the colour, ``#rrggbb``, of each value labelling a region of
    the atlas *name* of *nl* in the image of its grid, as its authors
    coloured it; ``{}`` for an atlas without colours.
    """
    return (getattr(nl, "atlas_colours", None) or {}).get(name, {})


def atlas_label_values(nl, name: str) -> Dict[str, List[int]]:
    """
    Return the values labelling each region of the atlas *name* of *nl*
    in the image of its grid (``nl.grids[name]``), by region name.

    The names are those of the atlas's relation, ``{}`` for an atlas the
    engine did not load: the atlas is the one *nl* records, by name
    (``nl.atlases``, :class:`~neurolang.atlases.Atlas`).
    """
    atlas = (getattr(nl, "atlases", None) or {}).get(name)
    return {} if atlas is None else atlas.label_values()


def _peak_neighbourhoods(img, peaks_mm, studies, radius_mm, chunk):
    """
    Yield the labelled voxels of the atlas image *img* within *radius_mm*
    of the *peaks_mm* of the *studies*, for chunks of about *chunk* peaks
    of whole studies: their values in the image, their flat indices, the
    study of the peak and the distance to it, in millimetres through the
    affine of the image, so the atlas's grid need not be that of the peaks.
    """
    affine = img.affine
    inverse = np.linalg.inv(affine)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    reach = np.ceil(radius_mm / spacing).astype(int) + 1
    # the image padded by twice the reach: the voxels within the reach of
    # a peak within the reach of the image are in it
    data = np.pad(np.asanyarray(img.dataobj).astype(np.int64), [
        (2 * r, 2 * r) for r in reach
    ])
    offsets = np.stack(np.meshgrid(
        *(np.arange(-r, r + 1) for r in reach), indexing="ij"
    ), -1).reshape(-1, 3)
    # those that can be within the radius of a peak, half a voxel's
    # diagonal at most from the centre of its voxel, and their millimetres
    steps = offsets @ affine[:3, :3].T
    keep = np.linalg.norm(steps, axis=1) <= (
        radius_mm + np.linalg.norm(affine[:3, :3] @ [0.5, 0.5, 0.5])
    )
    jumps = offsets[keep] @ [data.shape[1] * data.shape[2], data.shape[2], 1]
    steps = steps[keep]
    order = np.argsort(studies, kind="stable")
    peaks_mm = np.asarray(peaks_mm, dtype=float)[order]
    studies = np.asarray(studies)[order]
    centres = np.round(nib.affines.apply_affine(inverse, peaks_mm))
    near = np.all((centres >= -reach) & (centres < data.shape - 3 * reach), 1)
    peaks_mm, studies, centres = peaks_mm[near], studies[near], centres[near]
    firsts = np.flatnonzero(np.r_[True, studies[1:] != studies[:-1]])
    bounds = np.r_[np.unique(firsts[np.searchsorted(
        firsts, np.arange(0, len(studies), chunk), side="right"
    ) - 1]), len(studies)]
    for start, stop in zip(bounds[:-1], bounds[1:]):
        shift = (
            nib.affines.apply_affine(affine, centres[start:stop])
            - peaks_mm[start:stop]
        )
        # |step + shift|², with a product of matrices
        squared = (steps ** 2).sum(1) + (
            (shift ** 2).sum(1)[:, None] + 2 * shift @ steps.T
        )
        peak, offset = np.nonzero(squared <= radius_mm ** 2)
        flat = np.ravel_multi_index(
            tuple((centres[start:stop] + 2 * reach).astype(int).T), data.shape
        )[peak] + jumps[offset]
        values = data.ravel()[flat]
        labelled = values > 0
        peak, offset = peak[labelled], offset[labelled]
        yield (
            values[labelled], flat[labelled], studies[start:stop][peak],
            np.sqrt(np.abs(squared[peak, offset])),
        )


def atlas_activation(
    img, label_names: dict, peaks_mm: np.ndarray, studies: np.ndarray,
    radius_mm: float = 3.0, chunk: int = 4096,
) -> List[Tuple[str, Any]]:
    """
    Return the ``(label, study)`` pairs of the studies activating the
    regions of the atlas image *img*: one of their peaks is within
    *radius_mm* of the centre of a voxel of the region.

    *peaks_mm* are the peaks' MNI coordinates in millimetres, of the
    *studies*, and *label_names* names the values of the image (see
    :func:`_peak_neighbourhoods`).
    """
    pairs = set()
    for values, _, owners, _ in _peak_neighbourhoods(
        img, peaks_mm, studies, radius_mm, chunk
    ):
        pairs.update(zip(values.tolist(), owners.tolist()))
    return sorted(
        (label_names[value], study) for value, study in pairs
        if value in label_names
    )


def atlas_coverage(
    img, label_names: dict, peaks_mm: np.ndarray, studies: np.ndarray,
    fwhm_mm: float = 10.0, threshold: float = 1e-3, chunk: int = 4096,
) -> "pd.DataFrame":
    """
    Return how much the studies cover the regions of the atlas image *img*,
    the rows ``(probability, label, study)`` of at least *threshold*.

    A study activates a voxel v by max over its peaks p of
    exp(-|v - p|² / 2σ²), a Gaussian kernel of *fwhm_mm*, σ = fwhm_mm /
    √(8 ln 2), truncated at 3σ; it covers a region by the mean of its
    activation over the voxels of the region. Arguments are those of
    :func:`atlas_activation`.
    """
    import pandas as pd

    sigma = fwhm_mm / np.sqrt(8 * np.log(2))
    sizes = np.bincount(np.asanyarray(img.dataobj).astype(np.int64).ravel())
    found = []
    for values, voxels, owners, distances in _peak_neighbourhoods(
        img, peaks_mm, studies, 3 * sigma, chunk
    ):
        if not len(values):
            continue
        # the max over the peaks of each study at each voxel, then the sum
        # over the voxels of each region; the voxels come by study, by peak
        # and in order near each peak: a stable sort merges these runs
        change = np.r_[True, owners[1:] != owners[:-1]]
        names, codes = owners[change], np.cumsum(change) - 1
        key = codes * (voxels.max() + 1) + voxels
        order = np.argsort(key, kind="stable")
        starts = np.flatnonzero(np.diff(key[order], prepend=-1))
        first = order[starts]
        nearest = np.minimum.reduceat(distances[order], starts)
        pairs, pair = np.unique(
            codes[first] * len(sizes) + values[first], return_inverse=True
        )
        found.append(pd.DataFrame({
            "value": pairs % len(sizes), "study": names[pairs // len(sizes)],
            "activation": np.bincount(
                pair, np.exp(-nearest.astype(float) ** 2 / (2 * sigma ** 2))
            ),
        }))
    found = pd.concat(found) if found else pd.DataFrame(
        columns=["value", "study", "activation"]
    )
    found["activation"] /= sizes[found["value"].to_numpy(dtype=int)]
    found = found[
        (found["activation"] >= threshold)
        & found["value"].isin(list(label_names))
    ]
    return pd.DataFrame({
        "probability": found["activation"].to_numpy(dtype=float),
        "label": found["value"].map(label_names).to_numpy(dtype=str),
        "study": found["study"].to_numpy(),
    })


def cached_atlas_activation(
    cache_dir, img, label_names: dict, peaks_mm: np.ndarray,
    studies: np.ndarray, radius_mm: float = 3.0,
):
    """
    Return the pairs of :func:`atlas_activation`, kept in *cache_dir*, as
    a frame of ``label`` and ``study`` (read as arrays, not rebuilt as
    a list of tuples).

    They take about 15 s per atlas to find and depend only on the atlas
    image, its labels, the peaks, their studies and the radius, which
    name the file they are kept in: a change of any of them finds another
    file, or none and finds the pairs again (see
    :mod:`neurolang_apps.utils.engine_cache`).
    """
    key = engine_cache.digest(
        float(radius_mm), engine_cache.image_digest(img),
        _label_items(label_names),
        np.asarray(peaks_mm, dtype=float), np.asarray(studies),
    )

    def find():
        pairs = atlas_activation(
            img, label_names, peaks_mm, studies, radius_mm
        )
        names, codes = np.unique(
            [name for name, _ in pairs], return_inverse=True
        )
        return {
            "names": names.astype(str), "codes": codes.astype(np.int32),
            "studies": np.array([study for _, study in pairs]),
        }

    arrays = engine_cache.keep_arrays(cache_dir, "atlas_activation", key, find)
    import pandas as pd

    return pd.DataFrame({
        "label": arrays["names"][arrays["codes"]],
        "study": arrays["studies"],
    })


def cached_atlas_coverage(
    cache_dir, img, label_names: dict, peaks_mm: np.ndarray,
    studies: np.ndarray, fwhm_mm: float = 10.0, threshold: float = 1e-3,
):
    """
    Return the rows of :func:`atlas_coverage`, kept in *cache_dir* as the
    pairs of :func:`cached_atlas_activation` are, by what they depend on.
    """
    key = engine_cache.digest(
        float(fwhm_mm), float(threshold), engine_cache.image_digest(img),
        _label_items(label_names),
        np.asarray(peaks_mm, dtype=float), np.asarray(studies),
    )

    def find():
        rows = atlas_coverage(
            img, label_names, peaks_mm, studies, fwhm_mm, threshold
        )
        names, codes = np.unique(rows["label"], return_inverse=True)
        return {
            "names": names.astype(str), "codes": codes.astype(np.int32),
            "studies": np.array(rows["study"].tolist()),
            "probabilities": rows["probability"].to_numpy(np.float32),
        }

    import pandas as pd

    arrays = engine_cache.keep_arrays(cache_dir, "atlas_coverage", key, find)
    return pd.DataFrame({
        "probability": arrays["probabilities"].astype(float),
        "label": arrays["names"][arrays["codes"]],
        "study": arrays["studies"],
    })


def _relation_frame(nl, name: str):
    """Return the rows of the stored relation *name* of *nl*, as a frame."""
    import pandas as pd

    relation = nl.symbol_table[name].value
    relation = relation.unwrap() if hasattr(relation, "unwrap") else relation
    if hasattr(relation, "as_pandas_dataframe"):
        return relation.as_pandas_dataframe()
    return pd.DataFrame(list(relation))


def _register_atlas_activation(
    nl, labels: dict, img, settings: dict, pred_name: str, cache_dir=None
) -> None:
    """
    Register ``{predicate_name}(label, study)``, the studies activating
    each region of the atlas (see :func:`atlas_activation`), from the
    peaks in millimetres of the relation ``peaks`` (``x, y, z, study``),
    ``peak_mni`` by default, within ``radius_mm`` (3 by default). With a
    *cache_dir* the pairs are kept there (:func:`cached_atlas_activation`),
    and while the engine is built, as a table read mapped
    (:func:`~neurolang_apps.utils.engine_cache.keep_table`).
    """
    import pandas as pd

    peaks = _relation_frame(nl, settings.get("peaks", "peak_mni"))
    find = atlas_activation if cache_dir is None else functools.partial(
        cached_atlas_activation, cache_dir
    )
    radius = float(settings.get("radius_mm", 3))
    pairs = engine_cache.keep_table(
        nl.program_ir, "atlas_activation", [peaks],
        lambda: (engine_cache.image_digest(img), _label_items(labels), radius),
        lambda: pd.DataFrame(find(
            img, labels, peaks.iloc[:, :3].to_numpy(dtype=float),
            peaks.iloc[:, 3].to_numpy(), radius,
        ), columns=["label", "study"]),
    )
    name = settings.get("predicate_name", f"{pred_name}_activated")
    nl.add_tuple_set(pairs, name=name)
    nl.symbol_table[name].value.might_have_duplicates = False


def _register_atlas_coverage(
    nl, labels: dict, img, settings: dict, pred_name: str, cache_dir=None
) -> None:
    """
    Register ``{predicate_name}(label, study)``, by default
    ``{pred_name}_covered``, the probabilistic facts of how much each study
    covers each region of the atlas (see :func:`atlas_coverage`), with a
    kernel of ``fwhm_mm`` (10) and the rows of at least ``threshold``
    (0.001), from the peaks as :func:`_register_atlas_activation`, and
    kept as it.
    """
    peaks = _relation_frame(nl, settings.get("peaks", "peak_mni"))
    find = atlas_coverage if cache_dir is None else functools.partial(
        cached_atlas_coverage, cache_dir
    )
    fwhm = float(settings.get("fwhm_mm", 10))
    threshold = float(settings.get("threshold", 1e-3))
    rows = engine_cache.keep_table(
        nl.program_ir, "atlas_coverage", [peaks],
        lambda: (engine_cache.image_digest(img), _label_items(labels), fwhm,
                 threshold),
        lambda: find(
            img, labels, peaks.iloc[:, :3].to_numpy(dtype=float),
            peaks.iloc[:, 3].to_numpy(), fwhm, threshold,
        ),
    )
    nl.add_probabilistic_facts_from_tuples(
        rows, name=settings.get("predicate_name", f"{pred_name}_covered")
    )


def _register_atlas_points(nl, atlas, settings: dict) -> None:
    """
    Register ``{predicate_name}(x, y, z, label)``: the centre of every
    voxel of a region of *atlas*, in millimetres through its affine, with
    the name of its region (:meth:`~neurolang.atlases.Atlas.points`);
    stored, so that ``EUCLIDEAN`` joins it with a tree.
    """
    nl.add_tuple_set(
        engine_cache.keep_table(
            nl.program_ir, "atlas_points", [],
            lambda: (atlas.content_hash(),), atlas.points,
        ),
        name=settings["predicate_name"],
    )


def _label_items(labels: dict) -> list:
    """The values and names of the regions *labels*, sorted, to name the
    tables found from them."""
    return sorted((int(value), str(name)) for value, name in labels.items())


def _atlas_on_template(nl, atlas, cache_dir=None):
    """
    Return the *atlas* on the grid of the template of *nl*, resampled by
    nearest neighbour, so that its voxels (i, j, k) are those of ``voxel``
    and of the peaks (GH-1075); the *atlas* itself if *nl* has no template.
    The image is kept in *cache_dir*, by the atlas's voxels and the grid.
    """
    from neurolang.atlases import Atlas

    template = getattr(nl, "template", None)
    if template is None:
        return atlas
    image = engine_cache.keep_image(
        cache_dir, "atlas", engine_cache.digest(
            engine_cache.image_digest(atlas.image),
            engine_cache.grid_digest(template),
        ),
        lambda: _nilearn_image().resample_to_img(
            atlas.image, template, interpolation="nearest"
        ),
    )
    return Atlas(
        atlas.name, np.asanyarray(image.dataobj), image.affine, atlas.table,
        atlas.space, atlas.background, kind=atlas.kind, image=image,
    )


def _load_deterministic_atlas(
    nl, atlas_name: str, params: dict, data_dir: Path, cache_dir=None
) -> None:
    """
    Load a deterministic atlas (e.g. Destrieux, Schaefer) as engine
    predicates: ``{predicate_name}(label, region)``, with ``points`` its
    voxels in millimetres (see :func:`_register_atlas_points`), and with
    ``activated`` the studies activating each region (see
    :func:`_register_atlas_activation`) and with ``covered`` how much they
    cover it (see :func:`_register_atlas_coverage`), kept in *cache_dir* if
    there is one, which also remembers where the atlas is and its labels, so that nilearn
    is not imported to find them.
    """
    from neurolang.atlases import Atlas, label_colours, label_table

    kind = params.get("kind", atlas_name)
    info = _ATLAS_REGISTRY[kind]
    fetch_kw = {
        k: v for k, v in params.items()
        if k not in (
            "predicate_name", "activated", "covered", "points", "kind",
            "description",
        )
    }
    fetch_kw["data_dir"] = str(data_dir)

    def fetch():
        atl_data = info["fetch"](**fetch_kw)
        maps = Path(atl_data["maps"])
        table = label_table(atl_data["labels"])
        return {
            "maps": str(
                maps.relative_to(data_dir)
                if maps.is_relative_to(data_dir) else maps
            ),
            "labels": [
                [int(k), v] for k, v in zip(table["id"], table["name"])
            ],
            "colors": sorted(label_colours(
                atl_data.get("lut") if isinstance(atl_data, dict)
                else getattr(atl_data, "lut", None)
            ).items()),
        }

    found = engine_cache.keep_json(
        cache_dir, "fetched", engine_cache.digest(
            # what is kept: the place of the atlas (Destrieux's on the
            # MNI152 template since it was registered), its labels and colours
            atlas_name, "colours", "mni152", sorted(
                (k, repr(v)) for k, v in fetch_kw.items() if k != "data_dir"
            ),
        ), fetch,
    )
    maps = Path(data_dir) / found["maps"]
    if not maps.exists():  # the atlas was moved: ask for it again
        found = fetch()
        maps = Path(data_dir) / found["maps"]

    # A label of the look-up table may have no voxel in the image (the
    # medial walls of Destrieux): it is no region, as the background.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atlas = Atlas.from_labels(
            atlas_name, nib.load(str(maps)), found["labels"], "MNI152",
            normalise=True, kind=kind,
        )
        on_template = _atlas_on_template(nl, atlas, cache_dir)
    _register_grid(nl, atlas_name, on_template.image)
    _register_colours(nl, atlas_name, found.get("colors", ()))
    pred_name = params.get("predicate_name", atlas_name)
    nl.add_atlas_set(pred_name, on_template)
    # The points and the activations are in millimetres: those of the
    # atlas on its own grid, which may be finer than the template.
    if params.get("points"):
        _register_atlas_points(nl, atlas, params["points"])
    if params.get("activated"):
        _register_atlas_activation(
            nl, atlas.region_names(), atlas.image, params["activated"],
            pred_name, cache_dir,
        )
    if params.get("covered"):
        _register_atlas_coverage(
            nl, atlas.region_names(), atlas.image, params["covered"],
            pred_name, cache_dir,
        )


def _load_probabilistic_atlas(
    nl, atlas_name: str, params: dict, data_dir: Path
) -> None:
    """
    Load a probabilistic atlas (e.g. DiFuMo) as engine predicates.

    Registers two predicates:

    * ``{predicate_name}(component, region)`` — binary regions obtained by
      thresholding each probability map (default threshold 0.5).
    * ``{prob_predicate_name}(component, i, j, k, prob)`` — the raw
      probability value at each voxel for each component (filtered by
      ``prob_threshold``, default 0.01, to keep the set size manageable).

    """
    from neurolang.atlases import label_name

    info = _ATLAS_REGISTRY[params.get("kind", atlas_name)]
    fetch_kw = {
        k: v for k, v in params.items() if k not in ("predicate_name", "kind")
    }
    fetch_kw["data_dir"] = str(data_dir)
    atl_data = info["fetch"](**fetch_kw)

    import pandas as pd

    from neurolang.regions import ExplicitVBR

    img = nib.load(atl_data["maps"])
    _register_grid(nl, atlas_name, img)
    n_components = img.shape[-1]
    labels = list(atl_data["labels"])
    threshold = float(params.get("threshold", 0.5))
    prob_threshold = float(params.get("prob_threshold", 0.01))
    pred_name = params.get("predicate_name", atlas_name)
    prob_pred_name = params.get(
        "prob_predicate_name", f"{pred_name}_prob"
    )

    # Read one component at a time: loading the whole 4D image with
    # ``get_fdata`` takes several GB for large atlases such as DiFuMo.
    region_rows = []
    prob_frames = []
    for i in range(n_components):
        prob_map = np.asarray(img.dataobj[..., i])
        label = label_name(labels[i] if i < len(labels) else f"component_{i}")

        # ── Binary region predicate (thresholded) ──
        mask = prob_map > threshold
        if mask.any():
            voxels = np.argwhere(mask)
            region = ExplicitVBR(voxels, img.affine, image_dim=img.shape[:3])
            region_rows.append((label, region))

        # ── Probability predicate (component, i, j, k, prob) ──
        mask = prob_map > prob_threshold
        if mask.any():
            indices = np.argwhere(mask)
            prob_frames.append(
                pd.DataFrame(
                    {
                        "component": label,
                        "i": indices[:, 0],
                        "j": indices[:, 1],
                        "k": indices[:, 2],
                        "prob": prob_map[mask].astype(float),
                    }
                )
            )

    nl.add_tuple_set(region_rows, name=pred_name)

    if prob_frames:
        prob_rows = pd.concat(prob_frames, ignore_index=True)
    else:
        prob_rows = []
    nl.add_tuple_set(prob_rows, name=prob_pred_name)


def _load_atlas(
    nl, atlas_name: str, params: dict, data_dir: Path, cache_dir=None
) -> None:
    """Download a brain atlas via nilearn and register it as a predicate."""
    kind = params.get("kind", atlas_name)
    info = _ATLAS_REGISTRY.get(kind)
    if info is None:
        raise ValueError(
            f"Unknown atlas {kind!r}. "
            f"Available: {', '.join(sorted(_ATLAS_REGISTRY))}"
        )
    if info["probabilistic"]:
        _load_probabilistic_atlas(nl, atlas_name, params, data_dir)
    else:
        _load_deterministic_atlas(nl, atlas_name, params, data_dir, cache_dir)


def _get_mni_mask(data_dir: Path) -> nib.Nifti1Image:
    return nib.load(
        _nilearn_datasets().fetch_icbm152_2009(
            data_dir=str(data_dir / "icbm")
        )["t1"]
    )


def _resolve_mask(
    cfg: dict, data_dir: Path, resolution: Optional[float] = None,
    cache_dir=None,
) -> Optional[nib.Nifti1Image]:
    """
    Download the MNI mask if required by the engine config.

    The mask at the *resolution* is kept in *cache_dir* if there is one:
    nilearn, which finds the template and resamples it, is then not imported.
    """
    if not cfg.get("requires_mni_mask", False):
        return None

    def find():
        mask = _get_mni_mask(data_dir)
        if resolution is not None:
            # A 3x3 target affine keeps the original origin; scaling a 4x4
            # identity would also scale its homogeneous coordinate.
            mask = _nilearn_image().resample_img(mask, np.eye(3) * resolution)
        return mask

    return engine_cache.keep_image(
        cache_dir, "mask", engine_cache.digest("icbm152_2009", resolution),
        find,
    )


def _phase_builtins(nl, cfg):
    for sym_name in cfg.get("builtins", []):
        func = BUILTIN_SYMBOLS.get(sym_name)
        if func is not None:
            nl.add_symbol(func, name=sym_name)


def _phase_base_symbols(nl, cfg, mask):
    """Register common neuroimaging symbols when ``use_base_symbols`` is set."""
    if cfg.get("use_base_symbols", False) and mask is not None:
        from neurolang_apps.utils.engines.base import init_base_engine

        init_base_engine(nl, mask)


def _phase_python_init(nl, cfg, mask, data_dir):
    """
    Run the ``init_engine`` of each ``python_init`` module, in order.

    An init that takes a ``cache_dir`` is given the directory where the
    tables of the engine are kept (see
    :mod:`~neurolang_apps.utils.engine_cache`), or None without cache.
    """
    import importlib
    import inspect

    py_init = cfg.get("python_init") or []
    for module in [py_init] if isinstance(py_init, str) else py_init:
        mod = importlib.import_module(module)
        kwargs = dict(cfg.get("python_init_options", {}))
        if "cache_dir" in inspect.signature(mod.init_engine).parameters:
            kwargs["cache_dir"] = nl.engine_cache_dir
        mod.init_engine(nl, mask, data_dir, **kwargs)


def _solver_mixins(cfg, engine_name) -> list:
    """Return the classes named ``module:Class`` in ``solver_mixins``."""
    import importlib

    mixins = []
    for entry in cfg.get("solver_mixins", []):
        module_name, colon, class_name = entry.partition(":")
        try:
            mixin = getattr(importlib.import_module(module_name), class_name)
            problem = None if isinstance(mixin, type) else "is not a class"
        except (ImportError, AttributeError) as error:
            problem = f"cannot be loaded: {error}"
            if isinstance(error, ModuleNotFoundError):
                problem += (
                    "; install the package that provides it (the "
                    "engine's description, --list-engines, says which)"
                )
        if not colon:
            problem = "is not of the form module:Class"
        if problem:
            raise ValueError(
                f"Entry {entry!r} of solver_mixins of engine "
                f"{engine_name!r} {problem}"
            )
        mixins.append(mixin)
    return mixins


def _phase_downloads(cfg, data_dir, engine_name):
    for dl_entry in cfg.get("downloads", []):
        url = dl_entry["url"]
        dl_dest = str(data_dir / dl_entry.get("dest", engine_name))
        extract_members = dl_entry.get("extract", [])
        if isinstance(extract_members, bool):
            archive_name = Path(url).name
            _fetch_files(dl_dest, [(archive_name, url, {"uncompress": True})], verbose=1)
        elif extract_members:
            files = [(m, url, {"uncompress": True}) for m in extract_members]
            _fetch_files(dl_dest, files, verbose=1)
        else:
            # a name for a URL that has none, and the checksum of the file
            file_name = dl_entry.get("name", Path(url).name)
            options = {}
            if "md5" in dl_entry:
                options["md5sum"] = dl_entry["md5"]
            if "name" in dl_entry:
                options["move"] = file_name
            _fetch_files(dl_dest, [(file_name, url, options)], verbose=1)


def _phase_templates(nl, cfg, data_dir, engine_name):
    for tpl_name, tpl_params in cfg.get("templates", {}).items():
        _load_template(nl, tpl_name, tpl_params, data_dir / engine_name)


def _phase_atlases(nl, cfg, data_dir, engine_name, use_cache=True):
    cache_dir = (
        engine_cache.cache_dir(data_dir, engine_name) if use_cache else None
    )
    for atl_name, atl_params in cfg.get("atlases", {}).items():
        _load_atlas(
            nl, atl_name, atl_params, data_dir / engine_name, cache_dir
        )


def _phase_datalog_init(nl, cfg, data_dir, mask=None):
    """
    Run the ``datalog_init`` program of the engine, from its data directory:
    the paths of its commands (``.load_tractogram``, ``.load_atlas``...) are
    relative to it, where ``downloads`` puts the files. Its
    ``{kernel_radius_voxels}`` is the ``kernel_radius_mm`` of the engine in
    voxels of the grid of *mask*, the distances between voxel indices.
    """
    datalog_init = cfg.get("datalog_init")
    if datalog_init and "{kernel_radius_voxels}" in datalog_init:
        datalog_init = datalog_init.replace(
            "{kernel_radius_voxels}", f"{kernel_radius_voxels(cfg, mask):g}"
        )
    if datalog_init:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(data_dir):
            nl.execute_datalog_program(datalog_init)


RELATION_FILE_SEPARATORS = {".csv": ",", ".tsv": "\t"}


class UnsupportedRelationFile(ValueError):
    """Raised for a relation file whose extension is not supported."""


def relation_file_separator(path):
    """
    Return the column separator of the relation file *path*, ``None`` for
    a Parquet file.

    It follows from the extension: ``.csv`` or ``.tsv``, optionally
    followed by ``.gz``, or ``.parquet``. Other extensions raise
    :class:`UnsupportedRelationFile`.
    """
    suffixes = [s.lower() for s in Path(path).suffixes]
    if suffixes[-1:] == [".parquet"]:
        return None
    if suffixes[-1:] == [".gz"]:
        suffixes = suffixes[:-1]
    sep = RELATION_FILE_SEPARATORS.get(suffixes[-1] if suffixes else "")
    if sep is None:
        raise UnsupportedRelationFile(
            f"Unsupported relation file format: {Path(path).name}. "
            "Supported: .csv, .tsv, .csv.gz, .tsv.gz, .parquet"
        )
    return sep


def read_relation_file(path, data: bytes = None) -> pd.DataFrame:
    """
    Return the rows of the CSV, TSV or Parquet file *path* as a DataFrame.

    The first line of a CSV or TSV file is the header. ``~`` in *path* is
    expanded and the separator follows from the extension (see
    :func:`relation_file_separator`); gzipped files are decompressed. A
    Parquet file keeps the column types it was written with. With *data*,
    the rows are those bytes (an uploaded file), *path* only naming them.
    """
    import io

    import pandas as pd

    path = Path(path).expanduser()
    sep = relation_file_separator(path)
    if sep is None:
        return pd.read_parquet(path if data is None else io.BytesIO(data))
    if data is None:
        return pd.read_csv(path, sep=sep)
    gzipped = path.name.lower().endswith(".gz")
    return pd.read_csv(io.BytesIO(data), sep=sep,
                       compression="gzip" if gzipped else None)


def _phase_relations(nl, cfg, engine_name, data_dir, rel_base_dir):
    relations = cfg.get("relations", {})
    for rel_name, rel_cfg in relations.items():
        if isinstance(rel_cfg, str):
            rel_cfg = {"file": rel_cfg}
        rel_path = _resolve_relation_file(
            rel_cfg, engine_name, data_dir, base_dir=rel_base_dir
        )
        try:
            df = engine_cache.keep_table(
                nl.program_ir, "relation_file", [],
                lambda: (relation_file_separator(rel_path),
                         engine_cache.file_digest(rel_path)),
                lambda: read_relation_file(rel_path),
            )
        except UnsupportedRelationFile as exc:
            raise UnsupportedRelationFile(
                f"Relation {rel_name!r}: {exc}"
            ) from exc
        nl.add_tuple_set(df, name=rel_name)


def _phase_materialised(nl, cfg):
    """
    Solve the predicates of ``materialised``, in their order, and store
    each as a relation in place of its rules: a query reads it as any
    stored relation, rather than deriving it again (``mentions`` and
    ``term_in_study``, selections of the 10 million TF-IDF weights of
    neurostore, each deduplicated in every query: 5 s of a query's 14).

    A predicate's table is kept with the build's tables (see
    :func:`~neurolang_apps.utils.engine_cache.keep_table`), named from the
    rules it is solved from and the stored relations they read; it is a
    set, so it is marked as having no duplicate rows. A predicate the
    engine has no rule for is skipped; one depending on a probabilistic
    predicate cannot be solved deterministically, and is left a rule.
    """
    from nl_core.datalog.constraints_representation import reachable_code
    from nl_core.datalog.expression_processing import extract_logic_atoms
    from nl_expr.expressions import Symbol

    program = nl.program_ir
    for name in dict.fromkeys(cfg.get("materialised") or ()):
        symbol = Symbol(name)
        rules = program.intensional_database().get(symbol)
        if rules is None:
            continue
        variables = tuple(
            Symbol(f"x{i}")
            for i in range(len(rules.formulas[0].consequent.args))
        )
        reached = reachable_code(rules.formulas, program)
        read = sorted({
            atom.functor for rule in reached.formulas
            for atom in extract_logic_atoms(rule.antecedent)
            if isinstance(atom.functor, Symbol)  # not a comparison
        }, key=lambda s: s.name)
        if any(f in program.probabilistic_predicate_symbols for f in read):
            continue
        stored = program.extensional_database()
        frames = [
            stored[f].value.as_pandas_dataframe() for f in read
            if f in stored
        ]
        text = ", ".join(v.name for v in variables)

        def solve(name=name, text=text):
            with nl.scope:
                return nl.execute_datalog_program(
                    f"ans({text}) :- {name}({text})"
                ).as_pandas_dataframe()

        table = engine_cache.keep_table(
            program, "materialised", frames,
            lambda reached=reached, name=name: (
                name, sorted(str(rule) for rule in reached.formulas)
            ),
            solve,
        )
        del program.symbol_table[symbol]
        nl.add_tuple_set(table, name=name)
        # a set: the views of each query need not drop duplicate rows
        program.symbol_table[symbol].value.might_have_duplicates = False


def _phase_probabilistic_choices(nl, cfg):
    for ch_name, ch_cfg in cfg.get("probabilistic_choice", {}).items():
        source_val = nl.symbols[ch_cfg["source"]]
        if hasattr(source_val, "value"):
            source_val = source_val.value
        nl.add_uniform_probabilistic_choice_over_set(
            source_val, name=ch_name
        )


def _phase_resamplings(nl, cfg):
    for name, options in cfg.get("resamplings", {}).items():
        nl.add_resampling(name, **{
            k: v for k, v in options.items() if k != "description"
        })


def _view_declaration(name: str, sorts, predicates: Dict[str, Any]):
    """
    Return the view of the predicate *name* over the arguments of the
    *sorts* (rows, columns and, if a third, value), each by its columns'
    positions, from the arguments the engine declares for it.
    """
    from nl_core.relational_algebra.linear_algebra import (
        Axis, ViewDeclaration,
    )

    arguments = predicates.get(name, {}).get("arguments") or ()
    if len(sorts) not in (2, 3):
        raise ValueError(
            f"sparse view of {name!r}: give the sorts of its rows, of its "
            "columns and, if any, of its value"
        )
    axes, start = {}, 0
    for argument in arguments:
        width = len(argument["columns"])
        axes.setdefault(argument["sort"], []).append(
            Axis(argument["sort"], tuple(range(start, start + width)))
        )
        start += width
    found = []
    for sort in sorts:
        if len(axes.get(sort, ())) != 1:
            raise ValueError(
                f"sparse view of {name!r}: the predicate must have one "
                f"argument of the sort {sort!r}"
            )
        found.append(axes[sort][0])
    value = None
    if len(found) == 3:
        if len(found[2].columns) != 1:
            raise ValueError(
                f"sparse view of {name!r}: its value spans one column"
            )
        value = found[2].columns[0]
    return ViewDeclaration(found[0], found[1], value)


def _phase_sparse_views(nl, cfg):
    """
    Build the ``sparse_views`` of the engine, before any session is forked
    from it, as the engine's ``sparse_views``: by predicate, its
    :class:`~nl_core.relational_algebra.linear_algebra.SparseView`,
    one numbering of the entities of each sort shared by all. The views
    of the predicates the engine does not define (those a lightweight
    engine leaves out, the activations of atlases it does not load) are
    not built, nor any when the probabilistic solver, which reads them,
    does not compute contractions (``[PROBABILISTIC_SOLVER] contractions``
    of the configuration). The views of ``sparse_view_indexes`` are also
    kept by their column entities, so that a product with few of them
    reads their entries alone.
    """
    from nl_expr.config import config

    nl.sparse_views = {}
    if not config.getboolean(
        "PROBABILISTIC_SOLVER", "contractions", fallback=False
    ):
        return
    symbol_table = nl.program_ir.symbol_table
    declared = {
        name: sorts
        for name, sorts in (cfg.get("sparse_views") or {}).items()
        if name in symbol_table
    }
    if not declared:
        return
    from nl_core.relational_algebra.linear_algebra import build_sparse_views

    predicates = _declared_predicates(cfg)
    tables = getattr(nl.program_ir, "derived_tables", None)
    nl.sparse_views = build_sparse_views(
        symbol_table,
        {
            name: _view_declaration(name, sorts, predicates)
            for name, sorts in declared.items()
        },
        # kept with the build's tables, read memory-mapped: their pages are
        # shared by the processes, and by engines of the same tables
        None if tables is None else functools.partial(
            tables.arrays, "sparse_views"
        ),
        indexed=[
            name for name in cfg.get("sparse_view_indexes") or ()
            if name in declared
        ],
    )


_ONTOLOGY_OPTIONS = (
    "format", "individuals", "names", "prefixes", "negation",
)


def _ontology_file(source: str, engine_name, data_dir, base_dir) -> str:
    """
    Return the local path of the ontology file *source*.

    A URL is downloaded (and cached) to ``{data_dir}/{engine_name}/``; a
    local path is relative to *base_dir* (default: the built-in
    ``engines/`` directory).
    """
    if source.startswith(("http://", "https://")):
        onto_dir = str(data_dir / engine_name)
        result = _fetch_files(
            onto_dir, [(Path(source).name, source, {})], verbose=1
        )
        return result[0]
    return str((base_dir or _ENGINES_DIR) / Path(source).expanduser())


def load_ontology_entry(nl, entry, data_dir, engine_name, base_dir=None):
    """
    Load the ontology of *entry*, an entry of an engine's ``ontologies``
    (or of the REPL's ``.ontology``).

    It gives a file with ``url`` (a URL, a local path, or a file object),
    or several, loaded together, with ``urls``, or the triples of a SPARQL
    endpoint with ``endpoint`` and ``query``, ``graph`` or
    ``classes_under`` (see :mod:`~neurolang_apps.utils.sparql_endpoint`).
    ``format``, ``individuals``, ``names``, ``prefixes`` and ``negation``
    are passed to :meth:`~neurolang.frontend.NeurolangPDL.load_ontology`;
    with ``names: label`` the labels of the classes and properties of the
    triples of an endpoint that the file has none for are asked of it,
    in batches.  A ``live`` load also adds the engine's ``live_builtins``
    (the text functions), those whose name is not bound already.  It
    returns the names of the predicates the ontology adds.
    """
    from nl_expr.expressions import Symbol

    from . import sparql_endpoint

    options = {key: entry[key] for key in _ONTOLOGY_OPTIONS if key in entry}
    live = entry.get("live")
    if live:
        options.setdefault("names", sparql_endpoint.DEFAULTS["names"])
        sparql_endpoint.check_live(entry, options)
        before = nl.ontology_names
        bound_before = set(nl.program_ir.symbol_table)
    if entry.get("endpoint"):
        sources = [str(sparql_endpoint.fetch_triples(
            entry, Path(data_dir) / engine_name / "sparql"
        ))]
    else:
        sources = entry.get("urls") or [entry["url"]]
    paths = [
        _ontology_file(source, engine_name, data_dir, base_dir)
        if isinstance(source, str) else source
        for source in sources
    ]
    labels = None
    if entry.get("endpoint") and options.get("names") == "label":
        labels = sparql_endpoint.label_fetcher(entry)
    known = set(getattr(nl, "ontology_predicates", ()))
    nl.load_ontology(
        paths if len(paths) > 1 else paths[0], labels=labels, **options
    )
    if live:
        sparql_endpoint.register_live_relations(
            nl, entry, before, bound_before, labels,
            sources if entry.get("endpoint") else ()
        )
        symbol_table = nl.program_ir.symbol_table
        _phase_builtins(nl, {"builtins": [  # the text functions its labels
            name for name in sparql_endpoint.limits_of(entry)[
                "live_builtins"
            ] if Symbol(name) not in symbol_table  # are searched with
        ]})
    return sorted(set(nl.ontology_predicates) - known)


def ontology_sources(entries) -> List[str]:
    """The URLs and paths of the ontologies of *entries*, those of an
    engine's ``ontologies``; for an endpoint, its address and what is read
    of it (:func:`~neurolang_apps.utils.sparql_endpoint.describe`)."""
    from . import sparql_endpoint

    return [
        source for entry in entries or ()
        for source in (
            [sparql_endpoint.describe(entry)] if entry.get("endpoint")
            else entry.get("urls") or [entry["url"]]
        )
    ]


def engine_ontology_sources(engine_name: str) -> List[str]:
    """The addresses and paths of the ontologies *engine_name* loads (see
    :func:`ontology_sources`), none for an engine that is not registered."""
    try:
        cfg = get_engine_config(engine_name)
    except ValueError:
        return []
    return ontology_sources(cfg.get("ontologies"))


def _phase_ontologies(nl, cfg, data_dir, engine_name, base_dir=None):
    """Load the engine's ``ontologies`` (see :func:`load_ontology_entry`);
    ``nl.engine_ontologies`` tells the predicates each one defines, by
    source."""
    nl.engine_ontologies = {
        ", ".join(ontology_sources([entry])): load_ontology_entry(
            nl, entry, data_dir, engine_name, base_dir
        )
        for entry in cfg.get("ontologies", [])
    }


def _phase_text_embeddings(
    nl, cfg, data_dir, engine_name, rel_base_dir, yaml_path=None
):
    """
    Register the document indexes declared in ``text_embeddings``.

    Only the ids are read here; texts are fetched and embedded on first use.
    The caches are in the directory of the :func:`embeddings_owner`; in the
    engine's own when only it has them, or when the owner's embeddings are
    of other documents.
    """
    entries = cfg.get("text_embeddings", {})
    if not entries:
        return
    from neurolang_apps.utils import text_embeddings

    own_dir = data_dir / engine_name / "embeddings"
    nl.text_embedding_indexes = getattr(nl, "text_embedding_indexes", {})
    for emb_name, emb_cfg in entries.items():
        owner = embeddings_owner(engine_name, emb_name, yaml_path)

        def cache(file, owner_dir=data_dir / owner / "embeddings"):
            own, shared = own_dir / file, owner_dir / file
            return own if own.exists() and not shared.exists() else shared

        encoder = text_embeddings.Specter2Encoder(
            model_dir=cache("models"),
            **{
                key: emb_cfg[key]
                for key in ("model", "document_adapter", "query_adapter")
                if key in emb_cfg
            },
        )
        index = text_embeddings.EmbeddingIndex(
            ids=[row[0] for row in nl.symbols[emb_cfg["ids_from"]].value],
            load_texts=_text_loader(
                nl, emb_cfg, cache(f"{emb_name}_pubmed.json"),
                engine_name, data_dir, rel_base_dir,
            ),
            encoder=encoder,
            cache_path=cache(f"{emb_name}.npz"),
        )
        if index.cache_path.exists() and (
            text_embeddings.cached_key(index.cache_path) != index.cache_key
        ):
            index.cache_path = own_dir / f"{emb_name}.npz"
        nl.text_embedding_indexes[emb_name] = index
        nl.add_symbol(
            text_embeddings.make_similarity_function(index),
            name=emb_cfg["function"],
        )
        nl.add_symbol(
            text_embeddings.make_cutoff_function(
                index, emb_cfg.get("similarity_gate", 0.75)
            ),
            name=emb_cfg["function"] + "_cutoff",
        )


def _predicate_texts(nl, source):
    """Read ``{id: (title, text)}`` from engine predicates of the form
    ``p(id, text)``: ``predicate`` gives the texts, the optional
    ``title_predicate`` the titles."""
    def column(name):
        return {str(row[0]): row[1] for row in nl.symbols[name].value}

    texts = column(source["predicate"])
    titles = column(source["title_predicate"]) if (
        "title_predicate" in source
    ) else {}
    return {
        key: (titles.get(key, ""), text) for key, text in texts.items()
    }


def _text_loader(
    nl, emb_cfg, pubmed_cache, engine_name, data_dir, base_dir
):
    """Return ``load_texts(keys)`` for a ``text_embeddings`` source."""
    from neurolang_apps.utils import text_embeddings

    source = emb_cfg.get("source", "pubmed")
    if source == "pubmed":
        def load_texts(keys):
            return text_embeddings.fetch_pubmed_abstracts(
                keys, cache_path=pubmed_cache, email=emb_cfg.get("email")
            )
    elif isinstance(source, dict) and "predicate" in source:
        def load_texts(keys):
            return _predicate_texts(nl, source)
    elif isinstance(source, dict) and "file" in source:
        def load_texts(keys):
            path = _resolve_relation_file(
                source, engine_name, data_dir, base_dir=base_dir
            )
            return text_embeddings.load_text_table(
                path,
                source.get("id_column", "id"),
                source.get("text_columns", ["title", "abstract"]),
            )
    else:
        raise ValueError(
            f"Unknown text_embeddings source {source!r}: use 'pubmed' "
            "or a mapping with a 'file' or a 'predicate' key."
        )
    return load_texts


def build_engine(
    name: str,
    data_dir: Path,
    resolution: Optional[float] = None,
    yaml_path: Optional[Path] = None,
    use_cache: bool = True,
    progress: Optional[Callable[[str], None]] = None,
    map_tables: bool = True,
) -> "NeurolangPDL":
    """
    Create and populate a :class:`NeurolangPDL` engine from its
    declarative YAML config.

    Parameters
    ----------
    name :
        Registered engine name (e.g. ``"neurosynth"``, ``"destrieux"``).
    data_dir :
        Directory under which downloaded data is cached.
    resolution :
        If set, resample the MNI mask to the given isotropic resolution (mm).
    yaml_path :
        Path to an engine YAML file.  Defaults to the built-in
        ``engines/engines.yaml``.
    use_cache :
        Whether the tables the build takes long to find, the studies
        activating the regions of the atlases, are read from the data
        directory when they are there, and written there when they are
        not (see :mod:`neurolang_apps.utils.engine_cache`).
    progress :
        A function called with a sentence telling what the build is about to
        load, before each of the steps that take a while (``Loading the
        ontologies``…), e.g. for a page to show; only the steps the engine
        has are told.
    map_tables :
        With *use_cache*, whether the large tables of
        the build, those its rules derive and its source tables, are kept
        in ``DATA_DIR/derived_tables`` as Arrow files and read from there
        memory-mapped (see
        :class:`~neurolang_apps.utils.engine_cache.DerivedTables`). The
        ``prebuild`` of ``engine_cache``, which does not read them, builds
        without.

    Returns
    -------
    NeurolangPDL
        A fully initialised engine ready for query execution. Its
        ``template`` attribute is the MNI image whose grid the voxel
        indices of the engine refer to (the sorts of ``space: voxel``),
        resampled to *resolution* if given, or None if the engine does
        not require the MNI mask. Its ``grids`` attribute holds the
        images of the grids voxel indices may index, by name: the
        template, as ``template``, and each atlas, under its name (the
        sorts naming a ``grid``). Its ``sparse_views`` attribute holds the
        :class:`~nl_core.relational_algebra.linear_algebra.SparseView` of
        each relation of the engine's ``sparse_views``, by predicate.

    Raises
    ------
    ValueError
        If *name* is not a registered engine.
    ImportError
        If the engine's Python init module cannot be loaded.

    """
    from neurolang.frontend import NeurolangPDL

    cfg = get_engine_config(name, yaml_path)
    euclidean_join_settings.override(cfg.get("euclidean_join"))
    data_dir = Path(data_dir)
    rel_base_dir = (Path(yaml_path).parent if yaml_path else None)
    cache_dir = (
        engine_cache.cache_dir(data_dir, name) if use_cache else None
    )
    tell = progress or (lambda message: None)
    if cfg.get("requires_mni_mask"):
        tell("Reading the MNI template")
    mask = _resolve_mask(cfg, data_dir, resolution, cache_dir)

    # The solver mixins of the YAML come before the base solver, whose
    # catch-all refuses unknown commands.
    mixins = _solver_mixins(cfg, name)
    if mixins:
        from neurolang.frontend.probabilistic_frontend import (
            RegionFrontendCPLogicSolver as _BaseSolver,
        )

        class _CustomSolver(*mixins, _BaseSolver):
            pass

        _CustomSolver.__qualname__ = _BaseSolver.__qualname__
        _CustomSolver.__module__ = _BaseSolver.__module__
        nl = NeurolangPDL(solver_class=_CustomSolver)
    else:
        nl = NeurolangPDL()

    nl.template = mask
    nl.grids = {} if mask is None else {TEMPLATE_GRID: mask}
    # Where the Python init of the engine may keep its tables (None: nowhere).
    nl.engine_cache_dir = cache_dir
    _phase_builtins(nl, cfg)
    _phase_base_symbols(nl, cfg, mask)
    # The large tables of the build, its source tables and those its rules
    # derive from them (activated), are kept, the build's only: a session's
    # rules derive theirs as they are.
    if map_tables and use_cache and sys.platform != "emscripten":
        nl.program_ir.derived_tables = engine_cache.DerivedTables(
            Path(data_dir) / engine_cache.DERIVED_DIRECTORY
        )
    try:
        if cfg.get("python_init"):
            tell(f"Loading the data of {name}")
        _phase_python_init(nl, cfg, mask, data_dir)
        _phase_downloads(cfg, data_dir, name)
        _phase_templates(nl, cfg, data_dir, name)
        if cfg.get("atlases"):
            tell("Loading the atlases: " + ", ".join(cfg["atlases"]))
        _phase_atlases(nl, cfg, data_dir, name, use_cache)
        # Before the rules, which may use the predicates of the ontologies.
        if cfg.get("ontologies"):
            tell("Loading the ontologies (parsing them takes a few seconds)")
        _phase_ontologies(nl, cfg, data_dir, name, rel_base_dir)
        if cfg.get("datalog_init"):
            tell(f"Defining the rules of {name}")
        _phase_datalog_init(nl, cfg, data_dir, mask)
        _phase_relations(nl, cfg, name, data_dir, rel_base_dir)
        _phase_materialised(nl, cfg)
        _phase_text_embeddings(
            nl, cfg, data_dir, name, rel_base_dir, yaml_path
        )
        _phase_probabilistic_choices(nl, cfg)
        if cfg.get("resamplings"):
            tell("Drawing the bootstrap replicates")
        _phase_resamplings(nl, cfg)
        if cfg.get("sparse_views"):
            tell(
                "Building the sparse views: " + ", ".join(cfg["sparse_views"])
            )
        _phase_sparse_views(nl, cfg)
    finally:
        nl.program_ir.__dict__.pop("derived_tables", None)
    return nl
