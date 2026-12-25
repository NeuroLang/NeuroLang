"""Module implementing expression pattern matching."""

from collections import OrderedDict, namedtuple
import copy
from itertools import chain
import inspect
from inspect import isclass
from functools import lru_cache
import logging
from nl_expr.exceptions import NeuroLangException
from typing import Any, Tuple, TypeVar
import types
from warnings import warn
from weakref import WeakKeyDictionary

from . import expressions
from .type_system import replace_type_variable


LOG = logging.getLogger(__name__)
logging.addLevelName(logging.DEBUG - 1, 'FINEDEBUG')
FINEDEBUG = logging.DEBUG - 1


__all__ = ['add_match', 'PatternMatcher']


UndeterminedType = TypeVar('UndeterminedType')

Pattern = namedtuple('Pattern', ['pattern', 'guard', 'action'])

# A pattern with the check that PatternMatcher.match makes of it.
Candidate = namedtuple('Candidate', ('check',) + Pattern._fields)


class NeuroLangPatternMatchingNoMatch(expressions.NeuroLangException):
    pass


class PatternMatchingMetaClass(expressions.ParametricTypeClassMeta):
    @classmethod
    def __prepare__(cls, name, bases):
        return OrderedDict()

    def __new__(cls, name, bases, classdict):
        overwriteable_properties = (
            '__module__', '__patterns__', '__doc__',
            'type', 'plural_type_name', '__no_explicit_type__',
            '__generic_class__', '__parameterized__', '__entry_point__'
        )

        cls.__check_bases__(name, bases, classdict, overwriteable_properties)

        src_type, dst_type, needs_replacement = cls.__infer_patterns__(
            classdict
        )

        current_type = cls.__infer_type__(classdict, bases)

        classdict['type'] = current_type

        new_cls = super().__new__(cls, name, bases, classdict)
        if needs_replacement:
            cls.__replace_type_in_patterns__(new_cls, src_type, dst_type)

        return new_cls

    @staticmethod
    def __check_bases__(name, bases, classdict, overwriteable_properties):
        for base in bases:
            repeated_methods = []

            for k, v in classdict.items():
                base_v = getattr(base, k, None)
                if (
                    base_v is not None and
                    k is not base_v and
                    k not in overwriteable_properties and
                    (
                        hasattr(v, 'pattern') and
                        (
                            v.guard != base_v.guard or
                            v.pattern != base_v.pattern
                        )
                    )
                ):
                    repeated_methods.append(k)

            if len(repeated_methods) > 1:
                warn_message = (
                    f"Warning in class {name} "
                    f"overwrites {repeated_methods} from base {base}"
                )
                warn(warn_message)

    @staticmethod
    def __infer_type__(classdict, bases):
        current_type = classdict.get('type', Any)
        for base in bases:
            if not hasattr(base, 'type'):
                continue
            if current_type is Any:
                current_type = base.type
            elif not (
                base.type is Any or
                isinstance(base.type, TypeVar) or
                current_type is base.type
            ):
                current_type = UndeterminedType
                break
        return current_type

    @staticmethod
    def __infer_patterns__(classdict):
        src_type = None
        dst_type = None
        needs_replacement = False
        if (
            '__generic_class__' in classdict and
            hasattr(classdict['__generic_class__'], 'type') and
            isinstance(classdict['__generic_class__'].type, TypeVar)
        ):
            needs_replacement = True
            src_type = classdict['__generic_class__'].type
            dst_type = classdict['type']
        else:
            needs_replacement = False

        patterns = []
        __entry_point__ = None
        for v in classdict.values():
            if callable(v) and hasattr(v, 'pattern') and hasattr(v, 'guard'):
                pattern = getattr(v, 'pattern')
                if needs_replacement:
                    pattern = _pattern_replace_type(
                        pattern, src_type, dst_type
                    )
                patterns.append(
                    Pattern(pattern, getattr(v, 'guard'), v)
                )
                if hasattr(v, 'entry_point') and v.entry_point:
                    __entry_point__ = patterns[-1]

        classdict['__patterns__'] = patterns
        classdict['__entry_point__'] = __entry_point__

        return src_type, dst_type, needs_replacement

    @staticmethod
    def __replace_type_in_patterns__(new_cls, src_type, dst_type):
        for attribute_name in dir(new_cls):
            attribute = getattr(new_cls, attribute_name, None)
            if (
                attribute is None or
                not hasattr(attribute, '__annotations__')
            ):
                continue
            if isinstance(
                attribute,
                (types.FunctionType, types.MethodType)
            ):
                new_attribute = types.FunctionType(
                    attribute.__code__, attribute.__globals__,
                    name=attribute.__name__,
                    argdefs=attribute.__defaults__,
                    closure=attribute.__closure__
                )
            else:
                new_attribute = copy.copy(attribute)
            annotations = getattr(attribute, '__annotations__')
            if annotations:
                new_annotations = {
                    k: replace_type_variable(
                        dst_type, v, type_var=src_type
                    )
                    for k, v in annotations.items()
                }
                setattr(new_attribute, '__annotations__', new_annotations)
                setattr(new_cls, attribute_name, new_attribute)


def _pattern_replace_type(pattern, src_type, dst_type):
    if (
        isclass(pattern) and
        issubclass(pattern, expressions.Expression) and
        hasattr(pattern, '__generic_class__')
    ):
        pattern = pattern.__generic_class__[
            replace_type_variable(
                dst_type, pattern.type, type_var=src_type
            )
        ]
    elif isinstance(pattern, expressions.Expression):
        parameters = inspect.signature(
            pattern.__class__
        ).parameters
        args = []

        for argname, arg in parameters.items():
            if arg.default is not inspect.Parameter.empty:
                continue
            args.append(
                _pattern_replace_type(
                    getattr(pattern, argname),
                    src_type,
                    dst_type
                )
            )

        pattern_class = type(pattern)
        if hasattr(pattern_class, '__generic_class__'):
            pattern_class = pattern_class.__generic_class__[
                replace_type_variable(
                    dst_type, pattern.type, type_var=src_type
                )
            ]
        pattern = pattern_class(*args)
    elif isinstance(pattern, tuple):
        pattern = tuple(
            _pattern_replace_type(p, src_type, dst_type)
            for p in pattern
        )
    return pattern


def add_match(pattern, guard=None):
    """Decorate by adding patterns to a :class:`PatternMatcher` class.

    Should be used as
    `@add_match(PATTERN, GUARD)` to turn the decorated method, receiving
    an instance of :class:`Expression` into a matching case. See
    :py:meth:`PatternMatcher.pattern_match` for more details on patterns.
    """
    def bind_match(f):
        if (
            f.__name__.startswith("constant_") or
            f.__name__.startswith("function_")
        ):
            raise NeuroLangException(
                f"Method {f.__name__} is using one of the "
                "name prefixes reserved to embed functions "
                " and constants in the solver"
            )
        f.pattern = pattern
        f.guard = guard
        return f
    return bind_match


def add_entry_point_match(pattern, guard=None):
    """Decorate by adding patterns to a :class:`PatternMatcher` class.

    Should be used as
    `@add_match(PATTERN, GUARD)` to turn the decorated method, receiving
    an instance of :class:`Expression` into a matching case. See
    :py:meth:`PatternMatcher.pattern_match` for more details on patterns.

    Additionally, this decorator sets the entry point which should be the
    first match for specific walkers.
    """
    def bind_entry_point_match(f):
        f.pattern = pattern
        f.guard = guard
        f.entry_point = True
        return f
    return bind_entry_point_match


def _could_match(pattern, expression_type):
    """
    Whether ``pattern`` may match an expression of class
    ``expression_type``: False only when that class rules it out, which
    :meth:`PatternMatcher.pattern_match` would find for every such
    expression.  An Expression class or instance matches only expressions
    whose class is a subclass of it or of its generic class, and a tuple
    only a tuple; ``...`` and any other pattern stay.
    """
    if isclass(pattern) and issubclass(pattern, expressions.Expression):
        base = pattern
    elif isinstance(pattern, expressions.Expression):
        base = type(pattern)
    elif isinstance(pattern, tuple):
        return issubclass(expression_type, tuple)
    else:
        return True
    # A subclass of a parametrised class is one of it, not of its generic.
    return issubclass(expression_type, base) or issubclass(
        expression_type, getattr(base, '__generic_class__', base)
    )


def _check_by_walker(pattern):
    """:meth:`PatternMatcher.pattern_match` itself, of ``pattern``."""
    return lambda walker, expression: walker.pattern_match(pattern, expression)


def _compile_pattern(pattern):
    """
    A function ``check(walker, expression)`` with the truth of
    ``walker.pattern_match(pattern, expression)``, in which what depends
    on the pattern alone is found once. Instance patterns whose type is
    a plain ``tuple`` class, and classes that are not of expressions, are
    left to ``pattern_match``. A pattern whose attributes cannot be read
    raises at the walker's first match.
    """
    if pattern is ...:
        return lambda walker, expression: True
    elif isclass(pattern):
        if issubclass(pattern, expressions.Expression):
            return lambda walker, expression: isinstance(expression, pattern)
    elif isinstance(pattern, expressions.Expression):
        if not (isclass(pattern.type) and issubclass(pattern.type, Tuple)):
            return _compile_instance_pattern(pattern)
    elif isinstance(pattern, tuple):
        return _compile_tuple_pattern(pattern)
    else:
        return lambda walker, expression: pattern == expression
    return _check_by_walker(pattern)


def _compile_instance_pattern(pattern):
    """:func:`_compile_pattern` of an Expression instance."""
    pattern_class = type(pattern)
    generic_class = getattr(pattern_class, '__generic_class__', None)
    pattern_type = pattern.type
    parts = tuple(
        (name, _compile_pattern(getattr(pattern, name)))
        for name, parameter in signature(pattern_class).items()
        if parameter.default is inspect.Parameter.empty
    )

    def check(walker, expression):
        if not (
            generic_class is not None
            and isinstance(expression, generic_class)
            and expressions.is_leq_informative(expression.type, pattern_type)
            or isinstance(expression, pattern_class)
        ):
            return False
        for name, part in parts:
            if not part(walker, getattr(expression, name)):
                return False
        return True

    return check


def _compile_tuple_pattern(pattern):
    """:func:`_compile_pattern` of a tuple of patterns."""
    parts = tuple(map(_compile_pattern, pattern))

    def check(walker, expression):
        if not isinstance(expression, tuple):
            return pattern == expression
        if len(parts) != len(expression):
            return False
        for part, item in zip(parts, expression):
            if not part(walker, item):
                return False
        return True

    return check


def _compile_candidate(pattern):
    """
    The check of a pattern that :func:`_could_match` keeps: None when
    that settles it, as for an Expression class that is not parametrised.
    """
    if pattern is ... or (
        isclass(pattern)
        and issubclass(pattern, expressions.Expression)
        and not hasattr(pattern, '__generic_class__')
    ):
        return None
    return _compile_pattern(pattern)


# For each pattern matcher class, its patterns in order, their checks and,
# by class of expression, those that may match it: fixed once the class is
# made.
_DISPATCH = WeakKeyDictionary()


class PatternMatcher(metaclass=PatternMatchingMetaClass):
    """Class for expression pattern matching.

    Which ``pattern_match`` methods a class has is read at its first
    match, so overrides of them belong in the class body. They are asked
    only about the patterns that :func:`_could_match` keeps for the class
    of the expression.
    """

    def __init__(self, *args, **kwargs):
        pass

    @property
    def patterns(self):
        """Property holding an iterator of triplets ``(pattern, guard, action)``.

        - ``pattern``: is an Expression class, or instance where
          construction parameters and the type can be replaced
          by an ellipsis `...` to signal a wildcard. See
          :py:meth:`pattern_match` for more details.
        - ``guard``: is a function mapping an `Expression` instance
          to a boolean or ``None``.
        - ``action``: is the method receiving the matching ``expression``
          instance to be executed upon pattern and match being ``True``.
        """
        return iter(self._dispatch()[0])

    def _dispatch(self):
        """The patterns of this class in order, their checks, and the
        cache of those that may match each class of expression."""
        cls = self.__class__
        dispatch = _DISPATCH.get(cls)
        if dispatch is None:
            patterns = tuple(chain(*(
                pm.__patterns__ for pm in cls.mro()
                if hasattr(pm, '__patterns__')
            )))
            # A class with its own pattern_match methods is asked
            # about each pattern that _could_match keeps.
            own = any(
                getattr(cls, name) is not method
                for name, method in vars(PatternMatcher).items()
                if name.startswith('pattern_match')
            )
            compile_ = _check_by_walker if own else _compile_candidate
            checks = tuple(compile_(p.pattern) for p in patterns)
            dispatch = _DISPATCH[cls] = (patterns, checks, {})
        return dispatch

    def _candidate_patterns(self, expression):
        """The patterns, in order, that may match ``expression``."""
        patterns, checks, by_type = self._dispatch()
        expression_type = type(expression)
        # Parametrised classes have the patterns of their generic class,
        # and keying by them here would keep every one of them.
        if getattr(expression_type, '__parameterized__', False):
            expression_type = expression_type.__generic_class__
        candidates = by_type.get(expression_type)
        if candidates is None:
            candidates = by_type[expression_type] = tuple(
                Candidate(check, *p) for check, p in zip(checks, patterns)
                if _could_match(p.pattern, expression_type)
            )
        return candidates

    def match(self, expression):
        """Find the action for a given expression by going through the ``patterns``.

        Goes through the triplets in in ``patterns`` and calls the action
        specified by the first satisfied triplet.
        """

        if LOG.isEnabledFor(logging.INFO):
            return self._match_logged(expression)
        for check, _, guard, action in self._candidate_patterns(expression):
            if (check is None or check(self, expression)) and (
                guard is None or guard(expression)
            ):
                return action(self, expression)
        raise NeuroLangPatternMatchingNoMatch(f'No match for {expression}')

    def _match_logged(self, expression):
        """:meth:`match`, logging each pattern tried."""
        LOG.info(
            '\033[1m\033[91mExpression\033[0m: %(expression)s',
            {'expression': expression}
        )
        for _, pattern, guard, action in self._candidate_patterns(expression):
            name = '\033[1m\033[91m' + action.__qualname__ + '\033[0m'
            pattern_match = self.pattern_match(pattern, expression)
            guard_match = pattern_match and (
                guard is None or guard(expression)
            )
            if pattern_match and guard_match:
                LOG.info('\tMATCH %(name)s', {'name': name})
                LOG.info('\t\tpattern: %(pattern)s', {'pattern': pattern})
                LOG.info('\t\tguard: %(guard)s', {'guard': guard})
                result_expression = action(self, expression)
                LOG.info(
                    '\t\tresult: %(result_expression)s',
                    {'result_expression': result_expression}
                )
                break
            else:
                LOG.debug('\tNOMATCH %(name)s', {'name': name})
                LOG.debug(
                    '\t\tpattern: %(pattern)s %(pattern_match)s',
                    {'pattern': pattern, 'pattern_match': pattern_match}
                )
                LOG.debug(
                    '\t\tguard: %(guard)s %(guard_match)s',
                    {'guard': guard, 'guard_match': guard_match}
                )
        else:
            raise NeuroLangPatternMatchingNoMatch(f'No match for {expression}')

        return result_expression

    def pattern_match(self, pattern, expression):
        """Return ``True`` if ``pattern`` matches ``expression``.

        ``match`` uses :func:`_compile_pattern`, which must agree with this.

        Patterns are of the following form:

        - ``...`` matches everything.
        - :class:`Expression` class matches if ``expression`` is
          instance of the given class for any ``type``.
        - :class:`Expression` ``[T]`` matches if ``expression`` is
          instance of the given class with ``expression.type``
          a subtype of ``T``.
        - :class:`Expression` ``[T](Pattern_0, Pattern_1, .....,
          Pattern_N)`` matches if
          ``expression`` is instance of the given class with
          ``expression.type`` a subtype of ``T`` and recursively matches the
          construction parameters of the instance on the types given as
          ``Pattern_0``, ``Pattern_1``, etc.
        - ``(Pattern_0, ....., Pattern_N)`` matches when expression is a
          ``tuple`` of length `N + 1` where ``expression[0]`` matches
          ``Pattern_0``, ``expression[1]`` matches ``Pattern_1``, etc.
        - ``instance`` an instance of a python class not subclassing
          :class:`Expression` matches when
          ``instance == expression``
        """
        result = False
        log_message = None
        if pattern is ...:
            result = True
        elif isclass(pattern):
            if issubclass(pattern, expressions.Expression):
                result = isinstance(expression, pattern)
                log_message = "\t\tmatch type"
            else:
                raise ValueError(
                    'Class pattern matching only implemented '
                    'for Expression subclasses'
                )
        elif isinstance(pattern, expressions.Expression):
            result = self.pattern_match_expression(pattern, expression)
        elif isinstance(pattern, tuple) and isinstance(expression, tuple):
            result = self.pattern_match_tuple(pattern, expression)
        else:
            log_message = "\t\t\t\tMatch other %(pattern)s vs %(expression)s",
            result = pattern == expression

        if log_message is not None and LOG.isEnabledFor(FINEDEBUG):
            LOG.log(
                FINEDEBUG,
                log_message,
                {'expression': expression, 'pattern': pattern}
            )

        return result

    def pattern_match_expression(self, pattern, expression):
        if not (
            (
                hasattr(type(pattern), '__generic_class__') and
                isinstance(expression, type(pattern).__generic_class__) and
                expressions.is_leq_informative(
                    expression.type, pattern.type
                )
            ) or
            isinstance(expression, type(pattern))
        ):
            if LOG.isEnabledFor(FINEDEBUG):
                LOG.log(
                    FINEDEBUG,
                    "\t\t\t\t%(expression)s is not instance of pattern "
                    "class %(class)s",
                    {'expression': expression, 'class': pattern.__class__}
                )
            result = False
        elif isclass(pattern.type) and issubclass(pattern.type, Tuple):
            if LOG.isEnabledFor(FINEDEBUG):
                LOG.log(FINEDEBUG, "\t\t\t\tMatch tuple")
            if (
                isclass(expression.type) and
                issubclass(expression.type, Tuple)
            ):
                result = self.pattern_match_expression_tuple(
                    expression, pattern
                )
            else:
                result = False
        else:
            result = self.pattern_match_expression_parameters(
                pattern, expression
            )
        return result

    def pattern_match_expression_parameters(self, pattern, expression):
        parameters = signature(pattern.__class__)
        if LOG.isEnabledFor(FINEDEBUG):
            LOG.log(
                FINEDEBUG,
                "\t\t\t\tTrying to match parameters "
                "%(expression)s with %(pattern)s",
                {'expression': expression, 'pattern': pattern}
            )

        result = False
        for argname, arg in parameters.items():
            if arg.default is not inspect.Parameter.empty:
                continue
            p = getattr(pattern, argname)
            e = getattr(expression, argname)
            match = self.pattern_match(p, e)
            if not match:
                break
            else:
                if LOG.isEnabledFor(FINEDEBUG):
                    LOG.log(
                        FINEDEBUG,
                        "\t\t\t\t\tmatch %(p)s vs %(e)s",
                        {'p': p, 'e': e}
                    )
        else:
            result = True
        return result

    def pattern_match_expression_tuple(self, expression, pattern):
        result = True
        if (
            len(pattern.type.__args__) !=
            len(expression.type.__args__)
        ):
            result = False
        else:
            if pattern.value is ...:
                pattern_value = (
                    expressions.Constant[pattern.type.__args__[i]](...)
                    for i in range(len(pattern.type.__args__))
                )
            else:
                pattern_value = pattern.value
            for p, e in zip(pattern_value, expression.value):
                if not self.pattern_match(p, e):
                    result = False
                    break
            else:
                if LOG.isEnabledFor(FINEDEBUG):
                    LOG.log(
                        FINEDEBUG,
                        "\t\t\t\t\tMatched tuple's expression instance "
                        "%(expression)s with %(pattern)s",
                        {'expression': expression, 'pattern': pattern}
                    )
                result = True
        return result

    def pattern_match_tuple(self, pattern, expression):
        if len(pattern) != len(expression):
            result = False
        else:
            for p, e in zip(pattern, expression):
                if not self.pattern_match(p, e):
                    result = False
                    break
            else:
                if LOG.isEnabledFor(FINEDEBUG):
                    LOG.log(
                        FINEDEBUG,
                        "\t\t\t\tMatch tuples %(expression)s with %(pattern)s",
                        {'expression': expression, 'pattern': pattern}
                    )
                result = True
        return result


@lru_cache(maxsize=128)
def signature(cls):
    return inspect.signature(cls).parameters
