"""
Parse and resolve lmfit-style parameter constraint expressions.

Provides a pure API that maps user-facing component tokens onto full component
ids and lmfit parameter names, returning per-token issues instead of silently
dropping the whole expression. Used by optimization planning and (later) by
editor validation / fit-scope closure without depending on the optimizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Set

# Numbers first so ``1.5e3`` is not split into ``1`` / ``5e3``.
_TOKEN_RE = re.compile(
    r"(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)|"
    r"(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
)

# Identifiers that lmfit/asteval treat as math builtins or constants.
# Unresolved tokens in this set are left untouched; they are not component refs.
_LMFIT_BUILTIN_NAMES: frozenset[str] = frozenset(
    {
        "pi",
        "e",
        "inf",
        "nan",
        "True",
        "False",
        "abs",
        "sqrt",
        "exp",
        "log",
        "log10",
        "log2",
        "ln",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "min",
        "max",
        "floor",
        "ceil",
        "round",
        "fabs",
        "pow",
        "power",
        "hypot",
        "erf",
        "erfc",
        "sign",
        "where",
    }
)

ComponentRefStatus = Literal["exact", "prefix", "unknown", "ambiguous"]
ExpressionIssueCode = Literal[
    "unknown_component",
    "ambiguous_component",
    "missing_parameter",
]


@dataclass(frozen=True)
class ComponentReferenceMatch:
    """
    Result of matching one identifier against known component ids.

    Attributes
    ----------
    token : str
        Original identifier from the expression.
    status : {"exact", "prefix", "unknown", "ambiguous"}
        How the token related to ``component_ids``.
    component_id : str or None
        Resolved full id when ``status`` is ``exact`` or ``prefix``.
    candidates : tuple of str
        Matching ids when ``status`` is ``ambiguous`` (may be empty otherwise).
    """

    token: str
    status: ComponentRefStatus
    component_id: str | None = None
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpressionComponentRef:
    """
    One successfully resolved component reference inside an expression.

    Attributes
    ----------
    token : str
        Original text span that resolved to a component.
    start, end : int
        Half-open character range into the source expression.
    component_id : str
        Full component id after prefix/exact resolution.
    parameter_name : str
        Parameter on the target component (same name as the constrained
        parameter of the owner — dotted ``id.param`` syntax comes later).
    """

    token: str
    start: int
    end: int
    component_id: str
    parameter_name: str


@dataclass(frozen=True)
class ExpressionIssue:
    """
    One unresolved or invalid token in an expression.

    Attributes
    ----------
    token : str
        Offending identifier (or empty when not applicable).
    start, end : int
        Half-open character range into the source expression.
    code : ExpressionIssueCode
        Machine-readable reason.
    message : str
        Human-readable explanation suitable for tooltips.
    """

    token: str
    start: int
    end: int
    code: ExpressionIssueCode
    message: str


@dataclass(frozen=True)
class ParsedParameterExpression:
    """
    Pure parse of one parameter constraint expression.

    Attributes
    ----------
    source : str
        Original expression text.
    references : tuple of ExpressionComponentRef
        Successfully resolved component references (order of appearance).
    issues : tuple of ExpressionIssue
        Per-token problems; empty when the expression is fully valid.
    lmfit_expr : str or None
        Expression with component tokens rewritten to ``{id}_{param}`` for
        lmfit, or ``None`` when any issue prevents a safe translation.
    """

    source: str
    references: tuple[ExpressionComponentRef, ...]
    issues: tuple[ExpressionIssue, ...]
    lmfit_expr: str | None


def match_component_reference(
    token: str,
    component_ids: Iterable[str],
) -> ComponentReferenceMatch:
    """
    Classify how ``token`` matches the known component id set.

    Exact id match wins. Otherwise a unique ``id.startswith(token)`` match is a
    prefix hit; multiple prefix hits are ambiguous; none is unknown.

    Parameters
    ----------
    token : str
        Identifier from an expression (short prefix or full id).
    component_ids : Iterable[str]
        Known component ids for the current resolution scope.

    Returns
    -------
    ComponentReferenceMatch
        Status plus resolved id or ambiguous candidates.
    """
    ids = tuple(component_ids)
    if token in ids:
        return ComponentReferenceMatch(token=token, status="exact", component_id=token)
    matches = tuple(cid for cid in ids if cid.startswith(token))
    if len(matches) == 1:
        return ComponentReferenceMatch(
            token=token,
            status="prefix",
            component_id=matches[0],
            candidates=matches,
        )
    if len(matches) > 1:
        return ComponentReferenceMatch(
            token=token,
            status="ambiguous",
            candidates=matches,
        )
    return ComponentReferenceMatch(token=token, status="unknown")


def resolve_component_reference(token: str, component_ids: Iterable[str]) -> str | None:
    """
    Map an expression token to a full component id.

    Exact id match always applies. Otherwise, return the unique component id such that
    ``id.startswith(token)``.

    Parameters
    ----------
    token : str
        Identifier from an expression (short prefix or full id).
    component_ids : Iterable[str]
        Known component ids for the current optimization scope.

    Returns
    -------
    str or None
        Resolved full id, or ``None`` if unknown or ambiguous.
    """
    return match_component_reference(token, component_ids).component_id


def parse_parameter_expression(
    expr: str,
    *,
    owner_component_id: str,
    parameter_name: str,
    known_component_ids: Iterable[str],
    parameter_names_by_component: Mapping[str, Set[str]] | None = None,
) -> ParsedParameterExpression:
    """
    Parse a constraint expression into references, issues, and an lmfit string.

    Bare component tokens mean “the same parameter name on that component”
    (current storage semantics). Numbers and known lmfit builtins are ignored.
    Failed resolution yields per-token :class:`ExpressionIssue` entries and
    ``lmfit_expr is None``.

    Parameters
    ----------
    expr : str
        Raw constraint expression (may be empty).
    owner_component_id : str
        Component that owns the constrained parameter (used only for callers;
        self-references are allowed).
    parameter_name : str
        Name of the constrained parameter; also the parameter read on each
        referenced component until dotted syntax exists.
    known_component_ids : Iterable[str]
        Component ids visible in the current scope.
    parameter_names_by_component : mapping, optional
        ``component_id → set of parameter names``. When provided, references to
        components that lack ``parameter_name`` become ``missing_parameter``
        issues. When omitted, that check is skipped.

    Returns
    -------
    ParsedParameterExpression
        Structured parse result; pure (no graph mutation).
    """
    known_ids = frozenset(known_component_ids)
    references: list[ExpressionComponentRef] = []
    issues: list[ExpressionIssue] = []
    # (start, end, replacement) for successful refs; applied right-to-left.
    replacements: list[tuple[int, int, str]] = []

    for match in _TOKEN_RE.finditer(expr):
        if match.lastgroup == "number":
            continue

        token = match.group("ident")
        start, end = match.span()
        ref_match = match_component_reference(token, known_ids)

        if ref_match.status in {"exact", "prefix"}:
            component_id = ref_match.component_id
            assert component_id is not None
            if (
                parameter_names_by_component is not None
                and parameter_name not in parameter_names_by_component.get(component_id, ())
            ):
                issues.append(
                    ExpressionIssue(
                        token=token,
                        start=start,
                        end=end,
                        code="missing_parameter",
                        message=(f"component '{component_id}' has no parameter '{parameter_name}'"),
                    )
                )
                continue

            references.append(
                ExpressionComponentRef(
                    token=token,
                    start=start,
                    end=end,
                    component_id=component_id,
                    parameter_name=parameter_name,
                )
            )
            replacements.append((start, end, f"{component_id}_{parameter_name}"))
            continue

        if ref_match.status == "ambiguous":
            issues.append(
                ExpressionIssue(
                    token=token,
                    start=start,
                    end=end,
                    code="ambiguous_component",
                    message=f"ambiguous component reference '{token}'",
                )
            )
            continue

        if token in _LMFIT_BUILTIN_NAMES:
            continue

        issues.append(
            ExpressionIssue(
                token=token,
                start=start,
                end=end,
                code="unknown_component",
                message=f"unknown component reference '{token}'",
            )
        )

    if issues:
        return ParsedParameterExpression(
            source=expr,
            references=tuple(references),
            issues=tuple(issues),
            lmfit_expr=None,
        )

    lmfit_expr = expr
    for start, end, replacement in sorted(replacements, key=lambda item: item[0], reverse=True):
        lmfit_expr = lmfit_expr[:start] + replacement + lmfit_expr[end:]

    return ParsedParameterExpression(
        source=expr,
        references=tuple(references),
        issues=(),
        lmfit_expr=lmfit_expr,
    )


def rewrite_expression_component_ids(
    expr: str,
    id_map: Mapping[str, str],
) -> str:
    """
    Rewrite component id tokens in ``expr`` using ``id_map``.

    Tokens that resolve (exact or unique prefix) to a key in ``id_map`` are
    replaced with the mapped id. Numbers, lmfit builtins, and unresolved
    tokens are left unchanged.

    Parameters
    ----------
    expr : str
        Raw constraint expression.
    id_map : Mapping[str, str]
        Source component id → replacement id.

    Returns
    -------
    str
        Expression with remapped component references.
    """
    if not expr or not id_map:
        return expr
    known = frozenset(id_map)
    replacements: list[tuple[int, int, str]] = []
    for match in _TOKEN_RE.finditer(expr):
        if match.lastgroup != "ident":
            continue
        token = match.group("ident")
        if token in _LMFIT_BUILTIN_NAMES:
            continue
        ref = match_component_reference(token, known)
        if ref.status in {"exact", "prefix"} and ref.component_id is not None:
            start, end = match.span()
            replacements.append((start, end, id_map[ref.component_id]))
    rewritten = expr
    for start, end, replacement in sorted(replacements, key=lambda item: item[0], reverse=True):
        rewritten = rewritten[:start] + replacement + rewritten[end:]
    return rewritten


def shortest_unique_prefix(
    component_id: str,
    all_ids: Iterable[str],
    *,
    min_len: int = 5,
) -> str:
    """
    Return the shortest unique ``startswith`` prefix of ``component_id``.

    Matches the resolution rules used by :func:`match_component_reference`: a
    prefix is unique when exactly one known id starts with it. Prefers at
    least ``min_len`` characters when the id is long enough (tree display
    uses 5).

    Parameters
    ----------
    component_id : str
        Full component identifier to abbreviate.
    all_ids : iterable of str
        Known component ids in the insertion scope.
    min_len : int, optional
        Prefer prefixes at least this long when possible.

    Returns
    -------
    str
        Unique prefix, or the full id if no shorter unique prefix exists.
    """
    if not component_id:
        return component_id
    ids = {cid for cid in all_ids if cid}
    ids.add(component_id)
    start = min(max(1, min_len), len(component_id))
    for length in range(start, len(component_id) + 1):
        prefix = component_id[:length]
        matches = [cid for cid in ids if cid.startswith(prefix)]
        if len(matches) == 1:
            return prefix
    return component_id


def validate_transferred_expressions(
    parameters: Mapping[tuple[str, str], tuple[float, float, float, str | None]],
    affected: Set[tuple[str, str]],
) -> None:
    """Validate all constraints connected to transferred parameters before mutation.

    Values and bounds describe the proposed state on the working energy scale.
    A linked parameter must already equal the expression evaluated on that state.
    """
    import math

    from asteval import Interpreter

    components: dict[str, set[str]] = {}
    for component_id, name in parameters:
        components.setdefault(component_id, set()).add(name)
    parsed = {}
    graph: dict[tuple[str, str], set[tuple[str, str]]] = {key: set() for key in parameters}
    directed: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for key, (_, _, _, expr) in parameters.items():
        if not expr:
            continue
        result = parse_parameter_expression(
            expr,
            owner_component_id=key[0],
            parameter_name=key[1],
            known_component_ids=components,
            parameter_names_by_component=components,
        )
        parsed[key] = result
        refs = {(ref.component_id, ref.parameter_name) for ref in result.references}
        directed[key] = refs
        for ref in refs:
            graph[key].add(ref)
            graph[ref].add(key)
    closure = set(affected)
    pending = list(affected)
    while pending:
        key = pending.pop()
        for neighbor in graph.get(key, ()):
            if neighbor not in closure:
                closure.add(neighbor)
                pending.append(neighbor)

    visiting: set[tuple[str, str]] = set()
    visited: set[tuple[str, str]] = set()

    def visit(key: tuple[str, str]) -> None:
        if key in visiting:
            raise ValueError(f"Cyclic expression involving {key[0]}.{key[1]}")
        if key in visited:
            return
        visiting.add(key)
        for ref in directed.get(key, ()):
            visit(ref)
        visiting.remove(key)
        visited.add(key)

    symbols = {f"{cid}_{name}": value[0] for (cid, name), value in parameters.items()}
    for key in closure:
        result = parsed.get(key)
        if result is None:
            continue
        expr = result.source
        if result.issues:
            details = "; ".join(issue.message for issue in result.issues)
            raise ValueError(f"Invalid expression {key[0]}.{key[1]} = {expr}: {details}")
        visit(key)
        interpreter = Interpreter(usersyms=symbols, minimal=True)
        evaluated = interpreter(result.lmfit_expr)
        try:
            number = float(evaluated)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Cannot evaluate {key[0]}.{key[1]} = {expr}") from exc
        value, lower, upper, _ = parameters[key]
        if interpreter.error or not math.isfinite(number):
            raise ValueError(f"Cannot evaluate {key[0]}.{key[1]} = {expr}")
        if not lower - 1e-9 <= number <= upper + 1e-9 or not math.isclose(
            value, number, rel_tol=1e-9, abs_tol=1e-8
        ):
            raise ValueError(f"Conflicting expression {key[0]}.{key[1]} = {expr}")
