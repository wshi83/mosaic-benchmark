"""Syntax tree nodes of UQL, the query language of UQE (Dai et al., 2024)."""

from dataclasses import dataclass, field


@dataclass
class Star:
    """The `*` of a select list or of an aggregate such as COUNT(*)."""


@dataclass
class Var:
    """A variable name (a column or an alias), with an optional AS alias."""

    name: str
    alias: str | None = None


@dataclass
class NL:
    """Natural-language literal, e.g. "the review is positive"."""

    text: str
    alias: str | None = None


@dataclass
class Agg:
    """An aggregate over a variable or over `*`, with an optional AS alias."""

    op: str  # COUNT | AVG | SUM
    arg: object  # Var or Star
    alias: str | None = None


@dataclass
class NLPredicate:
    """A WHERE predicate stated in natural language."""

    text: str


@dataclass
class Compare:
    """A WHERE predicate that compares a variable with a literal."""

    var: str
    op: str  # <> >= <= != > < =
    value: object  # NL | int | float


@dataclass
class WhereExpr:
    """A WHERE clause in disjunctive normal form: an OR over AND-conjunctions, as in UQE."""

    disjuncts: list = field(default_factory=list)  # list[list[predicate]]


@dataclass
class OrderBy:
    """An ORDER BY clause: the sort keys and whether the order is descending."""

    items: list
    desc: bool = False


@dataclass
class Query:
    """A UQL query: the select list, the table and the optional clauses (None when absent)."""

    select: list  # list of Star|Var|NL|Agg|int
    table: str
    where: WhereExpr | None = None
    group_by: list | None = None  # list of Var|NL
    order_by: OrderBy | None = None
    limit: int | None = None
    to: str | None = None

    @property
    def is_aggregation(self) -> bool:
        """Whether this is an aggregation query, which in UQE summarizes groups of rows.

        True when the select list has an aggregate or the query has a GROUP BY clause.
        """
        return any(isinstance(s, Agg) for s in self.select) or bool(self.group_by)
