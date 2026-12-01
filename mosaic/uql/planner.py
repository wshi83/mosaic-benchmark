"""UQL compilation as in UQE (Dai et al., 2024): logical plan enumeration and cost-based selection.

Planning enumerates clause orderings and fusion opportunities, estimates the LLM cost of
each candidate (cost ~ number of rows fed to the LLM), and picks the cheapest. The plan
operators, UQE's kernels and their fusions, are:

    STRUCTURED_FILTER  concrete-column predicates evaluated first, free (no LLM)
    AGG_WHERE          fused aggregation + NL filter -> stratified sampling kernel
    WHERE_LIMIT        fused NL filter + LIMIT -> online-learning retrieval kernel
    WHERE_SCAN         NL filter without LIMIT -> full scan (cost |T|)
    SELECT_GROUPBY     fused semantic extraction + taxonomy classify
    SELECT_MAP         per-row semantic extraction (cost |T|)
    AGG_CONCRETE       aggregation over the filtered rows, free (no LLM)
    ORDER_BY, TO       concrete ops, free
"""

from dataclasses import dataclass, field

from mosaic.uql.ast_nodes import NL, Agg, Compare, NLPredicate
from mosaic.uql.parser import parse


@dataclass
class Op:
    """One plan operator: its kind, its parameters and its estimated rows fed to the LLM."""

    kind: str
    params: dict = field(default_factory=dict)
    est_rows_to_llm: float = 0.0


@dataclass
class Plan:
    """A sequence of operators with its estimated cost, in rows fed to the LLM."""

    ops: list
    est_cost_rows: float

    def describe(self) -> str:
        """Return the operator kinds joined by arrows, with the estimated number of LLM rows."""
        steps = " -> ".join(o.kind for o in self.ops)
        return f"{steps} (est LLM rows: {self.est_cost_rows:g})"


def _split_where(where) -> tuple[list, list]:
    """Split a DNF WHERE clause into structured and natural-language predicates.

    As in UQE, concrete-column predicates are evaluated first, then the NL predicates on the
    filtered table.

    Returns:
        A tuple (structured_predicates, nl_predicates), each flattened over the disjuncts.
    """
    structured, nl = [], []
    for conj in where.disjuncts:
        for pred in conj:
            if isinstance(pred, NLPredicate) or (
                isinstance(pred, Compare) and isinstance(pred.value, NL)
            ):
                nl.append(pred)
            else:
                structured.append(pred)
    return structured, nl


def compile_query(
    query,
    table_size: int,
    budget_agg: int = 128,
    budget_retrieval: int = 256,
    budget_taxonomy: int = 16,
) -> Plan:
    """Compile UQL (a string or a `Query` tree) into the cheapest physical plan.

    Args:
        query: UQL text or an already parsed `Query`.
        table_size: Number of rows of the table, the cost of a full scan.
        budget_agg: Rows sampled by the aggregation kernel and classified by group-by.
        budget_retrieval: Rows labeled by the retrieval kernel.
        budget_taxonomy: Rows in the taxonomy-building prompt of group-by.
    """
    q = parse(query) if isinstance(query, str) else query
    candidates = []

    structured, nl_preds = ([], [])
    if q.where is not None:
        structured, nl_preds = _split_where(q.where)

    base_ops = []
    if structured:
        base_ops.append(Op("STRUCTURED_FILTER", {"predicates": structured}))

    has_agg = any(isinstance(s, Agg) for s in q.select)
    has_groupby = bool(q.group_by)
    has_nl_select = any(isinstance(s, NL) for s in q.select)

    if has_agg and not has_groupby:
        if nl_preds:
            # Candidate A: fused AGG_WHERE via stratified sampling (budget rows).
            candidates.append(
                Plan(
                    base_ops
                    + [
                        Op(
                            "AGG_WHERE",
                            {"predicates": nl_preds, "agg": q.select, "budget": budget_agg},
                            budget_agg,
                        )
                    ],
                    budget_agg,
                )
            )
            # Candidate B: naive scan-filter, then aggregate (cost |T|).
            candidates.append(
                Plan(
                    base_ops
                    + [
                        Op("WHERE_SCAN", {"predicates": nl_preds}, table_size),
                        Op("AGG_CONCRETE", {"agg": q.select}),
                    ],
                    table_size,
                )
            )
        else:
            candidates.append(Plan(base_ops + [Op("AGG_CONCRETE", {"agg": q.select})], 0))

    elif has_groupby:
        # UQE says that classification runs "|T| LLM calls"; T here is the kernel's INPUT table,
        # which for group-by (an aggregation query) is the stochastic table produced by the
        # sampling proposal, i.e. budget_agg rows, not the full base table. The costs that UQE
        # reports confirm this: UQE group-by on 402k-row AirDialog costs $0.04 (~144 haiku
        # calls), impossible under full-table classification (~$50).
        gb_cost = budget_taxonomy + budget_agg
        ops = list(base_ops)
        if nl_preds:
            # GROUPBY+WHERE fusion of UQE: both share the same sampling proposal.
            ops.append(
                Op(
                    "AGG_WHERE",
                    {"predicates": nl_preds, "budget": budget_agg, "feeds_groupby": True},
                    budget_agg,
                )
            )
        # SELECT+GROUPBY fusion of UQE: extraction shares the classify call.
        ops.append(
            Op(
                "SELECT_GROUPBY",
                {
                    "group_by": q.group_by,
                    "select": q.select,
                    "taxonomy_budget": budget_taxonomy,
                    "classify_budget": budget_agg,
                    "limit": q.limit,
                },
                gb_cost,
            )
        )
        candidates.append(Plan(ops, sum(o.est_rows_to_llm for o in ops)))

    else:  # non-aggregation: retrieval / mapping
        ops = list(base_ops)
        cost = 0.0
        if nl_preds and q.limit is not None:
            # WHERE+LIMIT fusion of UQE: online learning with early termination.
            budget = budget_retrieval
            ops.append(
                Op(
                    "WHERE_LIMIT",
                    {"predicates": nl_preds, "budget": budget, "limit": q.limit},
                    budget,
                )
            )
            cost += budget
        elif nl_preds:
            ops.append(Op("WHERE_SCAN", {"predicates": nl_preds}, table_size))
            cost += table_size
        if has_nl_select:
            sel_cost = min(q.limit or table_size, table_size)
            ops.append(Op("SELECT_MAP", {"select": q.select}, sel_cost))
            cost += sel_cost
        if q.order_by:
            ops.append(Op("ORDER_BY", {"order_by": q.order_by}))
        candidates.append(Plan(ops, cost))

    if q.to:
        for c in candidates:
            c.ops.append(Op("TO", {"target": q.to}))

    return min(candidates, key=lambda c: c.est_cost_rows)
