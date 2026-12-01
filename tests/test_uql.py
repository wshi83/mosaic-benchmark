"""Tests of the UQL parser and planner.

The parser tests include the three query templates of UQE (Dai et al., 2024).
"""

from mosaic.uql.ast_nodes import NL, Agg, Compare, NLPredicate, Star, Var
from mosaic.uql.parser import parse
from mosaic.uql.planner import compile_query


def test_parse_aggregation_template():
    q = parse('SELECT COUNT(*) FROM movie_reviews WHERE "the review is positive"')
    assert q.table == "movie_reviews"
    assert isinstance(q.select[0], Agg) and q.select[0].op == "COUNT"
    assert isinstance(q.select[0].arg, Star)
    assert isinstance(q.where.disjuncts[0][0], NLPredicate)
    assert q.is_aggregation


def test_parse_retrieval_template():
    q = parse('SELECT * FROM dialogs WHERE "customer asked to cancel flight" LIMIT 256')
    assert isinstance(q.select[0], Star)
    assert q.limit == 256
    assert not q.is_aggregation


def test_parse_groupby_template():
    q = parse(
        "SELECT derived_attribute, COUNT(*) FROM dialogs "
        'GROUP BY "the outcome of the dialog" AS derived_attribute LIMIT 10'
    )
    assert isinstance(q.select[0], Var)
    assert isinstance(q.select[1], Agg)
    assert isinstance(q.group_by[0], NL)
    assert q.group_by[0].alias == "derived_attribute"
    assert q.limit == 10
    assert q.is_aggregation


def test_parse_mixed_predicates_and_clauses():
    q = parse(
        'SELECT review, "the main complaint" AS issue FROM reviews '
        'WHERE stars < 3 AND "mentions shipping" ORDER BY stars DESC LIMIT 5 TO out'
    )
    preds = q.where.disjuncts[0]
    assert isinstance(preds[0], Compare) and preds[0].op == "<" and preds[0].value == 3
    assert isinstance(preds[1], NLPredicate)
    assert q.order_by.desc and q.limit == 5 and q.to == "out"


def test_parse_or_dnf():
    q = parse('SELECT * FROM t WHERE "a" AND "b" OR "c" LIMIT 1')
    assert len(q.where.disjuncts) == 2
    assert len(q.where.disjuncts[0]) == 2


def test_plan_agg_where_uses_stratified_kernel():
    plan = compile_query(
        'SELECT COUNT(*) FROM reviews WHERE "the review is positive"', table_size=50_000
    )
    kinds = [o.kind for o in plan.ops]
    assert "AGG_WHERE" in kinds
    assert plan.est_cost_rows == 128  # budget, not 50k scan


def test_plan_where_limit_fuses_to_online_learning():
    plan = compile_query(
        'SELECT * FROM dialogs WHERE "customer cancels" LIMIT 256', table_size=400_000
    )
    assert [o.kind for o in plan.ops] == ["WHERE_LIMIT"]
    assert plan.est_cost_rows == 256


def test_plan_groupby_fusion():
    plan = compile_query(
        "SELECT derived_attribute, COUNT(*) FROM dialogs "
        'GROUP BY "the outcome of the dialog" AS derived_attribute LIMIT 10',
        table_size=400_000,
    )
    kinds = [o.kind for o in plan.ops]
    assert "SELECT_GROUPBY" in kinds
    assert plan.est_cost_rows <= 16 + 128  # taxonomy + classify budgets, not |T|


def test_plan_structured_filter_first():
    plan = compile_query(
        'SELECT * FROM t WHERE stars < 3 AND "mentions shipping" LIMIT 10', table_size=10_000
    )
    assert plan.ops[0].kind == "STRUCTURED_FILTER"


def test_plan_where_without_limit_costs_full_scan():
    plan = compile_query('SELECT * FROM t WHERE "x"', table_size=1234)
    assert plan.est_cost_rows == 1234
