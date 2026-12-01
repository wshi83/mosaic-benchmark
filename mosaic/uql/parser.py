"""UQL lexer and parser in ply (lex/yacc), transcribed from UQE (Dai et al., 2024).

The tokenizer pattern set and the context-free grammar are verbatim from UQE; the semantic
actions build the syntax tree of `mosaic.uql.ast_nodes`. ply reads the token patterns and the
grammar rules from the docstrings of the `t_*` and `p_*` functions, so those docstrings are
part of the code. `parse(query)` returns the `Query` of a UQL string and raises SyntaxError
on an illegal character or a grammar error.
"""

import ply.lex as lex
import ply.yacc as yacc

from mosaic.uql.ast_nodes import NL, Agg, Compare, NLPredicate, OrderBy, Query, Star, Var, WhereExpr

# Lexer: reserved words and token patterns.

reserved = {
    "select": "SELECT",
    "from": "FROM",
    "where": "WHERE",
    "as": "AS",
    "limit": "LIMIT",
    "group": "GROUP",
    "order": "ORDER",
    "by": "BY",
    "to": "TO",
    "and": "AND",
    "or": "OR",
    "count": "COUNT",
    "avg": "AVG",
    "sum": "SUM",
    "desc": "DESC",
}

tokens = [
    "SEPARATOR",
    "ALL",
    "NL_LITERAL",
    "VAR_NAME",
    "COMPARE_OPERATOR",
    "INTEGER",
    "FLOAT",
    "LEFT_PARENTHESIS",
    "RIGHT_PARENTHESIS",
] + list(reserved.values())

t_SEPARATOR = r","
t_ALL = r"\*"
t_COMPARE_OPERATOR = r"(<>|>=|<=|!=|>|<|=)"
t_LEFT_PARENTHESIS = r"\("
t_RIGHT_PARENTHESIS = r"\)"
t_ignore = " \t\n"


def t_NL_LITERAL(t):
    r'"((?:\\.|[^"\\])*)"'
    t.value = t.value[1:-1]
    return t


def t_FLOAT(t):
    r"[+-]?[0-9]*\.[0-9]+"
    t.value = float(t.value)
    return t


def t_INTEGER(t):
    r"[-]?\d+"
    t.value = int(t.value)
    return t


def t_VAR_NAME(t):
    r"[a-zA-Z_][a-zA-Z_0-9]*(\.[a-zA-Z_][a-zA-Z_0-9]*)*"
    t.type = reserved.get(t.value.lower(), "VAR_NAME")
    return t


def t_error(t):
    raise SyntaxError(f"Illegal character {t.value[0]!r} at position {t.lexpos}")


lexer = lex.lex()

# fmt: off
# Parser: grammar rules and semantic actions.


def p_uql_query(p):
    """uql_query : select_clause from_clause
                 | select_clause from_clause optional_clause_combo"""
    q = Query(select=p[1], table=p[2])
    if len(p) == 4:
        for kind, val in p[3]:
            setattr(q, kind, val)
    p[0] = q


def p_optional_clause_combo(p):
    """optional_clause_combo : optional_clause_combo optional_clause
                             | optional_clause"""
    p[0] = p[1] + [p[2]] if len(p) == 3 else [p[1]]


def p_optional_clause(p):
    """optional_clause : limit_clause
                       | to_clause
                       | where_clause
                       | group_by_clause
                       | order_by_clause"""
    p[0] = p[1]


def p_select_clause(p):
    """select_clause : SELECT select_expression"""
    p[0] = p[2]


def p_select_expression(p):
    """select_expression : select_expression SEPARATOR select_literal
                         | select_literal"""
    p[0] = p[1] + [p[3]] if len(p) == 4 else [p[1]]


def p_select_literal(p):
    """select_literal : ALL
                      | variable_literal
                      | nl_literal
                      | aggregation
                      | INTEGER"""
    p[0] = Star() if p[1] == "*" else p[1]


def p_aggregation(p):
    """aggregation : agg_op LEFT_PARENTHESIS VAR_NAME RIGHT_PARENTHESIS
                   | agg_op LEFT_PARENTHESIS ALL RIGHT_PARENTHESIS
                   | agg_op LEFT_PARENTHESIS VAR_NAME RIGHT_PARENTHESIS AS VAR_NAME
                   | agg_op LEFT_PARENTHESIS ALL RIGHT_PARENTHESIS AS VAR_NAME"""
    arg = Star() if p[3] == "*" else Var(p[3])
    alias = p[6] if len(p) == 7 else None
    p[0] = Agg(op=p[1].upper(), arg=arg, alias=alias)


def p_agg_op(p):
    """agg_op : AVG
              | COUNT
              | SUM"""
    p[0] = p[1]


def p_variable_literal(p):
    """variable_literal : VAR_NAME
                        | VAR_NAME AS VAR_NAME"""
    p[0] = Var(p[1], alias=p[3] if len(p) == 4 else None)


def p_nl_literal(p):
    """nl_literal : NL_LITERAL
                  | NL_LITERAL AS VAR_NAME"""
    p[0] = NL(p[1], alias=p[3] if len(p) == 4 else None)


def p_from_clause(p):
    """from_clause : FROM VAR_NAME"""
    p[0] = p[2]


def p_where_clause(p):
    """where_clause : WHERE where_expression"""
    p[0] = ("where", p[2])


def p_where_expression(p):
    """where_expression : where_expression AND predicate
                        | where_expression OR predicate
                        | predicate"""
    if len(p) == 2:
        p[0] = WhereExpr(disjuncts=[[p[1]]])
    elif p[2].lower() == "and":
        expr = p[1]
        expr.disjuncts[-1].append(p[3])
        p[0] = expr
    else:  # or
        expr = p[1]
        expr.disjuncts.append([p[3]])
        p[0] = expr


def p_group_by_clause(p):
    """group_by_clause : GROUP BY group_by_expression"""
    p[0] = ("group_by", p[3])


def p_group_by_expression(p):
    """group_by_expression : group_by_expression SEPARATOR group_by_literal
                           | group_by_literal"""
    p[0] = p[1] + [p[3]] if len(p) == 4 else [p[1]]


def p_group_by_literal(p):
    """group_by_literal : variable_literal
                        | nl_literal"""
    p[0] = p[1]


def p_order_by_clause(p):
    """order_by_clause : ORDER BY order_by_expression
                       | ORDER BY order_by_expression DESC"""
    p[0] = ("order_by", OrderBy(items=p[3], desc=len(p) == 5))


def p_order_by_expression(p):
    """order_by_expression : order_by_expression SEPARATOR order_by_literal
                           | order_by_literal"""
    p[0] = p[1] + [p[3]] if len(p) == 4 else [p[1]]


def p_order_by_literal(p):
    """order_by_literal : VAR_NAME
                        | NL_LITERAL
                        | INTEGER"""
    p[0] = p[1]


def p_predicate(p):
    """predicate : NL_LITERAL
                 | VAR_NAME COMPARE_OPERATOR NL_LITERAL
                 | VAR_NAME COMPARE_OPERATOR INTEGER
                 | VAR_NAME COMPARE_OPERATOR FLOAT"""
    if len(p) == 2:
        p[0] = NLPredicate(p[1])
    else:
        p[0] = Compare(var=p[1], op=p[2], value=p[3])


def p_limit_clause(p):
    """limit_clause : LIMIT INTEGER"""
    p[0] = ("limit", p[2])


def p_to_clause(p):
    """to_clause : TO VAR_NAME"""
    p[0] = ("to", p[2])


def p_error(p):
    raise SyntaxError(f"UQL syntax error at {p!r}")
# fmt: on


_parser = yacc.yacc(write_tables=False, debug=False)


def parse(query: str) -> Query:
    return _parser.parse(query, lexer=lexer.clone())
