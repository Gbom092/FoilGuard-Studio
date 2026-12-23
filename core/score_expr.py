"""Expressões de pontuação seguras (sem ``eval`` livre).

Aceita números, as variáveis passadas, ``+ - * / ** %``, comparações,
``a if c else b`` e as funções ``min, max, abs, sqrt, log, exp, floor, ceil``.
Usada pela pontuação da competição no otimizador da aeronave.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Dict, Mapping

FUNCTIONS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "log": math.log,
             "exp": math.exp, "floor": math.floor, "ceil": math.ceil}
VARIABLES = ("carga", "vazia", "total", "envergadura", "area", "margem", "clmax", "ld", "estol", "v_estol")
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _parse(text: str) -> ast.AST:
    if not text or not text.strip():
        raise ValueError("Expressão de pontuação vazia.")
    if len(text) > 400:
        raise ValueError("Expressão de pontuação longa demais.")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Expressão de pontuação inválida: {exc.msg}") from exc


def _eval(node: ast.AST, env: Mapping[str, float]):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Variável desconhecida na pontuação: {node.id}")
        return float(env[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(b) > 10:
            raise ValueError("Expoente grande demais na pontuação.")
        return _BIN[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
        return float(_CMP[type(node.ops[0])](_eval(node.left, env), _eval(node.comparators[0], env)))
    if isinstance(node, ast.IfExp):
        return _eval(node.body, env) if _eval(node.test, env) else _eval(node.orelse, env)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
            and not node.keywords and 1 <= len(node.args) <= 4):
        return float(FUNCTIONS[node.func.id](*[_eval(a, env) for a in node.args]))
    raise ValueError(f"Construção não permitida na pontuação: {ast.dump(node)[:60]}")


def evaluate_expression(text: str, variables: Mapping[str, float]) -> float:
    """Valor da expressão; ``ValueError`` se ela usar algo não permitido."""
    return float(_eval(_parse(text), dict(variables)))


def check_expression(text: str) -> None:
    """Valida a expressão com valores típicos (levanta ``ConfigError``)."""
    from core.config import ConfigError

    sample: Dict[str, float] = {k: 1.0 for k in VARIABLES}
    sample.update(carga=5.0, vazia=3.0, total=8.0, envergadura=2.0, area=0.8, margem=0.12, clmax=1.6, ld=12.0,
                  estol=0.4, v_estol=10.0)
    try:
        evaluate_expression(text, sample)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    except ArithmeticError:
        pass
