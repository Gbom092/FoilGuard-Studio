"""Painel de resultados: números-chave e lista curta de cada aba."""

from types import SimpleNamespace as N

from core.result_views import fmt, view


def test_selecao_tem_vencedor_e_lista():
    rows = [{"profile": "A", "topsis_score": 0.9}, {"profile": "B", "topsis_score": 0.8}]
    res = N(topsis=N(ranking=lambda: rows), metrics={"A": {"CLmax": 1.6, "CL_CDref": 80.0}})
    cards, top = view("selection_tab", res)
    assert cards[0] == ("Vencedor", "A")
    assert ("CLmax", "1,6") in cards
    cols, items = top
    assert cols[1] == "Perfil" and [k for _v, k in items] == ["A", "B"]


def test_generico_usa_o_summary():
    res = N(result=N(summary=lambda: {"início do estol, seção crítica [°]": 17.15, "região": "raiz",
                                      "CLmax pela seção crítica": 1.25}))
    cards, top = view("stall_tab", res)
    assert cards[0] == ("Início do estol", "17,1")
    assert ("Onde começa", "raiz") in cards and top is None


def test_nunca_levanta():
    assert view("selection_tab", object()) == ([], None)
    assert fmt(float("nan")) == "—" and fmt(1234.0) == "1.234" and fmt(True) == "sim"
