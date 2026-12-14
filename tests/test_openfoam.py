"""Arquivos de caso do OpenFOAM: sub-relaxação."""

from __future__ import annotations


def test_sub_relaxacao_configuravel(tmp_path):
    from flow.openfoam import RELAX_PRESETS, CaseSettings, write_case

    def fv(cs, relaxed):
        case = tmp_path / f"c{len(list(tmp_path.iterdir()))}"
        for sub in ("system", "constant", "0"):
            (case / sub).mkdir(parents=True)
        write_case(case, 4.0, cs, relaxed=relaxed)
        return (case / "system" / "fvSolution").read_text()

    padrao = fv(CaseSettings(), False)
    assert "consistent yes" in padrao and "U 0.8;" in padrao and '"(ReThetat|gammaInt)" 0.6;' in padrao
    assert "fields" not in padrao.split("relaxationFactors")[1]          # SIMPLEC: p sem relaxação
    recuo = fv(CaseSettings(relax_u=0.9, relax_turbulence=0.8), True)    # recuo automático limita
    assert "p 0.3;" in recuo and "U 0.7;" in recuo and '"(k|omega)" 0.5;' in recuo
    am = RELAX_PRESETS["amortecido"]
    escolhido = fv(CaseSettings(**am), True)                             # escolhido: valores pedidos
    assert "consistent no" in escolhido and "p 0.2;" in escolhido and '"(ReThetat|gammaInt)" 0.4;' in escolhido
