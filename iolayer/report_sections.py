r"""Seções do relatório de aerodinâmica: catálogo, construção e cache em disco.

Cada análise, ao terminar bem, monta as suas seções e grava uma cópia em
``<outputs>/relatorio_secoes/<chave>/`` (texto LaTeX, figuras e as condições da
análise naquele momento). A exportação junta essas cópias na ordem do fluxo do
relatório, então o relatório sai completo mesmo depois de fechar e abrir o
programa, sem rodar tudo de novo. Quando a mesma seção vem de duas abas (ex.:
autoridade de controle pela análise de voo ou pela análise completa), vale a
mais recente.

A validação 2D com CFD é lida direto da pasta da polar do OpenFOAM
(``run_info.json`` e ``case_info.json``) e, se o relatório completo da
simulação já foi gerado, das tabelas e figuras dele (malha, y⁺, convergência,
GCI, RANS × XFOIL).
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from iolayer.latex import Section, escape


# --------------------------------------------------------------------------- #
# Catálogo: ordem do relatório
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Spec:
    key: str
    title: str
    step: str            # etapa do fluxo cujos parâmetros viram "Condições da análise"
    default: bool = True  # entra por padrão
    group: str = ""


SPECS: Tuple[Spec, ...] = (
    Spec("metodo", "Metodologia e parâmetros das análises", "", group="Perfil (2D)"),
    Spec("selecao", "Seleção do perfil", "selection_tab", group="Perfil (2D)"),
    Spec("otimizacao", "Otimização do perfil", "optimization_tab", group="Perfil (2D)"),
    Spec("sensibilidade", "Sensibilidade construtiva", "sensitivity_tab", group="Perfil (2D)"),
    Spec("cfd", "Validação 2D com CFD", "openfoam_tab", group="Validação 2D"),
    Spec("geometria", "Geometria da aeronave", "geometry_page", group="Aeronave (3D)"),
    Spec("polar3d", "Polar da aeronave", "drag_tab", group="Aeronave (3D)"),
    Spec("polar-arrasto", "Polar de arrasto e arrasto parasita", "drag_tab", group="Aeronave (3D)"),
    Spec("helice", "Efeito da esteira da hélice", "slipstream_tab", group="Aeronave (3D)"),
    Spec("helice-comparacao", "Carga na envergadura com e sem a hélice", "slipstream_tab", group="Aeronave (3D)"),
    Spec("winglet", "Winglet e endplate", "winglet_tab", group="Aeronave (3D)"),
    Spec("estol", "Progressão do estol", "stall_tab", group="Aeronave (3D)"),
    Spec("esteira", "Downwash no profundor", "tail_wake_tab", group="Estabilidade e controle"),
    Spec("estatica", "Estabilidade estática longitudinal", "static_page", group="Estabilidade e controle"),
    Spec("latero", "Ventos laterais e estabilidade látero-direcional", "crosswind_page",
         group="Estabilidade e controle"),
    Spec("controle", "Autoridade de controle", "control_page", group="Estabilidade e controle"),
    Spec("dinamica", "Estabilidade dinâmica", "dynamics_page", group="Estabilidade e controle"),
    Spec("decolagem", "Decolagem e carga útil", "takeoff_page", group="Desempenho"),
    Spec("desempenho", "Cruzeiro e desempenho em voo", "flight_tab", group="Desempenho"),
    Spec("vn", "Diagrama V-n", "flight_tab", group="Desempenho"),
    Spec("flape", "Flape (estudo 2D)", "", default=False, group="Extras"),
    Spec("charneira", "Momento de charneira e servos", "", default=False, group="Extras"),
    Spec("peso", "Peso e balanceamento", "", default=False, group="Extras"),
    Spec("estrutura", "Estrutura: cargas e longarina", "", default=False, group="Extras"),
    Spec("missao", "Missão: carga útil por perfil", "", default=False, group="Extras"),
)
SPEC = {s.key: s for s in SPECS}

#: Quais seções cada aba produz (a análise completa produz várias).
SOURCES: Dict[str, Tuple[str, ...]] = {
    "selection_tab": ("selecao",),
    "optimization_tab": ("otimizacao",),
    "sensitivity_tab": ("sensibilidade",),
    "flap_tab": ("flape",),
    "aircraft_tab": ("geometria", "polar3d", "helice-comparacao", "esteira", "estatica", "latero", "controle",
                     "decolagem", "estrutura"),
    "drag_tab": ("polar-arrasto",),
    "slipstream_tab": ("helice",),
    "winglet_tab": ("winglet",),
    "stall_tab": ("estol",),
    "tail_wake_tab": ("esteira",),
    "flight_tab": ("controle", "dinamica", "desempenho", "vn", "peso"),
    "hinge_tab": ("charneira",),
    "mission_tab": ("missao",),
}

MAX_FIGURES = 6
CACHE_DIRNAME = "relatorio_secoes"


def default_keys() -> List[str]:
    return [s.key for s in SPECS if s.default]


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _sec(key: str, intro: str = "") -> Section:
    return Section(key, SPEC[key].title if key in SPEC else key, intro)


def _figs(sec: Section, folder: Optional[Path], items: Sequence[Tuple[str, str]]) -> None:
    """Figuras ``(nome sem extensão, legenda)`` de ``folder``, as que existirem."""
    if folder is None:
        return
    for stem, caption in items:
        p = Path(folder) / f"{stem}.png"
        if p.is_file():
            sec.add_figure(p, caption)


def _plots(result: Any) -> Dict[str, Path]:
    plots = (getattr(result, "outputs", {}) or {}).get("plots") or []
    return {Path(p).stem: Path(p) for p in plots}


def _add_plot(sec: Section, plots: Dict[str, Path], stem: str, caption: str) -> None:
    p = plots.get(stem)
    if p is not None and p.is_file():
        sec.add_figure(p, caption)


# --------------------------------------------------------------------------- #
# Construtores por aba
# --------------------------------------------------------------------------- #

def _profile_2d(attr: str, result: Any) -> List[Section]:
    from iolayer import project_report as pr

    fn = {"selection_tab": pr.selection_section, "optimization_tab": pr.optimization_section,
          "sensitivity_tab": pr.sensitivity_section, "flap_tab": pr.flap_section,
          "mission_tab": pr.mission_section}[attr]
    sec = fn(result)
    if sec is None:
        return []
    sec.key = SOURCES[attr][0]
    sec.title = SPEC[sec.key].title
    return [sec]


def geometry_section(plane: Any, plots: Optional[Dict[str, Path]] = None, cg_x: Optional[float] = None) -> Section:
    sec = _sec("geometria", "Aeronave analisada em todas as etapas 3D. A asa é discretizada no método de vórtices "
                            "(VLM) com as polares viscosas de cada seção.")
    wing = plane.wing
    data = {"Nome": plane.name, "Envergadura de referência [m]": plane.reference_span,
            "Área de referência [m²]": plane.reference_area, "Alongamento": wing.aspect_ratio,
            "Corda média aerodinâmica [m]": plane.reference_chord,
            "CG x [m]": plane.cg_x if cg_x is None else cg_x}
    sec.add_kv(data, "Dados de referência da aeronave")
    for surf in plane.surfaces:
        rows = [{"y [m]": s.y, "corda [m]": s.chord, "recuo BA [m]": s.offset, "torção [°]": s.twist,
                 "diedro [°]": s.dihedral, "perfil": s.airfoil or "—"} for s in surf.sections]
        sec.add_table(rows, f"Estações da superfície {surf.name}")
    ctrl = []
    for surf in plane.surfaces:
        for c in surf.controls:
            ctrl.append({"comando": c.name, "superfície": surf.name,
                         "y inicial [m]": getattr(c, "y_start", getattr(c, "start", float("nan"))),
                         "y final [m]": getattr(c, "y_end", getattr(c, "end", float("nan"))),
                         "dobradiça [x/c]": getattr(c, "hinge", getattr(c, "hinge_x", float("nan"))),
                         "antissimétrico": "sim" if getattr(c, "antisymmetric", False) else "não"})
    if ctrl:
        sec.add_table(ctrl, "Superfícies de comando")
    if plots:
        _add_plot(sec, plots, "planta", "Planta da aeronave")
    return sec


def aircraft_sections(result: Any) -> List[Section]:
    """Seções que saem da análise completa (Polar e estabilidade)."""
    out: List[Section] = []
    plots = _plots(result)
    plane = getattr(result, "aircraft", None)
    if plane is not None:
        out.append(geometry_section(plane, plots))
    polar = getattr(result, "polar", None)
    if polar is None:
        return out
    s = _sec("polar3d", "Polar da aeronave completa pelo VLM com as polares viscosas do XFOIL faixa a faixa e a "
                        "correção não linear pós-estol; inclui o arrasto parasita.")
    s.add_kv(polar.summary(), "Resumo da polar da aeronave")
    rows = [{"alpha": p.alpha, "CL": p.cl, "CD": p.cd, "Cm": p.cm,
             "CL/CD": p.cl / p.cd if p.cd else float("nan")} for p in polar.points]
    s.add_table(rows, "Polar da aeronave", headers={"alpha": "α [°]"})
    for stem, cap in (("polar_3d", "Polar da aeronave: CL, CD e Cm × α"),
                      ("distribuicao_envergadura", "Distribuição de carga na envergadura"),
                      ("progressao_estol", "Progressão do estol na envergadura pelo VLM"),
                      ("decomposicao_arrasto", "Decomposição do arrasto")):
        _add_plot(s, plots, stem, cap)
    out.append(s)
    if "distribuicao_envergadura_comparacao_helice" in plots:
        s = _sec("helice-comparacao", "A mesma aeronave resolvida sem a hélice, no mesmo α, para separar o "
                                      "efeito da esteira na carga e no início do estol.")
        _add_plot(s, plots, "distribuicao_envergadura_comparacao_helice",
                  "Carga na envergadura com e sem a esteira da hélice")
        _add_plot(s, plots, "distribuicao_envergadura_sem_helice", "Distribuição na envergadura sem a hélice")
        out.append(s)
    wake = getattr(result, "tail_wake", None)
    if wake is not None:
        s = _sec("esteira", "Downwash da asa no profundor pelo mesmo VLM da polar.")
        s.add_kv(wake.summary(), "Downwash e eficiência do profundor")
        out.append(s)
    s = _sec("estatica", "Ponto neutro e margem estática pela derivada de Cm em α com o comando fixo; "
                         "equilíbrio pelo comando de trimagem.")
    import numpy as np

    data = {"Margem estática [% CMA]": 100 * polar.static_margin, "Ponto neutro x [m]": polar.neutral_point,
            "α de equilíbrio [°]": polar.trim_alpha, "CL de equilíbrio": polar.trim_cl}
    pts = [p for p in polar.points if not p.stalled]
    if len(pts) >= 2:
        data["Cmα [/°] (comando fixo)"] = float(np.polyfit(
            [p.alpha for p in pts], [p.cm_neutral if p.cm_neutral == p.cm_neutral else p.cm for p in pts], 1)[0])
    s.add_kv(data, "Estabilidade estática longitudinal")
    controls = getattr(result, "controls", None)
    if controls is not None:
        try:
            s.add_table(controls.trim_rows(), "Deflexão de trimagem por α")
        except Exception:  # noqa: BLE001
            pass
    _add_plot(s, plots, "trimagem", "Trimagem: deflexão do comando e Cm × α")
    out.append(s)
    lat = getattr(result, "lateral", None)
    if lat is not None:
        s = _sec("latero", "Derivadas em derrapagem pelo VLM com a aeronave inteira e a derrapagem na corrida com "
                           "o vento de través.")
        s.add_kv(lat.summary(), "Derivadas látero-direcionais")
        sweep = getattr(result, "beta_sweep", None)
        if sweep is not None:
            s.add_kv(sweep.summary(), "Varredura em β")
        cw = getattr(result, "crosswind", None)
        if cw is not None:
            s.add_kv(cw.summary(), "Vento de través na decolagem")
        notes = list(lat.warnings()) + (list(cw.warnings()) if cw is not None else [])
        if notes:
            s.blocks.append("\\begin{itemize}\n" + "\n".join(f"  \\item {escape(n)}" for n in notes)
                            + "\n\\end{itemize}\n")
        _add_plot(s, plots, "derrapagem", "Coeficientes laterais × β e o ponto do vento de través")
        out.append(s)
    if controls is not None:
        s = _sec("controle", "Autoridade do comando para trimar e rodar, pela análise completa.")
        s.add_kv(controls.summary(), "Autoridade de controle")
        out.append(s)
    pay = getattr(result, "payload", None)
    if pay is not None:
        s = _sec("decolagem", "Simulação da corrida de decolagem com a polar 3D em efeito solo, a propulsão do "
                              "projeto e a pista; a carga útil máxima é a maior que cumpre os critérios.")
        data = {"Carga útil máxima [kg]": pay.payload_kg, "Massa total [kg]": pay.total_mass_kg,
                "Critério limitante": pay.limiting, "Velocidade de estol [m/s]": pay.stall_speed_ms,
                "CLmax da asa usado": pay.cl_max_wing, "Densidade do ar [kg/m³]": pay.density,
                "Pista sobrando [m]": pay.margin_m}
        tk = getattr(pay, "takeoff", None)
        if tk is not None:
            data["Distância até a rotação [m]"] = getattr(tk, "distance_m", float("nan"))
            data["Velocidade de rotação [m/s]"] = getattr(tk, "liftoff_speed_ms", float("nan"))
        s.add_kv(data, "Decolagem na carga útil máxima")
        if pay.notes:
            s.blocks.append("\\begin{itemize}\n" + "\n".join(f"  \\item {escape(n)}" for n in pay.notes)
                            + "\n\\end{itemize}\n")
        out.append(s)
    st = getattr(result, "structure", None)
    if st is not None:
        s = _sec("estrutura")
        s.add_kv({"Longarina": st.spar.section.label, "Flecha na ponta [mm]": st.spar.tip_deflection * 1000,
                  "Massa vazia estimada [kg]": st.empty_mass_kg}, "Estrutura")
        _add_plot(s, plots, "esforcos_estruturais", "Esforços na longarina")
        out.append(s)
    return out


#: Pasta de saída do projeto, para achar figuras que o resultado não lista.
_OUTPUTS: Dict[str, Optional[Path]] = {"dir": None}


def _folder(result: Any, *fallback: str) -> Optional[Path]:
    """Pasta das figuras: a de ``outputs['plots']``, ``figures`` ou ``<outputs>/aircraft/…``."""
    for p in list((getattr(result, "outputs", {}) or {}).get("plots") or []) + \
            list(getattr(result, "figures", None) or []):
        if str(p).lower().endswith(".png"):
            return Path(p).parent
    folder = getattr(result, "figure_dir", None)
    if folder is not None:
        return Path(folder)
    if fallback and _OUTPUTS["dir"] is not None:
        return Path(_OUTPUTS["dir"]).joinpath("aircraft", *fallback)
    return None


def _stall(result: Any) -> List[Section]:
    from iolayer import latex

    res = getattr(result, "result", None)
    if res is None:
        return []
    folder = _folder(result, "estol", "figuras")
    sec = latex.stall_section(res, None)
    sec.title = SPEC["estol"].title
    _figs(sec, folder, (("estol_secao_critica", "Método da seção crítica: cl local e clmax na envergadura"),
                        ("estol_ordem", "Ordem de estol das faixas"),
                        ("estol_planta", "Região que estola primeiro, em planta"),
                        ("estol_sustentacao", "CL × α linear e não linear até o estol"),
                        ("estol_washout", "Estudo de washout: margem do aileron")))
    return [sec]


def _flight(result: Any) -> List[Section]:
    from iolayer import latex

    secs = latex.flight_sections(result)
    for s in secs:
        if s.key in SPEC:
            s.title = SPEC[s.key].title
    return secs


def _extra(key: str, fn_name: str, attr: str = "result") -> Callable[[Any], List[Section]]:
    def build(result: Any) -> List[Section]:
        from iolayer import latex

        if attr and getattr(result, attr, None) is None:
            return []
        s = getattr(latex, fn_name)(result)
        s.key, s.title = key, SPEC[key].title
        return [s]

    return build


def _winglet(result: Any) -> List[Section]:
    from iolayer import latex

    study = getattr(result, "study", None)
    if study is None:
        return []
    folder = _folder(result, "winglet", "figuras")
    s = latex.winglet_section(study, folder)
    s.title = SPEC["winglet"].title
    return [s]


def _tail_wake(result: Any) -> List[Section]:
    from iolayer import latex

    res = getattr(result, "result", None)
    if res is None:
        return []
    s = latex.tail_wake_section(res, _folder(result, "esteira_profundor", "figuras"))
    s.title = SPEC["esteira"].title
    return [s]


BUILDERS: Dict[str, Callable[[Any], List[Section]]] = {
    "selection_tab": lambda r: _profile_2d("selection_tab", r),
    "optimization_tab": lambda r: _profile_2d("optimization_tab", r),
    "sensitivity_tab": lambda r: _profile_2d("sensitivity_tab", r),
    "flap_tab": lambda r: _profile_2d("flap_tab", r),
    "mission_tab": lambda r: _profile_2d("mission_tab", r),
    "aircraft_tab": aircraft_sections,
    "drag_tab": _extra("polar-arrasto", "drag_polar_section"),
    "slipstream_tab": _extra("helice", "slipstream_section"),
    "winglet_tab": _winglet,
    "stall_tab": _stall,
    "tail_wake_tab": _tail_wake,
    "flight_tab": _flight,
    "hinge_tab": _extra("charneira", "hinge_section"),
}


def build_for(attr: str, result: Any) -> List[Section]:
    """Seções de uma aba (vazio se a aba não entra no relatório ou o resultado não serve)."""
    fn = BUILDERS.get(attr)
    if fn is None or result is None:
        return []
    secs = [s for s in fn(result) if s is not None]
    base = getattr(result, "base", None)
    if attr in ("drag_tab", "slipstream_tab", "flight_tab") and base is not None \
            and getattr(base, "polar", None) is not None:
        # A aba rodou também a análise completa (geometria mudou): ela entra junto.
        keep = {s.key for s in secs}
        secs += [s for s in aircraft_sections(base) if s.key not in keep]
    return secs


# --------------------------------------------------------------------------- #
# CFD: lido da pasta da polar
# --------------------------------------------------------------------------- #

def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def latest_polar_dir(outputs_dir: Path, hint: Optional[Path] = None) -> Optional[Path]:
    """A pasta de polar do OpenFOAM mais recente (com ``run_info.json``)."""
    if hint is not None and (Path(hint) / "run_info.json").is_file():
        return Path(hint)
    root = Path(outputs_dir) / "openfoam"
    if not root.is_dir():
        return None
    found = [(p.stat().st_mtime, p.parent) for p in root.glob("*/run_info.json") if not p.parent.name.endswith("_gci")]
    return max(found)[1] if found else None


def cfd_conditions(run: Dict[str, Any], mesh: Dict[str, Any]) -> List[str]:
    cs, ms = run.get("case", {}) or {}, run.get("mesh", {}) or {}
    info = (mesh or {}).get("info", {}) or {}
    cells = ((mesh or {}).get("stats", {}) or {}).get("cells")
    out = [f"perfil {run.get('name', '—')}, Re {_f(cs.get('reynolds')):,.0f}".replace(",", "."),
           f"modelo {cs.get('model', '—')}, Tu no bordo de ataque {100 * _f(cs.get('turbulence_intensity')):.3g} %",
           f"malha C estruturada: {cells or '—'} células, y⁺ alvo {info.get('y_plus', ms.get('y_plus', '—'))}, "
           f"1ª célula {_f(info.get('first_cell')):.2e} c, raio {info.get('radius', ms.get('radius', '—'))} c",
           f"superfície {info.get('n_surface', ms.get('n_surface', '—'))} células por face, normal "
           f"{info.get('n_normal', ms.get('n_normal', '—'))}, crescimento {ms.get('growth_rate', '—')}",
           f"até {cs.get('iterations', '—')} iterações, média nas últimas {cs.get('average_window', '—')}, parada "
           + ("automática" if cs.get("auto_stop") else "pelo número de iterações"),
           f"URANS nos ângulos oscilantes: {cs.get('urans_mode', 'conforme a aba')}"]
    return out


def cfd_section(polar_dir: Optional[Path]) -> Optional[Section]:
    """Seção de CFD a partir da pasta exportada da polar (e do relatório completo, se existir)."""
    if polar_dir is None:
        return None
    polar_dir = Path(polar_dir)
    run = _read_json(polar_dir / "run_info.json")
    if not run:
        return None
    mesh = _read_json(polar_dir / "_malha" / "mesh_info.json")
    sec = _sec("cfd", "Polar RANS do perfil escolhido no OpenFOAM (simpleFoam, com URANS no pimpleFoam onde a "
                      "solução permanente oscila), escoamento 2D incompressível, para validar as polares do XFOIL "
                      "usadas nas etapas anteriores.")
    sec.conditions = cfd_conditions(run, mesh)
    sec.when = (polar_dir / "run_info.json").stat().st_mtime
    report = polar_dir / "relatorio"
    tex = sorted(report.glob("tabelas_cfd_*.tex")) if report.is_dir() else []
    if tex:
        body = "\n".join(line for line in tex[-1].read_text(encoding="utf-8").splitlines()
                         if not line.startswith("%"))
        sec.blocks.append(body)
        figs = report / "figuras"
        _figs(sec, figs, (("malha_geral", "Domínio e malha em C"),
                          ("malha_zonas", "Malha nos bordos de ataque e de fuga"),
                          ("yplus", "y⁺ da primeira célula ao longo da corda"),
                          ("residuos", "Histórico dos resíduos"),
                          ("monitores", "Monitores de CL, CD e CM ao longo das iterações"),
                          ("polar", "Polar RANS × XFOIL nos mesmos ângulos"),
                          ("cp", "Cp na superfície, RANS × XFOIL"),
                          ("gci", "Independência de malha: três malhas e banda do GCI")))
    else:
        rows = []
        for d in sorted(polar_dir.glob("a*")):
            info = _read_json(d / "case_info.json")
            if not info:
                continue
            src = info.get("urans") if info.get("status") == "URANS" else info.get("steady", {})
            src = src or {}
            cl, cd = _f(src.get("cl")), _f(src.get("cd"))
            rows.append({"α [°]": _f(info.get("alpha", d.name[1:])), "CL": cl, "CD": cd, "CM": _f(src.get("cm")),
                         "CL/CD": cl / cd if cd else float("nan"), "σ(CL)": _f(src.get("cl_std")),
                         "iterações": info.get("iterations", ""), "status": info.get("status", "")})
        rows.sort(key=lambda r: r["α [°]"])
        sec.add_table(rows, "Coeficientes do RANS por ângulo")
        sec.blocks.append(escape("[completar: gere o Relatório completo da simulação na aba CFD (OpenFOAM) para "
                                 "incluir malha, y⁺, convergência, GCI e a comparação RANS × XFOIL; depois exporte "
                                 "de novo]") + "\n")
    return sec


# --------------------------------------------------------------------------- #
# Cache em disco
# --------------------------------------------------------------------------- #

def cache_root(config: Any) -> Path:
    return Path(config.runtime.outputs_dir) / CACHE_DIRNAME


def save_cached(root: Path, sec: Section, source: str, conditions: Iterable[str], when: Optional[float] = None) -> Path:
    """Grava a seção com cópia das figuras (e do PDF ao lado, se houver)."""
    folder = Path(root) / sec.key
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for f in sec.figures:
        f = Path(f)
        if not f.is_file():
            continue
        shutil.copy2(f, folder / f.name)
        pdf = f.with_suffix(".pdf")
        if f.suffix.lower() == ".png" and pdf.is_file():
            shutil.copy2(pdf, folder / pdf.name)
        names.append(f.name)
    data = {"key": sec.key, "title": sec.title, "intro": sec.intro, "blocks": list(sec.blocks),
            "figures": names, "source": source, "conditions": [c for c in conditions if c],
            "when": when or time.time()}
    (folder / "secao.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder


def load_cached(root: Path, key: str) -> Optional[Section]:
    folder = Path(root) / key
    data = _read_json(folder / "secao.json")
    if not data:
        return None
    sec = Section(data["key"], data.get("title", key), data.get("intro", ""), list(data.get("blocks", [])),
                  [folder / n for n in data.get("figures", []) if (folder / n).is_file()])
    sec.conditions = list(data.get("conditions", []))
    sec.when = float(data.get("when", 0.0) or 0.0)
    sec.source = data.get("source", "")
    return sec


def cached_info(root: Path) -> Dict[str, Dict[str, Any]]:
    """``{chave: {when, source}}`` das seções guardadas."""
    out = {}
    for spec in SPECS:
        data = _read_json(Path(root) / spec.key / "secao.json")
        if data:
            out[spec.key] = {"when": float(data.get("when", 0) or 0), "source": data.get("source", "")}
    return out


def store_run(app: Any, attr: str, result: Any) -> List[str]:
    """Monta e guarda as seções de uma execução; devolve as chaves gravadas."""
    from core.report_params import step_params

    _OUTPUTS["dir"] = Path(app.app_config.runtime.outputs_dir)
    secs = build_for(attr, result)
    if not secs:
        return []
    root = cache_root(app.app_config)
    saved = []
    for sec in secs:
        step = SPEC[sec.key].step if sec.key in SPEC else ""
        conditions = step_params(app, step, app.app_config) if step else []
        save_cached(root, sec, attr, conditions)
        saved.append(sec.key)
    return saved


# --------------------------------------------------------------------------- #
# Montagem
# --------------------------------------------------------------------------- #

def collect(app: Any, keys: Optional[Sequence[str]] = None) -> List[Section]:
    """Seções escolhidas, na ordem do relatório: cache das execuções + metodologia e CFD lidos agora."""
    from iolayer import project_report as pr

    wanted = list(keys) if keys is not None else default_keys()
    cfg = app.app_config
    root = cache_root(cfg)
    out: List[Section] = []
    for spec in SPECS:
        if spec.key not in wanted:
            continue
        sec: Optional[Section] = None
        if spec.key == "metodo":
            evaluators = {"seleção": "NeuralFoil" if cfg.topsis.evaluator == "neuralfoil" else "XFOIL",
                          "otimização": "NeuralFoil (avaliador único)" if cfg.optimizer.evaluator == "neuralfoil"
                          else "XFOIL",
                          "aeronave 3D e demais etapas": "NeuralFoil" if cfg.project.solver == "neuralfoil"
                          else "XFOIL"}
            sec = pr.method_section(cfg, evaluators)
            sec.when = time.time()
        elif spec.key == "cfd":
            tab = getattr(app, "openfoam_tab", None)
            sec = cfd_section(latest_polar_dir(Path(cfg.runtime.outputs_dir), getattr(tab, "last_export", None)))
        else:
            sec = load_cached(root, spec.key)
            if sec is None and spec.key == "geometria":
                tab = getattr(app, "aircraft_tab", None)
                if tab is not None:
                    try:
                        sec = geometry_section(tab.aircraft, None, tab.cg_x.get(tab.aircraft.cg_x))
                        from core.report_params import step_params

                        sec.conditions = step_params(app, "geometry_page", cfg)
                        sec.when = time.time()
                    except Exception:  # noqa: BLE001
                        sec = None
        if sec is not None:
            out.append(sec)
    return out


def section_states(app: Any) -> Dict[str, str]:
    """Texto de estado de cada seção para o painel: de quando é o resultado guardado."""
    cfg = app.app_config
    info = cached_info(cache_root(cfg))
    out = {}
    for spec in SPECS:
        if spec.key == "metodo":
            out[spec.key] = "✓ atual"
        elif spec.key == "cfd":
            tab = getattr(app, "openfoam_tab", None)
            d = latest_polar_dir(Path(cfg.runtime.outputs_dir), getattr(tab, "last_export", None))
            if d is None:
                out[spec.key] = "○ sem polar"
            else:
                full = any((d / "relatorio").glob("tabelas_cfd_*.tex")) if (d / "relatorio").is_dir() else False
                out[spec.key] = (f"✓ {d.name[:16]}" + ("" if full else " ⚠ só a polar"))
        elif spec.key in info:
            out[spec.key] = "✓ " + time.strftime("%d/%m %H:%M", time.localtime(info[spec.key]["when"]))
        elif spec.key == "geometria":
            out[spec.key] = "✓ atual"
        else:
            out[spec.key] = "○"
    return out


def prefix_figures(sec: Section) -> None:
    """Prefixa os arquivos de figura com a chave da seção (nomes iguais em seções diferentes)."""
    pattern = re.compile(r"figuras/([^}]+)\}")
    sec.blocks = [pattern.sub(lambda m: f"figuras/{sec.key}__{m.group(1)}}}", b) for b in sec.blocks]
