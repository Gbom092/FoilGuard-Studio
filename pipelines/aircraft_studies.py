"""Pipelines dos estudos da aeronave 3D (interface PySide6 e linha de comando).

Convergência do VLM, comparação com o XFLR5 e exportação AVL/XML,
aeroelasticidade estática, hélice (BEMT/APC), otimização com pontuação e
frente de Pareto, robustez (Monte Carlo) e limites do CG, vista 3D com
exportação STL/DXF e CFD 3D da aeronave no OpenFOAM.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from aircraft.geometry import Aircraft
from iolayer.file_manager import safe_filename
from pipelines.aero_extras import ExtraResult, _density, _ensure_base, _report
from pipelines.context import PipelineCancelled, RunContext


def _root(context: RunContext, name: str) -> Path:
    root = context.workspace.aircraft / name
    root.mkdir(parents=True, exist_ok=True)
    return root


def _fmt_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]


def _sections_for(res, extra=()) -> list:
    secs = [("key_values", {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in res.summary().items()},
             "Resumo")]
    secs += list(extra)
    warnings = list(getattr(res, "warnings", []) or [])
    if warnings:
        secs.append(("heading", "Observações", 3))
        for w in warnings:
            secs.append(("note", w, "note"))
    return secs


def _payload_function(context: RunContext, plane: Aircraft) -> Callable:
    """``polar -> carga útil [kg]`` com a tração construída uma vez só."""
    from aircraft.performance_link import Polar3DAerodynamics, sync_performance_config
    from performance.atmosphere import isa_conditions
    from performance.payload import maximum_payload
    from performance.propulsion import build_thrust_model
    from performance.providers import from_section_polar

    perf = context.config.performance
    _t, _p, rho = isa_conditions(perf.mission.altitude_m, perf.mission.temperature_offset_c)
    thrust = build_thrust_model(perf.propulsion, base_dir=context.workspace.root, density=rho)

    def fn(polar) -> float:
        settings = copy.deepcopy(perf.aircraft)
        sync_performance_config(settings, plane, polar)
        free = Polar3DAerodynamics.from_aircraft_polar(polar, plane)
        coefficients, ceiling = from_section_polar(free, settings)
        res = maximum_payload(coefficients, ceiling, free, thrust, settings, perf.mission, rho,
                              profile_name=plane.name, sweep_points=0)
        return float(res.payload_kg)

    return fn


# --------------------------------------------------------------------------- #
def run_vlm_convergence(context: RunContext, aircraft: Aircraft, generate_report: bool = True) -> ExtraResult:
    from aircraft.studies3d import convergence_figures, vlm_convergence

    cfg = context.config.performance
    st = cfg.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("convergência do VLM", aircraft=plane)
    root = _root(context, "convergencia_vlm")
    out.figure_dir = root / "figuras"
    context.reporter.stage("Convergência de malha do VLM (3 densidades)")
    res = vlm_convergence(plane, st.vlm_alpha, st.vlm_ratio, config=cfg.analysis3d,
                          cancelled=context.reporter.cancelled)
    if context.reporter.cancelled():
        raise PipelineCancelled("cancelado")
    out.result = res
    out.figures = convergence_figures(res, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("heading", "Malhas", 3), ("table", res.rows()),
                                   ("heading", "Índice de convergência de malha (GCI, Roache)", 3),
                                   ("table", _fmt_rows(res.gci_rows()))] + [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Convergência do VLM: {plane.name}", f"α = {st.vlm_alpha:g}°",
                                        root / f"{safe_filename(plane.name)}_convergencia_vlm.html", secs,
                                        out.failures)
    return out


# --------------------------------------------------------------------------- #
class XflrCompare:
    def __init__(self, polar, externals, rows, exports):
        self.polar = polar
        self.externals = externals
        self.rows = rows
        self.exports = exports
        self.warnings: List[str] = []

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"Polares externas": ", ".join(e.name for e in self.externals) or "(nenhuma)"}
        for e in self.externals:
            sub = [r for r in self.rows if f"CL {e.name}" in r]
            if sub:
                dcl = np.array([r["ΔCL"] for r in sub])
                out[f"ΔCL médio × {e.name}"] = f"{float(np.mean(dcl)):+.4f} (máx {float(np.max(np.abs(dcl))):.4f})"
                if "ΔCD" in sub[0]:
                    dcd = np.array([r["ΔCD"] for r in sub])
                    out[f"ΔCD médio × {e.name}"] = f"{float(np.mean(dcd)):+.5f}"
                if "ΔCM" in sub[0]:
                    dcm = np.array([r["ΔCM"] for r in sub])
                    out[f"ΔCm médio × {e.name}"] = f"{float(np.mean(dcm)):+.4f}"
        return out


def run_xflr5_compare(context: RunContext, aircraft: Aircraft, files: List[str], profiles_folder=None, base=None,
                      export: bool = True, generate_report: bool = True) -> ExtraResult:
    from aircraft.polar_io import compare_rows, polar_overlay_figure, read_xflr5_polar, write_avl, write_xflr5_plane

    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("XFLR5 e AVL", aircraft=plane)
    root = _root(context, "xflr5_avl")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder, False)
    out.base = base
    externals = []
    for f in files or []:
        try:
            externals.append(read_xflr5_polar(f))
        except (OSError, ValueError) as exc:
            out.failures.append((Path(f).name, str(exc)))
    rows: List[Dict[str, object]] = []
    for e in externals:
        for r in compare_rows(base.polar, e):
            rows.append(r)
    exports = {}
    if export:
        name = safe_filename(plane.name)
        exports["AVL"] = write_avl(plane, root / f"{name}.avl")
        exports["XFLR5"] = write_xflr5_plane(plane, root / f"{name}_xflr5.xml")
        out.outputs["exports"] = list(exports.values())
    res = XflrCompare(base.polar, externals, rows, exports)
    if not externals:
        res.warnings.append("Nenhuma polar externa lida: escolha o .txt/.csv exportado pelo XFLR5 (Polars › Export).")
    out.result = res
    out.figures = [polar_overlay_figure(base.polar, externals, out.figure_dir)]
    if generate_report:
        secs = _sections_for(res, ([("heading", "Ponto a ponto", 3), ("table", rows)] if rows else [])
                             + [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Comparação com o XFLR5: {plane.name}", "", root / "comparacao_xflr5.html",
                                        secs, out.failures)
    return out


# --------------------------------------------------------------------------- #
def _stiffness(context: RunContext, base) -> tuple:
    st = context.config.performance.studies3d
    ei, gj, src = st.ae_ei_root, st.ae_gj_root, "informado"
    if ei > 0 and gj > 0:
        return ei, gj, src
    sec = None
    structure = getattr(base, "structure", None)
    if structure is not None:
        sec, src = structure.spar.section, "longarina dimensionada (Estrutura)"
    else:
        try:
            from structure.analysis import build_candidates

            cands = build_candidates(context.config.structure)
            if cands:
                sec, src = cands[len(cands) // 2], "candidato médio do catálogo da Estrutura"
        except Exception:  # noqa: BLE001
            sec = None
    if sec is None:
        raise ValueError("Informe EI e GJ da raiz ou rode a Estrutura antes.")
    ei = ei if ei > 0 else float(sec.bending_stiffness)
    gj = gj if gj > 0 else float(sec.torsional_stiffness)
    return ei, gj, src


def run_aeroelastic(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                    generate_report: bool = True) -> ExtraResult:
    from aircraft.studies3d import aeroelastic_figures, aeroelastic_loop

    perf = context.config.performance
    st = perf.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("aeroelasticidade", aircraft=plane)
    root = _root(context, "aeroelasticidade")
    out.figure_dir = root / "figuras"
    payload = 0.0
    if st.ae_mass_kg <= 0:
        base = _ensure_base(context, plane, base, profiles_folder)
        out.base = base
        pl = getattr(base, "payload", None)
        payload = float(pl.payload_kg) if pl is not None and math.isfinite(pl.payload_kg) else 0.0
    mass = st.ae_mass_kg if st.ae_mass_kg > 0 else plane.empty_mass_kg + payload
    if st.ae_speed_ms > 0:
        speed = st.ae_speed_ms
    else:
        # Velocidade de mergulho VD (a mesma da charneira): é onde torção e
        # divergência pesam; nunca abaixo da que sustenta n·W com CL 1,0.
        from pipelines.aero_extras import design_speed

        rho = _density(context.config)
        speed = max(design_speed(context.config),
                    math.sqrt(2 * st.ae_load_factor * mass * 9.80665 / (rho * plane.reference_area * 1.0)))
    ei, gj, src = _stiffness(context, base)
    spar_mass = 0.0
    exponent = st.ae_exponent
    if src != "informado":
        # Longarina da Estrutura: seção prismática, EI e GJ constantes na
        # envergadura (não escalam com a corda), e a massa dela é uniforme.
        exponent = 0.0
        spar = getattr(getattr(base, "structure", None), "spar", None)
        spar_mass = float(getattr(spar, "mass_kg", 0.0) or 0.0)
    context.reporter.stage("Laço aeroelástico (VLM ↔ viga)")
    res = aeroelastic_loop(plane, speed, _density(context.config), mass, ei, gj, load_factor=st.ae_load_factor,
                           elastic_axis=st.ae_elastic_axis, section_cm=st.ae_section_cm,
                           stiffness_exponent=exponent, wing_mass_kg=st.ae_wing_mass_kg,
                           config=perf.analysis3d, stiffness_source=src)
    out.result = res
    out.figures = aeroelastic_figures(res, out.figure_dir)
    if st.fl_enabled:
        from aircraft.flutter import flutter_analysis, flutter_figure
        from pipelines.aero_extras import design_speed

        context.reporter.stage("Flutter flexão-torção (p-k)")
        vd = design_speed(context.config)
        try:
            fl = flutter_analysis(plane, ei, gj, _density(context.config), st.ae_elastic_axis, st.fl_cg_chord,
                                  st.fl_gyration, st.ae_wing_mass_kg, exponent,
                                  st.fl_v_max if st.fl_v_max > 0 else 2.5 * vd, reference_speed=vd,
                                  config=perf.analysis3d, n_bending=int(st.fl_n_bending),
                                  n_torsion=int(st.fl_n_torsion), spar_mass_kg=spar_mass)
            res.flutter = fl
            res.warnings.extend(fl.warnings)
            out.figures.append(flutter_figure(fl, out.figure_dir))
        except Exception as exc:  # noqa: BLE001
            out.failures.append(("flutter", str(exc)))
    if generate_report:
        secs = _sections_for(res, [("image", p, "") for p in out.figures]
                             + [("heading", "Distribuição na envergadura", 3), ("table", res.rows())])
        out.outputs["report"] = _report(f"Aeroelasticidade e flutter: {plane.name}",
                                        f"V = {speed:.1f} m/s, n = {st.ae_load_factor:g}",
                                        root / f"{safe_filename(plane.name)}_aeroelasticidade.html", secs,
                                        out.failures)
    return out


# --------------------------------------------------------------------------- #
class PropellerStudy:
    def __init__(self):
        self.curves = []                  # PropellerCurve
        self.speeds = np.empty(0)
        self.thrust: Dict[str, np.ndarray] = {}
        self.torque: Dict[str, np.ndarray] = {}
        self.rpm: Dict[str, np.ndarray] = {}
        self.rpm_ref = float("nan")
        self.describe: Dict[str, object] = {}
        self.warnings: List[str] = []
        self.elements: Dict[str, object] = {}
        self.j_elements = float("nan")

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {}
        if self.elements:
            re_ = np.asarray(self.elements["reynolds"])
            out[f"Reynolds na pá (J = {self.j_elements:.2f})"] = f"{re_.min():,.0f} a {re_.max():,.0f}"
        for c in self.curves:
            eta = c.efficiency
            k = int(np.argmax(eta))
            out[c.source] = (f"CT0 {c.ct[0]:.4f} · CP0 {c.cp[0]:.4f} · ηmáx {eta[k]:.2f} em J = {c.j[k]:.2f} · "
                             f"T = 0 em J = {c.j_zero_thrust:.2f}")
        for name, t in self.thrust.items():
            if t.size:
                out[f"Tração estática / a {self.speeds[-1]:.0f} m/s [{name}]"] = f"{t[0]:.1f} N / {t[-1]:.1f} N"
                q = self.torque.get(name)
                if q is not None and q.size:
                    out[f"Torque estático [{name}]"] = f"{q[0]:.3f} N·m"
        out.update({k: v for k, v in self.describe.items()})
        return out


def run_propeller(context: RunContext, generate_report: bool = True, v_max: float = 25.0) -> ExtraResult:
    from performance.bemt import bemt_curve, curve_for, linear_curve
    from performance.propulsion import build_thrust_model

    perf = context.config.performance
    prop = copy.deepcopy(perf.propulsion.propeller)
    prop.validate()
    out = ExtraResult("hélice")
    root = _root(context, "helice_bemt")
    out.figure_dir = root / "figuras"
    rho = _density(context.config)
    res = PropellerStudy()
    rpm = prop.static_rpm if prop.static_rpm > 0 else 8000.0
    res.rpm_ref = rpm
    context.reporter.stage("Curvas da hélice (BEMT, APC e linear)")
    res.curves.append(linear_curve(prop))
    res.curves.append(bemt_curve(prop.diameter_m, prop.pitch_m, int(prop.blades), rpm, rho, prop.chord_scale))
    from performance.bemt import bemt_point, blade_setup

    base_dir = context.workspace.root if getattr(context, "workspace", None) else None
    setup = blade_setup(prop, rho, base_dir, rpm)
    if (prop.blade_file and setup["blade"] is None) or (prop.section_polars != "generic" and setup["section"] is None):
        res.warnings.append("Tabela da pá ou polares do perfil da pá não carregadas (veja o log); "
                            "a BEMT detalhada usou a pá/perfil genéricos.")
    if setup["blade"] is not None or setup["section"] is not None:
        res.curves.append(bemt_curve(prop.diameter_m, prop.pitch_m, int(prop.blades), rpm, rho, prop.chord_scale,
                                     **setup))
    # Distribuição ao longo da pá em J ≈ 0,5 p/D (subida típica).
    try:
        pd = (setup["blade"].pitch_at_75(prop.diameter_m) if setup["blade"] is not None
              else prop.pitch_m) / prop.diameter_m
        res.j_elements = 0.5 * pd
        res.elements = bemt_point(prop.diameter_m, prop.pitch_m, int(prop.blades), rpm,
                                  res.j_elements * rpm / 60.0 * prop.diameter_m, rho, prop.chord_scale,
                                  elements=True, **setup)
    except Exception as exc:  # noqa: BLE001
        out.failures.append(("distribuição na pá", str(exc)))
    if prop.apc_file:
        try:
            from performance.bemt import read_apc_per3

            res.curves.append(read_apc_per3(prop.apc_file, rpm))
        except (OSError, ValueError) as exc:
            out.failures.append(("APC", str(exc)))
    res.speeds = np.linspace(0.0, v_max, 26)
    n = rpm / 60.0
    d = prop.diameter_m
    for c in res.curves:
        j = res.speeds / (n * d)
        ct = np.array([c.ct_at(x) for x in j])
        cp = np.array([c.cp_at(x) for x in j])
        res.thrust[c.source.split(" (")[0] + " a rpm fixo"] = np.maximum(ct, 0) * rho * n ** 2 * d ** 4
        res.torque[c.source.split(" (")[0] + " a rpm fixo"] = cp * rho * n ** 2 * d ** 5 / (2 * math.pi)
    if perf.propulsion.model == "electric":
        try:
            model = build_thrust_model(perf.propulsion, context.workspace.root, rho)
            ops = [model.operate(v) for v in res.speeds]
            name = "motor + hélice (" + (curve_for(prop, rho).source.split(" (")[0]
                                         if prop.coefficients != "linear" else "linear") + ")"
            res.thrust[name] = np.array([o.thrust_n for o in ops])
            res.rpm[name] = np.array([o.rpm for o in ops])
            res.torque[name] = np.array([o.shaft_power_w / max(2 * math.pi * o.rotation_rps, 1e-9) for o in ops])
            res.describe = model.describe()
        except Exception as exc:  # noqa: BLE001
            out.failures.append(("modelo eletromecânico", str(exc)))
    else:
        res.warnings.append("Propulsão não está no modelo eletromecânico: as curvas são a rotação fixa "
                            f"({rpm:.0f} RPM). Para entrar na decolagem, escolha o modelo 3 em Decolagem.")
    out.result = res
    out.figures = propeller_figures(res, prop, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report("Hélice: BEMT × APC × linear",
                                        f"{prop.diameter_m / 0.0254:.0f}×{prop.pitch_m / 0.0254:.0f} pol, "
                                        f"{int(prop.blades)} pás", root / "helice_bemt.html", secs, out.failures)
    return out


def propeller_figures(res: PropellerStudy, prop, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    for c, col in zip(res.curves, colors):
        lab = c.source.split(" (")[0]
        a1.plot(c.j, c.ct, color=col, label=lab)
        a2.plot(c.j, c.cp, color=col, label=lab)
        a3.plot(c.j, c.efficiency, color=col, label=lab)
    for ax, yl in zip((a1, a2, a3), ("CT", "CP", "η")):
        ax.set_xlabel("J = V/(nD)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    a1.legend(fontsize=7)
    fig.suptitle(f"Coeficientes da hélice {prop.diameter_m / 0.0254:.0f}×{prop.pitch_m / 0.0254:.0f}", fontsize=11)
    p1 = out / "helice_coeficientes.png"
    fig.savefig(p1)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    for (name, t), col in zip(res.thrust.items(), colors):
        a1.plot(res.speeds, t, color=col, label=name)
        q = res.torque.get(name)
        if q is not None:
            a2.plot(res.speeds, q, color=col, label=name)
    a1.set_ylabel("tração [N]")
    a2.set_ylabel("torque no eixo [N·m]")
    for ax in (a1, a2):
        ax.set_xlabel("V [m/s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Tração e torque × velocidade", fontsize=11)
    p2 = out / "helice_tracao_torque.png"
    fig.savefig(p2)
    paths = [p1, p2]
    e = res.elements
    if e:
        fig = Figure(figsize=(12, 3.6), dpi=130, layout="constrained")
        a1, a2, a3 = fig.subplots(1, 3)
        x = np.asarray(e["x"])
        r_tip = 0.5 * prop.diameter_m
        a1.plot(x, np.asarray(e["chord"]) / r_tip, color=colors[0], label="c/R")
        a1b = a1.twinx()
        a1b.plot(x, e["beta_deg"], color=colors[1], label="β [°]")
        a1.set_ylabel("c/R", color=colors[0])
        a1b.set_ylabel("β [°]", color=colors[1])
        a2.plot(x, np.asarray(e["reynolds"]) / 1e3, color=colors[2])
        a2.set_ylabel("Reynolds [mil]")
        a3.plot(x, e["alpha_deg"], color=colors[3])
        a3.set_ylabel("α da seção [°]")
        for ax in (a1, a2, a3):
            ax.set_xlabel("r/R")
            ax.grid(alpha=0.3)
        fig.suptitle(f"Ao longo da pá (J = {res.j_elements:.2f}, {res.rpm_ref:.0f} RPM)", fontsize=11)
        p3 = out / "helice_pa.png"
        fig.savefig(p3)
        paths.append(p3)
    return paths


# --------------------------------------------------------------------------- #
class ParetoStudy:
    def __init__(self, outcome, base_payload: float):
        self.outcome = outcome
        self.base_payload = base_payload
        self.warnings = list(outcome.messages) + [f"viola: {v}" for v in outcome.violations]

    def summary(self) -> Dict[str, object]:
        o = self.outcome
        unit = {"payload": "kg", "efficiency": "CL/CD"}.get(o.objective, "pts")
        out = {"Objetivo": {"payload": "carga útil", "efficiency": "CL/CD máx.", "score": "pontuação"}.get(
            o.objective, o.objective),
               f"Mérito: partida → otimizada [{unit}]": f"{o.baseline_merit:.4g} → {o.merit:.4g}",
               "Carga útil: partida → otimizada [kg]": f"{o.baseline_payload_kg:.3f} → {o.payload_kg:.3f}",
               "Avaliações": o.evaluations, "Tempo [s]": round(o.elapsed, 1),
               "Pontos na frente de Pareto": len(o.pareto)}
        return out


def run_pareto(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
               generate_report: bool = True) -> ExtraResult:
    from pipelines.aircraft_optimization import run_configuration_optimization

    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("otimização e Pareto", aircraft=plane)
    root = _root(context, "pareto")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder)
    cfg = context.config.performance.configuration_optimizer
    cfg.validate()
    captured = {}
    import aircraft.optimize as opt_mod

    original = opt_mod.ConfigurationOptimizer.run

    def spy(self):
        o = original(self)
        captured["outcome"] = o
        return o

    opt_mod.ConfigurationOptimizer.run = spy
    try:
        optimized = run_configuration_optimization(context, base, generate_plots=False, generate_report=False)
    finally:
        opt_mod.ConfigurationOptimizer.run = original
    outcome = captured.get("outcome")
    if outcome is None:
        raise RuntimeError("A otimização não devolveu resultado.")
    out.base = base
    res = ParetoStudy(outcome, float(getattr(getattr(base, "payload", None), "payload_kg", float("nan"))))
    res.optimized = optimized
    res.mass_updated = bool(cfg.update_mass)
    out.result = res
    out.figures = pareto_figures(outcome, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("heading", "Variáveis", 3), ("table", outcome.comparison_rows())]
                             + [("image", p, "") for p in out.figures]
                             + ([("heading", "Frente de Pareto", 3), ("table", outcome.pareto_rows())]
                                if outcome.pareto else []))
        out.outputs["report"] = _report(f"Otimização da configuração: {plane.name}", cfg.score_expression
                                        if cfg.objective == "score" else cfg.objective, root / "pareto.html", secs,
                                        out.failures)
    return out


def pareto_figures(outcome, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    a1.plot(np.arange(1, len(outcome.history) + 1), outcome.history, color="#0072B2")
    a1.set_xlabel("avaliação")
    a1.set_ylabel("melhor mérito")
    a1.set_title("Convergência da busca", fontsize=10)
    a1.grid(alpha=0.3)
    arch = outcome.archive
    if arch:
        pay = np.array([r.get("carga", np.nan) for r in arch])
        sm = np.array([r.get("margem", np.nan) for r in arch])
        span = np.array([r.get("envergadura", np.nan) for r in arch])
        pen = np.array([r.get("penalidade", 0.0) for r in arch])
        ok = np.isfinite(pay) & np.isfinite(sm)
        feas = ok & (pen <= 1e-6)
        a2.scatter(100 * sm[ok & ~feas], pay[ok & ~feas], s=10, color="#BBBBBB", label="viola restrições")
        sc = a2.scatter(100 * sm[feas], pay[feas], s=14, c=span[feas], cmap="viridis", label="viáveis")
        if outcome.pareto:
            idx = sorted(outcome.pareto, key=lambda i: sm[i])
            a2.plot(100 * sm[idx], pay[idx], "o-", color="#D55E00", ms=5, mfc="none", label="frente de Pareto")
        if feas.any():
            cb = fig.colorbar(sc, ax=a2)
            cb.set_label("envergadura [m]")
        a2.legend(fontsize=7)
    a2.set_xlabel("margem estática [%]")
    a2.set_ylabel("carga útil [kg]")
    a2.set_title("Carga útil × margem × envergadura", fontsize=10)
    a2.grid(alpha=0.3)
    p = out / "pareto.png"
    fig.savefig(p)
    return [p]


# --------------------------------------------------------------------------- #
class RobustStudy:
    def __init__(self, mc, limits):
        self.mc = mc
        self.limits = limits
        self.warnings = (list(mc.warnings) if mc else []) + (list(limits.warnings) if limits else [])

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {}
        if self.limits is not None:
            out.update(self.limits.summary())
        if self.mc is not None:
            out.update(self.mc.summary())
        return out


def run_robustness(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None, flight=None,
                   generate_report: bool = True) -> ExtraResult:
    from aircraft.studies3d import cg_limits, monte_carlo, robustness_figures
    from performance.weight_balance import analyze_weight_balance

    perf = context.config.performance
    st = perf.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("robustez e CG", aircraft=plane)
    root = _root(context, "robustez")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder)
    out.base = base
    polar = base.polar
    wb = control = None
    if flight is not None:
        wb, control = getattr(flight, "weight_balance", None), getattr(flight, "control", None)
    if wb is None:
        pl = getattr(base, "payload", None)
        payload = float(pl.payload_kg) if pl is not None and math.isfinite(pl.payload_kg) else 0.0
        try:
            wb = analyze_weight_balance(plane, perf.flight, polar.neutral_point, payload)
        except Exception as exc:  # noqa: BLE001
            out.failures.append(("peso e balanceamento", str(exc)))
    limits = cg_limits(plane, polar, wb, control, perf.flight.min_static_margin)
    context.reporter.stage(f"Monte Carlo ({st.mc_samples} amostras)")
    fn = _payload_function(context, plane) if st.mc_payload else None
    vlm_trim = None
    if getattr(st, "mc_vlm", False):
        cd0s = [float(getattr(p, "cd_parasite", float("nan"))) for p in polar.points]
        cd0s = [c for c in cd0s if math.isfinite(c)]
        vlm_trim = {"speed": float(perf.analysis3d.velocity_ms), "density": _density(context.config),
                    "config": perf.analysis3d, "cd0": float(np.median(cd0s)) if cd0s else 0.03}
    mc = monte_carlo(plane, polar, st.mc_samples, st.mc_sigma_cg, st.mc_sigma_mass, st.mc_sigma_cd0, st.mc_sigma_cl,
                     perf.flight.min_static_margin, _density(context.config), fn, st.mc_target_kg, st.mc_seed,
                     cancelled=context.reporter.cancelled,
                     progress=lambda i, n: context.reporter.progress(i, n, "Monte Carlo", f"{i}/{n}"),
                     vlm_trim=vlm_trim, sigma_tail_inc=float(getattr(st, "mc_sigma_tail_inc", 0.0)))
    res = RobustStudy(mc, limits)
    out.result = res
    out.figures = robustness_figures(mc, limits, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Robustez e limites do CG: {plane.name}", "", root / "robustez.html", secs,
                                        out.failures)
    return out


# --------------------------------------------------------------------------- #
class View3D:
    def __init__(self, aircraft, mesh, values, label, wake, neutral_point, solution, alpha):
        self.aircraft = aircraft
        self.mesh = mesh
        self.values = values
        self.label = label
        self.wake = wake
        self.neutral_point = neutral_point
        self.solution = solution
        self.alpha = alpha
        self.exports: Dict[str, Path] = {}
        self.warnings: List[str] = []

    def summary(self) -> Dict[str, object]:
        s = self.solution
        out = {"α [°]": self.alpha, "Painéis": self.mesh.n_panels, "CL (VLM linear)": s.cl, "CDi": s.cdi,
               "Cm (CG)": s.cm}
        if math.isfinite(self.neutral_point):
            out["Ponto neutro [m]"] = self.neutral_point
        return out


def run_view3d(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None, export: bool = True,
               generate_report: bool = False) -> ExtraResult:
    from aircraft.export3d import draw_3d, panel_delta_cp, write_dxf, write_stl
    from aircraft.studies3d import _solver

    perf = context.config.performance
    st = perf.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("vista 3D", aircraft=plane)
    root = _root(context, "vista3d")
    out.figure_dir = root / "figuras"
    solver = _solver(plane, perf.analysis3d)
    if st.view_wake and solver.relax_wake == 0:
        solver.relax_wake = 1
    sol = solver.solve(st.view_alpha)
    mesh = solver.mesh
    if st.view_color == "cl":
        values, label = np.asarray(sol.strip_cl)[mesh.strip], "cl local"
    elif st.view_color == "nenhum":
        values, label = None, ""
    else:
        values, label = panel_delta_cp(sol, mesh), "ΔCp"
    wake = solver._wake_ext
    wake_lines = None
    if st.view_wake and wake is not None:
        wake_lines = (np.vstack([mesh.trail_a, mesh.trail_b]), np.vstack([wake[0], wake[1]]))
    from pipelines.flight import same_geometry

    x_np = float("nan")
    if base is not None and getattr(base, "polar", None) is not None and same_geometry(plane, base.aircraft):
        x_np = float(base.polar.neutral_point)
    if not math.isfinite(x_np):
        # Ponto neutro do VLM linear (sem a análise completa).
        p_, m_ = solver.solve(st.view_alpha + 1.0), solver.solve(st.view_alpha - 1.0)
        if abs(p_.cl - m_.cl) > 1e-9:
            x_np = plane.cg_x - (p_.cm - m_.cm) / (p_.cl - m_.cl) * plane.reference_chord
        sol = solver.solve(st.view_alpha)
    res = View3D(plane, mesh, values, label, wake_lines, x_np, sol, st.view_alpha)
    if export:
        name = safe_filename(plane.name)
        folder = profiles_folder
        try:
            res.exports["STL"] = write_stl(plane, root / f"{name}.stl", folder, include_fuselage=st.stl_fuselage)
            spar = (st.dxf_spar_x, st.dxf_spar_w_mm / 1000, st.dxf_spar_h_mm / 1000) if st.dxf_spar_h_mm > 0 else None
            res.exports["DXF"] = write_dxf(plane, root / f"{name}.dxf", folder, st.dxf_ribs, spar=spar)
            out.outputs["exports"] = list(res.exports.values())
        except Exception as exc:  # noqa: BLE001
            out.failures.append(("exportação", str(exc)))
    out.result = res
    from matplotlib.figure import Figure

    out.figure_dir.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(9, 6), dpi=130, layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    sm = draw_3d(ax, plane, mesh, values, neutral_point=x_np, wake=wake_lines, label=label)
    if sm is not None:
        cb = fig.colorbar(sm, ax=ax, shrink=0.6)
        cb.set_label(label)
    ax.set_title(f"{plane.name}: {label or 'geometria'} a α = {st.view_alpha:g}°", fontsize=10)
    p = out.figure_dir / "vista3d.png"
    fig.savefig(p)
    out.figures = [p]
    return out


# --------------------------------------------------------------------------- #
def cfd3d_settings(config):
    from flow.cfd3d import Case3DSettings

    perf = config.performance
    st = perf.studies3d
    return Case3DSettings(speed_ms=st.cfd3d_speed_ms or perf.analysis3d.velocity_ms,
                          nu=perf.analysis3d.kinematic_viscosity, alphas=list(st.cfd3d_alphas), beta=st.cfd3d_beta,
                          background_cells_per_chord=st.cfd3d_cells_per_chord,
                          surface_level=(int(st.cfd3d_level_min), int(st.cfd3d_level_max)),
                          feature_level=int(st.cfd3d_level_max), wake_level=int(st.cfd3d_wake_level),
                          layers=int(st.cfd3d_layers), target_yplus=float(st.cfd3d_target_yplus),
                          iterations=int(st.cfd3d_iterations), ramp_iterations=int(st.cfd3d_ramp),
                          continuation=bool(st.cfd3d_continuation), start_alpha=float(st.cfd3d_start_alpha),
                          oscillation_retry=bool(st.cfd3d_retry), sample_cp=bool(st.cfd3d_sample_cp),
                          procs=int(st.cfd3d_procs))


def run_cfd3d_case(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None, runner=None,
                   generate_report: bool = True, live=None) -> ExtraResult:
    from flow.cfd3d import figures, run_cfd3d

    st = context.config.performance.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("CFD 3D", aircraft=plane)
    root = _root(context, "cfd3d")
    out.figure_dir = root / "figuras"
    s = cfd3d_settings(context.config)
    flow = context.config.flow
    res = run_cfd3d(plane, root / "casos", s, profiles_folder, runner=runner,
                    launcher=getattr(flow, "openfoam_launcher", "auto"),
                    bashrc=getattr(flow, "openfoam_bashrc", "") or None, cancelled=context.reporter.cancelled,
                    progress=context.reporter.stage, live=live, gci=bool(st.cfd3d_gci),
                    gci_alpha=float(st.cfd3d_gci_alpha))
    from pipelines.flight import same_geometry

    ok = [p for p in res.points if math.isfinite(getattr(p, "cl", float("nan")))]
    if res.points and not ok:
        why = next((p.status for p in res.points if p.status), "")
        raise RuntimeError("O OpenFOAM não resolveu nenhum ângulo" + (f" ({why})" if why else "") +
                           ". Veja os logs em " + str(root / "casos") + "; erros de functionObject (como 'sha1') "
                           "costumam ser de instalações antigas do OpenFOAM (use v2006 ou mais novo).")
    for p in res.points:
        if not math.isfinite(getattr(p, "cl", float("nan"))):
            out.failures.append((f"α = {p.alpha:g}°", p.status or "sem coeficientes"))
    if base is not None and getattr(base, "polar", None) is not None and same_geometry(plane, base.aircraft):
        res.vlm = base.polar
    if res.cp_sections and st.cfd3d_compare_panels:
        try:
            from aircraft.panel3d import PanelSolver, build_model, section_cp

            context.reporter.stage("Painéis 3D no mesmo α (comparação de Cp)")
            model = build_model(plane, profiles_folder)
            sol = PanelSolver(model).solve(res.cp_alpha)
            gi = next(i for i, g in enumerate(model.grids) if g.kind == "wing")
            span = plane.wing.sections[-1].y
            for name, y, *_ in res.cp_sections:
                xc, cp, up, _yy = section_cp(model, sol, gi, 0.5 + 0.5 * y / span)
                res.panel_sections.append((name, y, xc, cp, up))
        except Exception as exc:  # noqa: BLE001
            out.failures.append(("painéis 3D", str(exc)))
    out.base = base
    out.result = res
    out.figures = figures(res, out.figure_dir)
    if generate_report:
        rows = [p.to_row() for p in res.points]
        secs = _sections_for(res, [("table", rows)] + [("image", p, "") for p in out.figures]
                             + ([("heading", "GCI", 3), ("table", res.gci_levels)] if res.gci_levels else []))
        out.outputs["report"] = _report(f"CFD 3D: {plane.name}", f"V = {s.speed_ms:g} m/s", root / "cfd3d.html",
                                        secs, out.failures)
    return out


# --------------------------------------------------------------------------- #
class SimStudy:
    def __init__(self, runs, tables):
        self.runs = runs
        self.tables = tables
        self.warnings: List[str] = []
        for r in runs:
            self.warnings += [f"{r.mode}: {w}" for w in r.warnings]

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for r in self.runs:
            for k, v in r.summary().items():
                out[k if len(self.runs) == 1 else f"[{r.mode}] {k}"] = v
        return out


def sim_settings(context: RunContext, plane: Aircraft, base):
    """Massa, inércias, trem e piloto do 6-DOF: ``(settings, tração(V), payload)``."""
    from aircraft.sim6dof import SimSettings
    from performance.propulsion import build_thrust_model

    perf = context.config.performance
    st = perf.studies3d
    pl = getattr(base, "payload", None)
    payload = st.sim_payload_kg if st.sim_payload_kg >= 0 else (
        float(pl.payload_kg) if pl is not None and math.isfinite(pl.payload_kg) else 0.0)
    mass = plane.empty_mass_kg + payload
    fl = perf.flight
    given = [float(v) for v in fl.inertia_kgm2]
    b = plane.reference_span
    length = fl.fuselage_length_m if fl.fuselage_length_m > 0 else (
        plane.fuselage.length if plane.fuselage is not None else 0.6 * b)
    rx, ry, rz = fl.gyration_radii
    est = (mass * (b * rx / 2) ** 2, mass * (length * ry / 2) ** 2, mass * ((b + length) / 2 * rz / 2) ** 2)
    inertia = tuple(g if g > 0 else e for g, e in zip(given, est))
    rho = _density(context.config)
    thrust_model = build_thrust_model(perf.propulsion, base_dir=context.workspace.root, density=rho)
    settings = SimSettings(
        mass_kg=mass, inertia=inertia, density=rho, vr_factor=st.sim_vr_factor,
        theta_rotation_deg=st.sim_theta_rotation_deg, rotation_rate_deg_s=st.sim_rotation_rate_deg_s,
        theta_climb_deg=st.sim_theta_climb_deg, target_height_m=st.sim_target_height_m,
        crosswind_ms=st.sim_crosswind_ms, gust_ms=st.sim_gust_ms, gust_start_s=st.sim_gust_start_s,
        gust_length_s=st.sim_gust_length_s, gear=st.sim_gear, gear_height_m=st.sim_gear_height_m,
        gear_track_m=st.sim_gear_track_m,
        main_gear_x=fl.main_gear_x_m if fl.main_gear_x_m > 0 else float("nan"),
        third_wheel_x=st.sim_third_wheel_x_m if st.sim_third_wheel_x_m != 0 else float("nan"),
        rolling_friction=perf.aircraft.rolling_friction, brake_friction=fl.landing_friction,
        approach_height_m=st.sim_approach_height_m, glide_deg=st.sim_glide_deg,
        approach_factor=fl.approach_factor, flare_height_m=st.sim_flare_height_m,
        pilot=getattr(st, "sim_pilot", "adaptativo"))
    gear = getattr(plane, "landing_gear", None)
    if gear is not None:
        # Trem definido na Geometria: vale no lugar dos campos do estudo.
        settings.gear = gear.kind
        if gear.cg_height > 0:
            settings.gear_height_m = gear.cg_height
        if gear.track > 0:
            settings.gear_track_m = gear.track
        for attr, val in (("main_gear_x", gear.main_x), ("third_wheel_x", gear.third_x),
                          ("tail_bumper_x", gear.tail_bumper_x)):
            if math.isfinite(val):
                setattr(settings, attr, float(val))
        settings.gear_static_deflection_m = gear.static_deflection_m
        settings.gear_damping = gear.damping_ratio
    return settings, lambda v: float(thrust_model.thrust(v)), pl


def run_sim6dof(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                generate_report: bool = True) -> ExtraResult:
    from aircraft.sim6dof import build_tables, figures, simulate

    perf = context.config.performance
    st = perf.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("simulação 6-DOF", aircraft=plane)
    root = _root(context, "sim6dof")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder, st.sim_payload_kg < 0 or st.sim_mode != "pouso")
    out.base = base
    settings, thrust, pl = sim_settings(context, plane, base)
    fl = perf.flight
    context.reporter.stage("Derivadas, comandos e efeito solo (VLM)")
    tables = build_tables(plane, base.polar, thrust, settings, perf.analysis3d)
    tables.thrust_z = -(fl.thrust_line_z_m - plane.cg_z)
    runs = []
    modes = ("decolagem", "pouso") if st.sim_mode == "ambos" else (st.sim_mode,)
    for mode in modes:
        if context.reporter.cancelled():
            raise PipelineCancelled("cancelado")
        context.reporter.stage(f"Integrando a {mode} (RK4)")
        settings.mode = mode
        r = simulate(tables, plane, settings)
        if mode == "decolagem" and pl is not None and getattr(pl, "takeoff", None) is not None:
            r.point_mass_distance = float(getattr(pl.takeoff, "distance_m", float("nan")))
        runs.append(r)
    res = SimStudy(runs, tables)
    out.result = res
    for r in runs:
        out.figures += figures(r, out.figure_dir)
    if generate_report:
        der = [{"derivada": k, "valor [/rad]": round(v, 5)} for k, v in tables.der.items()]
        secs = _sections_for(res, [("image", p, "") for p in out.figures]
                             + [("heading", "Derivadas usadas", 3), ("table", der)])
        out.outputs["report"] = _report(f"Simulação 6-DOF: {plane.name}", ", ".join(modes), root / "sim6dof.html",
                                        secs, out.failures)
    return out


# --------------------------------------------------------------------------- #
def run_panel3d(context: RunContext, aircraft: Aircraft, profiles_folder=None,
                generate_report: bool = True, base=None) -> ExtraResult:
    from aircraft.panel3d import figures, run_panel_study

    perf = context.config.performance
    st = perf.studies3d
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("painéis 3D", aircraft=plane)
    root = _root(context, "paineis3d")
    out.figure_dir = root / "figuras"
    bank, speed, nu = None, 0.0, 1.5e-5
    if getattr(st, "pan_viscous", False):
        base = _ensure_base(context, plane, base, profiles_folder, False)
        out.base = base
        bank = getattr(base, "bank", None)
        speed = float(perf.analysis3d.velocity_ms)
        nu = float(perf.analysis3d.kinematic_viscosity)
        if bank is None:
            out.failures.append(("acoplamento viscoso", "sem banco de polares da análise completa"))
    context.reporter.stage("Matriz de influência (fontes e dipolos)")
    res = run_panel_study(plane, st.pan_alphas, profiles_folder, int(st.pan_chord), float(st.pan_span_factor),
                          bool(st.pan_fuselage), config=perf.analysis3d, bank=bank, speed=speed, nu=nu)
    out.result = res
    out.figures = figures(res, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("table", res.rows())] + [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Painéis 3D: {plane.name}", f"{res.n_panels} painéis", root / "paineis3d.html",
                                        secs, out.failures)
    return out
