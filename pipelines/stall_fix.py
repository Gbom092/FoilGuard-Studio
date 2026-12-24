"""Busca da menor mudança na asa que deixa a aeronave controlável no estol."""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import numpy as np

from aircraft.geometry import Aircraft
from core.logging_setup import get_logger
from pipelines.aero_extras import ExtraResult, _ensure_base, _report
from pipelines.aircraft_studies import _fmt_rows, _root, _sections_for, sim_settings
from pipelines.context import PipelineCancelled, RunContext

logger = get_logger(__name__)
G = 9.80665


def run_stall_fix(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                  generate_report: bool = True) -> ExtraResult:
    from aircraft import stall_fix as fx
    from aircraft.drag_buildup import parasite_for_analysis
    from aircraft.flight_show import FlightShow, FreeFlight, build_chapters, build_show_tables
    from aircraft.sim6dof import build_tables
    from pipelines.flight_show import _speeds, _wheels

    perf = context.config.performance
    cfg, fs = perf.stall_fix, perf.flight_show
    cfg.validate()
    rep = context.reporter
    plane0 = copy.deepcopy(aircraft)
    plane0.validate()
    out = ExtraResult("correção do estol", aircraft=plane0)
    root = _root(context, "correcao_estol")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane0, base, profiles_folder, perf.studies3d.sim_payload_kg < 0)
    out.base = base
    if getattr(base, "bank", None) is None:
        raise ValueError("A correção do estol precisa das polares das seções. Rode Polar e estabilidade com a parte "
                         "viscosa ligada.")
    settings, thrust, _pl = sim_settings(context, plane0, base)
    rho, mass = settings.density, settings.mass_kg
    if not any(c.antisymmetric for c in plane0.wing.controls):
        raise ValueError("A asa não tem aileron declarado na Geometria: sem ele não há controle de inclinação a testar.")
    asym = abs(float(fs.stall_asymmetry_deg)) or 0.5
    folder = str(profiles_folder or "") or None
    count = [0]

    def fly(plane, bank, polar, label, chapters=("estol",), airfoils=None):
        """Tabelas e ensaio de uma aeronave: ``(ensaio, FlightShow)``."""
        if rep.cancelled():
            raise PipelineCancelled("cancelado")
        rep.message(f"Ensaio de estol: {label}")
        aero = build_tables(plane, polar, thrust, settings, perf.analysis3d)
        tab = build_show_tables(plane, bank, perf.analysis3d, aero, parasite_for_analysis(plane, perf), thrust=thrust,
                                cancelled=rep.cancelled)
        if rep.cancelled():
            raise PipelineCancelled("cancelado")
        count[0] += 1
        vs = math.sqrt(2 * mass * G / (rho * plane.reference_area * tab.cl_max))
        _vs, vc = _speeds(perf, base.polar, mass, plane.reference_area, rho)
        if fs.speed_ms > 0:
            vc = float(fs.speed_ms)
        vc = max(vc, 1.25 * vs)
        ff = FreeFlight(tab, mass, settings.inertia, rho, False)
        ff.stall_hold, ff.stall_bank = float(fs.stall_hold_s), float(fs.stall_bank_deg) or 15.0
        runs = []
        for a in (asym, -asym):
            ff.asymmetry, ff._halves = a, None
            chs, warn = build_chapters(ff, vc, vs, (), chapters if a > 0 else ("estol",))
            c = next((c for c in chs if c.key == "estol"), None)
            if c is None:
                raise ValueError("Sem profundor declarado: a aeronave não pode ser levada ao estol.")
            m = dict(c.metrics)
            runs.append((c, chs, m["controle no estol"], float(m["inclinação máxima no estol"].split("°")[0]), warn))
        worst = max(runs, key=lambda r: ("não obedece" in r[2], r[3]))
        first = tab.strip_alpha_stall
        i = int(np.argmin(first))
        reached = not any("não testado" in r[2] for r in runs)
        a_max = float(np.max(worst[0].data["alpha"]))
        test = fx.StallTest(reached and not any("não obedece" in r[2] for r in runs), reached,
                            worst[2] if reached else "não chega ao estol", worst[3], float(first[i]),
                            float(abs(tab.strip_y[i]) / (tab.b / 2)), tab.retained("roll", a_max), tab.cl_max)
        show = FlightShow(plane, tab, worst[1] if len(worst[1]) == len(chapters) else runs[0][1], mass,
                          tuple(settings.inertia), rho, float(polar.neutral_point), vc, vs, settings.vr_factor * vs,
                          wheels=_wheels(plane, settings), folder=folder)
        return test, show

    def option(kind, amount, change, plane, bank, reuse=None):
        """Opção completa: polar, carga útil e os capítulos para a vista 3D."""
        rep.message(f"Desempenho: {change}")
        polar, payload = performance_of(context, plane, bank)
        test, show = fly(plane, bank, polar, change, ("progressao", "estol"))
        best = polar.best_efficiency()
        return fx.Option(kind, amount, change, plane, test, payload,
                         math.sqrt(2 * mass * G / (rho * plane.reference_area * test.cl_max)),
                         float(best.efficiency) if best else math.nan, show)

    def travel_limit(option):
        """Maior curso para cabrar que não derruba a aeronave, com as mesmas tabelas.

        Devolve ``(curso, α máximo, chega ao estol)`` ou ``None``."""
        tab = copy.deepcopy(option.show.tables)
        full = math.degrees(tab.limit("pitch", tab.nose_up))
        onset = float(np.min(tab.strip_alpha_stall))
        for travel in np.arange(math.floor(full - 0.5), max(0.4 * full, 4.0) - 0.1, -1.0):
            if rep.cancelled():
                raise PipelineCancelled("cancelado")
            tab.set_nose_up(math.radians(float(travel)))
            good, top = True, 0.0
            for a in (asym, -asym):
                ff = FreeFlight(tab, mass, settings.inertia, rho, False)
                ff.stall_hold, ff.stall_bank = float(fs.stall_hold_s), float(fs.stall_bank_deg) or 15.0
                ff.asymmetry = a
                chs, _w = build_chapters(ff, option.show.v_cruise, option.show.v_stall, (), ("estol",))
                c = next(c for c in chs if c.key == "estol")
                top = max(top, float(np.max(c.data["alpha"])))
                good = good and "não obedece" not in dict(c.metrics)["controle no estol"]
            if good:
                return float(travel), top, top >= onset
        return None

    def travel_checks(plane, option):
        """``(θ̈ na rotação [°/s²], deflexão [°] que trima a aproximação)`` com o curso novo."""
        from aircraft.rotation import case_from_config, rotation_acceleration
        from performance.propulsion import build_thrust_model

        try:
            model = build_thrust_model(perf.propulsion, base_dir=context.workspace.root, density=rho)
            turn = rotation_acceleration(plane, base.polar, mass, case_from_config(plane, perf, model, rho))
        except Exception as exc:  # noqa: BLE001 - sem trem ou propulsão: só a trimagem
            res.warnings.append(f"Rotação na decolagem não conferida: {exc}")
            turn = math.nan
        tab = copy.deepcopy(current.show.tables)
        ff = FreeFlight(tab, mass, settings.inertia, rho, False)
        tab.limits["pitch"], tab.limits_up = math.radians(60.0), {}
        need = 0.0
        for v in np.linspace(perf.flight.approach_factor * current.v_stall, current.show.v_cruise, 5):
            need = max(need, math.degrees(ff.trim(float(v))[1]) * tab.nose_up)
        return turn, need

    rep.stage("Ensaio de estol da aeronave atual")
    current = option("atual", 0.0, "sem mudança", plane0, base.bank)
    res = fx.StallFixResult(current)
    out.result = res
    if not current.test.reached:
        res.warnings.append("O profundor no curso não leva esta aeronave ao estol em voo lento e reto, então não há o "
                            "que corrigir nessa condição. Rajada e manobra ainda podem levá-la até lá.")
    elif current.test.ok:
        res.warnings.append("A aeronave atual já obedece ao aileron no estol. As opções não foram calculadas.")
    else:
        found = []

        def search(kind, low, high, step, make, text):
            rep.stage(f"Procurando: {fx.LABEL[kind].lower()}")
            steps = 1 + math.ceil(math.log2(max((high - low) / step, 2.0)))
            tries = [0]

            def trial(x):
                p = make(x)
                p.validate()
                rep.progress(tries[0], max(steps, tries[0] + 1), text(x))
                test = fly(fx.draft(p), base.bank, base.polar, text(x))[0]
                tries[0] += 1
                return p, test
            try:
                hit = fx.smallest(trial, low, high, step, rep.cancelled)
            except PipelineCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                res.warnings.append(f"{fx.LABEL[kind]}: {exc}")
                return
            if hit is None:
                res.warnings.append(f"{fx.LABEL[kind]}: não resolve (testado até {text(high)}).")
            else:
                # Se a malha cheia discordar, tenta mais forte antes de desistir.
                more = [x for x in (0.5 * (hit[0] + high), high) if x > hit[0] + step]
                found.append((kind, hit[0], text(hit[0]), hit[1], base.bank, [(x, make, text) for x in more]))

        r0 = fx.tip_ratio(plane0)
        w_max, r_max = float(cfg.twist_max_deg), min(float(cfg.tip_ratio_max), 1.0)

        def t_text(x):
            return f"{x:.2f}° a menos na ponta".replace(".", ",")

        def r_text(x):
            return f"corda da ponta de {100 * r0:.0f} para {100 * x:.0f} % da raiz, mesma área"
        if cfg.twist:
            search(fx.TWIST, 0.0, w_max, 0.25, lambda x: fx.add_washout(plane0, x), t_text)
        if cfg.taper and r_max > r0 + 0.03:
            search(fx.TAPER, r0, r_max, 0.02, lambda x: fx.widen_tip(plane0, x), r_text)
        if cfg.twist and cfg.taper and r_max > r0 + 0.03:
            # Metade do caminho em cada um: costuma custar menos do que um só.
            search(fx.BOTH, 0.0, 1.0, 0.05,
                   lambda s: fx.add_washout(fx.widen_tip(plane0, r0 + s * (r_max - r0)), 0.5 * s * w_max),
                   lambda s: f"{t_text(0.5 * s * w_max)} e {r_text(r0 + s * (r_max - r0))}")
        if cfg.tip_airfoil.strip():
            name = Path(cfg.tip_airfoil.strip()).stem
            rep.stage(f"Perfil da ponta: {name}")
            try:
                p = fx.change_tip_airfoil(plane0, name)
                b2 = _ensure_base(context, p, None, profiles_folder, False)
                t, _s = fly(p, b2.bank, b2.polar, name)
                if t.ok:
                    found.append((fx.FOIL, 1.0, f"{name} do começo do aileron até a ponta", p, b2.bank, []))
                else:
                    res.warnings.append(f"Com {name} na ponta a aeronave continua sem obedecer ({t.bank:.0f}°).")
            except PipelineCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                res.warnings.append(f"Perfil da ponta {name}: {exc}")
        rep.stage("Custo de cada opção")
        for k, (kind, x, text, p, bank, more) in enumerate(found):
            rep.progress(k, len(found), text)
            o = option(kind, x, text, p, bank)
            for x2, make, label in more:
                if o.test.ok:
                    break
                p2 = make(x2)
                p2.validate()
                o = option(kind, x2, label(x2), p2, bank)
            res.options.append(o)
        rep.stage("Curso para cabrar")
        hold = travel_limit(current)
        if hold is not None:
            travel, top, reaches = hold
            tab0 = current.show.tables
            name = "elevon" if tab0.elevon else "profundor"
            now = math.degrees(tab0.limit("pitch", tab0.nose_up))
            p = fx.limit_nose_up(plane0, travel)
            o = option(fx.TRAVEL, travel, f"curso do {name} para cabrar de {now:.0f}° para {travel:.0f}°", p, base.bank)
            turn, need = travel_checks(p, o)
            o.blocked = [t for t, bad in (("com esse curso o nariz não levanta na velocidade de rotação" if turn <= 0 else
                                           f"a aceleração na rotação cai a {turn:.1f} °/s² (mínimo "
                                           f"{perf.flight.rotation_accel_deg_s2:.0f})",
                                           math.isfinite(turn) and turn < perf.flight.rotation_accel_deg_s2),
                                          (f"trimar a aproximação pede {need:.1f}°, mais que o curso", need > travel)) if bad]
            res.options.append(o)
            what = ("chega ao estol e ainda obedece" if reaches else "não chega ao estol em voo lento e reto")
            text = (f"Limitar o curso do {name} para {travel:.0f}° ao cabrar não mexe na asa: o α para em {top:.1f}° e a aeronave "
                    f"{what}. ")
            if o.blocked:
                text += "Mas não use assim: " + " e ".join(o.blocked) + "."
            else:
                text += (f"Rotação na decolagem ({turn:.0f} °/s²) e trimagem na aproximação ({need:.1f}°) cabem. "
                         if math.isfinite(turn) else f"A trimagem na aproximação ({need:.1f}°) cabe. ")
                text += "Rajada ou CG mais atrás ainda podem levar ao estol."
            res.warnings.append(re.sub(r"(?<=\d)\.(?=\d)", ",", text))
        good = [o for o in res.options if o.test.ok and not o.blocked]
        if good:
            res.best = max(good, key=lambda o: (o.payload if math.isfinite(o.payload) else -1e9, o.ld_max))
        else:
            res.warnings.append("Nenhuma opção resolveu dentro dos limites. Aumente os limites, teste um perfil de "
                                "estol mais suave na ponta ou reduza o alcance do aileron na envergadura.")
    if any(o.test.verdict.startswith("responde pouco") for o in [res.best] if o):
        res.warnings.append("A aeronave não cai de asa, mas quase não inclina: o aileron é pequeno. Veja Dimensionar "
                            "comandos.")
    res.evaluations = count[0]
    out.figures = _figures(res, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("heading", "Opções", 3), ("table", _fmt_rows(res.rows()))]
                             + [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Correção do estol: {plane0.name}", f"{mass:.2f} kg",
                                        root / "correcao_estol.html", secs, out.failures)
    rep.stage("Concluído")
    return out


def performance_of(context: RunContext, plane: Aircraft, bank):
    """``(polar 3D, carga útil)`` com as polares de seção já calculadas."""
    from aircraft.analysis import AircraftAnalyzer
    from aircraft.drag_buildup import parasite_for_analysis
    from pipelines.aircraft import _payload_from_polar

    perf = context.config.performance
    st = copy.deepcopy(perf.analysis3d)
    st.alpha_max = max(float(st.alpha_max), 24.0)           # a carga útil depende do CLmax: passa do estol
    polar = AircraftAnalyzer(plane, bank, st, parasite_cd=parasite_for_analysis(plane, perf),
                             trim_control=st.trim_control, cancelled=context.reporter.cancelled).run()
    saved = copy.deepcopy(perf.aircraft)
    try:
        payload = float(_payload_from_polar(context, plane, polar).payload_kg)
    except Exception as exc:  # noqa: BLE001 - não decola na pista: a opção fica sem carga
        logger.warning("Carga útil não calculada: %s", exc)
        payload = math.nan
    finally:
        perf.aircraft = saved
    return polar, payload


def _figures(res, out_dir) -> list:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    opts = [res.current] + res.options
    cols = ("#222222", "#0072B2", "#E69F00", "#009E73", "#CC79A7")
    styles = ("--", "-", "-", "-", "-")
    fig = Figure(figsize=(12.5, 7), dpi=130, layout="constrained")
    ax = fig.subplots(2, 2)
    for o, c, ls in zip(opts, cols, styles):
        ch = next(k for k in o.show.chapters if k.key == "estol")
        t0 = next((t for t, e in ch.events if e.startswith("Estol começa")), 0.0)
        ax[0, 0].plot(ch.t - t0, ch.data["phi"], color=c, ls=ls, lw=2 if o is res.best else 1.3, label=o.label)
        tab = o.show.tables
        ax[0, 1].plot(tab.alpha, [100 * tab.retained("roll", a) for a in tab.alpha], color=c, ls=ls, label=o.label)
        w = o.aircraft.wing
        y = np.array([s.y for s in w.sections])
        ax[1, 0].plot(y, [1000 * s.chord for s in w.sections], color=c, ls=ls, marker="o", ms=3, label=o.label)
    ax[0, 0].axhspan(-25, 25, color="#009E73", alpha=0.08)
    ax[0, 0].set(xlabel="tempo desde o início do estol [s]", ylabel="φ [°]", xlim=(-1, None))
    ax[0, 0].set_title("Inclinação no ensaio de estol", fontsize=10)
    ax[0, 1].set(xlabel="α [°]", ylabel="aileron que sobra [%]", xlim=(4, None))
    ax[0, 1].set_title("Eficácia do aileron", fontsize=10)
    ax[1, 0].set(xlabel="y [m]", ylabel="corda [mm]", ylim=(0, None))
    ax[1, 0].set_title("Corda da asa", fontsize=10)
    ax[0, 0].legend(fontsize=7)
    a = ax[1, 1]
    vals = [o.payload if math.isfinite(o.payload) else 0.0 for o in opts]
    a.barh(range(len(opts)), vals, color=cols[: len(opts)])
    for i, (o, v) in enumerate(zip(opts, vals)):
        a.text(v, i, (f" {v:.2f} kg" + (" ★" if o is res.best else "") if v else " não decola").replace(".", ","),
               va="center", fontsize=8)
    a.set_yticks(range(len(opts)), [o.label for o in opts], fontsize=8)
    a.invert_yaxis()
    a.set_xlim(0, max(vals + [1e-6]) * 1.2)
    a.set_title("Carga útil máxima", fontsize=10)
    for k in ax.flat:
        k.grid(alpha=0.3)
    p = out / "correcao_estol.png"
    fig.savefig(p)
    return [p]
