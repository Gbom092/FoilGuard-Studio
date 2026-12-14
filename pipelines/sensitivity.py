"""Pipeline de sensibilidade construtiva.

Fluxo::

    PERFIS -> GERAÇÃO DE DEFEITOS -> XFOIL 2D -> COMPARAÇÃO COM O IDEAL
    -> VARIAÇÃO DE DESEMPENHO -> ÍNDICE DE SENSIBILIDADE -> RANKING DE ROBUSTEZ
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from construction.simulator import (
    ConstructionSensitivitySimulator,
    ProfileSensitivity,
    build_robustness_rankings,
)
from core.logging_setup import get_logger
from iolayer.csv_export import save_coefficients, save_table
from iolayer.file_manager import safe_filename
from iolayer.report import ReportBuilder, config_summary
from pipelines.context import (
    PipelineCancelled,
    RunContext,
    quarantine_run_failures,
)
from construction.simulator import describe_case
from plots.sensitivity_plots import (
    RESPONSE_METRICS,
    plot_defect_heatmap,
    plot_dose_response,
    plot_sensitivity_map,
    plot_stall_effects,
    plot_defect_schematic,
    plot_monte_carlo,
    plot_absolute_vs_robustness,
    plot_defect_comparison,
    plot_defect_geometries,
    plot_degradation_by_defect,
    plot_index_with_uncertainty,
    plot_robustness_ranking,
    plot_polar_envelope,
    plot_tornado,
    plot_chordwise_map,
    plot_normal_error,
    plot_yield,
    plot_sobol,
    plot_reynolds,
    lot_requirements,
    lot_yield,
    tornado_rows,
    TORNADO_METRICS,
    YIELD_METRICS,
)
from xfoil.geometry import load_airfoil_folder

logger = get_logger(__name__)

#: Métricas exibidas nas tabelas de degradação.
REPORT_METRICS = (
    "CLmax", "CLref", "CDref", "CDmax", "CMref", "CMmin", "alpha_stall", "CL_CDref", "payload_kg",
)


@dataclass
class SensitivityPipelineResult:
    """Resultado do pipeline de sensibilidade construtiva.

    Attributes:
        results: Sensibilidade por perfil.
        robust_ranking: Ranking dos mais robustos.
        sensitive_ranking: Ranking dos mais sensíveis.
        failures: Falhas ``(item, motivo)``.
        outputs: Arquivos gerados por categoria.
    """

    results: List[ProfileSensitivity] = field(default_factory=list)
    robust_ranking: List[Dict[str, object]] = field(default_factory=list)
    sensitive_ranking: List[Dict[str, object]] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)


def run_sensitivity(
    context: RunContext,
    input_folder: Optional[Path | str] = None,
    profile_filter: Optional[Sequence[str]] = None,
    save_defect_geometries: bool = True,
    generate_plots: bool = True,
    generate_report: bool = True,
) -> SensitivityPipelineResult:
    """Executa a análise de sensibilidade a imprecisões construtivas.

    Args:
        context: Contexto de execução.
        input_folder: Pasta de perfis; padrão ``inputs/profiles_sensitivity``.
        profile_filter: Subconjunto de arquivos.
        save_defect_geometries: Grava os ``.dat`` das geometrias deformadas.
        generate_plots: Gera os gráficos.
        generate_report: Gera o relatório HTML.

    Returns:
        :class:`SensitivityPipelineResult`.

    Raises:
        PipelineCancelled: Cancelamento pelo usuário.
        ValueError: Nenhum perfil válido.
    """
    config = context.config
    workspace = context.workspace
    reporter = context.reporter
    outcome = SensitivityPipelineResult()

    root = workspace.sensitivity

    reporter.stage("Carregando perfis")
    folder = Path(input_folder) if input_folder else workspace.sensitivity_inputs()
    airfoils, failures = load_airfoil_folder(folder)
    outcome.failures.extend(failures)

    if profile_filter:
        wanted = {Path(f).stem.lower() for f in profile_filter}
        airfoils = [
            a for a in airfoils
            if a.name.lower() in wanted or (a.source and a.source.stem.lower() in wanted)
        ]
    if not airfoils:
        raise ValueError(f"Nenhum perfil válido em {folder}.")

    reporter.message(
        f"{len(airfoils)} perfil(is) para análise de sensibilidade construtiva."
    )

    simulator = ConstructionSensitivitySimulator(
        config, context.runner, progress=reporter.progress,
        payload_fn=_payload_function(context),
    )

    for position, airfoil in enumerate(airfoils, start=1):
        if reporter.cancelled():
            raise PipelineCancelled("análise cancelada pelo usuário")
        reporter.stage(
            f"Analisando {airfoil.name} ({position}/{len(airfoils)})"
        )
        result = simulator.analyze_profile(airfoil)
        outcome.results.append(result)
        cases = {o.case.label: o.case for o in result.outcomes + result.lot + result.chordwise}
        for case in result.failed_cases:
            reason = "não convergiu"
            if case in cases:
                reason += ": " + describe_case(cases[case], context.config.construction)
            outcome.failures.append((f"{airfoil.name}/{case}", reason))

        _export_profile_outputs(
            context, result, save_defect_geometries, generate_plots
        )

    # ------------------------------------------------------------------ #
    reporter.stage("Construindo rankings de robustez")
    robust, sensitive = build_robustness_rankings(outcome.results)
    outcome.robust_ranking = robust
    outcome.sensitive_ranking = sensitive

    outcome.outputs["rankings"] = save_table(
        robust,
        root / "rankings",
        "sensitivity_ranking",
        extra_sheets={
            "mais_sensiveis": sensitive,
            "detalhe_por_caso": _case_detail_rows(outcome.results),
            "lote": _lot_rows(outcome.results, context.config.construction),
        },
    )

    if generate_plots:
        reporter.stage("Gerando gráficos")
        plots_dir = root / "plots"
        written = [
            plot_robustness_ranking(outcome.results, plots_dir),
            plot_defect_comparison(outcome.results, plots_dir),
            plot_absolute_vs_robustness(outcome.results, plots_dir),
        ]
        uncertainty = plot_index_with_uncertainty(outcome.results, plots_dir)
        if uncertainty is not None:
            written.append(uncertainty)
        outcome.outputs.setdefault("plots", []).extend(written)

    if generate_report:
        reporter.stage("Gerando relatório")
        outcome.outputs["report"] = [build_sensitivity_report(context, outcome)]

    # Só isola falhas de leitura/geometria: um caso de defeito que não converge
    # não é culpa do arquivo de entrada, e o perfil ideal continua válido.
    load_failures = [
        (name, reason) for name, reason in outcome.failures if "/" not in name
    ]
    sources = {a.name: a for a in airfoils}
    outcome.outputs.update(
        quarantine_run_failures(context, folder, load_failures, sources)
    )

    reporter.stage("Concluído")
    best = robust[0]["profile"] if robust else "n/d"
    reporter.message(
        f"Análise concluída. Perfil construtivamente mais robusto: {best}."
    )
    return outcome


def _payload_function(context: RunContext):
    """``(polar, métricas) -> carga útil [kg]`` com a aeronave e a missão do módulo 4."""
    if not context.config.construction.payload_metric:
        return None
    try:
        from performance.atmosphere import isa_conditions
        from performance.propulsion import build_thrust_model
        from pipelines.mission import _evaluate_profile

        perf = context.config.performance
        _, _, density = isa_conditions(perf.mission.altitude_m, perf.mission.temperature_offset_c)
        thrust = build_thrust_model(perf.propulsion, base_dir=context.workspace.root, density=density)
    except Exception as exc:  # noqa: BLE001 - sem aeronave configurada: segue sem a métrica
        context.reporter.message(f"Carga útil desligada na sensibilidade: {exc}")
        return None

    def payload(polar, metrics) -> float:
        return float(_evaluate_profile(polar, metrics, perf, thrust, density).payload_kg)

    return payload


def _export_profile_outputs(
    context: RunContext,
    result: ProfileSensitivity,
    save_geometries: bool,
    generate_plots: bool,
) -> None:
    """Grava geometrias deformadas, coeficientes e gráficos de um perfil."""
    root = context.workspace.sensitivity
    stem = safe_filename(result.profile)

    for outcome in result.outcomes:
        if save_geometries:
            outcome.case.airfoil.to_dat(
                root / "profiles" / f"{stem}__{safe_filename(outcome.case.label)}.dat"
            )
        if outcome.ok:
            save_coefficients(
                outcome.polar, root / "coefficients", "csv", suffix="_coef"
            )

    if generate_plots and result.outcomes:
        plots_dir = root / "plots"
        plot_degradation_by_defect(result, plots_dir, f"{stem}_degradacao")
        plot_defect_geometries(result, plots_dir, f"{stem}_geometrias")
        plot_defect_schematic(result, plots_dir, f"{stem}_imperfeicoes")
        plot_monte_carlo(result, plots_dir, f"{stem}_monte_carlo")
        plot_sensitivity_map(result, plots_dir, f"{stem}_mapa")
        plot_dose_response(result, plots_dir, f"{stem}_resposta",
                           allowed_loss=context.config.construction.tolerance_loss_percent)
        plot_defect_heatmap(result, plots_dir, f"{stem}_mapa_calor")
        cfg = context.config.construction
        plot_stall_effects(result, plots_dir, f"{stem}_estol",
                           stall_tol_deg=cfg.tolerance_stall_deg, clmax_tol=cfg.tolerance_clmax)
        plot_polar_envelope(result, plots_dir, f"{stem}_envoltoria")
        plot_tornado(result, plots_dir, f"{stem}_tornado")
        plot_chordwise_map(result, plots_dir, f"{stem}_mapa_corda")
        plot_normal_error(result, plots_dir, chord_mm=cfg.waviness.chord_mm or 0.0,
                          stem=f"{stem}_erro_normal")
        plot_yield(result, lot_requirements(result, cfg.yield_loss_percent, cfg.requirements),
                   plots_dir, f"{stem}_aprovacao")
        plot_sobol(result, plots_dir, f"{stem}_sobol")
        plot_reynolds(result, plots_dir, f"{stem}_reynolds")


def _lot_rows(results: Sequence[ProfileSensitivity], cfg) -> List[Dict[str, object]]:
    """Uma linha por amostra do lote: defeitos sorteados, métricas e aprovação."""
    rows: List[Dict[str, object]] = []
    for result in results:
        if not result.lot:
            continue
        req = lot_requirements(result, cfg.yield_loss_percent, cfg.requirements)
        y = lot_yield(result, req)
        passed = iter(list(y.get("passed", [])))
        for o in result.lot:
            row: Dict[str, object] = {"perfil": result.profile, "amostra": o.case.realization + 1,
                                      "caso": o.case.label, "convergiu": o.ok}
            row.update({f"{k} [c]": v for k, v in o.case.parameters.items()})
            for key, _, _ in YIELD_METRICS:
                row[key] = o.metrics.get(key, float("nan"))
            row["aprovado"] = bool(next(passed, False)) if o.ok else False
            rows.append(row)
    return rows


def _case_detail_rows(results: Sequence[ProfileSensitivity]) -> List[Dict[str, object]]:
    """Tabela detalhada perfil × caso de defeito."""
    rows: List[Dict[str, object]] = []
    for result in results:
        for outcome in result.outcomes:
            row: Dict[str, object] = {
                "perfil": result.profile,
                "caso": outcome.case.label,
                "caso_base": outcome.case.base_label,
                "realizacao": outcome.case.realization,
                "familia": outcome.case.family,
                "convergiu": outcome.ok,
            }
            row.update({f"param_{k}": v for k, v in outcome.case.parameters.items()})
            for metric in REPORT_METRICS:
                row[f"{metric}_ideal"] = result.baseline_metrics.get(metric, float("nan"))
                row[f"{metric}_defeito"] = outcome.metrics.get(metric, float("nan"))
                row[f"delta_{metric}"] = outcome.deltas.get(metric, float("nan"))
                row[f"var_{metric}_%"] = outcome.percent.get(metric, float("nan"))
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #


def build_sensitivity_report(
    context: RunContext, outcome: SensitivityPipelineResult
) -> Path:
    """Monta o relatório HTML da sensibilidade construtiva."""
    config = context.config
    root = context.workspace.sensitivity
    plots_dir = root / "plots"

    report = ReportBuilder(
        "Sensibilidade a imprecisões construtivas",
        "Quantificação da degradação aerodinâmica causada por defeitos de fabricação",
    )

    report.cards(
        {
            "Perfis analisados": len(outcome.results),
            "Casos simulados": sum(len(r.outcomes) for r in outcome.results),
            "Casos com falha": len(outcome.failures),
            "Mais robusto": outcome.robust_ranking[0]["profile"] if outcome.robust_ranking else "—",
            "Mais sensível": outcome.sensitive_ranking[0]["profile"] if outcome.sensitive_ranking else "—",
        }
    )

    report.heading("1. Parâmetros")
    report.key_values(config_summary(config))
    construction = config.construction
    report.key_values(
        {
            "Rugosidade k mín / máx [c]": f"{construction.roughness.k_min} / {construction.roughness.k_max}",
            "Níveis de rugosidade": construction.roughness.n_levels,
            "Transição forçada pela rugosidade": construction.roughness.force_transition,
            "Chapeamento BA / BF [c]": (
                f"0–{construction.waviness.le_sheeting_end} e "
                f"{construction.waviness.te_sheeting_start}–1.0"
            ),
            "Amplitudes de abaulamento [c]": ", ".join(
                f"{a:g}" for a in construction.waviness.amplitudes
            ),
            "Protuberância no BA — posição [c]": construction.leading_edge.position,
            "Protuberância no BA — largura [c]": construction.leading_edge.width,
            "Amplitudes da protuberância [c]": ", ".join(
                f"{a:g}" for a in construction.leading_edge.amplitudes
            ),
            "Folgas no bordo de fuga [c]": (
                ", ".join(f"{g:g}" for g in construction.trailing_gap.gaps)
                if construction.trailing_gap.enabled else "desativado"
            ),
            "Corda / espaçamento de nervuras [mm]": (
                f"{construction.waviness.chord_mm:g} / "
                f"{construction.waviness.rib_spacing_mm:g}"
                if construction.waviness.chord_mm and construction.waviness.rib_spacing_mm
                else "não informado (modo simplificado)"
            ),
            "Realizações por caso": (
                construction.monte_carlo.n_realizations
                if construction.monte_carlo.enabled else 1
            ),
            "Espessura máx. Δt [c]": (
                ", ".join(f"{d:+g}" for d in construction.thickness.deltas)
                if construction.thickness.enabled else "desativado"
            ),
            "Arqueamento máx. Δf [c]": (
                ", ".join(f"{d:+g}" for d in construction.camber.deltas)
                if construction.camber.enabled else "desativado"
            ),
            "Degrau/junta: alturas [c]; início, largura, rampa [c]": (
                ", ".join(f"{h:+g}" for h in construction.step.heights)
                + f"; {construction.step.position:g}, {construction.step.length:g}, "
                f"{construction.step.ramp:g} ({construction.step.surface})"
                if construction.step.enabled else "desativado"
            ),
            "Mapa ao longo da corda": (
                f"{construction.chordwise.n_positions} posições, calombo de "
                f"{construction.chordwise.amplitude:g} c ({construction.chordwise.surface})"
                if construction.chordwise.enabled else "desativado"
            ),
            "Amostragem": (
                "hipercubo latino" if construction.monte_carlo.sampling == "lhs" else "sorteio puro"
            ),
            "Amostras do lote": (
                construction.monte_carlo.lot_samples if construction.monte_carlo.enabled else 0
            ),
            "Transição pela rugosidade": (
                f"crítica, Re_k > {construction.roughness.critical_reynolds:g}"
                if construction.roughness.transition_model == "critical" else "empírica"
            ),
            "Carga útil (módulo 4) em cada caso": construction.payload_metric,
            "Ruído numérico do XFOIL medido": construction.noise_check,
            "Reynolds extras": (", ".join(f"{r:g}" for r in construction.extra_reynolds)
                                or "nenhum"),
            "Distribuições medidas no lote": (", ".join(construction.monte_carlo.distributions)
                                              or "nenhuma (faixa uniforme)"),
            "Inclui caso combinado": construction.include_combined,
            "Agregação": "pior caso" if construction.aggregate_worst_case else "média",
        },
        "Modelos de defeito",
    )
    report.table(
        [
            {"métrica": k, "peso no índice": v}
            for k, v in construction.sensitivity_weights.items()
        ]
    )

    report.note(
        "<strong>Três grandezas distintas.</strong> "
        "<em>Desempenho absoluto</em> é a qualidade do perfil ideal. "
        "<em>Degradação relativa</em> é quanto ele piora com cada defeito. "
        "<em>Robustez construtiva</em> é o inverso do índice agregado de "
        "degradação. Um perfil pode ter desempenho excelente e robustez ruim — "
        "para uma equipe com processo de fabricação limitado, o segundo colocado "
        "robusto costuma render mais que o primeiro colocado frágil."
    )

    report.heading("2. Ranking de robustez construtiva")
    report.paragraph("<strong>Menor sensibilidade = maior robustez construtiva.</strong>")
    monte_carlo = config.construction.monte_carlo
    report.table(
        [
            {
                "posição": r.get("rank"),
                "perfil": r.get("profile"),
                "índice de sensibilidade": r.get("sensitivity_index"),
                "± variabilidade": r.get("sensitivity_std"),
                "robustez": r.get("robustness"),
                "casos": r.get("n_cases"),
                "realizações": r.get("n_realizations"),
                "falhas": r.get("n_failed"),
            }
            for r in outcome.robust_ranking
        ],
        highlight_first=True,
    )
    if monte_carlo.enabled:
        report.note(_uncertainty_reading(outcome))
        report.image(
            plots_dir / "indice_com_incerteza.png",
            "O ranking sobrevive à variabilidade de fabricação?",
        )
    report.image(plots_dir / "ranking_robustez.png", "Ranking de robustez")

    report.heading("3. Perfis mais sensíveis")
    report.table(
        [
            {
                "posição": r.get("rank"),
                "perfil": r.get("profile"),
                "índice de sensibilidade": r.get("sensitivity_index"),
            }
            for r in outcome.sensitive_ranking[:10]
        ]
    )

    report.heading("4. Comparação entre defeitos")
    report.image(
        plots_dir / "comparacao_defeitos.png",
        "Índice de sensibilidade por família de defeito",
    )
    report.image(
        plots_dir / "desempenho_vs_robustez.png",
        "Desempenho absoluto × robustez construtiva",
    )

    report.heading("5. Detalhamento por perfil")
    for result in outcome.results:
        stem = safe_filename(result.profile)
        inner = ReportBuilder("")
        inner.key_values(
            {
                "Índice de sensibilidade": result.sensitivity_index,
                "Robustez": result.robustness,
                "Casos simulados": len(result.outcomes),
                "Casos com falha": len(result.failed_cases),
            }
        )
        inner.heading("Desempenho absoluto (perfil ideal)", 3)
        inner.table(
            [
                {
                    "métrica": m,
                    "valor": result.baseline_metrics.get(m, float("nan")),
                }
                for m in REPORT_METRICS
            ]
        )
        inner.heading("Degradação relativa por caso de defeito", 3)
        inner.table(
            [
                {
                    "caso": o.case.label,
                    "família": o.case.family,
                    **{f"{m} [%]": o.percent.get(m, float("nan")) for m in REPORT_METRICS},
                }
                for o in result.outcomes
                if o.ok and o.case.family != "baseline"
            ]
        )
        inner.heading("Imperfeições no perfil", 3)
        inner.paragraph(
            "Onde cada imperfeição fica no perfil, no nível mais forte simulado, e o que ela "
            "causa em relação ao perfil ideal. As deformações estão ampliadas no desenho "
            "(fator na caixa) para ficarem visíveis; a rugosidade aparece como faixa na "
            "superfície, com a posição da transição forçada."
        )
        inner.image(plots_dir / f"{stem}_imperfeicoes.png", "Imperfeições no perfil")
        _report_new_sections(inner, result, plots_dir, stem, config.construction)
        inner.heading("Mapa das imperfeições e o efeito de cada uma", 3)
        inner.paragraph(
            "Cada ponto é um caso de defeito, na variação em relação ao perfil sem defeito "
            "(cruz na origem). A cor é a família, o tamanho é a intensidade, e a linha liga "
            "os níveis de uma mesma família, do mais leve ao mais forte. Variações "
            "orientadas: negativo = piora, também em CD (negativo = arrasto maior)."
        )
        inner.image(plots_dir / f"{stem}_mapa.png", "Mapa das imperfeições")
        inner.image(plots_dir / f"{stem}_mapa_calor.png", "Variação no nível mais severo de cada defeito")
        inner.image(plots_dir / f"{stem}_resposta.png", "Resposta à intensidade de cada defeito")
        loss = config.construction.tolerance_loss_percent
        inner.heading(f"Tolerância de fabricação (perda de até {loss:g}%)", 3)
        inner.paragraph(
            f"Maior intensidade de cada defeito, em % da corda, que mantém a perda de cada "
            f"métrica abaixo de {loss:g}%, interpolada entre os níveis simulados. "
            "\"&gt; x\" significa que nem o nível mais forte simulado (x) chegou a essa perda."
        )
        from construction.simulator import tolerance_limits

        inner.table(tolerance_limits(result, RESPONSE_METRICS, loss))
        cfg = config.construction
        inner.heading("Estol: quanto o defeito antecipa o estol e quanto CL tira", 3)
        inner.paragraph(
            "Δα estol é a variação do ângulo de início do estol (critério de estol da "
            "análise); negativo = o estol chega antes. ΔCLmax é a perda absoluta de CL "
            "máximo. No gráfico, ▼ marca o início do estol e ▲ o CLmax de cada curva; a "
            f"faixa verde é a tolerância ({cfg.tolerance_stall_deg:g}° e "
            f"{cfg.tolerance_clmax:g} de CLmax)."
        )
        from construction.simulator import stall_table

        inner.image(plots_dir / f"{stem}_estol.png", "Estol antecipado e CL perdido")
        inner.table(stall_table(result))
        tol_a = {r["defeito"]: r for r in tolerance_limits(
            result, ["alpha_stall"], cfg.tolerance_stall_deg, absolute=True)}
        tol_c = {r["defeito"]: r for r in tolerance_limits(
            result, ["CLmax"], cfg.tolerance_clmax, absolute=True)}
        inner.table([
            {
                "defeito": d,
                f"estol antecipado ≤ {cfg.tolerance_stall_deg:g}° até [%c]": tol_a[d]["alpha_stall [%c]"],
                f"perda de CLmax ≤ {cfg.tolerance_clmax:g} até [%c]": tol_c.get(d, {}).get("CLmax [%c]", "—"),
            }
            for d in tol_a
        ])
        mc_png = plots_dir / f"{stem}_monte_carlo.png"
        if mc_png.is_file():
            from plots.sensitivity_plots import monte_carlo_table

            inner.heading("Monte Carlo: dispersão entre realizações", 3)
            inner.paragraph(
                "Cada realização sorteia um padrão diferente do defeito (na ondulação, a "
                "amplitude de cada vão entre nervuras). Os pontos são as realizações; a caixa "
                "vai do 1º ao 3º quartil; o losango com a barra é a média ± 1 desvio-padrão "
                "(σ). σ mostra o quanto o resultado varia de uma asa construída para outra "
                "com o mesmo nível de defeito. O IC 95% da média (± 1,96·σ/√n) mostra se o "
                "número de realizações basta: se ele for grande perto da média, aumente as "
                "realizações. O último painel mostra a média acumulada estabilizando."
            )
            inner.image(mc_png, "Monte Carlo: dispersão entre realizações")
            inner.table(monte_carlo_table(result))
        inner.image(plots_dir / f"{stem}_degradacao.png", "Efeito de cada defeito")
        inner.image(plots_dir / f"{stem}_geometrias.png", "Geometria ideal × deformada")
        report.collapsible(
            f"{result.profile} — índice {result.sensitivity_index:.4f}"
            if math.isfinite(result.sensitivity_index)
            else f"{result.profile} — não calculado",
            inner,
        )

    if outcome.failures:
        report.heading("6. Casos que não convergiram")
        report.table([
            {"item": n, "motivo": r.split(":", 1)[0],
             "imperfeições (do mais ao menos extremo)": r.split(":", 1)[1].strip() if ":" in r else ""}
            for n, r in outcome.failures
        ])
        report.note(
            "Casos que não convergem são frequentemente informativos: um defeito "
            "que impede a convergência do XFOIL costuma indicar separação massiva, "
            "isto é, um perfil muito sensível àquele tipo de imperfeição. "
            "Eles são excluídos do índice para não introduzir viés numérico, mas "
            "devem ser considerados na leitura do resultado."
        )

    report.heading("7. Conclusões")
    report.paragraph(_sensitivity_conclusions(outcome))

    html_path = report.save(root / "reports" / "relatorio_sensibilidade.html")
    pdf_path = report.save_pdf(root / "reports" / "relatorio_sensibilidade.pdf")
    if pdf_path is not None:
        outcome.outputs.setdefault("report_pdf", []).append(pdf_path)
    else:
        context.reporter.message(
            "PDF do relatório não gerado: instale o ReportLab (pip install reportlab).")
    return html_path


def _report_new_sections(inner: ReportBuilder, result: ProfileSensitivity, plots_dir: Path,
                         stem: str, cfg) -> None:
    """Envoltória, tornado, mapa ao longo da corda, erro normal e aprovação."""
    rough = [o for o in result.outcomes if o.case.family == "roughness"]
    if rough:
        inner.heading("Transição causada pela rugosidade", 3)
        if result.roughness_model == "critical":
            inner.paragraph(
                "Modelo de rugosidade crítica: a camada limite do perfil liso é calculada pelo "
                "XFOIL no meio do intervalo de referência de α, e a transição ocorre no primeiro "
                f"ponto em que Re_k = u_k·k/ν passa de {cfg.roughness.critical_reynolds:g} "
                "(u_k: velocidade na altura da rugosidade, perfil laminar de Pohlhausen). "
                "\"1.0\": a rugosidade não antecipa a transição e só a forma geométrica "
                "da rugosidade age.")
        else:
            inner.paragraph("Modelo empírico de transição (exponencial em k/c).")
        chord = float(cfg.waviness.chord_mm or 0.0)
        inner.table([{
            "k [%c]": round(100 * float(o.case.parameters.get("k", float("nan"))), 4),
            **({"k [mm]": round(chord * float(o.case.parameters.get("k", 0)), 3)} if chord > 0 else {}),
            "transição extradorso [x/c]": o.case.parameters.get("xtr_top"),
            "transição intradorso [x/c]": o.case.parameters.get("xtr_bottom"),
        } for o in rough])
    if (plots_dir / f"{stem}_envoltoria.png").is_file():
        inner.heading("Impacto no voo: envoltória das polares", 3)
        inner.paragraph(
            "Linha preta: perfil nominal. Faixa escura: média ± 1 desvio-padrão das amostras; "
            "faixa clara: mínimo e máximo. Com o lote ligado, as amostras são perfis "
            "fabricados com todos os defeitos sorteados ao mesmo tempo; sem ele, são os "
            "casos de defeito simulados. Cada polar é interpolada na grade de α do nominal "
            "só onde convergiu, e um α só tem faixa com pelo menos 3 amostras."
        )
        inner.image(plots_dir / f"{stem}_envoltoria.png", "Envoltória de incerteza das polares")
    if (plots_dir / f"{stem}_tornado.png").is_file():
        inner.heading("Onde apertar o controle de qualidade: tornado", 3)
        inner.paragraph(
            "Um defeito por vez, no nível mais negativo e no mais positivo simulados (só o "
            "maior nas famílias que não têm nível negativo). Barras ordenadas do defeito "
            "mais influente para o menos influente. Variação orientada: negativo = piora."
        )
        inner.image(plots_dir / f"{stem}_tornado.png", "Tornado")
        rows = []
        for key, name in TORNADO_METRICS:
            for r in tornado_rows(result, key):
                rows.append({"métrica": name, "defeito": r["family"],
                             "nível − [%c]": 100 * r["low_x"] if r["low_x"] is not None else None,
                             "Δ no nível − [%]": r["low"],
                             "nível + [%c]": 100 * r["high_x"] if r["high_x"] is not None else None,
                             "Δ no nível + [%]": r["high"]})
        inner.table(rows)
        if result.noise_percent:
            inner.paragraph(
                "Faixa cinza no tornado: ruído numérico do XFOIL, a maior variação de cada "
                "métrica do perfil sem defeito só por mudar o painelamento (±30 painéis e a "
                "razão de densidade BF/BA). Efeitos dentro dela não se distinguem do ruído.")
            inner.table([{"métrica": k, "ruído numérico [%]": round(v, 3)}
                         for k, v in sorted(result.noise_percent.items())
                         if k in ("CLmax", "CLref", "CDmin", "CDref", "CL_CDmax", "CL_CDref",
                                  "alpha_stall", "CMref", "payload_kg")])
    if (plots_dir / f"{stem}_sobol.png").is_file():
        from construction.global_sensitivity import sobol_table

        inner.heading("Sensibilidade global no lote (Sobol)", 3)
        inner.paragraph(
            "Com todos os defeitos variando juntos, quanto da variação de cada métrica vem de "
            "cada defeito. Barra escura: o defeito sozinho (S1); clara: incluindo as interações "
            "com os outros (ST). ST bem maior que S1 indica que o defeito pesa em combinação. "
            "Os índices vêm de um modelo substituto quadrático ajustado ao lote; Q² é a "
            "qualidade dele na validação cruzada (abaixo de 0,5, aumente as amostras do lote).")
        inner.image(plots_dir / f"{stem}_sobol.png", "Índices de Sobol")
        inner.table(sobol_table(result, ["CLmax", "CL_CDmax", "payload_kg"],
                                n_boot=min(int(getattr(cfg, "bootstrap", 0) or 0), 200)))
        if getattr(cfg, "bootstrap", 0):
            inner.paragraph("IC95: intervalo de confiança de 95 % do ST por bootstrap do lote (reamostra as "
                            "amostras e reajusta o modelo). Um intervalo largo pede mais amostras no lote.")
    if result.transition_bands:
        inner.heading("Transição da rugosidade por faixa de α", 3)
        inner.paragraph(
            "A camada limite muda com o ângulo: perto do estol o pico de sucção vai para o bordo de ataque "
            "e a mesma rugosidade dispara a transição mais cedo. Cada caso com rugosidade foi calculado "
            "por faixa, com a transição tirada da camada limite no meio dela, e as polares foram "
            "costuradas: " + "; ".join(f"{a0:+.1f}° a {a1:+.1f}° (camada limite em {ac:+.1f}°)"
                                       for a0, a1, ac in result.transition_bands) + ".")
    if result.retried:
        ok = sum(1 for v in result.retried.values() if v == "convergiu")
        inner.note(f"{len(result.retried)} caso(s) não convergiram na primeira tentativa e foram refeitos com "
                   f"passo de α pela metade e mais iterações; {ok} convergiram.", kind="note")
    if (plots_dir / f"{stem}_reynolds.png").is_file():
        inner.heading("O mesmo defeito em outros Reynolds", 3)
        inner.paragraph(
            "Maior nível de cada defeito recalculado em cada Reynolds (a transição da "
            "rugosidade é recalculada também). Um defeito inofensivo em cruzeiro pode pesar "
            "na decolagem, em Reynolds mais baixo.")
        inner.image(plots_dir / f"{stem}_reynolds.png", "Efeito por Reynolds")
    if (plots_dir / f"{stem}_mapa_corda.png").is_file():
        inner.heading("Zonas críticas ao longo da corda", 3)
        inner.paragraph(
            f"Um calombo de Hicks-Henne de {100 * cfg.chordwise.amplitude:.2g}% da corda é "
            "colocado em cada posição marcada e a polar é recalculada. Cada célula é a "
            "variação de CL (em cima) e de CD em % (embaixo) naquele α com o calombo naquela "
            "posição. Regiões fortes mostram onde a superfície precisa de mais cuidado "
            "(em geral, perto da transição e do pico de sucção)."
        )
        inner.image(plots_dir / f"{stem}_mapa_corda.png", "Mapa ao longo da corda")
    if (plots_dir / f"{stem}_erro_normal.png").is_file():
        inner.heading("Erro normal à superfície", 3)
        inner.paragraph(
            "Em cima, o perfil com o desvio normal do caso combinado ampliado (fator no "
            "título), para conferir se as imperfeições geradas são coerentes com o processo "
            "de fabricação. Embaixo, o desvio Δn ao longo da corda de cada defeito no maior "
            "nível (contínua: extradorso; tracejada: intradorso; + = para fora)."
        )
        inner.image(plots_dir / f"{stem}_erro_normal.png", "Erro normal ampliado")
    if result.lot:
        req = lot_requirements(result, cfg.yield_loss_percent, cfg.requirements)
        y = lot_yield(result, req, n_boot=int(getattr(cfg, "bootstrap", 0) or 0))
        inner.heading("Chance de falha: lote fabricado e taxa de aprovação", 3)
        inner.paragraph(
            f"{y['n_total']} perfis fabricados, cada um com todos os defeitos sorteados ao "
            "mesmo tempo dentro das faixas configuradas ("
            + ("hipercubo latino" if cfg.monte_carlo.sampling == "lhs" else "sorteio puro")
            + "). Um perfil é aprovado quando atende a todos os requisitos; amostra que não "
            "convergiu conta como reprovada. "
            + ("Requisitos definidos na configuração." if cfg.requirements else
               f"Requisito padrão: piora de até {cfg.yield_loss_percent:g}% em relação ao nominal.")
        )
        inner.image(plots_dir / f"{stem}_aprovacao.png", "Lote, requisitos e aprovação")
        def ci(pair):
            if not pair or not all(np.isfinite(pair)):
                return "—"
            return f"{100 * pair[0]:.0f}–{100 * pair[1]:.0f}"

        rows = [{"requisito": f"{name} {'≥' if sense == '>=' else '≤'} {req[key]:.4g}",
                 "nominal": result.baseline_metrics.get(key, float("nan")),
                 "aprovação [%]": 100 * y["per_metric"].get(key, float("nan")),
                 "IC 95 % [%]": ci(y.get("per_metric_ci", {}).get(key))}
                for key, name, sense in YIELD_METRICS if key in req]
        rows.append({"requisito": "todos ao mesmo tempo", "nominal": None,
                     "aprovação [%]": 100 * y["yield"], "IC 95 % [%]": ci(y.get("yield_ci"))})
        inner.table(rows)
        failed = [o for o in result.lot if not o.ok]
        if failed:
            inner.paragraph(
                f"{len(failed)} amostra(s) do lote não convergiram. Abaixo, os defeitos de cada "
                "uma, do mais extremo para o menos extremo (% da faixa: 100% = o maior nível "
                "configurado). Um defeito que aparece no topo de várias delas é o suspeito "
                "mais provável; confirme no tornado ou rodando só ele."
            )
            inner.table([{"amostra": o.case.label, "imperfeições": describe_case(o.case, cfg)}
                         for o in failed])


def _uncertainty_reading(outcome: SensitivityPipelineResult) -> str:
    """Texto sobre a distinguibilidade dos perfis frente à variabilidade."""
    from construction.simulator import distinguishable

    valid = [r for r in outcome.results if math.isfinite(r.sensitivity_index)]
    valid.sort(key=lambda r: r.sensitivity_index)
    if len(valid) < 2:
        return "Perfis insuficientes para comparar a variabilidade."

    leader = valid[0]
    tied = [r.profile for r in valid[1:] if not distinguishable(leader, r)]

    base = (
        "<strong>Leitura da incerteza.</strong> A barra de cada perfil é o desvio "
        "do índice entre realizações — quanto o resultado muda quando os vãos "
        "entre nervuras não saem idênticos. "
    )
    if tied:
        return base + (
            f"Os perfis <strong>{', '.join(tied)}</strong> estão dentro da faixa de "
            f"<strong>{leader.profile}</strong>: por este critério eles "
            "<strong>não são distinguíveis</strong>. Escolher entre eles pela "
            "robustez construtiva seria decidir no ruído — use desempenho "
            "absoluto ou facilidade de fabricação como desempate."
        )
    return base + (
        f"<strong>{leader.profile}</strong> se separa de todos os demais por uma "
        "margem maior que a variabilidade de fabricação: a liderança em robustez "
        "é real, não artefato do sorteio."
    )


def _sensitivity_conclusions(outcome: SensitivityPipelineResult) -> str:
    """Conclusões geradas a partir dos resultados."""
    valid = [r for r in outcome.results if math.isfinite(r.sensitivity_index)]
    if not valid:
        return "Não foi possível calcular o índice de sensibilidade para nenhum perfil."

    best = min(valid, key=lambda r: r.sensitivity_index)
    worst = max(valid, key=lambda r: r.sensitivity_index)

    parts = [
        f"O perfil <strong>{best.profile}</strong> é o construtivamente mais "
        f"robusto (índice {best.sensitivity_index:.4f}), enquanto "
        f"<strong>{worst.profile}</strong> é o mais sensível "
        f"({worst.sensitivity_index:.4f})."
    ]

    if worst.sensitivity_index > 0 and best.sensitivity_index >= 0:
        ratio = worst.sensitivity_index / max(best.sensitivity_index, 1e-6)
        if ratio > 2.0:
            parts.append(
                f"A diferença é de {ratio:.1f}× — significativa o bastante para "
                "influenciar a escolha do perfil quando o processo de fabricação "
                "não é rigorosamente controlado."
            )

    families: Dict[str, List[float]] = {}
    for result in valid:
        for family, value in result.by_family.items():
            families.setdefault(family, []).append(value)
    if families:
        worst_family = max(families, key=lambda f: float(np.mean(families[f])))
        translations = {
            "roughness": "a rugosidade de superfície",
            "waviness": "o abaulamento entre nervuras",
            "leading_edge": "os defeitos no bordo de ataque",
            "combined": "a combinação de todos os defeitos",
        }
        parts.append(
            f"Na média dos perfis, {translations.get(worst_family, worst_family)} "
            "foi o defeito de maior impacto — é onde o controle de qualidade da "
            "fabricação rende mais desempenho."
        )

    return " ".join(parts)
