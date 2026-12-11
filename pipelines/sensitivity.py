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
)
from xfoil.geometry import load_airfoil_folder

logger = get_logger(__name__)

#: Métricas exibidas nas tabelas de degradação.
REPORT_METRICS = (
    "CLmax", "CLref", "CDref", "CDmax", "CMref", "CMmin", "alpha_stall", "CL_CDref",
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
        config, context.runner, progress=reporter.progress
    )

    for position, airfoil in enumerate(airfoils, start=1):
        if reporter.cancelled():
            raise PipelineCancelled("análise cancelada pelo usuário")
        reporter.stage(
            f"Analisando {airfoil.name} ({position}/{len(airfoils)})"
        )
        result = simulator.analyze_profile(airfoil)
        outcome.results.append(result)
        for case in result.failed_cases:
            outcome.failures.append((f"{airfoil.name}/{case}", "não convergiu"))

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
        report.table([{"item": n, "motivo": r} for n, r in outcome.failures])
        report.note(
            "Casos que não convergem são frequentemente informativos: um defeito "
            "que impede a convergência do XFOIL costuma indicar separação massiva, "
            "isto é, um perfil muito sensível àquele tipo de imperfeição. "
            "Eles são excluídos do índice para não introduzir viés numérico, mas "
            "devem ser considerados na leitura do resultado."
        )

    report.heading("7. Conclusões")
    report.paragraph(_sensitivity_conclusions(outcome))

    return report.save(root / "reports" / "relatorio_sensibilidade.html")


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
