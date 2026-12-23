#!/usr/bin/env python3
"""Ponto de entrada do ``aero_profile_tool``.

Sem argumentos, abre a interface gráfica. Com um subcomando, executa o pipeline
correspondente em modo texto — útil para lotes longos, execução em servidor ou
integração com scripts.

Exemplos::

    python main.py                              # interface gráfica
    python main.py check                        # verifica a instalação do XFOIL
    python main.py selection                    # seleção com a configuração padrão
    python main.py selection --mission carga_maxima --reynolds 380000
    python main.py optimize --profiles inputs/profiles_optimization
    python main.py sensitivity --workers 4
    python main.py demo                          # gera perfis NACA de exemplo
    python main.py flow perfil.dat --alpha 6 --lbm   # escoamento 2D
    python main.py flow perfil.dat --lbm-mesh media --lbm-reynolds 1e5 --sweep 0 12 2 --gpus todas
    python main.py crosscheck                    # painéis × XFOIL invíscido
    python main.py openfoam perfil.dat --re 200000 --alpha -2 14 2   # RANS
"""

from __future__ import annotations

import argparse
import sys
import warnings

# O CuPy avisa quando não acha um CUDA Toolkit instalado à parte, mesmo quando
# usa o NVRTC que vem com ele (caso normal com pip install cupy-cuda12x).
# Se a compilação dos núcleos falhar, o LBM avisa com o motivo real.
warnings.filterwarnings("ignore", message="CUDA path could not be detected")
from pathlib import Path
from typing import List, Optional, Sequence

# Garante que os pacotes do projeto sejam importáveis quando o script é chamado
# de qualquer diretório.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config  # noqa: E402
from core.logging_setup import get_logger, setup_logging  # noqa: E402
from core.missions import apply_mission, mission_description, mission_names  # noqa: E402

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Argumentos
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Constrói o analisador de argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        prog="foilguard_studio",
        description=(
            "Análise, seleção, otimização e avaliação de robustez construtiva de "
            "perfis aerodinâmicos, com o XFOIL como avaliador."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help=f"arquivo de configuração (padrão: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--log-level", default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="nível de log",
    )

    subparsers = parser.add_subparsers(dest="command")

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--profiles", type=Path, default=None, help="pasta de perfis")
        sub.add_argument(
            "--only", nargs="+", default=None,
            help="analisar apenas estes perfis (nomes de arquivo, sem extensão)",
        )
        sub.add_argument("--reynolds", type=float, default=None)
        sub.add_argument("--ncrit", type=float, default=None)
        sub.add_argument("--panels", type=int, default=None)
        sub.add_argument("--alpha-min", type=float, default=None)
        sub.add_argument("--alpha-max", type=float, default=None)
        sub.add_argument("--alpha-step", type=float, default=None)
        sub.add_argument("--workers", type=int, default=None, help="0 = automático")
        sub.add_argument("--no-cache", action="store_true", help="ignora o cache")
        sub.add_argument(
            "--no-quarantine", action="store_true",
            help="não move para subpasta os arquivos que falharam ou duplicados",
        )
        sub.add_argument("--no-plots", action="store_true")
        sub.add_argument("--no-report", action="store_true")
        sub.add_argument("--mission", default=None, help="perfil de missão a aplicar")

    selection = subparsers.add_parser("selection", help="seleção de perfis por TOPSIS")
    add_common(selection)
    selection.add_argument(
        "--export", default="csv", choices=["csv", "xlsx", "both"],
        help="formato dos arquivos de coeficientes",
    )
    selection.add_argument(
        "--optimize-weights", action="store_true",
        help="busca automaticamente um conjunto de pesos robusto",
    )

    optimize = subparsers.add_parser("optimize", help="otimização individual de perfis")
    add_common(optimize)
    optimize.add_argument(
        "--algorithm", default=None,
        choices=["differential_evolution", "nsga2", "nelder_mead"],
    )
    optimize.add_argument("--max-iterations", type=int, default=None)
    optimize.add_argument("--max-time", type=float, default=None, help="segundos")

    sensitivity = subparsers.add_parser(
        "sensitivity", help="sensibilidade a imprecisões construtivas"
    )
    add_common(sensitivity)
    sensitivity.add_argument(
        "--worst-case", action="store_true",
        help="agrega o índice pelo pior caso em vez da média",
    )
    sensitivity.add_argument(
        "--realizations", type=int, default=None,
        help="realizações de Monte Carlo por caso de defeito (1 desativa)",
    )
    sensitivity.add_argument(
        "--chord-mm", type=float, default=None,
        help="corda local em mm, para derivar o número de vãos entre nervuras",
    )
    sensitivity.add_argument(
        "--rib-spacing-mm", type=float, default=None,
        help="espaçamento entre nervuras em mm",
    )

    mission_cmd = subparsers.add_parser(
        "mission", help="carga útil máxima na pista disponível"
    )
    add_common(mission_cmd)
    mission_cmd.add_argument("--runway", type=float, default=None, help="pista [m]")
    mission_cmd.add_argument("--altitude", type=float, default=None, help="altitude [m]")
    mission_cmd.add_argument(
        "--empty-mass", type=float, default=None, help="massa vazia [kg]"
    )
    mission_cmd.add_argument(
        "--wing-area", type=float, default=None, help="área alar [m²]"
    )
    mission_cmd.add_argument(
        "--span", type=float, default=None, help="envergadura [m]"
    )
    mission_cmd.add_argument(
        "--static-thrust", type=float, default=None, help="tração estática [N]"
    )
    mission_cmd.add_argument(
        "--thrust-curve", default=None, help="CSV de bancada com colunas V,T"
    )
    mission_cmd.add_argument(
        "--headwind", type=float, default=None, help="vento de proa [m/s]"
    )
    mission_cmd.add_argument(
        "--friction", type=float, default=None, help="atrito de rolamento"
    )
    mission_cmd.add_argument(
        "--min-climb", type=float, default=None,
        help="razão de subida mínima aceitável [m/s]",
    )
    mission_cmd.add_argument(
        "--obstacle", type=float, default=None,
        help="altura a transpor dentro da pista [m]; zero exige só a rotação",
    )
    mission_cmd.add_argument(
        "--max-pitch", type=float, default=None,
        help="atitude máxima na rotação [graus]",
    )

    plane = subparsers.add_parser(
        "aircraft", help="aeronave completa: polar 3D, estol e carga útil"
    )
    add_common(plane)
    plane.add_argument("--plane", default=None, help="YAML da aeronave")
    plane.add_argument(
        "--import-xflr5", default=None,
        help="importa um plano .xml do XFLR5 e grava o YAML correspondente",
    )
    plane.add_argument(
        "--velocity", type=float, default=None,
        help="velocidade de referência para o Reynolds local [m/s]",
    )
    plane.add_argument(
        "--alpha3d-min", type=float, default=None, help="alpha inicial da polar 3D",
    )
    plane.add_argument(
        "--trim-control", default=None,
        help="comando que equilibra a polar; 'auto' escolhe o de maior "
             "momento de arfagem",
    )
    plane.add_argument(
        "--crosswind", type=float, default=None,
        help="vento de través na corrida [m/s]; impõe derrapagem e avalia as "
             "derivas. Zero desliga o caso",
    )
    plane.add_argument(
        "--beta-max", type=float, default=None,
        help="maior derrapagem da varredura látero-direcional [graus]",
    )
    plane.add_argument(
        "--structure", action="store_true",
        help="dimensiona a longarina e estima a massa vazia pela geometria",
    )
    plane.add_argument(
        "--load-factor", type=float, default=None,
        help="fator de carga do caso de projeto estrutural",
    )
    plane.add_argument(
        "--safety-factor", type=float, default=None,
        help="fator de segurança aplicado aos esforços",
    )
    plane.add_argument(
        "--spar", default=None,
        help="famílias de longarina, separadas por vírgula: "
             "tube, elliptic, box, rod",
    )
    plane.add_argument(
        "--spar-material", default=None,
        help="material principal da longarina (ver structure.spar.material)",
    )
    plane.add_argument(
        "--estimated-mass", action="store_true",
        help="usa a massa vazia estimada na carga útil, no lugar da informada",
    )
    plane.add_argument(
        "--alpha3d-max", type=float, default=None, help="alpha final da polar 3D",
    )
    plane.add_argument(
        "--n-reynolds", type=int, default=None,
        help="níveis de Reynolds por perfil",
    )
    plane.add_argument(
        "--obstacle", type=float, default=None,
        help="altura a transpor dentro da pista [m]; zero exige só a rotação",
    )
    plane.add_argument(
        "--max-pitch", type=float, default=None,
        help="atitude máxima na rotação [graus]",
    )
    plane.add_argument(
        "--runway", type=float, default=None, help="pista [m]",
    )
    plane.add_argument(
        "--altitude", type=float, default=None, help="altitude [m]",
    )
    plane.add_argument(
        "--static-thrust", type=float, default=None, help="tração estática [N]",
    )
    plane.add_argument(
        "--min-climb", type=float, default=None,
        help="razão de subida mínima aceitável [m/s]",
    )
    plane.add_argument(
        "--no-payload", action="store_true", help="não calcula a carga útil",
    )
    plane.add_argument(
        "--inviscid", action="store_true",
        help="apenas VLM, sem acoplamento com as polares do XFOIL",
    )
    plane.add_argument(
        "--optimize", action="store_true",
        help="otimiza a configuração (torções, cordas, incidência do profundor)",
    )
    plane.add_argument(
        "--opt-iterations", type=int, default=None,
        help="iterações da otimização de configuração",
    )

    flow = subparsers.add_parser(
        "flow", help="escoamento 2D: Cp por painéis e túnel de vento LBM-LES (CPU)"
    )
    flow.add_argument("profile", type=Path, help="arquivo .dat do perfil")
    flow.add_argument("--alpha", type=float, default=4.0, help="ângulo de ataque [graus]")
    flow.add_argument("--panels", type=int, default=160, help="número de painéis")
    flow.add_argument(
        "--lbm", action="store_true",
        help="roda também o túnel de vento LBM-LES até a média periódica convergir",
    )
    flow.add_argument("--lbm-reynolds", type=float, default=3000.0)
    flow.add_argument("--lbm-nx", type=int, default=320)
    flow.add_argument("--lbm-max-times", type=float, default=25.0,
                      help="limite de travessias da corda")
    flow.add_argument("--no-bouzidi", action="store_true",
                      help="contorno em escadinha (reflexão a meio caminho)")
    flow.add_argument("--lbm-mesh", default="uniforme",
                      choices=["uniforme", "rapida", "media", "fina"],
                      help="malha do LBM: uniforme (--lbm-nx) ou refinada em níveis")
    flow.add_argument("--backend", default="auto", choices=["auto", "numba", "numpy", "cupy"],
                      help="motor do LBM (cupy = GPU NVIDIA)")
    flow.add_argument("--collision", default="bgk", choices=["bgk", "regularized"])
    flow.add_argument("--sgs", default="auto", choices=["auto", "vreman", "smagorinsky", "none"])
    flow.add_argument("--sweep", type=float, nargs=3, metavar=("A0", "A1", "DA"), default=None,
                      help="varredura de α no LBM (um ângulo por dispositivo, fila dinâmica)")
    flow.add_argument("--gpus", default="todas",
                      help="dispositivos da varredura: 'todas', '0,1,2', '0,cpu'…")
    flow.add_argument("--snapshots", action="store_true",
                      help="salva a figura do campo de cada ângulo da varredura")

    ofm = subparsers.add_parser(
        "openfoam", help="polar RANS (k-ω SST γ-Reθ) com o OpenFOAM, no WSL ou nativo"
    )
    ofm.add_argument("profile", type=Path, help="arquivo .dat do perfil")
    ofm.add_argument("--re", type=float, required=True, help="Reynolds")
    ofm.add_argument("--alpha", type=float, nargs=3, default=[-2.0, 14.0, 2.0],
                     metavar=("INICIO", "FIM", "PASSO"))
    ofm.add_argument("--iterations", type=int, default=None)
    ofm.add_argument("--no-auto-stop", action="store_true",
                     help="rodar até o máximo de iterações, sem parar quando a média estabiliza")
    ofm.add_argument("--workers", type=int, default=None, help="ângulos em paralelo")
    ofm.add_argument("--procs", type=int, default=None, help="núcleos por ângulo (MPI)")
    ofm.add_argument("--model", default=None, choices=["kOmegaSSTLM", "kOmegaSST"])
    ofm.add_argument("--tu", type=float, default=None, help="intensidade de turbulência (fração)")
    ofm.add_argument("--fine-mesh", action="store_true", help="malha ~2x mais fina")
    ofm.add_argument("--y-plus", type=float, default=1.0, help="y⁺ alvo da 1ª célula")
    ofm.add_argument("--domain", type=float, default=30.0, help="raio do domínio em cordas")
    ofm.add_argument("--growth", type=float, default=None, help="crescimento das células na normal")
    ofm.add_argument("--cells", type=int, default=None,
                     help="nº de elementos desejado (ajusta superfície e crescimentos)")
    ofm.add_argument("--first-order", action="store_true",
                     help="upwind (1ª ordem) em k, ω, Reθ e γ em vez de 2ª ordem")
    ofm.add_argument("--urans", action="store_true",
                     help="URANS (pimpleFoam) nos ângulos que oscilarem no permanente (demorado)")
    ofm.add_argument("--gci", type=float, nargs="+", default=None, metavar="ALFA",
                     help="estudo de malha (GCI, 3 malhas) nesse(s) ângulo(s) em vez da polar "
                          "(ex.: --gci 4 12: um colado e um perto do estol)")
    ofm.add_argument("--gci-ratio", type=float, default=1.4, help="razão de refinamento do GCI")
    ofm.add_argument("--hysteresis", action="store_true",
                     help="depois da subida, desce de novo pela faixa do estol (ramo de descida)")
    ofm.add_argument("--no-adaptive", action="store_true",
                     help="sem passo adaptativo (não refina perto do estol nem pula depois dele)")
    ofm.add_argument("--report", action="store_true",
                     help="gera o relatório completo da simulação (HTML + PDF) no fim")
    ofm.add_argument("--to-selection", action="store_true",
                     help="copia a polar para a pasta de seleção (entra no TOPSIS)")
    ofm.add_argument("--check", action="store_true", help="só verifica a instalação")

    cross = subparsers.add_parser(
        "crosscheck",
        help="verifica geometrias: método de painéis × XFOIL invíscido, quinas e ruído",
    )
    cross.add_argument("--profiles", type=Path, default=None, help="pasta de perfis")
    cross.add_argument("--no-xfoil", action="store_true",
                       help="só as verificações locais e do método de painéis")
    flow.add_argument("--out", type=Path, default=Path("outputs/plots/flow"))

    subparsers.add_parser("check", help="verifica a instalação do XFOIL")
    subparsers.add_parser("missions", help="lista os perfis de missão disponíveis")
    demo = subparsers.add_parser(
        "demo", help="gera perfis NACA de exemplo nas pastas de entrada"
    )
    demo.add_argument(
        "--count", type=int, default=6, help="quantidade de perfis a gerar"
    )
    gui = subparsers.add_parser("gui", help="abre a interface gráfica (padrão)")
    gui.add_argument(
        "--classica", action="store_true",
        help="abre a interface clássica (Tkinter) em vez da nova (PySide6)",
    )

    return parser


def apply_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    """Aplica as opções de linha de comando sobre a configuração.

    Args:
        config: Configuração carregada.
        args: Argumentos analisados.

    Returns:
        Configuração modificada e validada.
    """
    if getattr(args, "mission", None):
        config = apply_mission(config, args.mission)

    mapping = (
        ("reynolds", config.xfoil, "reynolds"),
        ("ncrit", config.xfoil, "ncrit"),
        ("panels", config.xfoil, "panels"),
        ("alpha_min", config.analysis, "alpha_min"),
        ("alpha_max", config.analysis, "alpha_max"),
        ("alpha_step", config.analysis, "alpha_step"),
        ("workers", config.runtime, "n_workers"),
        ("algorithm", config.optimizer, "algorithm"),
        ("max_iterations", config.optimizer, "max_iterations"),
        ("max_time", config.optimizer, "max_time_seconds"),
        ("runway", config.performance.mission, "runway_length_m"),
        ("altitude", config.performance.mission, "altitude_m"),
        ("headwind", config.performance.mission, "headwind_ms"),
        ("min_climb", config.performance.mission, "min_climb_rate_ms"),
        ("obstacle", config.performance.mission, "obstacle_height_m"),
        ("max_pitch", config.performance.aircraft, "max_pitch_deg"),
        ("empty_mass", config.performance.aircraft, "empty_mass_kg"),
        ("wing_area", config.performance.aircraft, "wing_area_m2"),
        ("span", config.performance.aircraft, "wing_span_m"),
        ("friction", config.performance.aircraft, "rolling_friction"),
        ("static_thrust", config.performance.propulsion, "static_thrust_n"),
        ("thrust_curve", config.performance.propulsion, "thrust_curve_csv"),
        ("velocity", config.performance.analysis3d, "velocity_ms"),
        ("alpha3d_min", config.performance.analysis3d, "alpha_min"),
        ("alpha3d_max", config.performance.analysis3d, "alpha_max"),
        ("n_reynolds", config.performance.analysis3d, "n_reynolds"),
        ("plane", config.performance, "aircraft_file"),
        ("crosswind", config.performance.mission, "crosswind_ms"),
        ("beta_max", config.performance.analysis3d, "beta_max_deg"),
        ("trim_control", config.performance.analysis3d, "trim_control"),
        ("load_factor", config.structure, "load_factor"),
        ("safety_factor", config.structure, "safety_factor"),
        ("spar_material", config.structure.spar, "material"),
    )
    for attribute, target, field in mapping:
        value = getattr(args, attribute, None)
        if value is not None:
            setattr(target, field, value)

    if getattr(args, "structure", False):
        config.structure.enabled = True
    if getattr(args, "estimated_mass", False):
        config.structure.enabled = True
        config.structure.use_estimated_mass = True
    spar_kinds = getattr(args, "spar", None)
    if spar_kinds:
        config.structure.enabled = True
        config.structure.spar.kinds = [
            kind.strip() for kind in spar_kinds.split(",") if kind.strip()
        ]

    if getattr(args, "no_cache", False):
        config.runtime.use_cache = False
    if getattr(args, "inviscid", False):
        config.performance.analysis3d.viscous = False
    if getattr(args, "no_quarantine", False):
        config.runtime.quarantine_failed = False
    if getattr(args, "optimize_weights", False):
        config.topsis.weight_sensitivity.optimize_weights = True
    if getattr(args, "worst_case", False):
        config.construction.aggregate_worst_case = True
    if getattr(args, "realizations", None) is not None:
        config.construction.monte_carlo.n_realizations = max(1, args.realizations)
        config.construction.monte_carlo.enabled = args.realizations > 1
    if getattr(args, "chord_mm", None) is not None:
        config.construction.waviness.chord_mm = args.chord_mm
    if getattr(args, "rib_spacing_mm", None) is not None:
        config.construction.waviness.rib_spacing_mm = args.rib_spacing_mm
    if getattr(args, "log_level", None):
        config.runtime.log_level = args.log_level

    config.validate()
    return config


# --------------------------------------------------------------------------- #
# Comandos
# --------------------------------------------------------------------------- #


def command_check(args: argparse.Namespace) -> int:
    """Verifica a instalação do XFOIL."""
    from xfoil.runner import check_xfoil

    config = load_config(args.config)
    ok, message = check_xfoil(config.xfoil.executable)
    print(("OK   " if ok else "ERRO ") + message)
    if not ok:
        print(
            "\nComo resolver:\n"
            "  1. Baixe o XFOIL em https://web.mit.edu/drela/Public/web/xfoil/\n"
            "  2. Coloque o executável no PATH, ou\n"
            "  3. Defina 'xfoil.executable' em config/default_config.yaml, ou\n"
            "  4. Defina a variável de ambiente XFOIL_PATH."
        )
    return 0 if ok else 1


def command_missions(args: argparse.Namespace) -> int:
    """Lista os perfis de missão disponíveis."""
    names = mission_names()
    if not names:
        print("Nenhuma missão encontrada em config/missions.yaml.")
        return 1
    print("Missões disponíveis:\n")
    for name in names:
        print(f"  {name}")
        description = mission_description(name)
        if description:
            for line in _wrap(description, 74):
                print(f"      {line}")
        print()
    return 0


def command_demo(args: argparse.Namespace) -> int:
    """Gera perfis NACA de exemplo nas três pastas de entrada."""
    from iolayer.file_manager import prepare_workspace
    from xfoil.geometry import Airfoil

    config = load_config(args.config)
    workspace = prepare_workspace(config)

    catalog = [
        "2412", "4412", "6412", "2415", "4415", "6409",
        "1410", "3412", "5412", "4418",
    ][: max(1, args.count)]

    targets = [
        workspace.selection_inputs(),
        workspace.optimization_inputs(),
        workspace.sensitivity_inputs(),
    ]
    for digits in catalog:
        airfoil = Airfoil.naca4(digits)
        for folder in targets:
            airfoil.to_dat(folder / f"naca{digits}.dat")

    # O perfil simétrico da empenagem não entra no catálogo de candidatos —
    # ele não disputa a asa —, mas é necessário para a aeronave de exemplo.
    tail = Airfoil.naca4("0009")
    tail.to_dat(workspace.selection_inputs() / "naca0009.dat")

    plane_file = Path(config.performance.aircraft_file)
    if not plane_file.is_absolute():
        plane_file = workspace.root / plane_file
    if not plane_file.is_file():
        from aircraft.geometry import example_aircraft

        example_aircraft(airfoil="NACA4412", tip_airfoil="NACA2412").save(plane_file)
        print(f"Aeronave de exemplo gravada em {plane_file}.")

    print(f"{len(catalog)} perfil(is) NACA gerado(s) em:")
    for folder in targets:
        print(f"  {folder}")
    print("\nExecute agora:  python main.py selection")
    return 0


def command_selection(args: argparse.Namespace) -> int:
    """Executa o pipeline de seleção."""
    from pipelines.context import build_context
    from pipelines.selection import run_selection

    config = apply_overrides(load_config(args.config), args)
    context = build_context(config, _console_reporter(), evaluator=config.topsis.evaluator)

    result = run_selection(
        context,
        input_folder=args.profiles,
        profile_filter=args.only,
        export_format=args.export,
        generate_plots=not args.no_plots,
        generate_report=not args.no_report,
    )

    print("\n" + "=" * 68)
    print("RANKING")
    print("=" * 68)
    for row in (result.topsis.ranking() if result.topsis else [])[:15]:
        flag = "" if row["feasible"] else "  (inviável)"
        print(f"{row['rank']:>3}  {str(row['profile']):<28} {row['topsis_score']:.4f}{flag}")

    if result.weight_sensitivity:
        print("\n" + result.weight_sensitivity.summary_text(top=3))

    if result.topsis is not None:
        from topsis.topsis import dominance_warnings

        for item in dominance_warnings(result.topsis):
            print(
                f"\nATENÇÃO — {item['perfil']} ({item['posicao']}º) deve "
                f"{item['fracao']:.0%} da vantagem a um único critério "
                f"({item['criterio_dominante']}, peso {item['peso_do_criterio']:.2f})."
            )

    if getattr(result, "suspicious", None):
        print("\nATENÇÃO — polares com pontos descartados por arrasto impossível:")
        for name, note in result.suspicious[:10]:
            print(f"  {name}: {note}")
        if len(result.suspicious) > 10:
            print(f"  … e mais {len(result.suspicious) - 10}")

    _print_outputs(result.outputs)
    return 0


def command_optimize(args: argparse.Namespace) -> int:
    """Executa o pipeline de otimização."""
    from pipelines.context import build_context
    from pipelines.optimization import run_optimization

    config = apply_overrides(load_config(args.config), args)
    context = build_context(config, _console_reporter(), evaluator=config.optimizer.evaluator)

    result = run_optimization(
        context,
        input_folder=args.profiles,
        profile_filter=args.only,
        generate_plots=not args.no_plots,
        generate_report=not args.no_report,
    )

    print("\n" + "=" * 78)
    print("GANHOS DA OTIMIZAÇÃO")
    print("=" * 78)
    header = f"{'Perfil':<24}{'ΔCLmax%':>10}{'ΔCLref%':>10}{'ΔCDref%':>10}{'ΔCL/CD%':>10}"
    print(header)
    for item in result.results:
        print(
            f"{item.profile[:23]:<24}"
            f"{_num(item.gains.get('CLmax')):>10}"
            f"{_num(item.gains.get('CLref')):>10}"
            f"{_num(item.gains.get('CDref')):>10}"
            f"{_num(item.gains.get('CL_CDref')):>10}"
        )

    _print_outputs(result.outputs)
    return 0


def command_sensitivity(args: argparse.Namespace) -> int:
    """Executa o pipeline de sensibilidade construtiva."""
    from pipelines.context import build_context
    from pipelines.sensitivity import run_sensitivity

    config = apply_overrides(load_config(args.config), args)
    context = build_context(config, _console_reporter())

    result = run_sensitivity(
        context,
        input_folder=args.profiles,
        profile_filter=args.only,
        generate_plots=not args.no_plots,
        generate_report=not args.no_report,
    )

    print("\n" + "=" * 68)
    print("RANKING DE ROBUSTEZ CONSTRUTIVA (menor índice = mais robusto)")
    print("=" * 68)
    for row in result.robust_ranking:
        index = row.get("sensitivity_index")
        print(f"{row.get('rank'):>3}  {str(row.get('profile')):<28} {_num(index, 4):>10}")

    _print_outputs(result.outputs)
    return 0


def command_mission(args: argparse.Namespace) -> int:
    """Executa o pipeline de desempenho de missão."""
    from pipelines.context import build_context
    from pipelines.mission import run_mission

    config = apply_overrides(load_config(args.config), args)
    context = build_context(config, _console_reporter())

    result = run_mission(
        context,
        input_folder=args.profiles,
        profile_filter=args.only,
        generate_plots=not args.no_plots,
        generate_report=not args.no_report,
        export_format=getattr(args, "format", "csv"),
    )

    print("\n" + "=" * 74)
    print("CARGA ÚTIL MÁXIMA NA PISTA DISPONÍVEL")
    print("=" * 74)
    print(f"{'#':>3}  {'perfil':<28} {'carga':>9} {'dist.':>9} {'limitado por':>16}")
    for position, item in enumerate(result.results, start=1):
        distance = item.takeoff.distance_m if item.takeoff else float("nan")
        print(
            f"{position:>3}  {item.profile[:28]:<28} "
            f"{item.payload_kg:>7.2f} kg {distance:>7.1f} m {item.limiting:>16}"
        )

    _print_outputs(result.outputs)
    return 0


def command_aircraft(args: argparse.Namespace) -> int:
    """Executa a análise da aeronave completa."""
    from aircraft.geometry import Aircraft
    from pipelines.aircraft import run_aircraft
    from pipelines.context import build_context

    config = apply_overrides(load_config(args.config), args)
    context = build_context(config, _console_reporter())

    plane = None
    if args.import_xflr5:
        from aircraft.xflr5 import import_plane

        plane, warnings = import_plane(args.import_xflr5)
        destination = Path(args.plane or config.performance.aircraft_file)
        if not destination.is_absolute():
            destination = context.workspace.root / destination
        plane.save(destination)
        print(f"Plano do XFLR5 importado e gravado em {destination}.")
        for warning in warnings:
            print(f"  aviso: {warning}")

    result = run_aircraft(
        context,
        aircraft=plane,
        aircraft_file=args.plane,
        profiles_folder=args.profiles,
        compute_payload=not args.no_payload,
        generate_plots=not args.no_plots,
        generate_report=not args.no_report,
    )

    if args.optimize:
        from pipelines.aircraft_optimization import run_configuration_optimization

        result = run_configuration_optimization(
            context, result, max_iterations=args.opt_iterations,
            generate_plots=not args.no_plots,
            generate_report=not args.no_report,
        )

    polar = result.polar
    print("\n" + "=" * 74)
    print(f"AERONAVE: {result.aircraft.name}")
    print("=" * 74)
    for key, value in result.aircraft.describe().items():
        print(f"  {key:<32} {value}")
    print("-" * 74)
    for key, value in polar.summary().items():
        print(f"  {key:<32} {value}")
    if result.payload is not None:
        print("-" * 74)
        print(f"  {'Carga útil máxima [kg]':<32} {result.payload.payload_kg:.3f}")
        print(f"  {'Critério limitante':<32} {result.payload.limiting}")
    if result.lateral is not None:
        print("-" * 74)
        for key, value in result.lateral.summary().items():
            print(f"  {key:<32} {value}")
    if result.controls is not None:
        print("-" * 74)
        for key, value in result.controls.summary().items():
            print(f"  {key:<32} {value}")
    if result.crosswind is not None:
        print("-" * 74)
        for key, value in result.crosswind.summary().items():
            print(f"  {key:<32} {value}")
    if result.structure is not None:
        print("-" * 74)
        for key, value in result.structure.spar.summary().items():
            print(f"  {key:<32} {value}")
        print(f"  {'Massa vazia estimada [kg]':<32} "
              f"{result.structure.empty_mass_kg:.3f}")
    for warning in polar.warnings:
        print(f"  atenção: {warning}")
    if result.lateral is not None:
        for warning in result.lateral.warnings():
            print(f"  atenção: {warning}")
    if result.controls is not None:
        for warning in result.controls.warnings:
            print(f"  atenção: {warning}")
    if result.crosswind is not None:
        for warning in result.crosswind.warnings():
            print(f"  atenção: {warning}")
    if result.structure is not None:
        for warning in result.structure.warnings:
            print(f"  atenção: {warning}")

    _print_outputs(result.outputs)
    return 0


def command_gui(args: argparse.Namespace) -> int:
    """Abre a interface gráfica: a nova (PySide6) por padrão, a clássica (Tkinter)
    com ``gui --classica`` ou quando o PySide6 não está instalado."""
    if not getattr(args, "classica", False):
        try:
            import PySide6  # noqa: F401

            from gui_qt.app import main as qt_main
        except ImportError as exc:
            print(
                f"Interface nova indisponível ({exc}); abrindo a clássica.\n"
                "Para a nova: pip install PySide6"
            )
        else:
            return int(qt_main(sys.argv[:1], args.config) or 0)
    try:
        from gui.main_window import launch
    except ImportError as exc:
        print(
            f"Não foi possível iniciar a interface gráfica: {exc}\n\n"
            "O Tkinter pode não estar instalado. Em Linux:\n"
            "    sudo apt install python3-tk\n\n"
            "Alternativamente, use a linha de comando: python main.py selection"
        )
        return 1
    launch(args.config)
    return 0


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #


def _console_reporter():
    """Reporter de progresso para o terminal."""
    from pipelines.context import ProgressReporter

    state = {"last": -1}

    def on_progress(done: int, total: int, item: str, status: str) -> None:
        if total <= 0:
            return
        percent = int(100 * done / total)
        if percent == state["last"] and done < total:
            return
        state["last"] = percent
        bar = "█" * (percent // 3) + "·" * (33 - percent // 3)
        sys.stdout.write(f"\r  [{bar}] {percent:3d}%  {item[:34]:<34}")
        sys.stdout.flush()
        if done >= total:
            sys.stdout.write("\n")

    def on_stage(name: str) -> None:
        state["last"] = -1
        print(f"\n▶ {name}")

    return ProgressReporter(on_stage=on_stage, on_progress=on_progress)


def _print_outputs(outputs) -> None:
    """Lista os arquivos gerados."""
    print("\n" + "=" * 68)
    print("ARQUIVOS GERADOS")
    print("=" * 68)
    for category, files in (outputs or {}).items():
        if not files:
            continue
        print(f"  {category}: {len(files)} arquivo(s)")
        for path in list(files)[:3]:
            print(f"      {path}")
        if len(files) > 3:
            print(f"      … e mais {len(files) - 3}")


def _num(value, decimals: int = 2) -> str:
    """Formata um número para a saída de terminal."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/d"
    return "n/d" if number != number else f"{number:+.{decimals}f}"


def _wrap(text: str, width: int) -> List[str]:
    """Quebra um texto em linhas de largura máxima."""
    import textwrap

    return textwrap.wrap(" ".join(text.split()), width=width)


def command_flow(args: argparse.Namespace) -> int:
    """Gera as figuras de escoamento 2D de um perfil."""
    import time

    from flow.lbm import REFINEMENT_PRESETS, LBMSolver, LBMWindTunnel
    from flow.panel import HessSmith, resample_for_panels
    from plots.flow_plots import plot_lbm_snapshot, plot_panel_solution
    from xfoil.geometry import Airfoil

    foil = Airfoil.from_file(args.profile)
    foil.validate(repair=True)
    x, y = resample_for_panels(foil.x, foil.y, max(args.panels, 40))
    solver = HessSmith(x, y)
    sol = solver.solve(args.alpha)
    out = Path(args.out)
    path = plot_panel_solution(solver, sol, foil.name, out / f"{foil.name}_paineis_a{args.alpha:g}.png")
    print(f"Painéis: CL = {sol.cl:.4f} (Kutta-Joukowski {sol.cl_kj:.4f}), "
          f"CM¼ = {sol.cm_c4:.4f}\n  -> {path}")
    if args.sweep:
        return _flow_sweep(args, foil, out)
    if args.lbm:
        xr, yr = resample_for_panels(foil.x, foil.y, 200)
        common = dict(alpha_deg=args.alpha, reynolds=args.lbm_reynolds, backend=args.backend,
                      collision=args.collision, sgs=args.sgs, interpolated=not args.no_bouzidi)
        if args.lbm_mesh == "uniforme":
            tunnel = LBMWindTunnel(xr, yr, nx=args.lbm_nx, ny=args.lbm_nx // 2, **common)
        else:
            chord, levels = REFINEMENT_PRESETS[args.lbm_mesh]
            tunnel = LBMSolver(xr, yr, chord_cells=chord, n_levels=levels, **common)
        print(f"LBM-LES: {tunnel.describe()}; LES {tunnel.sgs}, colisão {tunnel.collision}; "
              f"Re efetivo {tunnel.effective_reynolds:,.0f} (camada limite resolvida até "
              f"Re ≈ {tunnel.resolvable_reynolds:,.0f}); até {args.lbm_max_times:g} "
              "travessias da corda…")
        t0 = time.time()

        def show(done: float, total: float) -> None:
            el = time.time() - t0
            eta = el / max(done, 1e-9) * (total - done)
            print(f"  {done:5.2f}/{total:g} travessias  {el / 60:5.1f} min  (máx. restante "
                  f"{eta / 60:5.1f} min)", end="\r")

        stats = tunnel.run_until_converged(args.lbm_max_times, progress=show)
        print()
        lbm_path = plot_lbm_snapshot(tunnel, foil.name,
                                     out / f"{foil.name}_lbm_a{args.alpha:g}.png", stats)
        regime = (f"periódico, St = {stats['strouhal']:.2f}" if stats["periodic"]
                  else "estacionário")
        print(f"LBM: CL ≈ {stats['cl']:.3f}, CD ≈ {stats['cd']:.3f} ({regime}; "
              f"{'convergiu' if stats['converged'] else 'NÃO convergiu'} em "
              f"{stats['flow_times']:.1f} travessias; qualitativos)\n  -> {lbm_path}")
    return 0


def _flow_sweep(args: argparse.Namespace, foil, out: Path) -> int:
    """Polar LBM distribuída entre GPUs (``flow --sweep``)."""
    from flow.lbm_sweep import alpha_range, device_label, parse_devices, run_sweep, save_sweep
    from flow.panel import resample_for_panels
    from plots.flow_plots import plot_lbm_polar

    alphas = alpha_range(*args.sweep)
    if args.lbm_mesh == "uniforme":
        print("AVISO: a malha uniforme tem ~1,4 corda de altura; o bloqueio infla CL e CD. "
              "Para a polar, use --lbm-mesh rapida/media/fina.")
    devs = parse_devices(args.gpus)
    xr, yr = resample_for_panels(foil.x, foil.y, 200)
    spec = {"mesh": args.lbm_mesh, "nx": args.lbm_nx, "collision": args.collision,
            "sgs": args.sgs, "interpolated": not args.no_bouzidi}
    print(f"Varredura LBM: {len(alphas)} ângulo(s), Re = {args.lbm_reynolds:,.0f}, malha "
          f"{args.lbm_mesh}, até {args.lbm_max_times:g} travessias por ângulo; dispositivos: "
          + ", ".join(device_label(d) for d in devs[:len(alphas)]))

    def show(event: str, dev: str, alpha, data) -> None:
        if event == "start":
            print(f"  [{dev}] α = {alpha:+.1f}° iniciado")
        elif event == "progress":
            done, total, cl, cd = data
            print(f"  [{dev}] α = {alpha:+.1f}°  {done:5.2f}/{total:g}  CL {cl:.3f}  CD {cd:.4f}")
        elif event in ("done", "diverged", "error"):
            p = data
            print(f"  [{dev}] α = {alpha:+.1f}° {p.status}: CL {p.cl:.3f}, CD {p.cd:.4f} "
                  f"({p.flow_times:.1f} travessias, {p.seconds / 60:.1f} min) {p.message if event != 'done' else ''}")
        elif event == "fatal":
            print(f"  [{dev}] não iniciou: {data}")

    snaps = out / "lbm_sweep" if args.snapshots else None
    points = run_sweep(xr, yr, alphas, args.lbm_reynolds, spec, devs, args.lbm_max_times,
                       name=foil.name, snapshot_dir=snaps, progress=show)
    path = save_sweep(points, foil.name, args.lbm_reynolds, out)
    fig = plot_lbm_polar(points, foil.name, args.lbm_reynolds, out / f"{path.stem}.png")
    print(f"Polar: {path}\nGráfico: {fig}")
    return 0


def command_openfoam(args: argparse.Namespace) -> int:
    """Polar RANS com o OpenFOAM."""
    import numpy as np

    from flow.openfoam import URANS_PRESETS, CaseSettings, MeshSettings, check_openfoam, run_polar, save_polar
    from plots.flow_plots import plot_rans_polar
    from xfoil.geometry import Airfoil

    config = load_config(args.config)
    fl = config.flow
    ok, msg = check_openfoam(fl.openfoam_launcher, fl.openfoam_bashrc)
    print(("OK: " if ok else "ERRO: ") + msg)
    if args.check or not ok:
        return 0 if ok else 2
    foil = Airfoil.from_file(args.profile)
    foil.validate(repair=True)
    a0, a1, da = args.alpha
    alphas = list(np.round(np.arange(a0, a1 + 0.5 * da, da), 4))
    cs = CaseSettings(
        reynolds=args.re, model=args.model or fl.openfoam_model,
        turbulence_intensity=args.tu if args.tu is not None else fl.openfoam_turbulence,
        iterations=args.iterations or fl.openfoam_iterations,
        auto_stop=fl.openfoam_auto_stop and not args.no_auto_stop,
        turbulence_schemes="first" if args.first_order else "second",
        urans_mode="oscilantes" if args.urans else getattr(fl, "openfoam_urans_mode", "off"),
        urans_alphas=tuple(getattr(fl, "openfoam_urans_alphas", []) or ()),
        urans_time_scheme=getattr(fl, "openfoam_urans_scheme", "backward"),
        urans_auto_stop=bool(getattr(fl, "openfoam_urans_auto_stop", True)),
        urans_dt=float(getattr(fl, "openfoam_urans_dt", 0.005)),
        urans_flow_throughs=float(getattr(fl, "openfoam_urans_time", 15.0)),
        **URANS_PRESETS.get(getattr(fl, "openfoam_urans_preset", "preciso"), {}),
        procs=args.procs or getattr(fl, "openfoam_procs", 1),
        algorithm=fl.openfoam_algorithm, relax_u=fl.openfoam_relax_u, relax_p=fl.openfoam_relax_p,
        relax_turbulence=fl.openfoam_relax_turbulence, relax_transition=fl.openfoam_relax_transition,
        continuation=bool(fl.openfoam_continuation), start_alpha=float(fl.openfoam_start_alpha),
        ramp_iterations=int(fl.openfoam_ramp_iterations), ramp_relax=tuple(fl.openfoam_ramp_relax),
        oscillation_abort=bool(fl.openfoam_oscillation_abort),
        adaptive=bool(fl.openfoam_adaptive) and not args.no_adaptive,
        hysteresis=bool(fl.openfoam_hysteresis) or args.hysteresis,
    )
    ms = MeshSettings(y_plus=args.y_plus, radius=args.domain)
    if args.fine_mesh:
        ms = MeshSettings(y_plus=args.y_plus, radius=args.domain, n_surface=230, growth_rate=1.05,
                          wake_growth=1.05)
    if args.growth:
        ms.growth_rate = args.growth
    if args.cells:
        from flow.openfoam import settings_for_cells

        ms = settings_for_cells(ms, args.cells, cs.reynolds)
    if args.gci is not None:
        from flow.cfd_gci import gci_summary_lines, run_gci_study

        study = run_gci_study(foil.x, foil.y, foil.name, args.gci, Path(fl.openfoam_workdir), cs, ms,
                              ratio=args.gci_ratio, workers=args.workers or 3,
                              launcher=fl.openfoam_launcher, bashrc=fl.openfoam_bashrc, message=print,
                              export_dir=Path(config.runtime.outputs_dir) / "openfoam")
        print("\n".join(gci_summary_lines(study)))
        print(f"Estudo: {study['path']}")
        return 0
    workdir = Path(fl.openfoam_workdir)
    print(f"{foil.name}: {len(alphas)} ângulo(s), Re = {args.re:,.0f}, {cs.model}, "
          f"{args.workers or fl.openfoam_workers} em paralelo. Casos em {workdir}.")
    points = run_polar(foil.x, foil.y, foil.name, alphas, workdir, cs, ms,
                       workers=args.workers or fl.openfoam_workers,
                       launcher=fl.openfoam_launcher, bashrc=fl.openfoam_bashrc, message=print,
                       export_dir=Path(config.runtime.outputs_dir) / "openfoam")
    out = save_polar(points, foil.name, args.re, Path(config.runtime.outputs_dir) / "coefficients",
                     model=cs.model)
    if out is None:
        print("Nenhum ângulo deu resultado: polar não gravada. Veja os log.simpleFoam acima.")
        return 1
    fig = plot_rans_polar(points, foil.name, args.re,
                          Path(config.runtime.outputs_dir) / "plots" / "openfoam" / f"{out.stem}.png")
    print(f"Polar: {out}\nGráfico: {fig}")
    if args.report:
        from flow.cfd_report import build_cfd_report

        saved = [p for p in points if p.case_dir]
        if saved:
            rep_out = build_cfd_report(Path(saved[0].case_dir).parent, airfoil=foil,
                                       xfoil_config=config.xfoil, runtime=config.runtime, message=print)
            print(f"Relatório: {rep_out['html']}")
    if args.to_selection:
        target = Path(config.runtime.inputs_dir) / "profiles_selection" / out.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Copiada para {target} (entra na próxima seleção).")
    return 0


def command_crosscheck(args: argparse.Namespace) -> int:
    """Verificação cruzada das geometrias de uma pasta."""
    from flow.crosscheck import crosscheck_folder
    from iolayer.csv_export import save_table
    from xfoil.geometry import load_airfoil_folder
    from xfoil.runner import find_xfoil

    config = apply_overrides(load_config(args.config), args)
    folder = Path(args.profiles) if args.profiles else Path(config.runtime.inputs_dir) / "profiles_selection"
    airfoils, failures = load_airfoil_folder(folder, deduplicate=False)
    executable = None if args.no_xfoil else find_xfoil(config.xfoil.executable)
    print(f"Verificando {len(airfoils)} perfil(is) de {folder}"
          f"{'' if executable else ' (sem XFOIL)'}…")
    results = crosscheck_folder(
        airfoils, executable,
        progress=lambda k, n, name: print(f"  [{k}/{n}] {name}", end="\r"),
    )
    print()
    bad = [r for r in results if not r.ok]
    for r in bad:
        print(f"  VERIFICAR {r.name}: {'; '.join(r.issues)}")
    for name, reason in failures:
        print(f"  ILEGÍVEL  {name}: {reason}")
    path = save_table([r.row() for r in results], Path(config.runtime.outputs_dir) / "rankings",
                      "verificacao_geometrias", formats=("csv",))
    print(f"{len(results) - len(bad)} OK, {len(bad)} a verificar. Tabela: {path[0] if path else '-'}")
    return 0 if not bad else 1


COMMANDS = {
    "selection": command_selection,
    "optimize": command_optimize,
    "sensitivity": command_sensitivity,
    "mission": command_mission,
    "aircraft": command_aircraft,
    "flow": command_flow,
    "crosscheck": command_crosscheck,
    "openfoam": command_openfoam,
    "check": command_check,
    "missions": command_missions,
    "demo": command_demo,
    "gui": command_gui,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada.

    Args:
        argv: Argumentos; usa ``sys.argv`` se omitido.

    Returns:
        Código de saída do processo.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    command = args.command or "gui"
    if command != "gui":
        setup_logging(
            Path("outputs/logs"), args.log_level or "INFO", console=True
        )

    handler = COMMANDS.get(command)
    if handler is None:  # pragma: no cover - argparse já valida
        parser.print_help()
        return 2

    try:
        return handler(args)
    except ConfigError as exc:
        print(f"\nErro de configuração: {exc}")
        return 2
    except FileNotFoundError as exc:
        print(f"\nArquivo não encontrado: {exc}")
        return 2
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.")
        return 130
    except Exception as exc:  # noqa: BLE001
        logger.exception("Falha na execução do comando '%s'.", command)
        print(f"\nFalha: {exc}\nConsulte outputs/logs para o detalhamento.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
