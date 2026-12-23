"""Contexto de execução compartilhado pelos três pipelines.

Concentra configuração, workspace, executor do XFOIL e callbacks de progresso,
de modo que a GUI e a linha de comando usem exatamente o mesmo código de
negócio — a interface apenas fornece os callbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from core.config import AppConfig
from core.logging_setup import get_logger, setup_logging
from iolayer.file_manager import (
    Workspace,
    prepare_workspace,
    quarantine_files,
    split_failure_entries,
)
from xfoil.geometry import Airfoil
from xfoil.runner import XfoilNotFoundError, XfoilRunner

logger = get_logger(__name__)


@dataclass
class ProgressReporter:
    """Encaminha eventos de progresso para a interface.

    Todos os callbacks são opcionais; quando ausentes, os eventos vão apenas
    para o log. Isso mantém os pipelines utilizáveis em modo headless.

    Attributes:
        on_stage: ``(nome_da_etapa)`` — mudança de fase do pipeline.
        on_progress: ``(concluídos, total, item, status)``.
        on_message: ``(texto)`` — mensagem livre para a interface.
        should_cancel: Consultado periodicamente; ``True`` interrompe.
    """

    on_stage: Optional[Callable[[str], None]] = None
    on_progress: Optional[Callable[[int, int, str, str], None]] = None
    on_message: Optional[Callable[[str], None]] = None
    should_cancel: Callable[[], bool] = field(default=lambda: False)

    def stage(self, name: str) -> None:
        """Sinaliza o início de uma etapa."""
        logger.info("== %s ==", name)
        if self.on_stage:
            self.on_stage(name)

    def progress(self, done: int, total: int, item: str = "", status: str = "") -> None:
        """Sinaliza avanço dentro de uma etapa."""
        if self.on_progress:
            self.on_progress(done, total, item, status)

    def message(self, text: str) -> None:
        """Envia uma mensagem à interface."""
        logger.info(text)
        if self.on_message:
            self.on_message(text)

    def cancelled(self) -> bool:
        """``True`` se o usuário pediu cancelamento."""
        return bool(self.should_cancel())


class PipelineCancelled(RuntimeError):
    """Execução interrompida a pedido do usuário."""


def quarantine_run_failures(
    context: "RunContext",
    folder: Path | str,
    entries: Sequence[Tuple[str, str]],
    airfoils: Optional[Mapping[str, "Airfoil"]] = None,
) -> Dict[str, List[Path]]:
    """Isola os arquivos problemáticos da pasta de entrada após uma execução.

    Duas classes de ocorrência são tratadas, em subpastas distintas:

    * **duplicatas** — geometrias repetidas, isoladas em ``_duplicados/``;
    * **falhas** — geometria inválida ou perfil que não convergiu no XFOIL,
      isoladas em ``_com_erro/``.

    A separação importa porque as causas são diferentes: uma duplicata é apenas
    redundante, enquanto uma falha pode ser recuperável ajustando painéis,
    iterações ou faixa de alpha. O usuário decide o que fazer com cada grupo.

    As ocorrências chegam identificadas ora pelo nome do arquivo (falhas de
    leitura), ora pelo nome interno do perfil (falhas do XFOIL). O mapa
    ``airfoils`` é usado para traduzir a segunda forma no arquivo de origem.

    Args:
        context: Contexto da execução (traz a configuração).
        folder: Pasta de entrada usada na execução.
        entries: Lista de ``(item, motivo)``.
        airfoils: Mapa ``nome_do_perfil -> Airfoil`` para resolver a origem.

    Returns:
        Dicionário com as listas ``"duplicados"`` e ``"com_erro"`` dos caminhos
        efetivamente isolados. Vazio quando a quarentena está desativada.
    """
    runtime = context.config.runtime
    if not runtime.quarantine_failed or not entries:
        return {}

    resolved = _resolve_entry_files(entries, airfoils)
    duplicates, failures = split_failure_entries(resolved)

    moved_duplicates = quarantine_files(
        duplicates, folder, runtime.duplicates_dirname
    )
    moved_failures = quarantine_files(
        failures, folder, runtime.quarantine_dirname
    )

    if moved_duplicates or moved_failures:
        context.reporter.message(
            f"Arquivos isolados: {len(moved_failures)} com erro em "
            f"'{runtime.quarantine_dirname}/' e {len(moved_duplicates)} "
            f"duplicado(s) em '{runtime.duplicates_dirname}/'. "
            f"Eles não serão lidos nas próximas execuções."
        )

    return {
        "duplicados": [p for p, _ in moved_duplicates],
        "com_erro": [p for p, _ in moved_failures],
    }


def _resolve_entry_files(
    entries: Sequence[Tuple[str, str]],
    airfoils: Optional[Mapping[str, "Airfoil"]],
) -> List[Tuple[str, str]]:
    """Traduz nomes de perfil em nomes de arquivo, quando possível."""
    if not airfoils:
        return list(entries)

    sources = {
        name: foil.source.name
        for name, foil in airfoils.items()
        if foil.source is not None
    }
    return [(sources.get(item, item), reason) for item, reason in entries]


@dataclass
class RunContext:
    """Recursos compartilhados por uma execução.

    Attributes:
        config: Configuração da aplicação.
        workspace: Estrutura de pastas.
        runner: Executor do XFOIL.
        reporter: Canal de progresso.
    """

    config: AppConfig
    workspace: Workspace
    runner: XfoilRunner
    reporter: ProgressReporter


def build_context(
    config: AppConfig,
    reporter: Optional[ProgressReporter] = None,
    root: Optional[Path | str] = None,
    evaluator: str = "xfoil",
) -> RunContext:
    """Prepara o contexto de execução.

    Args:
        config: Configuração já validada.
        reporter: Canal de progresso; um vazio é criado se omitido.
        root: Raiz do projeto.
        evaluator: ``xfoil`` ou ``neuralfoil``: quem calcula as polares desta
            execução. Com ``neuralfoil`` o XFOIL não precisa estar instalado.

    Returns:
        :class:`RunContext` pronto para uso.

    Raises:
        XfoilNotFoundError: Se o executável do XFOIL não for localizado.
    """
    config.validate()
    workspace = prepare_workspace(config, root)
    setup_logging(workspace.logs, config.runtime.log_level)

    channel = reporter or ProgressReporter()
    # O executor recebe o mesmo canal de cancelamento: assim o pedido chega até
    # o processo do XFOIL em andamento, e não só até o fim da etapa.
    from plots.style import configure_figures

    configure_figures(config.figures)
    if evaluator == "neuralfoil":
        from xfoil.neuralfoil_runner import NeuralFoilRunner

        runner = NeuralFoilRunner(config.xfoil, config.runtime, log_dir=workspace.logs,
                                  cancelled=channel.cancelled, model_size=config.neuralfoil.model_size)
        channel.message(f"Polares 2D pelo NeuralFoil (rede {config.neuralfoil.model_size}).")
    else:
        runner = XfoilRunner(
            config.xfoil,
            config.runtime,
            log_dir=workspace.logs,
            cancelled=channel.cancelled,
        )
    return RunContext(
        config=config,
        workspace=workspace,
        runner=runner,
        reporter=channel,
    )


def solver_name(context: "RunContext") -> str:
    """``NeuralFoil`` ou ``XFOIL``, conforme o executor desta execução."""
    return "NeuralFoil" if type(context.runner).__name__.startswith("NeuralFoil") else "XFOIL"
