"""Gestão da estrutura de pastas e cópia de geometrias.

Nota de arquitetura
-------------------

O pacote foi nomeado ``iolayer`` — e não ``io``, como sugerido no enunciado —
porque ``io`` é um módulo da biblioteca padrão do Python. Um pacote local com
esse nome sombreia a stdlib e quebra importações internas de bibliotecas de
terceiros (``pandas``, ``matplotlib``) de forma difícil de diagnosticar.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from core.config import AppConfig
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)

#: Subpastas criadas dentro de ``outputs/``.
OUTPUT_SUBDIRS = (
    "coefficients",
    "winners",
    "optimized_profiles",
    "rankings",
    "plots",
    "logs",
    "cache",
    "reports",
    "sensitivity",
    "sensitivity/profiles",
    "sensitivity/coefficients",
    "sensitivity/rankings",
    "sensitivity/plots",
    "sensitivity/reports",
    "sensitivity/logs",
    "mission",
    "mission/coefficients",
    "mission/rankings",
    "mission/plots",
    "mission/reports",
    "aircraft",
    "aircraft/tables",
    "aircraft/plots",
    "aircraft/reports",
)

#: Subpastas criadas dentro de ``inputs/``.
INPUT_SUBDIRS = (
    "profiles_selection",
    "profiles_optimization",
    "profiles_sensitivity",
    "profiles_mission",
    "profiles_aircraft",
)


@dataclass
class Workspace:
    """Diretórios de trabalho da aplicação.

    Attributes:
        root: Raiz do projeto.
        inputs: Pasta de entradas.
        outputs: Pasta de saídas.
    """

    root: Path
    inputs: Path
    outputs: Path

    # -- atalhos ------------------------------------------------------------ #
    @property
    def coefficients(self) -> Path:
        """``outputs/coefficients``."""
        return self.outputs / "coefficients"

    @property
    def winners(self) -> Path:
        """``outputs/winners``."""
        return self.outputs / "winners"

    @property
    def optimized(self) -> Path:
        """``outputs/optimized_profiles``."""
        return self.outputs / "optimized_profiles"

    @property
    def rankings(self) -> Path:
        """``outputs/rankings``."""
        return self.outputs / "rankings"

    @property
    def plots(self) -> Path:
        """``outputs/plots``."""
        return self.outputs / "plots"

    @property
    def logs(self) -> Path:
        """``outputs/logs``."""
        return self.outputs / "logs"

    @property
    def reports(self) -> Path:
        """``outputs/reports``."""
        return self.outputs / "reports"

    @property
    def sensitivity(self) -> Path:
        """``outputs/sensitivity``."""
        return self.outputs / "sensitivity"

    @property
    def aircraft(self) -> Path:
        """``outputs/aircraft``."""
        return self.outputs / "aircraft"

    @property
    def mission(self) -> Path:
        """``outputs/mission``."""
        return self.outputs / "mission"

    def selection_inputs(self) -> Path:
        """``inputs/profiles_selection``."""
        return self.inputs / "profiles_selection"

    def optimization_inputs(self) -> Path:
        """``inputs/profiles_optimization``."""
        return self.inputs / "profiles_optimization"

    def sensitivity_inputs(self) -> Path:
        """``inputs/profiles_sensitivity``."""
        return self.inputs / "profiles_sensitivity"

    def mission_inputs(self) -> Path:
        """``inputs/profiles_mission``, com recuo para a pasta de seleção.

        O módulo de missão costuma avaliar exatamente os perfis candidatos da
        seleção. Exigir uma cópia numa pasta própria seria burocracia; se a
        pasta dedicada não existir ou estiver vazia, usa-se a da seleção.
        """
        dedicated = self.inputs / "profiles_mission"
        return self._folder_or_selection(dedicated)

    def aircraft_inputs(self) -> Path:
        """``inputs/profiles_aircraft``, com recuo para a pasta de seleção.

        Os perfis das seções da aeronave costumam ser os mesmos candidatos já
        avaliados na seleção; exigir uma cópia à parte seria burocracia.
        """
        return self._folder_or_selection(self.inputs / "profiles_aircraft")

    def _folder_or_selection(self, dedicated: Path) -> Path:
        """A pasta dedicada, se tiver geometrias; senão, a da seleção."""
        if dedicated.is_dir() and any(dedicated.glob("*.dat")):
            return dedicated
        if dedicated.is_dir() and any(dedicated.glob("*.txt")):
            return dedicated
        return self.selection_inputs()


def prepare_workspace(config: AppConfig, root: Optional[Path | str] = None) -> Workspace:
    """Cria (se necessário) toda a árvore de pastas do projeto.

    Args:
        config: Configuração, de onde vêm os caminhos relativos.
        root: Raiz do projeto; padrão é o diretório do pacote.

    Returns:
        :class:`Workspace` com os caminhos resolvidos.
    """
    base = Path(root) if root else Path(__file__).resolve().parent.parent
    inputs = _resolve(base, config.runtime.inputs_dir)
    outputs = _resolve(base, config.runtime.outputs_dir)

    for sub in INPUT_SUBDIRS:
        (inputs / sub).mkdir(parents=True, exist_ok=True)
    for sub in OUTPUT_SUBDIRS:
        (outputs / sub).mkdir(parents=True, exist_ok=True)

    # O cache pode estar fora de ``outputs`` se o usuário reconfigurar.
    _resolve(base, config.runtime.cache_dir).mkdir(parents=True, exist_ok=True)

    return Workspace(root=base, inputs=inputs, outputs=outputs)


def _resolve(base: Path, path: str) -> Path:
    """Resolve um caminho relativo à raiz do projeto."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base / candidate


def safe_filename(name: str, max_length: int = 120) -> str:
    """Converte um nome arbitrário em nome de arquivo seguro.

    Args:
        name: Nome de origem.
        max_length: Comprimento máximo.

    Returns:
        Nome sanitizado, sempre não vazio.
    """
    cleaned = "".join(c if c.isalnum() or c in "-_." else "_" for c in name.strip())
    cleaned = cleaned.strip("._") or "perfil"
    return cleaned[:max_length]


def copy_winners(
    airfoils: Dict[str, Airfoil],
    winners: Sequence[str],
    destination: Path | str,
    clear: bool = True,
) -> List[Path]:
    """Copia as geometrias dos perfis vencedores para a pasta de destino.

    Copia o **arquivo original** quando ele existe (preservando comentários e
    formatação do autor do perfil); se a geometria só existir em memória, grava
    um ``.dat`` normalizado.

    Args:
        airfoils: Dicionário ``nome -> Airfoil``.
        winners: Nomes dos vencedores, em ordem de ranking.
        destination: Pasta de destino.
        clear: Remove arquivos ``.dat`` anteriores da pasta.

    Returns:
        Lista dos arquivos escritos.
    """
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)

    if clear:
        for old in folder.glob("*.dat"):
            old.unlink(missing_ok=True)

    written: List[Path] = []
    for position, name in enumerate(winners, start=1):
        airfoil = airfoils.get(name)
        if airfoil is None:
            logger.warning("Vencedor '%s' não encontrado entre as geometrias.", name)
            continue
        target = folder / f"{position:02d}_{safe_filename(name)}.dat"
        if airfoil.source and airfoil.source.is_file():
            shutil.copy2(airfoil.source, target)
        else:
            airfoil.to_dat(target)
        written.append(target)
        logger.info("Vencedor %d copiado: %s", position, target.name)

    return written


def save_geometry(airfoil: Airfoil, destination: Path | str, suffix: str = "") -> Path:
    """Grava uma geometria em ``destination`` com nome sanitizado.

    Args:
        airfoil: Perfil a gravar.
        destination: Pasta de destino.
        suffix: Sufixo antes da extensão (ex.: ``"_optimized"``).

    Returns:
        Caminho do arquivo escrito.
    """
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{safe_filename(airfoil.name)}{suffix}.dat"
    return airfoil.to_dat(path)


def quarantine_files(
    entries: Sequence[Tuple[str, str]],
    source_folder: Path | str,
    subfolder: str,
    move: bool = True,
) -> List[Tuple[Path, str]]:
    """Isola numa subpasta os arquivos que falharam ou que são duplicados.

    A subpasta é criada **dentro da própria pasta de entrada**. Como a varredura
    de perfis não é recursiva, arquivos ali dentro deixam automaticamente de ser
    lidos nas execuções seguintes — sem que nada seja apagado e sem exigir que o
    usuário mexa em configuração.

    Junto dos arquivos é gravado um ``_motivos.txt`` explicando por que cada um
    foi isolado, de modo que a decisão continue auditável semanas depois.

    Args:
        entries: Lista de ``(nome_do_arquivo, motivo)``.
        source_folder: Pasta onde os arquivos estão.
        subfolder: Nome da subpasta de destino.
        move: Se ``True`` move; se ``False`` apenas copia.

    Returns:
        Lista de ``(caminho_de_destino, motivo)`` dos arquivos efetivamente
        isolados. Arquivos inexistentes ou já isolados são ignorados.
    """
    folder = Path(source_folder)
    if not entries or not folder.is_dir():
        return []

    destination = folder / subfolder
    moved: List[Tuple[Path, str]] = []

    for name, reason in entries:
        origin = folder / Path(name).name
        if not origin.is_file():
            # A falha pode ter sido do perfil (nome interno), não do arquivo.
            continue
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / origin.name
        if target.exists():
            target = destination / f"{origin.stem}_{_timestamp()}{origin.suffix}"
        try:
            if move:
                shutil.move(str(origin), str(target))
            else:
                shutil.copy2(origin, target)
        except OSError as exc:  # arquivo aberto em outro programa, permissão…
            logger.warning("Não foi possível isolar %s: %s", origin.name, exc)
            continue
        moved.append((target, reason))
        logger.info("%s isolado em %s/ (%s)", origin.name, subfolder, reason)

    if moved:
        log = destination / "_motivos.txt"
        header = f"# Isolados em {_timestamp(readable=True)}\n"
        lines = [f"{path.name}: {reason}" for path, reason in moved]
        with log.open("a", encoding="utf-8") as handle:
            handle.write(header + "\n".join(lines) + "\n\n")

    return moved


def _timestamp(readable: bool = False) -> str:
    """Marca temporal para nomes de arquivo ou para o registro de motivos."""
    from datetime import datetime

    now = datetime.now()
    return now.strftime("%d/%m/%Y %H:%M" if readable else "%Y%m%d_%H%M%S")


def split_failure_entries(
    entries: Sequence[Tuple[str, str]],
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Separa as ocorrências entre duplicatas e falhas propriamente ditas.

    Args:
        entries: Lista de ``(item, motivo)`` produzida pelo carregamento.

    Returns:
        Tupla ``(duplicatas, falhas)``.
    """
    duplicates = [(n, r) for n, r in entries if "duplicata" in r.lower()]
    failures = [(n, r) for n, r in entries if "duplicata" not in r.lower()]
    return duplicates, failures


def list_profile_files(folder: Path | str) -> List[Path]:
    """Lista os arquivos de perfil de uma pasta.

    Args:
        folder: Diretório a varrer.

    Returns:
        Lista ordenada de caminhos (``.dat``, ``.txt``, ``.csv``).
    """
    path = Path(folder)
    if not path.is_dir():
        return []
    files: List[Path] = []
    for pattern in ("*.dat", "*.txt", "*.csv"):
        files.extend(path.glob(pattern))
    return sorted(set(files))
