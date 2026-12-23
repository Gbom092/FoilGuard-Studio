"""Execução do XFOIL em segundo plano, com isolamento, cache e re-tentativas.

Princípios de projeto
---------------------

* **Nenhuma janela é aberta.** O XFOIL é dirigido por ``stdin`` em modo não
  interativo; em Windows a flag ``CREATE_NO_WINDOW`` suprime o console.
* **Isolamento total.** Cada execução ocorre em um diretório temporário próprio,
  o que torna a paralelização segura: o XFOIL grava arquivos com nomes fixos e
  duas instâncias no mesmo diretório se corromperiam mutuamente.
* **Nenhuma falha individual interrompe o lote.** Erros são capturados,
  registrados e convertidos em um :class:`~xfoil.polar.Polar` com
  ``status="failed"``.
* **Cache determinístico.** A chave é o hash SHA-256 da geometria mais todos os
  parâmetros que afetam o resultado; parâmetros iguais nunca reexecutam o XFOIL.

Sequência de comandos
---------------------

Os três blocos exigidos pelo enunciado são gerados por funções separadas:

* :func:`build_geometry_setup` — ``LOAD``/``PANE``/``PPAR``
* :func:`build_solver_setup` — ``OPER``/``VPAR`` (Ncrit, xtr, VACC, ITER)
* :func:`build_analysis_setup` — ``VISC``/``MACH``/``PACC``/``ASEQ``
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import AnalysisConfig, RuntimeConfig, XfoilConfig
from core.logging_setup import get_logger, write_profile_log
from xfoil.geometry import Airfoil
from xfoil.parser import PolarParseError, diagnose_stdout, parse_polar_file
from xfoil.polar import Polar, sanitize_polar

logger = get_logger(__name__)

#: Nomes de executável testados durante a autodetecção.
_CANDIDATE_NAMES = ("xfoil", "xfoil.exe", "XFOIL.exe")

#: Diretórios adicionais varridos na autodetecção.
_CANDIDATE_DIRS = (
    Path.cwd(),
    Path.cwd() / "xfoil_bin",
    Path.home() / "xfoil",
    Path("/usr/local/bin"),
    Path("/usr/bin"),
    Path("/opt/xfoil"),
    Path("C:/XFOIL"),
    Path("C:/Program Files/XFOIL"),
)


#: Intervalo de verificação do cancelamento durante uma execução [s].
CANCEL_POLL_SECONDS = 0.1

#: Pontos de α seguidos com ``CL = NaN``, **antes de qualquer ponto bom**, que
#: encerram o XFOIL na hora. Um XFOIL que já começa em NaN não se recupera na
#: varredura: deixá-lo seguir só gasta o tempo limite inteiro (minutos) para no
#: fim falhar igual. NaN no meio da varredura não encerra: o ramo negativo,
#: depois do ``INIT``, ainda pode sair bom.
NAN_POINTS_TO_ABORT = 4

#: Deslocamento do número de painéis nas re-tentativas depois de um NaN: um
#: repanelamento ligeiramente diferente costuma tirar o XFOIL do NaN, com efeito
#: desprezível na polar.
NAN_PANEL_OFFSETS = (10, -10, 20)

#: Evento compartilhado com os processos filhos, definido no inicializador.
_WORKER_CANCEL = None


def _init_worker(event) -> None:
    """Guarda o evento de cancelamento no processo filho."""
    global _WORKER_CANCEL
    _WORKER_CANCEL = event


def _worker_cancelled() -> bool:
    """``True`` quando o processo pai pediu cancelamento."""
    return _WORKER_CANCEL is not None and _WORKER_CANCEL.is_set()


def _terminate(process: "subprocess.Popen") -> None:
    """Encerra o processo, com força se necessário."""
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=0.3)
    except Exception:  # noqa: BLE001
        pass
    if process.poll() is None:
        # SIGTERM ignorado ou processo travado: não há por que insistir.
        try:
            process.kill()
            process.wait(timeout=0.3)
        except Exception:  # noqa: BLE001
            pass


class XfoilCancelled(RuntimeError):
    """A execução foi interrompida a pedido do usuário."""


class XfoilNotFoundError(FileNotFoundError):
    """O executável do XFOIL não foi localizado."""


class XfoilExecutionError(RuntimeError):
    """Falha durante a execução do XFOIL."""


# --------------------------------------------------------------------------- #
# Localização do executável
# --------------------------------------------------------------------------- #


def find_xfoil(explicit: Optional[str] = None) -> Path:
    """Localiza o executável do XFOIL.

    Ordem de busca: caminho explícito, variável de ambiente ``XFOIL_PATH``,
    ``PATH`` do sistema e, por fim, diretórios usuais de instalação.

    Args:
        explicit: Caminho fornecido pelo usuário.

    Returns:
        Caminho absoluto do executável.

    Raises:
        XfoilNotFoundError: Se nada for encontrado.
    """
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path.resolve()
        resolved = shutil.which(str(explicit))
        if resolved:
            return Path(resolved).resolve()
        raise XfoilNotFoundError(f"XFOIL não encontrado no caminho informado: {explicit}")

    env = os.environ.get("XFOIL_PATH")
    if env and Path(env).is_file():
        return Path(env).resolve()

    for name in _CANDIDATE_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    for directory in _CANDIDATE_DIRS:
        for name in _CANDIDATE_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()

    raise XfoilNotFoundError(
        "Executável do XFOIL não encontrado. Informe o caminho em "
        "config/default_config.yaml (xfoil.executable), defina a variável de "
        "ambiente XFOIL_PATH ou coloque o binário no PATH."
    )


def check_xfoil(executable: Optional[str] = None, timeout: float = 20.0) -> Tuple[bool, str]:
    """Verifica se o XFOIL responde corretamente.

    Args:
        executable: Caminho do binário (``None`` para autodetectar).
        timeout: Tempo máximo de espera.

    Returns:
        Tupla ``(ok, mensagem)``.
    """
    try:
        path = find_xfoil(executable)
    except XfoilNotFoundError as exc:
        return False, str(exc)

    try:
        proc = subprocess.run(
            [str(path)],
            input="\nQUIT\n",
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_creation_flags(),
        )
    except subprocess.TimeoutExpired:
        return False, f"{path}: XFOIL não respondeu em {timeout:.0f}s."
    except OSError as exc:
        return False, f"{path}: não foi possível executar ({exc})."

    output = (proc.stdout or "") + (proc.stderr or "")
    if "XFOIL" in output.upper():
        return True, f"XFOIL operacional em {path}."
    return False, f"{path}: saída inesperada, o binário pode estar corrompido."


def _creation_flags() -> int:
    """Flags de criação de processo que suprimem o console no Windows."""
    if sys.platform.startswith("win"):
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


# --------------------------------------------------------------------------- #
# Requisição de análise
# --------------------------------------------------------------------------- #


@dataclass
class AnalysisRequest:
    """Descreve uma análise completa de um perfil.

    Attributes:
        airfoil: Geometria já validada e normalizada.
        xfoil: Parâmetros do solver.
        analysis: Faixa de alpha e critérios.
        xtr_top: Sobrescreve ``xfoil.xtr_top`` (usado pelo modelo de rugosidade).
        xtr_bottom: Sobrescreve ``xfoil.xtr_bottom``.
        label: Rótulo usado em arquivos e logs (padrão: nome do perfil).
        tag: Marcador livre (ex.: ``"baseline"``, ``"roughness_k0.0010"``).
    """

    airfoil: Airfoil
    xfoil: XfoilConfig
    analysis: AnalysisConfig
    xtr_top: Optional[float] = None
    xtr_bottom: Optional[float] = None
    label: Optional[str] = None
    tag: str = ""

    def effective_xtr(self) -> Tuple[float, float]:
        """Posições de transição efetivamente aplicadas."""
        top = self.xtr_top if self.xtr_top is not None else self.xfoil.xtr_top
        bot = self.xtr_bottom if self.xtr_bottom is not None else self.xfoil.xtr_bottom
        return float(top), float(bot)

    def name(self) -> str:
        """Rótulo efetivo da análise."""
        return self.label or self.airfoil.name

    def cache_key(self) -> str:
        """Chave de cache determinística (SHA-256).

        Inclui a geometria arredondada a 1e-9 e todos os parâmetros que alteram
        o resultado numérico. Alterar qualquer um deles invalida o cache.
        """
        xtr_top, xtr_bot = self.effective_xtr()
        payload = {
            "coords": np.round(self.airfoil.coords, 9).tolist(),
            "reynolds": self.xfoil.reynolds,
            "mach": self.xfoil.mach,
            "ncrit": self.xfoil.ncrit,
            "panels": self.xfoil.panels,
            "te_le_density_ratio": self.xfoil.te_le_density_ratio,
            "cvpar": self.xfoil.cvpar,
            "cterat": self.xfoil.cterat,
            "iterations": self.xfoil.max_iterations,
            "vaccel": self.xfoil.vaccel,
            "xtr": [xtr_top, xtr_bot],
            "alpha": [
                self.analysis.alpha_min,
                self.analysis.alpha_max,
                self.analysis.alpha_step,
            ],
            "bidirectional": self.analysis.bidirectional_sweep,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Construção dos blocos de comando
# --------------------------------------------------------------------------- #


#: Algumas compilações do XFOIL para Linux (pacote do Debian/Ubuntu, usado
#: também no WSL) morrem com SIGFPE quando a saída gráfica é desligada por
#: ``PLOP / G F``. Na primeira vez que isso acontece o comando deixa de ser
#: enviado (com um X/Xvfb disponível o XFOIL roda normalmente sem ele).
_PLOP_BROKEN = {"on": False}


def build_geometry_setup(cfg: XfoilConfig, dat_name: str) -> List[str]:
    """``XFOIL_GEOMETRY_SETUP`` — carregamento e repanelamento.

    O menu ``PPAR`` recebe:

    * ``N``  — número de painéis;
    * ``P``  — parâmetro de concentração por curvatura (``cvpar``);
    * ``T``  — razão de tamanho de painel no bordo de fuga (``cterat``);
    * ``R``  — razão de densidade de painéis bordo de fuga / bordo de ataque,
      o parâmetro de 1.15 pedido no enunciado. É este valor que controla o
      refinamento relativo das duas regiões críticas da geometria.

    Args:
        cfg: Configuração do XFOIL.
        dat_name: Nome do arquivo de geometria dentro do diretório de trabalho.

    Returns:
        Lista de linhas a enviar ao ``stdin``.
    """
    plop = [] if _PLOP_BROKEN["on"] else [
        "PLOP",
        "G F",          # desativa a saída gráfica: nada é aberto na tela
        "",
    ]
    return plop + [
        f"LOAD {dat_name}",
        "",             # aceita o nome do perfil lido do arquivo
        "PANE",
        "PPAR",
        f"N {int(cfg.panels)}",
        f"P {cfg.cvpar:.4f}",
        f"T {cfg.cterat:.4f}",
        f"R {cfg.te_le_density_ratio:.4f}",
        "",
        "",
    ]


def build_solver_setup(cfg: XfoilConfig, xtr_top: float, xtr_bottom: float) -> List[str]:
    """``XFOIL_SOLVER_SETUP`` — parâmetros viscosos dentro do menu ``OPER``.

    Args:
        cfg: Configuração do XFOIL.
        xtr_top: Transição forçada no extradorso (1.0 = livre).
        xtr_bottom: Transição forçada no intradorso.

    Returns:
        Lista de linhas (assume que o menu ``OPER`` já está ativo).
    """
    return [
        "VPAR",
        f"N {cfg.ncrit:.3f}",
        f"XTR {xtr_top:.4f} {xtr_bottom:.4f}",
        f"VACC {cfg.vaccel:.5f}",
        "",
    ]


def build_analysis_setup(
    cfg: XfoilConfig,
    analysis: AnalysisConfig,
    polar_name: str,
    iterations: int,
) -> List[str]:
    """``XFOIL_ANALYSIS_SETUP`` — regime viscoso, acumulação e varredura.

    A varredura é feita em dois ramos quando ``bidirectional_sweep`` está ativo:
    partindo de um alpha central (0° ou o limite mais próximo de 0) para cima e
    depois para baixo. Cada ramo reaproveita a solução convergida anterior como
    condição inicial, o que aumenta muito a taxa de convergência em ângulos
    altos — a estratégia padrão recomendada para varreduras com XFOIL.

    Args:
        cfg: Configuração do XFOIL.
        analysis: Faixa de alpha.
        polar_name: Nome do arquivo de polar acumulada.
        iterations: Limite de iterações do solver viscoso.

    Returns:
        Lista de linhas (assume menu ``OPER`` ativo).
    """
    lines: List[str] = [
        f"VISC {cfg.reynolds:.1f}",
        f"MACH {cfg.mach:.4f}",
        f"ITER {int(iterations)}",
        "PACC",
        polar_name,
        "",  # sem arquivo de dump
    ]

    a_min, a_max, step = analysis.alpha_min, analysis.alpha_max, analysis.alpha_step
    if analysis.bidirectional_sweep and a_min < 0.0 < a_max:
        # Ramo ascendente a partir de 0, depois ramo descendente a partir de 0.
        lines.append(f"ASEQ 0.0 {a_max:.4f} {step:.4f}")
        lines.append("INIT")  # reinicia a camada limite antes de inverter
        lines.append(f"ASEQ 0.0 {a_min:.4f} {step:.4f}")
    else:
        lines.append(f"ASEQ {a_min:.4f} {a_max:.4f} {step:.4f}")

    lines.append("PACC")  # encerra a acumulação e grava o arquivo
    return lines


def build_command_script(
    request: AnalysisRequest, dat_name: str, polar_name: str, iterations: int
) -> str:
    """Monta o script completo enviado ao ``stdin`` do XFOIL."""
    xtr_top, xtr_bottom = request.effective_xtr()
    lines: List[str] = []
    lines += build_geometry_setup(request.xfoil, dat_name)
    lines.append("OPER")
    lines += build_solver_setup(request.xfoil, xtr_top, xtr_bottom)
    lines += build_analysis_setup(
        request.xfoil, request.analysis, polar_name, iterations
    )
    lines += ["", "QUIT"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Cache em disco
# --------------------------------------------------------------------------- #


class PolarCache:
    """Cache de polares em disco, indexado pelo hash da requisição."""

    def __init__(self, directory: Path | str, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.enabled = enabled
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.npz"

    def load(self, key: str, name: str) -> Optional[Polar]:
        """Recupera uma polar do cache, ou ``None`` se ausente/corrompida."""
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                data = {k: archive[k] for k in archive.files if k != "__meta__"}
                meta_path = path.with_suffix(".json")
                metadata = (
                    json.loads(meta_path.read_text("utf-8"))
                    if meta_path.is_file()
                    else {}
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Cache corrompido em %s (%s); será reexecutado.", path, exc)
            return None
        metadata["from_cache"] = True
        logger.info("%s: resultado obtido do cache (parâmetros idênticos).", name)
        return Polar(name=name, data=data, metadata=metadata, status="ok")

    def store(self, key: str, polar: Polar) -> None:
        """Grava uma polar no cache."""
        if not self.enabled or polar.status == "failed":
            return
        path = self._path(key)
        try:
            np.savez_compressed(path, **{k: v for k, v in polar.data.items()})
            meta = {k: _jsonable(v) for k, v in polar.metadata.items()}
            path.with_suffix(".json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), "utf-8"
            )
        except OSError as exc:  # pragma: no cover - disco cheio, permissão etc.
            logger.warning("Não foi possível gravar o cache %s: %s", path, exc)

    def clear(self) -> int:
        """Remove todos os arquivos do cache.

        Returns:
            Número de arquivos removidos.
        """
        if not self.directory.is_dir():
            return 0
        count = 0
        for file in self.directory.iterdir():
            if file.suffix in (".npz", ".json"):
                file.unlink(missing_ok=True)
                count += 1
        return count


def _jsonable(value: object) -> object:
    """Converte valores numpy/Path para tipos serializáveis."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


class XfoilRunner:
    """Executa análises do XFOIL de forma isolada, resiliente e cacheada.

    Args:
        xfoil_config: Parâmetros do solver.
        runtime: Configuração de execução (cache, paralelismo, diretórios).
        log_dir: Diretório para os logs individuais por perfil.
        cancelled: Consultado durante a execução; quando devolve ``True``, o
            processo do XFOIL em andamento é encerrado imediatamente. Sem isso,
            um pedido de cancelamento só teria efeito ao fim da etapa — e uma
            etapa pode levar minutos.
    """

    def __init__(
        self,
        xfoil_config: XfoilConfig,
        runtime: Optional[RuntimeConfig] = None,
        log_dir: Optional[Path | str] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.cancelled = cancelled or (lambda: False)
        self.config = xfoil_config
        self.runtime = runtime or RuntimeConfig()
        self.executable = find_xfoil(xfoil_config.executable)
        self.log_dir = Path(log_dir) if log_dir else Path(self.runtime.outputs_dir) / "logs"
        self.cache = PolarCache(self.runtime.cache_dir, self.runtime.use_cache)
        logger.info("XFOIL: %s", self.executable)

    # ------------------------------------------------------------------ #
    def run(self, request: AnalysisRequest, use_cache: bool = True) -> Polar:
        """Executa uma análise completa, com re-tentativas automáticas.

        A estratégia de re-tentativa aumenta progressivamente o número de
        iterações e relaxa o parâmetro de aceleração de Newton, que são as duas
        alavancas eficazes contra falhas de convergência do XFOIL em ângulos
        altos.

        Args:
            request: Descrição da análise.
            use_cache: Consulta e alimenta o cache.

        Returns:
            :class:`~xfoil.polar.Polar`; em caso de falha total, com
            ``status="failed"`` e ``messages`` preenchido.
        """
        name = request.name()
        key = request.cache_key()

        if use_cache:
            cached = self.cache.load(key, name)
            if cached is not None:
                _refresh_postprocessing_metadata(cached, request)
                _sanitize_cached(cached)
                return cached

        attempts = max(1, self.config.max_retries + 1)
        last_messages: List[str] = []
        started = time.perf_counter()
        self._nan_retries = 0

        if self.cancelled():
            return self._cancelled_polar(request)

        for attempt in range(attempts):
            if self.cancelled():
                return self._cancelled_polar(request)
            iterations = (
                self.config.max_iterations
                if attempt == 0
                else int(self.config.retry_iterations * (1 + 0.5 * (attempt - 1)))
            )
            if attempt:
                logger.warning(
                    "%s: tentativa %d/%d com ITER=%d.",
                    name, attempt + 1, attempts, iterations,
                )
            try:
                polar, messages = self._execute_once(request, iterations, attempt)
            except XfoilCancelled:
                return self._cancelled_polar(request)
            last_messages = messages
            if polar is not None and polar.n_points >= 3:
                polar.metadata["attempts"] = attempt + 1
                polar.metadata["elapsed_seconds"] = round(
                    time.perf_counter() - started, 3
                )
                problems = polar.validate()
                if problems:
                    polar.status = "partial"
                    polar.messages.extend(problems)
                    logger.warning("%s: polar com ressalvas — %s", name, "; ".join(problems))
                else:
                    logger.info(
                        "%s: convergência obtida (%d pontos, %.1fs).",
                        name, polar.n_points, time.perf_counter() - started,
                    )
                if use_cache:
                    self.cache.store(key, polar)
                return polar

        logger.error(
            "[ERROR] XFOIL não convergiu para o perfil %s: %s",
            name,
            "; ".join(last_messages) or "sem diagnóstico",
        )
        return Polar(
            name=name,
            data={k: np.array([]) for k in ("alpha", "CL", "CD", "CM")},
            metadata=self._metadata(request, iterations=self.config.max_iterations),
            status="failed",
            messages=last_messages or ["falha desconhecida"],
        )

    # ------------------------------------------------------------------ #
    def _cancelled_polar(self, request: AnalysisRequest) -> Polar:
        """Polar vazia marcando que a análise foi cancelada, não que falhou.

        A distinção importa: um perfil cancelado não deve ser mandado para a
        quarentena nem tratado como geometria ruim — ele simplesmente não foi
        analisado.
        """
        return Polar(
            name=request.name(),
            data={k: np.array([]) for k in ("alpha", "CL", "CD", "CM")},
            metadata=self._metadata(request, self.config.max_iterations),
            status="cancelled",
            messages=["cancelado pelo usuário"],
        )

    # ------------------------------------------------------------------ #
    def _run_process(self, script: str, workdir: Path) -> Tuple[str, bool]:
        """Executa o XFOIL podendo ser interrompido a qualquer momento.

        ``subprocess.run`` bloqueia até o processo terminar ou estourar o
        tempo limite, e durante esse bloqueio nada pode interromper. Como o
        limite é de alguns minutos, um pedido de cancelamento ficaria em espera
        até o XFOIL desistir sozinho — exatamente o oposto do que se quer ao
        apertar "cancelar".

        Aqui o processo é iniciado e vigiado em intervalos curtos: se o
        cancelamento chegar, ele é encerrado na hora.

        Args:
            script: Comandos enviados ao XFOIL pela entrada padrão.
            workdir: Diretório isolado de trabalho.

        Returns:
            Tupla ``(saída combinada, estourou o tempo limite)``.

        Raises:
            XfoilCancelled: O usuário cancelou durante a execução.
        """
        process = subprocess.Popen(
            [str(self.executable)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(workdir),
            creationflags=_creation_flags(),
        )

        collector: Dict[str, Any] = {"lines": [], "nan": False}
        self._last_nan = False

        def pump() -> None:
            # Lê a saída linha a linha para notar o NaN enquanto o XFOIL roda.
            try:
                process.stdin.write(script)
                process.stdin.close()
            except Exception:  # noqa: BLE001 - o processo pode ter morrido
                pass
            streak, good = 0, False
            try:
                for line in process.stdout:
                    collector["lines"].append(line)
                    if "CL =" in line:
                        if "NaN" in line:
                            streak += 1
                        else:
                            streak, good = 0, True
                        if streak >= NAN_POINTS_TO_ABORT and not good:
                            collector["nan"] = True
                            break
            except Exception:  # noqa: BLE001 - o processo pode ter sido morto
                pass

        worker = threading.Thread(target=pump, daemon=True)
        worker.start()

        deadline = time.perf_counter() + float(self.config.timeout)
        while worker.is_alive():
            # A espera nunca ultrapassa o que falta para o tempo limite: com um
            # limite curto, esperar o intervalo cheio de verificação deixaria o
            # timeout passar despercebido.
            remaining = max(0.0, deadline - time.perf_counter())
            worker.join(min(CANCEL_POLL_SECONDS, remaining) or CANCEL_POLL_SECONDS)
            if not worker.is_alive():
                break
            if self.cancelled():
                _terminate(process)
                # A thread de leitura é auxiliar e roda em modo *daemon*: não
                # há por que esperá-la indefinidamente depois de matar o
                # processo que ela estava lendo.
                worker.join(0.5)
                raise XfoilCancelled("execução do XFOIL cancelada pelo usuário")
            if collector["nan"]:
                break
            if time.perf_counter() > deadline:
                _terminate(process)
                worker.join(0.5)
                return "".join(collector["lines"]), True

        if collector["nan"]:
            _terminate(process)
            worker.join(0.5)
            self._last_nan = True
        else:
            try:
                process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                _terminate(process)
        return "".join(collector["lines"]), False

    # ------------------------------------------------------------------ #
    def boundary_layer(self, airfoil, xfoil_cfg: XfoilConfig, alpha: float,
                       iterations: int = 300) -> Optional[Dict[str, np.ndarray]]:
        """Camada limite do perfil num ângulo (comando ``DUMP`` do XFOIL).

        Transição livre (e^N). Chega ao ângulo em passos de 1° a partir de 0°
        para convergir melhor.

        Returns:
            ``{"s", "x", "y", "ue", "dstar", "theta", "cf"}`` (sem a esteira),
            ou ``None`` se não convergiu.
        """
        workdir = Path(tempfile.mkdtemp(prefix="xfoil_bl_"))
        try:
            airfoil.to_dat(workdir / "airfoil.dat", header=airfoil.name[:60])
            lines = build_geometry_setup(xfoil_cfg, "airfoil.dat")
            lines.append("OPER")
            lines += build_solver_setup(xfoil_cfg, 1.0, 1.0)
            lines += [f"VISC {xfoil_cfg.reynolds:.1f}", f"MACH {xfoil_cfg.mach:.4f}",
                      f"ITER {int(iterations)}"]
            steps = np.arange(0.0, float(alpha), 1.0 if alpha >= 0 else -1.0).tolist() + [float(alpha)]
            lines += [f"ALFA {a:.3f}" for a in steps]
            lines += ["DUMP bl.txt", "", "QUIT"]
            self._run_process("\n".join(lines) + "\n", workdir)
            path = workdir / "bl.txt"
            if not path.is_file():
                return None
            rows = []
            for line in path.read_text(errors="replace").splitlines():
                parts = line.split()
                if not parts or parts[0].startswith("#") or len(parts) < 7:
                    continue
                try:
                    rows.append([float(v) for v in parts[:7]])
                except ValueError:
                    continue
            if len(rows) < 20:
                return None
            arr = np.array(rows)
            if not np.all(np.isfinite(arr)):
                return None
            keys = ("s", "x", "y", "ue", "dstar", "theta", "cf")
            return {k: arr[:, i] for i, k in enumerate(keys)}
        except XfoilCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - modelo físico é opcional
            logger.debug("DUMP da camada limite falhou: %s", exc)
            return None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def cp_distribution(self, airfoil, xfoil_cfg: XfoilConfig, alpha: float,
                        iterations: int = 300) -> Optional[Dict[str, np.ndarray]]:
        """Distribuição de Cp num ângulo (comando ``CPWR``), viscosa.

        Returns:
            ``{"x", "y", "cp"}`` na ordem dos painéis do XFOIL, ou ``None``.
        """
        workdir = Path(tempfile.mkdtemp(prefix="xfoil_cp_"))
        try:
            airfoil.to_dat(workdir / "airfoil.dat", header=airfoil.name[:60])
            lines = build_geometry_setup(xfoil_cfg, "airfoil.dat")
            lines.append("OPER")
            lines += build_solver_setup(xfoil_cfg, xfoil_cfg.xtr_top, xfoil_cfg.xtr_bottom)
            lines += [f"VISC {xfoil_cfg.reynolds:.1f}", f"MACH {xfoil_cfg.mach:.4f}",
                      f"ITER {int(iterations)}"]
            steps = np.arange(0.0, float(alpha), 1.0 if alpha >= 0 else -1.0).tolist() + [float(alpha)]
            lines += [f"ALFA {a:.3f}" for a in steps]
            lines += ["CPWR cp.txt", "", "QUIT"]
            out, _ = self._run_process("\n".join(lines) + "\n", workdir)
            path = workdir / "cp.txt"
            if not path.is_file() or "Convergence failed" in out.split("a = ")[-1]:
                return None
            rows = []
            for line in path.read_text(errors="replace").splitlines():
                parts = line.split()
                if len(parts) < 2 or parts[0].startswith("#"):
                    continue
                try:
                    vals = [float(v) for v in parts[:3]]
                except ValueError:
                    continue
                rows.append(vals if len(vals) == 3 else [vals[0], float("nan"), vals[1]])
            if len(rows) < 20:
                return None
            arr = np.array(rows)
            return {"x": arr[:, 0], "y": arr[:, 1], "cp": arr[:, 2]}
        except XfoilCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("CPWR falhou: %s", exc)
            return None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------ #
    def _execute_once(
        self, request: AnalysisRequest, iterations: int, attempt: int
    ) -> Tuple[Optional[Polar], List[str]]:
        """Executa uma única invocação do XFOIL em diretório isolado."""
        name = request.name()
        messages: List[str] = []
        nan_retries = getattr(self, "_nan_retries", 0)
        if attempt > 0 and nan_retries > 0:
            offset = NAN_PANEL_OFFSETS[min(nan_retries, len(NAN_PANEL_OFFSETS)) - 1]
            request = replace(request, xfoil=replace(request.xfoil, panels=int(request.xfoil.panels) + offset))
            logger.warning("%s: o XFOIL deu NaN na tentativa anterior; repetindo com %d painéis.",
                           name, request.xfoil.panels)
        workdir = Path(tempfile.mkdtemp(prefix="xfoil_"))

        try:
            dat_name = "airfoil.dat"
            polar_name = "polar.txt"
            request.airfoil.to_dat(workdir / dat_name, header=name[:60])
            script = build_command_script(request, dat_name, polar_name, iterations)
            (workdir / "commands.txt").write_text(script, encoding="utf-8")

            try:
                stdout, timed_out = self._run_process(script, workdir)
                if getattr(self, "_last_nan", False):
                    self._nan_retries = nan_retries + 1
                    messages.append(f"XFOIL deu NaN em {NAN_POINTS_TO_ABORT} ângulos seguidos (encerrado na hora)")
                    logger.error("%s: %s", name, messages[-1])
                if timed_out:
                    messages.append(
                        f"timeout de {self.config.timeout:.0f}s excedido"
                    )
                    logger.error("%s: %s", name, messages[-1])
            except XfoilCancelled:
                raise
            except OSError as exc:
                messages.append(f"falha ao executar o XFOIL: {exc}")
                logger.error("%s: %s", name, messages[-1])
                return None, messages

            diag = diagnose_stdout(stdout)
            if attempt == 0 or messages:
                write_profile_log(
                    self.log_dir,
                    f"{name}_attempt{attempt + 1}",
                    f"=== COMANDOS ===\n{script}\n=== STDOUT ===\n{stdout}",
                )
            if diag.failed_points:
                messages.append(f"{diag.failed_points} ponto(s) não convergiram")
            messages.extend(m for m in diag.messages if m != "convergência viscosa falhou")

            polar_path = workdir / polar_name
            if ("SIGFPE" in stdout and not _PLOP_BROKEN["on"]
                    and (not polar_path.is_file() or polar_path.stat().st_size < 400)):
                _PLOP_BROKEN["on"] = True
                logger.warning("Este XFOIL morre com SIGFPE quando o gráfico é desligado (PLOP/G F); "
                               "repetindo sem o comando.")
                return self._execute_once(request, iterations, attempt)
            if not polar_path.is_file():
                messages.append("XFOIL não gerou arquivo de polar")
                return None, messages

            try:
                data = parse_polar_file(polar_path)
            except PolarParseError as exc:
                messages.append(str(exc))
                return None, messages

            metadata = self._metadata(request, iterations)
            metadata["nonconverged_points"] = diag.failed_points
            polar = Polar(name=name, data=data, metadata=metadata, status="ok")
            polar.messages.extend(messages)

            # O XFOIL nem sempre avisa quando não converge: às vezes devolve um
            # ponto com arrasto praticamente nulo. Filtrar aqui impede que ele
            # entre no cache e contamine todas as execuções seguintes.
            discarded = sanitize_polar(polar)
            if discarded:
                messages.append(polar.messages[-1])

            return polar, messages

        finally:
            if self.runtime.keep_temp_dirs:
                logger.debug("Diretório temporário preservado: %s", workdir)
            else:
                shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------ #
    def _metadata(self, request: AnalysisRequest, iterations: int) -> Dict[str, object]:
        """Monta os metadados exigidos nos arquivos de coeficientes."""
        xtr_top, xtr_bottom = request.effective_xtr()
        cfg, an = request.xfoil, request.analysis
        return {
            "profile": request.name(),
            "tag": request.tag,
            "reynolds": cfg.reynolds,
            "mach": cfg.mach,
            "ncrit": cfg.ncrit,
            "panels": cfg.panels,
            "te_le_density_ratio": cfg.te_le_density_ratio,
            "iterations": iterations,
            "xtr_top": xtr_top,
            "xtr_bottom": xtr_bottom,
            "vaccel": cfg.vaccel,
            "alpha_min": an.alpha_min,
            "alpha_max": an.alpha_max,
            "alpha_step": an.alpha_step,
            "alpha_ref_min": an.alpha_ref_min,
            "alpha_ref_max": an.alpha_ref_max,
            "bidirectional_sweep": an.bidirectional_sweep,
            "stall_criterion": an.stall_criterion,
            "xfoil_executable": str(self.executable),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": "ok",
        }

    # ------------------------------------------------------------------ #
    def run_batch(
        self,
        requests: Sequence[AnalysisRequest],
        n_workers: Optional[int] = None,
        progress: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> Dict[str, Polar]:
        """Executa várias análises, em paralelo quando seguro.

        Cada processo trabalha em seu próprio diretório temporário, de modo que
        não há disputa por arquivos. O cache é consultado no processo pai antes
        de despachar, evitando trabalho redundante.

        Args:
            requests: Lista de análises.
            n_workers: Número de processos (``None`` usa a configuração).
            progress: Callback ``(concluídos, total, nome, status)``.

        Returns:
            Dicionário ``nome -> Polar`` (inclui os que falharam).
        """
        results: Dict[str, Polar] = {}
        pending: List[AnalysisRequest] = []

        for req in requests:
            cached = self.cache.load(req.cache_key(), req.name())
            if cached is not None:
                _refresh_postprocessing_metadata(cached, req)
                _sanitize_cached(cached)
                results[req.name()] = cached
            else:
                pending.append(req)

        total = len(requests)
        done = len(results)
        if progress:
            for name in results:
                progress(done, total, name,
                         "failed (cache)" if results[name].status == "failed" else "cache")

        workers = n_workers or self.runtime.resolved_workers()
        workers = max(1, min(workers, len(pending))) if pending else 1

        if workers == 1 or len(pending) <= 1:
            for req in pending:
                if self.cancelled():
                    logger.info("Lote interrompido pelo usuário.")
                    break
                polar = self.run(req)
                results[req.name()] = polar
                done += 1
                if progress:
                    progress(done, total, req.name(), polar.status)
            return results

        logger.info(
            "Executando %d análise(s) em %d processo(s) paralelo(s).",
            len(pending), workers,
        )
        payload = {
            "executable": str(self.executable),
            "runtime": self.runtime,
            "config": self.config,
            "log_dir": str(self.log_dir),
        }
        # O evento é compartilhado com os processos filhos: quando o usuário
        # cancela, cada um encerra o próprio XFOIL em menos de um décimo de
        # segundo, em vez de rodar até o fim da análise que já não interessa.
        manager = multiprocessing.Manager()
        cancel_event = manager.Event()

        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(cancel_event,),
            ) as pool:
                futures = {
                    pool.submit(_run_worker, payload, req): req for req in pending
                }
                remaining = set(futures)

                while remaining:
                    if self.cancelled() and not cancel_event.is_set():
                        logger.info(
                            "Cancelamento solicitado: encerrando %d análise(s) "
                            "em andamento.", len(remaining),
                        )
                        cancel_event.set()
                        for future in remaining:
                            future.cancel()

                    # Espera curta, para que o pedido de cancelamento seja
                    # notado sem depender de alguma análise terminar antes.
                    finished, remaining = wait(
                        remaining, timeout=CANCEL_POLL_SECONDS,
                        return_when=FIRST_COMPLETED,
                    )

                    for future in finished:
                        req = futures[future]
                        if future.cancelled():
                            continue
                        try:
                            polar = future.result()
                        except Exception as exc:  # pragma: no cover
                            logger.error(
                                "[ERROR] Falha inesperada no processo do perfil "
                                "%s: %s", req.name(), exc,
                            )
                            polar = Polar(
                                name=req.name(),
                                data={
                                    k: np.array([])
                                    for k in ("alpha", "CL", "CD", "CM")
                                },
                                metadata=self._metadata(
                                    req, self.config.max_iterations
                                ),
                                status="failed",
                                messages=[str(exc)],
                            )
                        else:
                            if polar.status != "cancelled":
                                self.cache.store(req.cache_key(), polar)
                        results[req.name()] = polar
                        done += 1
                        if progress:
                            progress(done, total, req.name(), polar.status)
        finally:
            manager.shutdown()

        return results

    def rerun_failed(
        self,
        requests: Sequence[AnalysisRequest],
        previous: Dict[str, Polar],
        progress: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> Dict[str, Polar]:
        """Reanalisa apenas os perfis cujo resultado anterior falhou.

        Args:
            requests: Conjunto completo de requisições.
            previous: Resultados anteriores.
            progress: Callback de progresso.

        Returns:
            Dicionário atualizado com os novos resultados mesclados.
        """
        failed = [r for r in requests if previous.get(r.name(), None) is None
                  or previous[r.name()].status == "failed"]
        if not failed:
            logger.info("Nenhum perfil com falha para reanalisar.")
            return dict(previous)
        logger.info("Reanalisando %d perfil(is) que falharam.", len(failed))
        # Ignora o cache: os parâmetros são os mesmos que falharam antes.
        merged = dict(previous)
        for i, req in enumerate(failed, start=1):
            polar = self.run(req, use_cache=False)
            merged[req.name()] = polar
            if progress:
                progress(i, len(failed), req.name(), polar.status)
        return merged


#: Campos de metadados que descrevem o **pós-processamento** da polar, e não a
#: polar em si. Eles não entram na chave do cache — mudar o intervalo de
#: referência não exige reexecutar o XFOIL —, mas precisam refletir a
#: configuração da execução atual, e não a que gerou o cache.
POSTPROCESSING_METADATA = (
    "alpha_ref_min",
    "alpha_ref_max",
    "ref_statistic",
    "stall_criterion",
)


def _sanitize_cached(polar: Polar) -> None:
    """Aplica o filtro físico a uma polar vinda do cache.

    Entradas gravadas antes do filtro existir carregam os pontos ruins. Limpar
    na leitura evita reanalisar centenas de perfis só para corrigir alguns
    pontos — e é barato, porque a operação é idempotente.
    """
    if "nonphysical_points" in polar.metadata:
        return
    sanitize_polar(polar)
    polar.metadata.setdefault("nonphysical_points", 0)


def _refresh_postprocessing_metadata(polar: Polar, request: AnalysisRequest) -> None:
    """Atualiza os metadados de pós-processamento de uma polar vinda do cache.

    Sem isso, um arquivo de coeficientes gerado a partir do cache declararia o
    intervalo de referência da execução **antiga**, enquanto as métricas foram
    calculadas com o intervalo **atual** — um erro de rastreabilidade silencioso
    e difícil de perceber semanas depois.

    Args:
        polar: Polar recuperada do cache (modificada in place).
        request: Requisição da execução atual.
    """
    analysis = request.analysis
    current = {
        "alpha_ref_min": analysis.alpha_ref_min,
        "alpha_ref_max": analysis.alpha_ref_max,
        "ref_statistic": analysis.ref_statistic,
        "stall_criterion": analysis.stall_criterion,
    }
    changed = {
        key: value
        for key, value in current.items()
        if polar.metadata.get(key) != value
    }
    if changed:
        logger.debug(
            "%s: metadados de pós-processamento atualizados a partir do cache (%s).",
            polar.name,
            ", ".join(f"{k}={v}" for k, v in changed.items()),
        )
    polar.metadata.update(current)
    polar.metadata["cached_analysis_reused"] = True


def _run_worker(payload: Dict[str, object], request: AnalysisRequest) -> Polar:
    """Ponto de entrada executado em processo filho (deve ser importável)."""
    runtime: RuntimeConfig = payload["runtime"]  # type: ignore[assignment]
    # Desativa o cache no filho: a escrita é centralizada no processo pai para
    # evitar condição de corrida nos arquivos do cache.
    child_runtime = replace(runtime, use_cache=False)
    runner = XfoilRunner(
        payload["config"],  # type: ignore[arg-type]
        child_runtime,
        payload["log_dir"],  # type: ignore[arg-type]
        cancelled=_worker_cancelled,
    )
    return runner.run(request, use_cache=False)
