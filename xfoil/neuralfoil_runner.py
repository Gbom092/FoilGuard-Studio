r"""NeuralFoil como avaliador no lugar do XFOIL.

:class:`NeuralFoilRunner` tem a mesma interface do
:class:`~xfoil.runner.XfoilRunner` (``run``, ``run_batch``, ``rerun_failed``,
``boundary_layer``, ``cp_distribution``) e devolve :class:`~xfoil.polar.Polar`
no mesmo formato, então a seleção e a otimização usam um ou outro sem saber
qual é.

O que muda em relação ao XFOIL
------------------------------

* **Velocidade:** uma polar inteira (140 α) sai em ~10 ms, contra segundos do
  XFOIL. Uma otimização de horas vira minutos.
* **Sempre converge:** a rede devolve um valor para todo α, inclusive depois do
  estol. Não há casos "sem convergir".
* **Erro:** a rede foi treinada sobre resultados do XFOIL; o erro típico é de
  poucos por cento em CL e CD dentro da faixa de treino. Ela devolve uma
  ``analysis_confidence`` (0 a 1) por ponto: perto do estol e depois dele a
  confiança cai, e é aí que o CLmax e o α de estol ficam menos certos. A
  confiança mínima e média na faixa de referência ficam nos metadados da
  polar, e uma polar com confiança média baixa na faixa de referência vem
  marcada como ``partial``.
* **Sem Mach:** o modelo é incompressível (irrelevante abaixo de Mach 0,1).
* **Sem camada-limite detalhada nem Cp do XFOIL:** ``boundary_layer`` e
  ``cp_distribution`` devolvem ``None``. As figuras de escoamento da seleção
  não são afetadas (usam o método de painéis próprio).
* **Transição forçada:** repassada à rede (``xtr_upper``/``xtr_lower``), o que
  mantém os casos de rugosidade da otimização robusta.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from core.config import RuntimeConfig, XfoilConfig
from core.logging_setup import get_logger
from xfoil.polar import Polar
from xfoil.runner import AnalysisRequest

logger = get_logger(__name__)

try:  # pragma: no cover - depende do ambiente
    import neuralfoil as _nf

    HAS_NEURALFOIL = hasattr(_nf, "get_aero_from_coordinates")
except ImportError:  # pragma: no cover
    _nf = None
    HAS_NEURALFOIL = False

MODEL_SIZES = ("xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge")

#: Confiança média mínima na faixa de referência para a polar valer como "ok".
MIN_REF_CONFIDENCE = 0.5


class NeuralFoilNotInstalled(RuntimeError):
    """O pacote ``neuralfoil`` não está instalado."""


def neuralfoil_available() -> tuple[bool, str]:
    if HAS_NEURALFOIL:
        return True, f"NeuralFoil {getattr(_nf, '__version__', '?')}"
    return False, "NeuralFoil não instalado (pip install neuralfoil)."


class _NoCache:
    """O NeuralFoil é mais rápido que ler o cache do disco; não há cache."""

    enabled = False

    def load(self, *_a, **_k):
        return None

    def store(self, *_a, **_k):
        return None

    def clear(self) -> int:
        return 0


class NeuralFoilRunner:
    """Avaliador NeuralFoil com a interface do executor do XFOIL.

    Args:
        xfoil_config: Usado para Reynolds, Ncrit e transição (os mesmos campos
            do XFOIL, para que trocar de avaliador não mude o caso analisado).
        runtime: Configuração de execução.
        model_size: Tamanho da rede (``xlarge`` é o padrão do pacote; os
            maiores são mais precisos e um pouco mais lentos).
        cancelled: Consultado entre perfis.
    """

    name = "NeuralFoil"

    def __init__(self, xfoil_config: XfoilConfig, runtime: Optional[RuntimeConfig] = None,
                 log_dir: Optional[Path | str] = None, cancelled: Optional[Callable[[], bool]] = None,
                 model_size: str = "xlarge") -> None:
        if not HAS_NEURALFOIL:
            raise NeuralFoilNotInstalled(
                "O avaliador NeuralFoil foi escolhido, mas o pacote não está instalado. "
                "Instale com 'pip install neuralfoil' ou volte o avaliador para XFOIL.")
        if model_size not in MODEL_SIZES:
            raise ValueError(f"Tamanho de modelo do NeuralFoil desconhecido: {model_size}")
        self.config = xfoil_config
        self.runtime = runtime or RuntimeConfig()
        self.cancelled = cancelled or (lambda: False)
        self.model_size = model_size
        self.cache = _NoCache()
        self.executable = f"NeuralFoil {getattr(_nf, '__version__', '?')} ({model_size})"
        self.log_dir = Path(log_dir) if log_dir else Path(self.runtime.outputs_dir) / "logs"
        logger.info("Avaliador: %s", self.executable)

    # ------------------------------------------------------------------ #
    def _alphas(self, request: AnalysisRequest) -> np.ndarray:
        an = request.analysis
        step = max(float(an.alpha_step), 1e-3)
        return np.round(np.arange(an.alpha_min, an.alpha_max + 0.5 * step, step), 6)

    def _metadata(self, request: AnalysisRequest) -> Dict[str, object]:
        xtr_top, xtr_bottom = request.effective_xtr()
        cfg, an = request.xfoil, request.analysis
        return {
            "profile": request.name(),
            "tag": request.tag,
            "evaluator": "neuralfoil",
            "neuralfoil_model": self.model_size,
            "reynolds": cfg.reynolds,
            "mach": cfg.mach,
            "ncrit": cfg.ncrit,
            "panels": None,
            "iterations": None,
            "xtr_top": xtr_top,
            "xtr_bottom": xtr_bottom,
            "alpha_min": an.alpha_min,
            "alpha_max": an.alpha_max,
            "alpha_step": an.alpha_step,
            "alpha_ref_min": an.alpha_ref_min,
            "alpha_ref_max": an.alpha_ref_max,
            "ref_statistic": an.ref_statistic,
            "bidirectional_sweep": False,
            "stall_criterion": an.stall_criterion,
            "xfoil_executable": self.executable,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": "ok",
            "nonphysical_points": 0,
        }

    def run(self, request: AnalysisRequest, use_cache: bool = True) -> Polar:  # noqa: ARG002
        """Polar do perfil pela rede neural (nunca levanta: falha vira ``status='failed'``)."""
        name = request.name()
        meta = self._metadata(request)
        alphas = self._alphas(request)
        started = time.perf_counter()
        try:
            foil = request.airfoil
            coords = foil.resample(120).coords if hasattr(foil, "resample") else foil.coords
            xtr_top, xtr_bottom = request.effective_xtr()
            out = _nf.get_aero_from_coordinates(
                coordinates=np.asarray(coords, dtype=float), alpha=alphas, Re=float(request.xfoil.reynolds),
                n_crit=float(request.xfoil.ncrit), xtr_upper=float(min(max(xtr_top, 0.0), 1.0)),
                xtr_lower=float(min(max(xtr_bottom, 0.0), 1.0)), model_size=self.model_size)
        except Exception as exc:  # noqa: BLE001
            logger.error("NeuralFoil falhou em %s: %s", name, exc)
            meta["status"] = "failed"
            return Polar(name=name, data={k: np.array([]) for k in ("alpha", "CL", "CD", "CM")},
                         metadata=meta, status="failed", messages=[f"NeuralFoil: {exc}"])

        data = {
            "alpha": alphas.astype(float),
            "CL": np.asarray(out["CL"], dtype=float).reshape(-1),
            "CD": np.asarray(out["CD"], dtype=float).reshape(-1),
            "CM": np.asarray(out["CM"], dtype=float).reshape(-1),
        }
        conf = np.asarray(out.get("analysis_confidence", np.ones_like(alphas)), dtype=float).reshape(-1)
        data["confidence"] = conf
        for src, dst in (("Top_Xtr", "Top_Xtr"), ("Bot_Xtr", "Bot_Xtr")):
            if src in out:
                data[dst] = np.asarray(out[src], dtype=float).reshape(-1)
        good = np.isfinite(data["CL"]) & np.isfinite(data["CD"]) & (data["CD"] > 0)
        data = {k: v[good] for k, v in data.items()}

        an = request.analysis
        ref = (data["alpha"] >= an.alpha_ref_min) & (data["alpha"] <= an.alpha_ref_max)
        conf_ref = data["confidence"][ref] if np.any(ref) else data["confidence"]
        meta["confidence_min"] = float(np.min(data["confidence"])) if data["confidence"].size else float("nan")
        meta["confidence_ref_mean"] = float(np.mean(conf_ref)) if conf_ref.size else float("nan")
        meta["elapsed_seconds"] = round(time.perf_counter() - started, 4)
        meta["attempts"] = 1
        polar = Polar(name=name, data=data, metadata=meta, status="ok", messages=[])
        if polar.n_points < 3:
            polar.status = "failed"
            polar.messages.append("NeuralFoil: menos de 3 pontos válidos")
        elif meta["confidence_ref_mean"] < MIN_REF_CONFIDENCE:
            polar.status = "partial"
            polar.messages.append(
                f"NeuralFoil com confiança baixa na faixa de referência "
                f"({meta['confidence_ref_mean']:.2f}): geometria fora do que a rede conhece; confira no XFOIL.")
        meta["status"] = polar.status
        return polar

    def run_batch(self, requests: Sequence[AnalysisRequest], n_workers: Optional[int] = None,  # noqa: ARG002
                  progress: Optional[Callable[[int, int, str, str], None]] = None) -> Dict[str, Polar]:
        """Avalia em série: cada perfil leva milissegundos, processos só atrasariam."""
        results: Dict[str, Polar] = {}
        total = len(requests)
        for k, req in enumerate(requests, start=1):
            if self.cancelled():
                break
            polar = self.run(req)
            results[req.name()] = polar
            if progress is not None:
                progress(k, total, req.name(), polar.status)
        return results

    def rerun_failed(self, requests: Sequence[AnalysisRequest], previous: Dict[str, Polar],
                     progress: Optional[Callable[[int, int, str, str], None]] = None) -> Dict[str, Polar]:  # noqa: ARG002
        """Nada a refazer: a rede não tem convergência para melhorar."""
        return dict(previous)

    def boundary_layer(self, *_a, **_k):
        return None

    def cp_distribution(self, *_a, **_k):
        return None


def make_runner(evaluator: str, xfoil_config: XfoilConfig, runtime: RuntimeConfig, log_dir=None,
                cancelled=None, model_size: str = "xlarge"):
    """Executor certo para o avaliador pedido (``xfoil`` ou ``neuralfoil``)."""
    if evaluator == "neuralfoil":
        return NeuralFoilRunner(xfoil_config, runtime, log_dir=log_dir, cancelled=cancelled,
                                model_size=model_size)
    from xfoil.runner import XfoilRunner

    return XfoilRunner(xfoil_config, runtime, log_dir=log_dir, cancelled=cancelled)

