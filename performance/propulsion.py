r"""Curva de tração do conjunto motor-hélice.

Duas fontes possíveis
---------------------

**Tabela medida.** É sempre preferível. Um ensaio de bancada com célula de
carga e túnel (ou um carro, ou um dia de vento estável) dá pares
:math:`(V, T)` que carregam a hélice real, o motor real e a bateria real. O
modelo lê o CSV e interpola linearmente entre os pontos.

**Modelo quadrático.** Quando só existe a tração estática, usa-se

.. math::

    T(V) = T_0 \left[1 - \left(\frac{V}{V_{T=0}}\right)^{2}\right]

com :math:`V_{T=0}` a velocidade em que a hélice deixa de tracionar — na
prática, próxima do passo geométrico multiplicado pela rotação. A forma
quadrática não é arbitrária: reproduz razoavelmente a queda de tração de uma
hélice de passo fixo na faixa de velocidades de um aeromodelo, onde a
velocidade de voo é pequena em relação à velocidade induzida no disco.

O modelo é deliberadamente **conservador nas bordas**: a tração nunca é
extrapolada acima do maior valor tabelado, e nunca fica negativa. Uma tração
extrapolada para cima seria a forma mais fácil de o programa inventar carga
útil que o avião não levanta.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from core.config import PropulsionConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)


class PropulsionError(ValueError):
    """Erro de definição da curva de tração."""


@dataclass
class ThrustModel:
    """Tração disponível em função da velocidade.

    Attributes:
        speeds: Velocidades tabeladas [m/s], crescentes. Vazio no modo
            quadrático.
        thrusts: Trações correspondentes [N].
        static_thrust_n: Tração estática do modelo quadrático [N].
        zero_thrust_speed_ms: Velocidade de tração nula do modelo quadrático.
        efficiency: Fator multiplicativo de instalação.
        source: Descrição da origem dos dados, para o relatório.
    """

    speeds: np.ndarray
    thrusts: np.ndarray
    static_thrust_n: float
    zero_thrust_speed_ms: float
    efficiency: float = 1.0
    source: str = "modelo quadrático"

    @property
    def tabulated(self) -> bool:
        """``True`` quando o modelo usa uma curva medida."""
        return self.speeds.size > 0

    def thrust(self, speed: float | np.ndarray) -> np.ndarray:
        """Tração disponível [N] na velocidade indicada.

        Args:
            speed: Velocidade verdadeira [m/s]. Aceita escalar ou vetor.

        Returns:
            Tração, nunca negativa, no mesmo formato da entrada.
        """
        v = np.atleast_1d(np.asarray(speed, dtype=float))

        if self.tabulated:
            # ``np.interp`` mantém os valores das extremidades fora da faixa,
            # em vez de extrapolar — que é exatamente o comportamento seguro.
            raw = np.interp(v, self.speeds, self.thrusts)
        else:
            ratio = v / max(self.zero_thrust_speed_ms, 1e-9)
            raw = self.static_thrust_n * (1.0 - ratio**2)

        result = np.maximum(0.0, raw * self.efficiency)
        return result if np.ndim(speed) else float(result[0])

    def describe(self) -> dict:
        """Resumo textual para o relatório."""
        return {
            "Fonte da curva": self.source,
            "Tração estática [N]": f"{float(self.thrust(0.0)):.2f}",
            "Tração a 15 m/s [N]": f"{float(self.thrust(15.0)):.2f}",
            "Fator de instalação": f"{self.efficiency:.2f}",
        }


def load_thrust_curve(path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Lê um CSV de bancada com colunas de velocidade e tração.

    Aceita cabeçalhos em português ou inglês (``V``, ``velocidade``, ``speed``;
    ``T``, ``tracao``, ``thrust``) e também um arquivo sem cabeçalho, caso em
    que assume duas colunas na ordem ``V, T``.

    Args:
        path: Caminho do CSV.

    Returns:
        Tupla ``(velocidades, trações)`` ordenada por velocidade crescente.

    Raises:
        PropulsionError: Arquivo ausente, ilegível ou com menos de dois pontos.
    """
    file = Path(path)
    if not file.is_file():
        raise PropulsionError(f"Curva de tração não encontrada: {file}")

    speed_keys = {"v", "velocidade", "speed", "v_ms", "v[m/s]"}
    thrust_keys = {"t", "tracao", "tração", "thrust", "t_n", "t[n]"}

    speeds: List[float] = []
    thrusts: List[float] = []

    text = file.read_text("utf-8-sig").splitlines()
    if not text:
        raise PropulsionError(f"Curva de tração vazia: {file}")

    delimiter = ";" if text[0].count(";") > text[0].count(",") else ","
    rows = list(csv.reader(text, delimiter=delimiter))
    header = [cell.strip().lower() for cell in rows[0]]

    if any(cell in speed_keys for cell in header):
        i_v = next(i for i, c in enumerate(header) if c in speed_keys)
        i_t = next((i for i, c in enumerate(header) if c in thrust_keys), None)
        if i_t is None:
            raise PropulsionError(f"Coluna de tração não identificada em {file}.")
        body = rows[1:]
    else:
        i_v, i_t, body = 0, 1, rows

    for row in body:
        if len(row) <= max(i_v, i_t):
            continue
        try:
            speeds.append(float(row[i_v].replace(",", ".")))
            thrusts.append(float(row[i_t].replace(",", ".")))
        except ValueError:
            continue

    if len(speeds) < 2:
        raise PropulsionError(
            f"Curva de tração precisa de ao menos dois pontos válidos: {file}"
        )

    order = np.argsort(speeds)
    return np.asarray(speeds, float)[order], np.asarray(thrusts, float)[order]


def build_thrust_model(
    config: PropulsionConfig,
    base_dir: Optional[Path | str] = None,
    density: float = 1.225,
):
    """Constrói o modelo de tração a partir da configuração.

    Usa a tabela medida quando ``thrust_curve_csv`` aponta para um arquivo
    legível; caso contrário, cai no modelo quadrático. Uma tabela ilegível gera
    aviso e **não** interrompe a execução — o cálculo segue com o modelo
    analítico, que é pior, mas o usuário fica sabendo.

    Args:
        config: Bloco de propulsão.
        base_dir: Raiz para resolver caminhos relativos.
        density: Densidade do ar, usada pelo modelo eletromecânico.

    Returns:
        :class:`ThrustModel` ou :class:`~performance.electric.ElectricPropulsion`,
        conforme ``config.model``. Ambos expõem ``thrust`` e ``describe``.
    """
    if config.model == "electric":
        from performance.electric import ElectricPropulsion

        model = ElectricPropulsion(
            config.motor, config.propeller, config.battery, density=density
        )
        model.flight_factor = float(getattr(config, "flight_factor", 1.0))
        return model

    if config.thrust_curve_csv:
        candidate = Path(config.thrust_curve_csv)
        if not candidate.is_absolute() and base_dir is not None:
            candidate = Path(base_dir) / candidate
        try:
            speeds, thrusts = load_thrust_curve(candidate)
            logger.info(
                "Curva de tração lida de %s (%d pontos, %.1f–%.1f m/s).",
                candidate, speeds.size, speeds[0], speeds[-1],
            )
            return ThrustModel(
                speeds=speeds,
                thrusts=thrusts,
                static_thrust_n=float(thrusts[0]),
                zero_thrust_speed_ms=config.zero_thrust_speed_ms,
                efficiency=config.installed_efficiency * getattr(config, "flight_factor", 1.0),
                source=f"tabela medida ({candidate.name}, {speeds.size} pontos)",
            )
        except PropulsionError as error:
            logger.warning("%s — usando o modelo quadrático.", error)

    return ThrustModel(
        speeds=np.empty(0),
        thrusts=np.empty(0),
        static_thrust_n=config.static_thrust_n,
        zero_thrust_speed_ms=config.zero_thrust_speed_ms,
        efficiency=config.installed_efficiency * getattr(config, "flight_factor", 1.0),
        source=(
            f"modelo quadrático (T0 = {config.static_thrust_n:.1f} N, "
            f"V(T=0) = {config.zero_thrust_speed_ms:.1f} m/s)"
        ),
    )
