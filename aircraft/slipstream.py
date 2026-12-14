r"""Esteira da hélice (disco atuador) sobre as superfícies do VLM.

Numa aeronave de AeroDesign a hélice trativa sopra a raiz da asa e, quase
sempre, a empenagem. Na corrida de decolagem, com velocidade baixa e tração
máxima, o ar dentro da esteira anda bem mais rápido que o escoamento livre:
a raiz da asa sustenta mais, o profundor ganha eficácia e a rotação muda.

Modelo (teoria da quantidade de movimento, disco atuador uniforme):

* velocidade induzida no disco, de :math:`T = 2\rho A\,v_i (V + v_i)`:

  .. math:: v_i = \tfrac12\left(-V + \sqrt{V^2 + 2T/(\rho A)}\right)

* incremento axial a uma distância :math:`x` atrás do disco (McCormick,
  *Aerodynamics of V/STOL Flight*, cap. 4), que vale :math:`v_i` no disco e
  tende a :math:`2v_i` longe dele:

  .. math:: \Delta u(x) = v_i\left(1 + \frac{x}{\sqrt{x^2 + R^2}}\right)

* contração da esteira por continuidade:
  :math:`R_s = R\sqrt{(V + v_i)/(V + \Delta u)}`;
* rotação (swirl): o torque :math:`Q = P/\Omega`, com
  :math:`P = T(V+v_i)/\eta_{perfil}`, sai na esteira como velocidade
  tangencial de circulação constante :math:`v_\theta = C/r` (com núcleo no
  cubo), :math:`C = Q/(\rho (V+v_i)\pi R^2)`; ela se desenvolve com o mesmo
  fator axial de :math:`\Delta u`.

Atrás do bordo de fuga da asa, metade do swirl é considerada recuperada pela
asa (Veldhuis, *Propeller Wing Aerodynamic Interference*, 2005), o que reduz
o efeito de rolamento no profundor.

O eixo da esteira é a linha de tração (eixo :math:`x` do corpo). Ela não se
curva com o ângulo de ataque nem com o downwash da asa: em ângulos altos a
parte da empenagem imersa fica superestimada. A borda da esteira é suavizada
em 5 % do raio para não criar degrau no lado direito do VLM.

Tudo é devolvido adimensionalizado pela velocidade do escoamento livre,
como o VLM trabalha.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

#: Rendimento de perfil das pás: P = T(V + v_i)/η. Só afeta o swirl.
PROFILE_EFFICIENCY = 0.85
#: Raio do núcleo do swirl, em fração do raio da esteira.
SWIRL_CORE_FRACTION = 0.4
#: Largura da borda suavizada da esteira, em fração do raio.
EDGE_FRACTION = 0.05


@dataclass
class Propeller:
    """Uma hélice e a condição em que ela trabalha.

    Attributes:
        x, y, z: Centro do disco [m], no referencial da aeronave.
        diameter: Diâmetro [m].
        thrust: Tração [N] na velocidade ``speed``.
        speed: Velocidade do escoamento livre [m/s].
        density: Densidade do ar [kg/m³].
        rpm: Rotação [rpm]; zero desliga o swirl.
        clockwise: Sentido de giro visto de trás (do piloto olhando para a
            frente). Horário é o usual de motores com hélice trativa comum.
        swirl: Considera a rotação da esteira.
    """

    x: float
    y: float
    z: float
    diameter: float
    thrust: float
    speed: float
    density: float = 1.225
    rpm: float = 0.0
    clockwise: bool = True
    swirl: bool = True
    #: Posição x a partir da qual a asa já endireitou parte do swirl (bordo
    #: de fuga da raiz) e a fração recuperada (Veldhuis, 2005: ~metade).
    recovery_x: float = math.inf
    swirl_recovery: float = 0.5

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def disk_area(self) -> float:
        return math.pi * self.radius ** 2

    def induced_velocity(self) -> float:
        """Velocidade induzida no disco :math:`v_i` [m/s]."""
        v = max(self.speed, 0.0)
        t = max(self.thrust, 0.0)
        return 0.5 * (-v + math.sqrt(v * v + 2.0 * t / (self.density * self.disk_area)))

    def far_wake_ratio(self) -> float:
        """Razão de pressão dinâmica no fim da esteira, :math:`((V+2v_i)/V)^2`."""
        v = max(self.speed, 1e-9)
        return ((v + 2.0 * self.induced_velocity()) / v) ** 2

    def swirl_constant(self) -> float:
        """:math:`C` de :math:`v_\\theta = C/r` na esteira desenvolvida [m²/s]."""
        if not self.swirl or self.rpm <= 0 or self.thrust <= 0:
            return 0.0
        vi = self.induced_velocity()
        power = self.thrust * (self.speed + vi) / PROFILE_EFFICIENCY
        omega = self.rpm * 2.0 * math.pi / 60.0
        torque = power / omega
        return torque / (self.density * (self.speed + vi) * math.pi * self.radius ** 2)

    def velocity(self, points: np.ndarray) -> np.ndarray:
        """Velocidade da esteira nos pontos, dividida pela velocidade livre."""
        p = np.asarray(points, float)
        out = np.zeros_like(p)
        v_inf = max(self.speed, 1e-9)
        vi = self.induced_velocity()
        if vi <= 0 or self.radius <= 0:
            return out
        r_prop = self.radius
        dx = p[:, 0] - self.x
        dy = p[:, 1] - self.y
        dz = p[:, 2] - self.z
        r = np.hypot(dy, dz)
        develop = 1.0 + dx / np.sqrt(dx * dx + r_prop * r_prop)      # 0 → 2
        du = vi * develop
        r_s = r_prop * np.sqrt((v_inf + vi) / (v_inf + du))
        inside = 0.5 * (1.0 - np.tanh((r - r_s) / (EDGE_FRACTION * r_prop)))
        out[:, 0] = du * inside / v_inf
        c = self.swirl_constant()
        if c > 0:
            # Vórtice de Lamb–Oseen/Scully: v = C·r/(r² + r_c²), C/r longe do
            # eixo e rotação de corpo rígido perto dele; r_c no cubo (raiz
            # das pás pouco carregada).
            core = SWIRL_CORE_FRACTION * r_s
            vt = c * r / (r * r + core * core)
            vt = vt * 0.5 * develop * inside / v_inf
            vt = np.where(p[:, 0] > self.recovery_x, vt * (1.0 - self.swirl_recovery), vt)
            # Horário visto de trás: ω aponta para a frente (−x); v = ω × r.
            sign = 1.0 if self.clockwise else -1.0
            with np.errstate(invalid="ignore", divide="ignore"):
                ey = np.where(r > 0, dz / np.maximum(r, 1e-12), 0.0)
                ez = np.where(r > 0, -dy / np.maximum(r, 1e-12), 0.0)
            out[:, 1] = sign * vt * ey
            out[:, 2] = sign * vt * ez
        return out

    def describe(self) -> dict:
        vi = self.induced_velocity()
        return {
            "tração [N]": self.thrust,
            "velocidade [m/s]": self.speed,
            "v induzida no disco [m/s]": vi,
            "velocidade na esteira desenvolvida [m/s]": self.speed + 2 * vi,
            "q esteira / q livre": self.far_wake_ratio(),
            "ângulo de swirl desenvolvido a 0,7R [°]": (
                math.degrees(math.atan2(self.swirl_constant() / (0.7 * self.radius), self.speed + 2 * vi))
                if self.swirl_constant() > 0 else 0.0),
        }


def slipstream_velocity(props: Sequence[Propeller], points: np.ndarray) -> np.ndarray:
    """Soma das esteiras de várias hélices nos pontos (adimensional)."""
    total = np.zeros_like(np.asarray(points, float))
    for prop in props:
        total += prop.velocity(points)
    return total


def propellers_from_config(cfg, aircraft=None, propulsion=None, speed: Optional[float] = None,
                           density: float = 1.225) -> List[Propeller]:
    """Monta as hélices a partir de ``performance.slipstream``.

    Diâmetro zero usa o da hélice do modelo elétrico; tração zero usa a do
    modelo de propulsão na velocidade de referência (ou a estática, se a
    velocidade for nula); rpm zero com o modelo elétrico usa a rotação dele.
    """
    if cfg is None or not cfg.enabled:
        return []
    v = float(speed if speed is not None else cfg.speed_ms)
    diameter = float(cfg.diameter_m)
    if diameter <= 0 and propulsion is not None:
        diameter = float(propulsion.propeller.diameter_m)
    thrust = float(cfg.thrust_n)
    rpm = float(cfg.rpm)
    if (thrust <= 0 or (rpm <= 0 and cfg.swirl)) and propulsion is not None:
        try:
            from performance.propulsion import build_thrust_model

            model = build_thrust_model(propulsion, density=density)
            if thrust <= 0:
                thrust = float(model.thrust(v)) / max(cfg.count, 1)
            if rpm <= 0 and hasattr(model, "operate"):
                op = model.operate(v)
                rpm = float(getattr(op, "rpm", 0.0) or 0.0)
        except Exception:  # noqa: BLE001 - sem modelo: fica o que veio
            pass
    if diameter <= 0 or thrust <= 0:
        return []
    rec_x = math.inf
    if aircraft is not None:
        try:
            wing = aircraft.wing
            rec_x = float(wing.position[0] + wing.sections[0].offset + wing.sections[0].chord)
        except Exception:  # noqa: BLE001
            rec_x = math.inf
    props = [Propeller(cfg.x_m, cfg.y_m, cfg.z_m, diameter, thrust, v, density, rpm,
                       cfg.rotation == "horário", cfg.swirl, rec_x)]
    if cfg.count >= 2:
        props.append(Propeller(cfg.x_m, -cfg.y_m, cfg.z_m, diameter, thrust, v, density, rpm,
                               (cfg.rotation == "horário") != cfg.counter_rotating, cfg.swirl, rec_x))
    return props


def attach_to_settings(settings, performance, speed: Optional[float] = None,
                       aircraft=None) -> List[Propeller]:
    """Liga a esteira na análise 3D quando ``performance.slipstream.enabled``.

    As hélices ficam num atributo de execução de ``settings`` (não vai para o
    YAML), que o :class:`~aircraft.analysis.AircraftAnalyzer` lê quando não
    recebe ``propellers``; passa assim por estol, efeito solo, trimagem e
    winglet sem mudar cada chamada. Use numa cópia das configurações.
    """
    cfg = getattr(performance, "slipstream", None)
    if cfg is None or not cfg.enabled:
        settings.runtime_propellers = []
        return []
    v = float(speed if speed is not None else settings.velocity_ms)
    props = propellers_from_config(cfg, aircraft=aircraft, propulsion=performance.propulsion, speed=v)
    settings.runtime_propellers = props
    return props
