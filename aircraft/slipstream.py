r"""Esteira da hélice (disco atuador) sobre as superfícies do VLM.

Numa aeronave de AeroDesign a hélice trativa sopra a raiz da asa e, quase
sempre, a empenagem. Na corrida de decolagem, com velocidade baixa e tração
máxima, o ar dentro da esteira anda bem mais rápido que o escoamento livre:
a raiz da asa sustenta mais, o profundor ganha eficácia e a rotação muda.

Modelo (teoria da quantidade de movimento, disco atuador uniforme; ou, com
``model = "bemt"``, as mesmas integrais com a distribuição radial da BEMT):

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

Distribuição radial (opcional): a BEMT da hélice (diâmetro, passo, pás) dá a
forma :math:`g(r/R)` da velocidade induzida axial e :math:`h(r/R)` do swirl, que
substituem o perfil uniforme e o vórtice :math:`C/r`. Tração e torque totais
continuam os mesmos do disco (as formas são normalizadas), então muda onde a
asa e o profundor recebem a esteira, não quanto ela carrega no total: pouca
velocidade perto do cubo, pico entre 0,5 e 0,8 R e zero na ponta. Na contração,
cada anel conserva a posição relativa :math:`r/R_s` e o momento angular.

Eixo curvo (``curved``): o jato sai do disco na linha de tração e vai se
alinhando com o escoamento livre conforme a velocidade de excesso diminui em
relação à cruzada: o ângulo local do eixo é
:math:`\theta(x) = \operatorname{atan}\big(V\sin\alpha / (V\cos\alpha + \Delta u(x))\big)`
(e o mesmo em :math:`\beta` no plano x-y). Atrás do bordo de fuga da asa o
eixo ainda desce com o downwash :math:`\varepsilon = d\varepsilon/d\alpha\,
(\alpha - \alpha_0)`, com :math:`d\varepsilon/d\alpha = 2a/(\pi A)`. O centro
do tubo é a integral de :math:`\tan\theta`; o excesso de velocidade aponta ao
longo do eixo. Com isso a parte da empenagem imersa deixa de ser
superestimada em α alto.

Força normal da hélice (``normal_force``): em α (ou β) o disco desvia a
componente cruzada do escoamento que passa por ele e recebe uma força normal
ao eixo, :math:`N = k_N\,\rho A (V + v_i) V \sin\alpha`, aplicada no disco
(:math:`k_N \approx 0{,}6`, de momento com recuperação parcial; De Young).
Ela soma à sustentação e, com a hélice à frente do CG, desestabiliza em
arfagem e em guinada.

Sem ``curved``, o eixo é a linha de tração (eixo :math:`x` do corpo). A borda da esteira é suavizada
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
    #: Formas radiais ``(x, g, h)`` da BEMT (:func:`performance.bemt.radial_profile`);
    #: ``None`` = disco atuador uniforme.
    radial: Optional[tuple] = None
    #: Eixo da esteira curvando com α/β e com o downwash atrás da asa.
    curved: bool = False
    alpha_deg: float = 0.0
    beta_deg: float = 0.0
    eps_gradient: float = 0.0          # dε/dα (adimensional)
    eps_alpha0: float = -2.0           # α de sustentação nula da asa [°]
    #: Ângulo de escoamento induzido pelo VLM ao longo do eixo (x absoluto,
    #: ε [rad], positivo para baixo). Quando existe, substitui a estimativa
    #: dε/dα (que só vale atrás da asa e ignora flape, torção e efeito solo).
    eps_profile: Optional[tuple] = None
    #: Força normal da hélice (somada aos coeficientes no VLM).
    normal_force: bool = False
    normal_factor: float = 0.6

    @property
    def model(self) -> str:
        return "BEMT (radial)" if self.radial is not None else "disco atuador uniforme"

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

    def axis_path(self, dx: np.ndarray):
        """Centro do tubo ``(y_c, z_c)`` e ângulos ``(θ_y, θ_z)`` [rad] do eixo
        a uma distância ``dx`` atrás do disco."""
        dx = np.asarray(dx, float)
        if not self.curved:
            z = np.zeros_like(dx)
            return self.y + z, self.z + z, z, z
        v = max(self.speed, 1e-9)
        vi = self.induced_velocity()
        a = math.radians(self.alpha_deg)
        b = math.radians(self.beta_deg)
        s_max = max(float(np.max(dx)) if dx.size else 0.0, 0.0) + 1e-6
        s = np.linspace(0.0, s_max, 400)
        du = vi * (1.0 + s / np.sqrt(s * s + self.radius ** 2))
        th_z = np.arctan2(v * math.sin(a), v * math.cos(a) + du)
        th_y = np.arctan2(v * math.sin(b), v * math.cos(a) + du)
        if self.eps_profile is not None:
            px, pe = self.eps_profile
            # Rampa de meia corda (raio) no bordo de fuga, como na estimativa.
            ramp = np.clip((self.x + s - px[2]) / max(self.radius, 1e-6) + 0.5, 0.0, 1.0) if len(px) > 2 else 1.0
            th_z = th_z - np.interp(self.x + s, px, pe, right=float(pe[-1])) * ramp
        elif self.eps_gradient > 0 and math.isfinite(self.recovery_x):
            eps = math.radians(self.eps_gradient * (self.alpha_deg - self.eps_alpha0))
            ramp = np.clip((self.x + s - self.recovery_x) / max(self.radius, 1e-6) + 0.5, 0.0, 1.0)
            th_z = th_z - eps * ramp
        zc = np.concatenate([[0.0], np.cumsum(0.5 * (np.tan(th_z[1:]) + np.tan(th_z[:-1])) * np.diff(s))])
        yc = np.concatenate([[0.0], np.cumsum(0.5 * (np.tan(th_y[1:]) + np.tan(th_y[:-1])) * np.diff(s))])
        pos = np.clip(dx, 0.0, None)
        z_at = np.interp(pos, s, zc) + np.minimum(dx, 0.0) * math.tan(th_z[0])
        y_at = np.interp(pos, s, yc) + np.minimum(dx, 0.0) * math.tan(th_y[0])
        return (self.y + y_at, self.z + z_at, np.interp(pos, s, th_y), np.interp(pos, s, th_z))

    def normal_force_coefficients(self, reference_area: float, chord: float, span: float,
                                  cg: Sequence[float]) -> dict:
        """ΔCL, ΔCD, ΔCm, ΔCY e ΔCn da força normal da hélice."""
        zero = {"cl": 0.0, "cd": 0.0, "cm": 0.0, "cy": 0.0, "cn": 0.0}
        if not self.normal_force or self.thrust <= 0 or reference_area <= 0:
            return zero
        v = max(self.speed, 1e-9)
        vi = self.induced_velocity()
        a = math.radians(self.alpha_deg)
        b = math.radians(self.beta_deg)
        # Força / (q S), com q = ½ρV².
        base = 2.0 * self.normal_factor * self.disk_area * (1.0 + vi / v) / reference_area
        fz = base * math.sin(a)
        fy = base * math.sin(b)
        rx = self.x - float(cg[0])
        out = {"cl": fz * math.cos(a), "cd": fz * math.sin(a),
               "cm": -rx * fz / max(chord, 1e-9), "cy": fy,
               "cn": (rx * fy) / max(span, 1e-9)}
        return out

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
        yc, zc, th_y, th_z = self.axis_path(dx)
        dy = p[:, 1] - yc
        dz = p[:, 2] - zc
        r = np.hypot(dy, dz)
        develop = 1.0 + dx / np.sqrt(dx * dx + r_prop * r_prop)      # 0 → 2
        du = vi * develop
        r_s = r_prop * np.sqrt((v_inf + vi) / (v_inf + du))
        inside = 0.5 * (1.0 - np.tanh((r - r_s) / (EDGE_FRACTION * r_prop)))
        xr = None
        if self.radial is not None:
            xs, g, h = self.radial
            xr = np.clip(r / np.maximum(r_s, 1e-12), 0.0, 1.0)
            du = du * np.interp(xr, xs, g)
        excess = du * inside / v_inf
        if self.curved:
            out[:, 0] = excess * np.cos(th_z) * np.cos(th_y)
            out[:, 1] = excess * np.sin(th_y)
            out[:, 2] = excess * np.sin(th_z)
        else:
            out[:, 0] = excess
        c = self.swirl_constant()
        if c > 0 and xr is not None:
            # Momento angular de cada anel conservado na contração:
            # v_θ = C·h(r/R_s)/R_s.
            vt = c * np.interp(xr, xs, h) / np.maximum(r_s, 1e-12)
            vt = vt * 0.5 * develop * inside / v_inf
            vt = np.where(p[:, 0] > self.recovery_x, vt * (1.0 - self.swirl_recovery), vt)
            sign = 1.0 if self.clockwise else -1.0
            with np.errstate(invalid="ignore", divide="ignore"):
                ey = np.where(r > 0, dz / np.maximum(r, 1e-12), 0.0)
                ez = np.where(r > 0, -dy / np.maximum(r, 1e-12), 0.0)
            out[:, 1] += sign * vt * ey
            out[:, 2] += sign * vt * ez
        elif c > 0:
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
            out[:, 1] += sign * vt * ey
            out[:, 2] += sign * vt * ez
        return out

    def describe(self) -> dict:
        vi = self.induced_velocity()
        swirl07 = 0.0
        if self.swirl_constant() > 0:
            c = self.swirl_constant()
            vt07 = (c * float(np.interp(0.7, self.radial[0], self.radial[2])) / self.radius
                    if self.radial is not None else c / (0.7 * self.radius))
            swirl07 = math.degrees(math.atan2(vt07, self.speed + 2 * vi))
        return {
            "modelo da esteira": self.model,
            "tração [N]": self.thrust,
            "velocidade [m/s]": self.speed,
            "v induzida no disco [m/s]": vi,
            "velocidade na esteira desenvolvida [m/s]": self.speed + 2 * vi,
            "q esteira / q livre": self.far_wake_ratio(),
            "ângulo de swirl desenvolvido a 0,7R [°]": swirl07,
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
    radial = None
    if getattr(cfg, "model", "disco") == "bemt":
        radial = bemt_radial(cfg, propulsion, diameter, v, density, rpm)
    curved = bool(getattr(cfg, "curved", False))
    eps_grad, alpha0 = 0.0, -2.0
    if curved and aircraft is not None:
        try:
            ar = aircraft.wing.aspect_ratio if hasattr(aircraft.wing, "aspect_ratio") else \
                aircraft.reference_span ** 2 / aircraft.reference_area
            a = 2 * math.pi * ar / (2 + math.sqrt(ar * ar + 4))
            eps_grad = 2 * a / (math.pi * ar)
        except Exception:  # noqa: BLE001
            eps_grad = 0.0
    extra = dict(radial=radial, curved=curved, eps_gradient=eps_grad, eps_alpha0=alpha0,
                 normal_force=bool(getattr(cfg, "normal_force", False)))
    props = [Propeller(cfg.x_m, cfg.y_m, cfg.z_m, diameter, thrust, v, density, rpm,
                       cfg.rotation == "horário", cfg.swirl, rec_x, **extra)]
    if cfg.count >= 2:
        props.append(Propeller(cfg.x_m, -cfg.y_m, cfg.z_m, diameter, thrust, v, density, rpm,
                               (cfg.rotation == "horário") != cfg.counter_rotating, cfg.swirl, rec_x,
                               **extra))
    return props


def bemt_radial(cfg, propulsion, diameter: float, speed: float, density: float, rpm: float):
    """Formas radiais da BEMT para a hélice da propulsão (passo, pás, corda)
    no diâmetro da esteira. Sem rpm, usa a de referência da hélice (ou 8000)."""
    from performance.bemt import radial_profile

    prop = getattr(propulsion, "propeller", None)
    pitch = float(getattr(prop, "pitch_m", 0.0) or 0.0) or 0.45 * diameter
    if prop is not None and getattr(prop, "diameter_m", 0) > 0 and abs(prop.diameter_m - diameter) > 1e-9:
        pitch = pitch * diameter / prop.diameter_m          # mantém P/D
    blades = int(getattr(prop, "blades", 2) or 2)
    chord = float(getattr(prop, "chord_scale", 1.0) or 1.0)
    n = rpm if rpm > 0 else (float(getattr(prop, "static_rpm", 0.0) or 0.0) or 8000.0)
    try:
        setup = {}
        if prop is not None and abs(getattr(prop, "diameter_m", 0) - diameter) < 1e-9:
            from performance.bemt import blade_setup

            setup = blade_setup(prop, density, None, n)
        return radial_profile(diameter, pitch, blades, n, max(speed, 0.0), density, chord, **setup)
    except Exception:  # noqa: BLE001 - BEMT falhou: volta ao disco uniforme
        return None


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
