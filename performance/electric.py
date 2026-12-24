r"""Propulsão elétrica: motor, hélice e bateria acoplados.

Por que acoplar
---------------

Um modelo de tração :math:`T(V)` fixo descreve o conjunto num único ponto de
operação. Na decolagem nada fica num único ponto: a velocidade cresce, a razão
de avanço da hélice cresce com ela, a hélice fica mais leve, o motor acelera, a
corrente cai — e a tração não segue nenhuma curva arbitrada, segue **o
equilíbrio entre as três peças**.

Motor
-----

Modelo de três constantes, o mesmo que qualquer bancada mede:

.. math::

    I = \frac{V_{bat} - \omega/K_v}{R_i}, \qquad
    Q_{motor} = \frac{I - I_0}{K_v}

A força contraeletromotriz :math:`\omega/K_v` é o mecanismo central: quanto mais
rápido o motor gira, menos tensão sobra para empurrar corrente, menos torque ele
faz. É o que impede a rotação de crescer sem limite.

Hélice
------

Passo fixo, por coeficientes adimensionais:

.. math::

    T = C_T(J)\,\rho\,n^{2}D^{4}, \qquad
    Q_{hélice} = \frac{C_P(J)}{2\pi}\,\rho\,n^{2}D^{5},
    \qquad J = \frac{V}{nD}

Os coeficientes caem linearmente com :math:`J` e se anulam perto do passo
geométrico adimensional :math:`p/D` — a pá deixa de ter ângulo de ataque quando
o avião alcança a velocidade que o passo "parafusa" a cada volta.

Rotação de equilíbrio
---------------------

A rotação não é escolhida: é a raiz de

.. math:: Q_{motor}(n) = Q_{hélice}(n, V)

Motor e hélice puxam em direções opostas — o torque do motor cai com a rotação,
o da hélice sobe com o quadrado dela — então a raiz existe, é única, e uma
bisseção a encontra sem risco de divergir.

Limite de potência
------------------

O regulamento do AeroDesign limita a potência elétrica de entrada. Quando o
ponto de equilíbrio ultrapassa o limite, a corrente é cortada e a rotação é
recalculada com o torque disponível — o que reproduz o que o limitador faz na
prática, em vez de simplesmente truncar a tração no fim da conta.

Bateria
-------

A tensão cai com o estado de carga, e com ela caem rotação e tração. Numa
corrida de poucos segundos o efeito é pequeno; ao longo de uma missão, não é.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from core.config import BatteryConfig, MotorConfig, PropellerConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Faixa de rotação varrida na busca do equilíbrio [rev/s].
MIN_RPS = 1.0
MAX_RPS = 500.0


class PropulsionModelError(ValueError):
    """Conjunto propulsivo mal definido ou sem ponto de equilíbrio."""


@dataclass
class OperatingPoint:
    """Estado do conjunto propulsivo em um instante.

    Attributes:
        thrust_n: Tração disponível [N], já com o fator de instalação.
        rotation_rps: Rotação da hélice [rev/s].
        rpm: Rotação em RPM.
        current_a: Corrente da bateria [A].
        voltage_v: Tensão do pacote [V].
        electric_power_w: Potência elétrica de entrada [W].
        shaft_power_w: Potência no eixo [W].
        advance_ratio: Razão de avanço :math:`J`.
        efficiency: Rendimento propulsivo :math:`TV/P_{eixo}`.
        power_limited: A potência foi cortada pelo limite do regulamento.
    """

    thrust_n: float
    rotation_rps: float
    rpm: float
    current_a: float
    voltage_v: float
    electric_power_w: float
    shaft_power_w: float
    advance_ratio: float
    efficiency: float
    power_limited: bool


class ElectricPropulsion:
    """Conjunto motor-hélice-bateria resolvido por equilíbrio de torque.

    Args:
        motor: Parâmetros do motor.
        propeller: Parâmetros da hélice.
        battery: Parâmetros da bateria.
        density: Densidade do ar [kg/m³].
    """

    def __init__(
        self,
        motor: MotorConfig,
        propeller: PropellerConfig,
        battery: BatteryConfig,
        density: float = 1.225,
    ) -> None:
        self.motor = motor
        self.propeller = propeller
        self.battery = battery
        self.density = float(density)

        self._ct0 = float(propeller.ct_static)
        self._cp0 = float(propeller.cp_static)
        #: Curva BEMT/APC que dá a **forma** de CT(J) e CP(J); o nível segue
        #: ``_ct0``/``_cp0`` (e a calibração pela bancada).
        self.curve = None
        try:
            from performance.bemt import curve_for

            self.curve = curve_for(propeller, density)
        except Exception as exc:  # noqa: BLE001 - arquivo da APC ilegível: volta ao linear
            logger.warning("Curva da hélice indisponível (%s); usando a forma linear.", exc)
        if self.curve is not None:
            self._ct0 = max(self.curve.ct_at(0.0), 1e-4)
            self._cp0 = max(self.curve.cp_at(0.0), 1e-5)
        self._calibrated = False
        self._calibrate()

    # ------------------------------------------------------------------ #
    # Calibração pela medida de bancada
    # ------------------------------------------------------------------ #
    def _calibrate(self) -> None:
        """Ajusta os coeficientes da hélice à tração estática medida.

        A forma das curvas vem da teoria; o **nível** vem da sua bancada. Sem
        esse passo, o modelo entregaria a tração de uma hélice genérica de
        mesmo diâmetro e passo, que pode errar 20 % com facilidade.

        Quando a rotação estática também foi medida, ela calibra o
        :math:`C_P` primeiro — é ela que determina o quanto a hélice carrega o
        motor —, e só então o :math:`C_T` é ajustado pela tração.
        """
        propeller = self.propeller
        if propeller.static_thrust_n <= 0:
            return

        voltage = self.voltage_at(self.battery.initial_soc)

        if propeller.static_rpm > 0:
            self._cp0 = self._cp_for_rotation(propeller.static_rpm / 60.0)
            logger.debug("CP0 calibrado para %.4f", self._cp0)
        rotation = self.operate(0.0, self.battery.initial_soc).rotation_rps

        if rotation <= 0:
            logger.warning(
                "Calibração da hélice ignorada: não há rotação de equilíbrio."
            )
            return

        # A medida de bancada é da hélice **isolada**, então ela calibra o
        # coeficiente da hélice; o fator de instalação continua se aplicando por
        # cima, porque descreve o que a aeronave tira dela depois de montada.
        # Dividir aqui pelo fator faria os dois se cancelarem, e o parâmetro
        # deixaria de ter efeito algum — que era o comportamento anterior.
        #
        # Se a sua tração foi medida com a hélice já montada no avião, a perda
        # de instalação está dentro da medida: nesse caso use fator 1.
        denominator = self.density * rotation**2 * propeller.diameter_m**4
        if denominator <= 0:
            return

        self._ct0 = float(propeller.static_thrust_n / denominator)
        self._calibrated = True
        logger.info(
            "Hélice calibrada pela bancada: CT0 = %.4f, CP0 = %.4f, rotação "
            "estática = %.0f RPM.", self._ct0, self._cp0, rotation * 60.0,
        )

    def _cp_for_rotation(self, target_rps: float) -> float:
        """``CP0`` que faz o conjunto equilibrar na rotação medida.

        Resolvido por bisseção, e não por fórmula fechada, porque o limitador
        de potência realimenta o problema: mudar o :math:`C_P` muda a rotação
        de equilíbrio, que muda o quanto o limitador precisa cortar, que muda
        a rotação de novo. Uma expressão direta ignoraria esse laço e erraria
        por dezenas de por cento quando o limitador está ativo.

        A monotonicidade é o que garante a bisseção: hélice mais pesada
        (:math:`C_P` maior) sempre gira mais devagar.
        """
        if target_rps <= 0:
            return self._cp0

        original = self._cp0
        low, high = 1e-4, 5.0

        def rotation_for(value: float) -> float:
            self._cp0 = value
            return self.operate(0.0, self.battery.initial_soc).rotation_rps

        try:
            if rotation_for(low) < target_rps:
                return original
            if rotation_for(high) > target_rps:
                return original
            for _ in range(60):
                middle = 0.5 * (low + high)
                if rotation_for(middle) > target_rps:
                    low = middle
                else:
                    high = middle
                if high - low < 1e-6:
                    break
            return 0.5 * (low + high)
        finally:
            self._cp0 = original

    # ------------------------------------------------------------------ #
    # Coeficientes da hélice
    # ------------------------------------------------------------------ #
    def _pitch_ratio(self) -> float:
        """Passo adimensional :math:`p/D`."""
        return self.propeller.pitch_m / self.propeller.diameter_m

    def thrust_coefficient(self, advance_ratio: float) -> float:
        """:math:`C_T` na razão de avanço indicada, nunca negativo."""
        if self.curve is not None:
            shape = self.curve.ct_at(advance_ratio) / max(self.curve.ct_at(0.0), 1e-9)
            return float(max(0.0, self._ct0 * shape))
        zero = self._pitch_ratio() * self.propeller.thrust_advance_factor
        if zero <= 0:
            return 0.0
        return float(max(0.0, self._ct0 * (1.0 - advance_ratio / zero)))

    def power_coefficient(self, advance_ratio: float) -> float:
        """:math:`C_P` na razão de avanço indicada.

        Não vai a zero junto com o empuxo: mesmo sem tracionar, a hélice
        continua consumindo potência para vencer o arrasto das pás. O piso de
        20 % representa essa parcela e evita que o equilíbrio de torque perca
        a raiz em velocidades altas.
        """
        if self.curve is not None:
            shape = self.curve.cp_at(advance_ratio) / max(self.curve.cp_at(0.0), 1e-9)
            return float(self._cp0 * max(0.05, shape))
        zero = self._pitch_ratio() * self.propeller.power_advance_factor
        if zero <= 0:
            return self._cp0
        decay = 1.0 - advance_ratio / zero
        return float(self._cp0 * max(0.20, decay))

    # ------------------------------------------------------------------ #
    # Motor e bateria
    # ------------------------------------------------------------------ #
    def voltage_at(self, soc_percent: float) -> float:
        """Tensão do pacote no estado de carga indicado [V]."""
        curve = np.asarray(self.battery.voltage_curve, dtype=float)
        order = np.argsort(curve[:, 0])
        soc = np.clip(soc_percent, 0.0, 100.0)
        per_cell = float(np.interp(soc, curve[order, 0], curve[order, 1]))
        return per_cell * self.battery.cells

    def _motor_torque(
        self, rotation_rps: float, voltage: float
    ) -> Tuple[float, float, bool]:
        """Torque disponível no eixo da hélice, corrente e corte de potência.

        Returns:
            Tupla ``(torque [N·m], corrente [A], limitado por potência)``.
        """
        motor = self.motor
        omega_prop = 2.0 * math.pi * rotation_rps
        omega_motor = omega_prop * motor.gear_ratio

        back_emf = omega_motor / motor.kv_rad
        resistance = motor.internal_resistance_ohm + self.battery.internal_resistance_ohm
        current = (voltage - back_emf) / max(resistance, 1e-9)
        current = max(0.0, current)

        torque_motor = max(0.0, (current - motor.no_load_current_a) / motor.kv_rad)
        # A redução multiplica o torque na mesma proporção em que divide a
        # rotação.
        return torque_motor * motor.gear_ratio, current, False

    def _propeller_torque(self, rotation_rps: float, speed: float) -> float:
        """Torque exigido pela hélice [N·m]."""
        diameter = self.propeller.diameter_m
        if rotation_rps <= 0:
            return 0.0
        advance = speed / (rotation_rps * diameter)
        power_coefficient = self.power_coefficient(advance)
        return float(
            power_coefficient / (2.0 * math.pi)
            * self.density * rotation_rps**2 * diameter**5
        )

    # ------------------------------------------------------------------ #
    def _solve_rotation(self, speed: float, voltage: float) -> Tuple[float, bool]:
        """Rotação de equilíbrio entre motor e hélice.

        A diferença ``Q_motor − Q_hélice`` é positiva em rotação baixa (o motor
        sobra) e negativa em rotação alta (a hélice pesa mais). Uma bisseção
        acha a raiz sem chute inicial e sem risco de divergir — diferente de um
        método de Newton, que numa curva com joelho pode saltar para fora da
        faixa física.

        Returns:
            Tupla ``(rotação [rev/s], limitado por potência)``.
        """
        def residual(rotation: float) -> float:
            torque, _, _ = self._motor_torque(rotation, voltage)
            return torque - self._propeller_torque(rotation, speed)

        low, high = MIN_RPS, MAX_RPS
        if residual(low) <= 0.0:
            return 0.0, False
        if residual(high) > 0.0:
            logger.warning(
                "Rotação de equilíbrio acima de %.0f rev/s; verifique Kv, "
                "diâmetro e passo da hélice.", MAX_RPS,
            )
            return high, self._motor_torque(high, voltage)[2]

        for _ in range(80):
            middle = 0.5 * (low + high)
            if residual(middle) > 0.0:
                low = middle
            else:
                high = middle
            if high - low < 1e-4:
                break

        return 0.5 * (low + high), False

    def _throttled_voltage(self, speed: float, pack_voltage: float) -> Tuple[float, bool]:
        r"""Tensão efetiva depois do limitador de potência.

        O limitador do regulamento não corta a corrente com a tensão intacta —
        ele **reduz a tensão efetiva** aplicada ao motor, que é o que um ESC faz
        por modulação de largura de pulso. A diferença não é sutil: cortar só a
        corrente deixa a força contraeletromotriz calculada com a tensão cheia,
        o equilíbrio de torque cai numa rotação baixa demais e a tração sai
        subestimada por um fator de mais de dois.

        Aqui a tensão efetiva é reduzida até que a potência de entrada do motor
        no **novo** equilíbrio iguale o limite, que é o comportamento físico.

        Returns:
            Tupla ``(tensão efetiva, foi limitado)``.
        """
        limit = self.motor.power_limit_w
        if limit <= 0:
            return pack_voltage, False

        def power_at(voltage: float) -> float:
            rotation, _ = self._solve_rotation(speed, voltage)
            if rotation <= 0:
                return 0.0
            _, current, _ = self._motor_torque(rotation, voltage)
            return current * voltage

        if power_at(pack_voltage) <= limit:
            return pack_voltage, False

        low, high = 1e-3, pack_voltage
        for _ in range(60):
            middle = 0.5 * (low + high)
            if power_at(middle) > limit:
                high = middle
            else:
                low = middle
            if high - low < 1e-4:
                break
        return 0.5 * (low + high), True

    # ------------------------------------------------------------------ #
    def operate(self, speed: float, soc_percent: float = 100.0) -> OperatingPoint:
        """Resolve o conjunto na velocidade e no estado de carga indicados.

        Args:
            speed: Velocidade de voo [m/s].
            soc_percent: Estado de carga da bateria [%].

        Returns:
            :class:`OperatingPoint` com tração, rotação, corrente e potências.
        """
        pack_voltage = self.voltage_at(soc_percent)
        speed = max(0.0, speed)
        voltage, limited = self._throttled_voltage(speed, pack_voltage)
        rotation, _ = self._solve_rotation(speed, voltage)

        if rotation <= 0:
            return OperatingPoint(
                thrust_n=0.0, rotation_rps=0.0, rpm=0.0, current_a=0.0,
                voltage_v=pack_voltage, electric_power_w=0.0, shaft_power_w=0.0,
                advance_ratio=float("inf"), efficiency=0.0, power_limited=limited,
            )

        diameter = self.propeller.diameter_m
        advance = speed / (rotation * diameter)
        thrust = (
            self.thrust_coefficient(advance)
            * self.density * rotation**2 * diameter**4
            * self.propeller.installed_efficiency
        )

        torque, motor_current, _ = self._motor_torque(rotation, voltage)
        shaft_power = torque * 2.0 * math.pi * rotation
        electric_power = motor_current * voltage
        # Num ESC ideal a potência atravessa: a corrente que sai da bateria é a
        # do motor reduzida na mesma razão em que a tensão foi cortada.
        battery_current = electric_power / max(pack_voltage, 1e-9)
        efficiency = thrust * speed / shaft_power if shaft_power > 1e-9 else 0.0

        return OperatingPoint(
            thrust_n=float(max(0.0, thrust)),
            rotation_rps=float(rotation),
            rpm=float(rotation * 60.0),
            current_a=float(battery_current),
            voltage_v=float(pack_voltage),
            electric_power_w=float(electric_power),
            shaft_power_w=float(shaft_power),
            advance_ratio=float(advance),
            efficiency=float(min(max(efficiency, 0.0), 1.0)),
            power_limited=bool(limited),
        )

    # ------------------------------------------------------------------ #
    #: Tração real / prevista, medida em voo.
    flight_factor: float = 1.0

    def thrust(self, speed, soc_percent: float = 100.0):
        """Tração disponível [N]; aceita escalar ou vetor de velocidades."""
        values = np.atleast_1d(np.asarray(speed, dtype=float))
        result = np.array(
            [self.operate(float(v), soc_percent).thrust_n for v in values]
        ) * self.flight_factor
        return result if np.ndim(speed) else float(result[0])

    def describe(self) -> dict:
        """Resumo para o relatório."""
        static = self.operate(0.0)
        cruise = self.operate(15.0)
        return {
            "Modelo": "eletromecânico (motor + hélice + bateria)",
            "Hélice": (
                f"{self.propeller.diameter_m / 0.0254:.0f}×"
                f"{self.propeller.pitch_m / 0.0254:.0f} pol"
            ),
            "Calibrada pela bancada": "sim" if self._calibrated else "não",
            "Curvas CT/CP": self.curve.source if self.curve is not None else "linear",
            "Tração estática [N]": f"{static.thrust_n:.2f}",
            "Rotação estática [RPM]": f"{static.rpm:.0f}",
            "Corrente estática [A]": f"{static.current_a:.1f}",
            "Potência elétrica estática [W]": f"{static.electric_power_w:.0f}",
            "Limitado pela potência": "sim" if static.power_limited else "não",
            "Tração a 15 m/s [N]": f"{cruise.thrust_n:.2f}",
            "Rendimento a 15 m/s": f"{cruise.efficiency:.2f}",
        }
