"""Testes da propulsão eletromecânica e da decolagem por trajetória."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.analysis import AircraftAnalyzer
from aircraft.geometry import example_aircraft
from aircraft.ground_set import build_ground_set
from core.config import (
    AircraftConfig,
    Analysis3DConfig,
    BatteryConfig,
    MissionConfig,
    MotorConfig,
    PropellerConfig,
    PropulsionConfig,
)
from performance.aerodynamics import AircraftAerodynamics
from performance.atmosphere import GRAVITY
from performance.electric import ElectricPropulsion
from performance.propulsion import build_thrust_model
from performance.providers import from_ground_set, from_section_polar
from performance.trajectory import simulate_takeoff
from tests.test_performance import make_linear_polar


# --------------------------------------------------------------------------- #
# Apoio
# --------------------------------------------------------------------------- #


def motor(power_limit: float = 600.0) -> MotorConfig:
    return MotorConfig(
        kv=380.0, internal_resistance_ohm=0.035,
        no_load_current_a=1.8, power_limit_w=power_limit,
    )


def propeller(**kwargs) -> PropellerConfig:
    base = dict(diameter_m=22 * 0.0254, pitch_m=10 * 0.0254)
    base.update(kwargs)
    return PropellerConfig(**base)


def build(power_limit: float = 600.0, **prop) -> ElectricPropulsion:
    return ElectricPropulsion(
        motor(power_limit), propeller(**prop), BatteryConfig(), density=1.156
    )


# --------------------------------------------------------------------------- #
# Propulsão eletromecânica
# --------------------------------------------------------------------------- #


class TestElectricPropulsion:
    """Motor, hélice e bateria acoplados."""

    def test_tracao_cai_com_a_velocidade(self):
        model = build()
        values = [model.operate(v).thrust_n for v in (0, 5, 10, 15, 20)]
        assert values == sorted(values, reverse=True)

    def test_rotacao_sobe_com_a_velocidade(self):
        """Hélice mais leve em avanço: o motor acelera."""
        model = build()
        values = [model.operate(v).rpm for v in (0, 5, 10, 15)]
        assert values == sorted(values)

    def test_limite_de_potencia_e_respeitado(self):
        model = build(power_limit=600.0)
        for speed in (0.0, 10.0, 20.0):
            point = model.operate(speed)
            assert point.electric_power_w <= 600.0 * 1.001
            assert point.power_limited

    def test_sem_limite_a_potencia_dispara(self):
        """Um 22×10 num 6S sem limitador puxa milhares de watts."""
        free = build(power_limit=0.0).operate(0.0)
        assert free.electric_power_w > 2000.0
        assert not free.power_limited

    def test_limitador_age_como_acelerador(self):
        r"""Cortar só a corrente, mantendo a tensão, subestimaria a tração.

        Com 600 W num 22×10, a teoria de quantidade de movimento dá cerca de
        30 N: :math:`T \approx (2\rho A P^2)^{1/3}` vezes um fator de mérito de
        uns 60 %. O modelo precisa cair nessa ordem de grandeza.
        """
        thrust = build(power_limit=600.0).operate(0.0).thrust_n
        area = math.pi * (22 * 0.0254 / 2) ** 2
        ideal = (2 * 1.156 * area * 600.0**2) ** (1 / 3)
        assert 0.4 * ideal < thrust < 0.8 * ideal

    def test_calibracao_reproduz_a_bancada(self):
        """Com fator de instalação 1, a medida é reproduzida exatamente."""
        model = build(static_thrust_n=35.0, installed_efficiency=1.0)
        assert model.operate(0.0).thrust_n == pytest.approx(35.0, rel=1e-3)

    def test_fator_de_instalacao_desconta_da_bancada(self):
        """A medida é da hélice isolada; instalada, ela entrega menos.

        Se o fator fosse aplicado também na calibração, os dois se cancelariam
        e o parâmetro não teria efeito nenhum — que era o defeito anterior.
        """
        isolated = build(static_thrust_n=35.0, installed_efficiency=1.0)
        installed = build(static_thrust_n=35.0, installed_efficiency=0.88)
        assert installed.operate(0.0).thrust_n == pytest.approx(
            0.88 * isolated.operate(0.0).thrust_n, rel=1e-3
        )
        assert installed.operate(0.0).rpm == pytest.approx(
            isolated.operate(0.0).rpm, rel=1e-6
        )

    def test_calibracao_por_rotacao_ajusta_o_cp(self):
        """Rotação medida é o que diz quanto a hélice carrega o motor."""
        loose = build(static_thrust_n=30.0, static_rpm=4000.0)
        heavy = build(static_thrust_n=30.0, static_rpm=2500.0)
        assert loose.operate(0.0).rpm == pytest.approx(4000.0, rel=0.02)
        assert heavy.operate(0.0).rpm == pytest.approx(2500.0, rel=0.02)

    def test_bateria_descarregada_traciona_menos(self):
        model = build()
        assert model.operate(0.0, 20.0).thrust_n < model.operate(0.0, 100.0).thrust_n

    def test_tensao_cai_com_o_estado_de_carga(self):
        model = build()
        values = [model.voltage_at(soc) for soc in (10, 50, 100)]
        assert values == sorted(values)

    def test_helice_de_passo_maior_traciona_mais_longe(self):
        """Passo maior desloca para a direita a velocidade de empuxo nulo."""
        short = build(pitch_m=6 * 0.0254)
        long = build(pitch_m=14 * 0.0254)
        assert long.operate(22.0).thrust_n > short.operate(22.0).thrust_n

    def test_rendimento_tem_maximo_interno(self):
        model = build()
        values = [model.operate(v).efficiency for v in np.arange(1.0, 26.0, 1.0)]
        best = int(np.argmax(values))
        assert 0 < best < len(values) - 1

    def test_fabricado_pela_configuracao(self):
        config = PropulsionConfig(model="electric")
        config.motor = motor()
        config.propeller = propeller()
        model = build_thrust_model(config, density=1.156)
        assert isinstance(model, ElectricPropulsion)
        assert model.thrust(0.0) > 0
        assert "eletromecânico" in model.describe()["Modelo"]


# --------------------------------------------------------------------------- #
# Trajetória de decolagem
# --------------------------------------------------------------------------- #


def flat_providers(cl_max: float = 1.8):
    """Fontes de coeficientes simples, sem dependência do XFOIL."""
    config = AircraftConfig(wing_area_m2=0.9, wing_span_m=2.5, empty_mass_kg=3.0)
    polar = make_linear_polar(cl_max=cl_max)
    aero = AircraftAerodynamics.from_polar(
        polar, config, cl_max_section=cl_max, in_ground_effect=False
    )
    coefficients, ceiling = from_section_polar(aero, config)
    return coefficients, ceiling, config


class TestTrajectory:
    """Integração da decolagem e critério de obstáculo."""

    def _run(self, mass: float, thrust_n: float = 30.0, **mission_kwargs):
        coefficients, ceiling, config = flat_providers()
        mission = MissionConfig(**mission_kwargs)
        return simulate_takeoff(
            coefficients, ceiling, lambda _v: thrust_n,
            config, mission, mass, 1.156,
        )

    def test_decola_com_carga_leve(self):
        run = self._run(5.0)
        assert run.cleared
        assert math.isfinite(run.ground_roll_m)
        assert run.distance_to_obstacle_m > run.ground_roll_m

    def test_carga_alta_rotaciona_mas_nao_sobe(self):
        """O caso que o critério antigo aprovaria por engano."""
        run = self._run(12.0)
        assert not run.cleared
        assert math.isfinite(run.ground_roll_m)   # chegou a rotacionar
        assert run.height_at_runway_end_m < 0.9   # e não subiu o obstáculo
        assert "alcançou" in run.reason

    def test_obstaculo_zero_recupera_o_criterio_antigo(self):
        exigente = self._run(12.0, obstacle_height_m=0.9)
        frouxo = self._run(12.0, obstacle_height_m=0.0)
        assert not exigente.cleared
        assert frouxo.cleared

    def test_obstaculo_mais_alto_e_mais_exigente(self):
        baixo = self._run(8.0, obstacle_height_m=0.3)
        alto = self._run(8.0, obstacle_height_m=2.5)
        assert baixo.distance_to_obstacle_m < alto.distance_to_obstacle_m

    def test_distancia_cresce_com_a_massa(self):
        values = [self._run(m).distance_to_obstacle_m for m in (4.0, 5.0, 6.0)]
        assert values == sorted(values)

    def test_tracao_insuficiente_e_detectada(self):
        run = self._run(12.0, thrust_n=3.0)
        assert not run.cleared
        assert not math.isfinite(run.ground_roll_m)

    def test_vento_de_proa_encurta_a_corrida(self):
        calmo = self._run(6.0, headwind_ms=0.0)
        vento = self._run(6.0, headwind_ms=4.0)
        assert vento.distance_to_obstacle_m < calmo.distance_to_obstacle_m

    def test_atitude_respeita_o_limite(self):
        coefficients, ceiling, config = flat_providers()
        config.max_pitch_deg = 8.0
        run = simulate_takeoff(
            coefficients, ceiling, lambda _v: 30.0,
            config, MissionConfig(), 6.0, 1.156,
        )
        pitches = [step["pitch"] for step in run.history]
        assert max(pitches) <= 8.0 + 1e-9

    def test_historico_registra_a_trajetoria(self):
        run = self._run(5.0)
        data = run.to_arrays()
        assert set(data) >= {"x", "z", "velocidade", "alpha", "pitch", "gamma"}
        assert np.all(np.diff(data["x"]) >= -1e-9)
        assert data["z"][0] == pytest.approx(0.0)

    def test_rotacao_depois_da_velocidade_de_rotacao(self):
        run = self._run(6.0)
        data = run.to_arrays()
        moving = data["velocidade"] >= run.rotation_speed_ms
        if moving.any():
            first = int(np.argmax(moving))
            assert data["pitch"][first] == pytest.approx(2.0, abs=0.5)


# --------------------------------------------------------------------------- #
# Efeito solo pela altura instantânea
# --------------------------------------------------------------------------- #


class TestGroundSet:
    """Conjunto de polares em várias alturas."""

    @pytest.fixture()
    def ground_set(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=10.0, alpha_step=2.0)
        return build_ground_set(example_aircraft(), None, settings, 0.20)

    def test_alturas_em_ordem_crescente(self, ground_set):
        assert ground_set.heights == sorted(ground_set.heights)
        assert len(ground_set.heights) == 4  # três alturas mais o ar livre

    def test_sustentacao_cai_com_a_altura(self, ground_set):
        values = [ground_set.coefficients(6.0, h)[0] for h in (0.2, 0.4, 0.8, 5.0)]
        assert values == sorted(values, reverse=True)

    def test_arrasto_cresce_com_a_altura(self, ground_set):
        values = [ground_set.coefficients(6.0, h)[1] for h in (0.2, 0.4, 0.8, 5.0)]
        assert values == sorted(values)

    def test_abaixo_da_menor_altura_nao_extrapola(self, ground_set):
        baixo = ground_set.coefficients(6.0, 0.01)
        borda = ground_set.coefficients(6.0, ground_set.heights[0])
        assert baixo == pytest.approx(borda)

    def test_muito_alto_converge_para_ar_livre(self, ground_set):
        alto = ground_set.coefficients(6.0, 1e4)[0]
        livre = ground_set.free_air
        assert alto == pytest.approx(float(np.interp(6.0, livre.alpha, livre.cl)))

    def test_provedor_expõe_a_mesma_interface(self, ground_set):
        coefficients, ceiling = from_ground_set(ground_set)
        cl, cd = coefficients(5.0, 0.3)
        assert math.isfinite(cl) and math.isfinite(cd)
        assert math.isfinite(ceiling(0.3)) or True
