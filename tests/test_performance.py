"""Testes do módulo de desempenho de missão."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.config import AircraftConfig, MissionConfig, PropulsionConfig
from performance.aerodynamics import (
    AerodynamicsError,
    AircraftAerodynamics,
    ground_effect_factor,
)
from performance.atmosphere import GRAVITY, air_density, isa_conditions
from performance.payload import evaluate_mass, maximum_payload
from performance.providers import from_section_polar
from performance.propulsion import (
    PropulsionError,
    ThrustModel,
    build_thrust_model,
    load_thrust_curve,
)
from performance.takeoff import climb_rate, takeoff_run
from performance.trajectory import simulate_takeoff
from xfoil.polar import Polar


# --------------------------------------------------------------------------- #
# Apoio
# --------------------------------------------------------------------------- #


def make_linear_polar(cl_max: float = 1.9, cd0: float = 0.010) -> Polar:
    """Polar sintética com estol bem definido e polar de arrasto quadrática."""
    alpha = np.arange(-8.0, 18.01, 0.5)
    cl = 0.6 + 0.11 * alpha
    cl = np.minimum(cl, cl_max) - np.maximum(0.0, alpha - 14.0) * 0.15
    cd = cd0 + 0.012 * (cl - 0.8) ** 2 + np.maximum(0.0, alpha - 12.0) ** 2 * 0.002
    return Polar(
        "sintetico",
        {"alpha": alpha, "CL": cl, "CD": cd, "CM": -0.2 * np.ones_like(alpha)},
    )


@pytest.fixture()
def aircraft() -> AircraftConfig:
    return AircraftConfig()


@pytest.fixture()
def mission() -> MissionConfig:
    return MissionConfig()


@pytest.fixture()
def aero(aircraft):
    polar = make_linear_polar()
    return AircraftAerodynamics.from_polar(
        polar, aircraft, cl_max_section=float(np.max(polar.cl)),
        in_ground_effect=False,
    )




def providers(polar, config):
    """Fontes de coeficientes a partir de uma polar 2D."""
    aero = AircraftAerodynamics.from_polar(polar, config, in_ground_effect=False)
    return from_section_polar(aero, config), aero

# --------------------------------------------------------------------------- #
# Atmosfera
# --------------------------------------------------------------------------- #


def test_isa_ao_nivel_do_mar():
    temperature, pressure, density = isa_conditions(0.0)
    assert temperature == pytest.approx(288.15, abs=0.01)
    assert pressure == pytest.approx(101325.0, rel=1e-6)
    assert density == pytest.approx(1.225, abs=0.002)


def test_densidade_cai_com_altitude_e_com_calor():
    assert air_density(1000.0) < air_density(0.0)
    assert air_density(600.0, 15.0) < air_density(600.0, 0.0)


def test_altitude_fora_da_troposfera_falha():
    with pytest.raises(ValueError):
        isa_conditions(20000.0)


# --------------------------------------------------------------------------- #
# Propulsão
# --------------------------------------------------------------------------- #


def test_modelo_quadratico_cai_ate_zero():
    model = build_thrust_model(
        PropulsionConfig(static_thrust_n=30.0, zero_thrust_speed_ms=25.0)
    )
    assert model.thrust(0.0) == pytest.approx(30.0)
    assert model.thrust(25.0) == pytest.approx(0.0, abs=1e-9)
    # Nunca negativa acima da velocidade de tração nula.
    assert model.thrust(40.0) == 0.0
    # Monotonicamente decrescente.
    speeds = np.linspace(0, 24, 25)
    assert np.all(np.diff(model.thrust(speeds)) < 0)


def test_curva_tabelada_tem_precedencia(tmp_path):
    csv = tmp_path / "bancada.csv"
    csv.write_text("V,T\n0,40\n10,32\n20,18\n", encoding="utf-8")
    model = build_thrust_model(
        PropulsionConfig(static_thrust_n=30.0, thrust_curve_csv=str(csv))
    )
    assert model.tabulated
    assert model.thrust(0.0) == pytest.approx(40.0)
    assert model.thrust(5.0) == pytest.approx(36.0)


def test_curva_tabelada_nao_extrapola_para_cima(tmp_path):
    """Extrapolar tração é a forma mais fácil de inventar carga que não existe."""
    csv = tmp_path / "bancada.csv"
    csv.write_text("V,T\n5,30\n15,20\n", encoding="utf-8")
    _, thrusts = load_thrust_curve(csv)
    model = build_thrust_model(
        PropulsionConfig(thrust_curve_csv=str(csv))
    )
    assert model.thrust(0.0) == pytest.approx(float(thrusts[0]))
    assert model.thrust(40.0) == pytest.approx(float(thrusts[-1]))


def test_curva_com_ponto_e_virgula_e_decimal_brasileiro(tmp_path):
    csv = tmp_path / "bancada.csv"
    csv.write_text("velocidade;tracao\n0;40,5\n10;30,5\n", encoding="utf-8")
    speeds, thrusts = load_thrust_curve(csv)
    assert speeds.tolist() == [0.0, 10.0]
    assert thrusts.tolist() == [40.5, 30.5]


def test_curva_invalida_cai_no_modelo_quadratico(tmp_path):
    csv = tmp_path / "ruim.csv"
    csv.write_text("V,T\n1,2\n", encoding="utf-8")  # um ponto só
    with pytest.raises(PropulsionError):
        load_thrust_curve(csv)
    model = build_thrust_model(
        PropulsionConfig(static_thrust_n=25.0, thrust_curve_csv=str(csv))
    )
    assert not model.tabulated
    assert model.thrust(0.0) == pytest.approx(25.0)


# --------------------------------------------------------------------------- #
# Aerodinâmica 3D
# --------------------------------------------------------------------------- #


def test_clmax_da_asa_e_menor_que_o_do_perfil(aircraft):
    polar = make_linear_polar()
    section_max = float(np.max(polar.cl))
    aero = AircraftAerodynamics.from_polar(
        polar, aircraft, cl_max_section=section_max, in_ground_effect=False
    )
    assert aero.cl_max_wing < section_max
    assert aero.cl_max_wing == pytest.approx(section_max * aircraft.cl_3d_factor)


def test_arrasto_induzido_cresce_com_quadrado_do_cl(aero):
    assert float(aero.induced_drag(1.0)) == pytest.approx(
        4.0 * float(aero.induced_drag(0.5))
    )


def test_efeito_solo_reduz_o_induzido(aircraft):
    polar = make_linear_polar()
    free = AircraftAerodynamics.from_polar(polar, aircraft, in_ground_effect=False)
    ground = AircraftAerodynamics.from_polar(polar, aircraft, in_ground_effect=True)
    assert ground.induced_drag(1.0) < free.induced_drag(1.0)
    assert 0.0 < ground.ground_factor < 1.0


def test_fator_de_efeito_solo_tende_a_um_longe_do_chao():
    assert ground_effect_factor(50.0, 2.2) == pytest.approx(1.0, abs=1e-3)
    assert ground_effect_factor(0.0, 2.2) == 1.0


def test_arrasto_de_perfil_usa_o_ramo_antes_do_estol(aero):
    """A polar é dupla-valorada; só o ramo pré-estol tem sentido físico."""
    peak = int(np.argmax(aero.cl_section))
    cl_test = float(aero.cl_section[peak]) * 0.8
    cd = aero.profile_drag_at_cl(cl_test)
    assert cd < float(np.max(aero.cd_section[: peak + 1]))
    assert cd > 0


def test_velocidade_de_estol_cresce_com_a_raiz_do_peso(aero, aircraft):
    v1 = aero.stall_speed(30.0, 1.225, aircraft.wing_area_m2)
    v4 = aero.stall_speed(120.0, 1.225, aircraft.wing_area_m2)
    assert v4 == pytest.approx(2.0 * v1)


def test_polar_curta_demais_e_rejeitada(aircraft):
    polar = Polar("curto", {"alpha": [0.0], "CL": [1.0], "CD": [0.01], "CM": [0.0]})
    with pytest.raises(AerodynamicsError):
        AircraftAerodynamics.from_polar(polar, aircraft)


# --------------------------------------------------------------------------- #
# Corrida de decolagem
# --------------------------------------------------------------------------- #


def test_corrida_reproduz_solucao_analitica_sem_arrasto_nem_atrito(aircraft, mission):
    """Com tração constante e sem resistências, ``s = V_LO² / (2a)``.

    É o único caso em que a integral tem forma fechada, e serve de aferição
    independente do integrador — se ele errar aqui, erra em tudo.
    """
    polar = make_linear_polar(cd0=0.0)
    plane = AircraftConfig(
        wing_area_m2=aircraft.wing_area_m2,
        # Alongamento enorme zera o arrasto induzido, que é a única resistência
        # que sobreviveria a uma polar de arrasto nulo.
        wing_span_m=60.0,
        empty_mass_kg=4.0,
        cd0_extra=0.0,
        rolling_friction=0.0,
        ground_effect=False,
    )
    # Polar sem arrasto algum: força o balanço a ser só tração e inércia.
    polar.data["CD"] = np.zeros_like(polar.cd)
    aero = AircraftAerodynamics.from_polar(
        polar, plane, cl_max_section=float(np.max(polar.cl)), in_ground_effect=False
    )
    # Tração constante: tabela de dois pontos com o mesmo valor.
    thrust = ThrustModel(
        speeds=np.array([0.0, 100.0]),
        thrusts=np.array([40.0, 40.0]),
        static_thrust_n=40.0,
        zero_thrust_speed_ms=100.0,
        source="constante",
    )
    rules = MissionConfig(integration_steps=2000, headwind_ms=0.0)

    run = takeoff_run(aero, thrust, plane, rules, 4.0, 1.225)

    acceleration = 40.0 / 4.0
    expected = run.liftoff_speed_ms**2 / (2.0 * acceleration)
    assert run.distance_m == pytest.approx(expected, rel=1e-3)


def test_distancia_cresce_com_a_massa(aero, aircraft, mission):
    thrust = build_thrust_model(PropulsionConfig())
    distances = [
        takeoff_run(aero, thrust, aircraft, mission, mass, 1.225).distance_m
        for mass in (3.0, 5.0, 7.0, 9.0)
    ]
    assert distances == sorted(distances)


def test_vento_de_proa_encurta_a_corrida(aero, aircraft):
    thrust = build_thrust_model(PropulsionConfig())
    calm = takeoff_run(aero, thrust, aircraft, MissionConfig(headwind_ms=0.0), 6.0, 1.225)
    windy = takeoff_run(aero, thrust, aircraft, MissionConfig(headwind_ms=4.0), 6.0, 1.225)
    assert windy.distance_m < calm.distance_m
    # O vento não muda a aerodinâmica: a velocidade de rotação é a mesma.
    assert windy.liftoff_speed_ms == pytest.approx(calm.liftoff_speed_ms)


def test_altitude_alonga_a_corrida(aero, aircraft, mission):
    thrust = build_thrust_model(PropulsionConfig())
    low = takeoff_run(aero, thrust, aircraft, mission, 6.0, air_density(0.0))
    high = takeoff_run(aero, thrust, aircraft, mission, 6.0, air_density(1500.0))
    assert high.distance_m > low.distance_m


def test_tracao_insuficiente_marca_inviavel(aero, aircraft, mission):
    weak = build_thrust_model(
        PropulsionConfig(static_thrust_n=1.0, zero_thrust_speed_ms=25.0)
    )
    run = takeoff_run(aero, weak, aircraft, mission, 20.0, 1.225)
    assert not run.feasible
    assert math.isinf(run.distance_m)
    assert "aceleração" in run.reason


def test_rotacao_acima_do_estol(aero, aircraft, mission):
    thrust = build_thrust_model(PropulsionConfig())
    run = takeoff_run(aero, thrust, aircraft, mission, 6.0, 1.225)
    assert run.liftoff_speed_ms == pytest.approx(
        mission.rotation_margin * run.stall_speed_ms
    )


def test_subida_piora_com_a_carga(aero, aircraft, mission):
    thrust = build_thrust_model(PropulsionConfig())
    rates = [
        climb_rate(aero, thrust, aircraft, mission, mass, 1.225).climb_rate_ms
        for mass in (3.0, 6.0, 9.0)
    ]
    assert rates == sorted(rates, reverse=True)


# --------------------------------------------------------------------------- #
# Carga útil
# --------------------------------------------------------------------------- #


def test_carga_maxima_e_viavel_e_um_grama_a_mais_nao_e(aircraft, mission):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    thrust = build_thrust_model(PropulsionConfig())
    density = air_density(mission.altitude_m)

    result = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft, mission, density, "teste"
    )
    assert result.feasible
    assert result.payload_kg > 0

    empty = aircraft.empty_mass_kg
    tolerance = mission.payload_tolerance_kg

    _, _, ok_below, _ = evaluate_mass(
        coefficients, ceiling, free, thrust, aircraft, mission,
        empty + result.payload_kg - tolerance, density,
    )
    _, _, ok_above, _ = evaluate_mass(
        coefficients, ceiling, free, thrust, aircraft, mission,
        empty + result.payload_kg + 10 * tolerance, density,
    )
    assert ok_below
    assert not ok_above


def test_pista_maior_leva_mais_carga(aircraft):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    thrust = build_thrust_model(PropulsionConfig())

    short = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft,
        MissionConfig(runway_length_m=40.0, min_climb_rate_ms=0.0),
        1.225, "curta",
    )
    long = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft,
        MissionConfig(runway_length_m=90.0, min_climb_rate_ms=0.0),
        1.225, "longa",
    )
    assert long.payload_kg > short.payload_kg
    assert short.limiting == "pista"


def test_subida_exigente_limita_a_carga(aircraft):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    thrust = build_thrust_model(PropulsionConfig())

    lenient = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft,
        MissionConfig(min_climb_rate_ms=0.0), 1.225, "leve",
    )
    strict = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft,
        MissionConfig(min_climb_rate_ms=3.0), 1.225, "exigente",
    )
    assert strict.payload_kg < lenient.payload_kg
    assert strict.limiting == "subida"


def test_aviao_que_nao_decola_vazio_devolve_zero(aircraft):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    weak = build_thrust_model(
        PropulsionConfig(static_thrust_n=1.5, zero_thrust_speed_ms=20.0)
    )
    result = maximum_payload(
        coefficients, ceiling, free, weak, aircraft, MissionConfig(), 1.225, "fraco"
    )
    assert not result.feasible
    assert result.payload_kg == 0.0
    assert result.limiting == "inviável sem carga"
    assert result.notes


def test_teto_da_busca_e_sinalizado(aircraft):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    strong = build_thrust_model(
        PropulsionConfig(static_thrust_n=400.0, zero_thrust_speed_ms=90.0)
    )
    result = maximum_payload(
        coefficients, ceiling, free, strong, aircraft,
        MissionConfig(max_payload_kg=0.5, min_climb_rate_ms=0.0),
        1.225, "forte",
    )
    assert result.limiting == "limite da busca"
    assert any("teto" in note for note in result.notes)


def test_clmax_maior_leva_mais_carga(aircraft, mission):
    """O CLmax governa a decolagem — é o resultado que justifica o módulo."""
    thrust = build_thrust_model(PropulsionConfig())
    payloads = []
    for cl_max in (1.5, 1.9, 2.3):
        polar = make_linear_polar(cl_max=cl_max)
        free = AircraftAerodynamics.from_polar(
            polar, aircraft, cl_max_section=cl_max, in_ground_effect=False
        )
        coefficients, ceiling = from_section_polar(free, aircraft)
        payloads.append(
            maximum_payload(
                coefficients, ceiling, free, thrust, aircraft,
                MissionConfig(min_climb_rate_ms=0.0), 1.225, f"cl{cl_max}",
            ).payload_kg
        )
    assert payloads == sorted(payloads)


def test_varredura_acompanha_a_carga_maxima(aircraft, mission):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    thrust = build_thrust_model(PropulsionConfig())
    result = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft, mission, 1.225, "teste"
    )
    assert result.sweep
    loads = [p["carga_kg"] for p in result.sweep]
    assert loads == sorted(loads)
    assert max(loads) > result.payload_kg  # a curva passa do ponto de projeto
    finite = [p["distancia_m"] for p in result.sweep if math.isfinite(p["distancia_m"])]
    assert finite == sorted(finite)


def test_linha_de_tabela_tem_as_chaves_do_relatorio(aircraft, mission):
    polar = make_linear_polar()
    (coefficients, ceiling), free = providers(polar, aircraft)
    thrust = build_thrust_model(PropulsionConfig())
    row = maximum_payload(
        coefficients, ceiling, free, thrust, aircraft, mission, 1.225, "teste"
    ).to_row()
    for key in (
        "perfil", "carga_util_kg", "distancia_decolagem_m",
        "razao_subida_ms", "criterio_limitante",
    ):
        assert key in row
