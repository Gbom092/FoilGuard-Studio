"""Testes do módulo de aeronave completa."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from aircraft.analysis import AircraftAnalyzer
from aircraft.geometry import (
    SURFACE_HTAIL,
    SURFACE_WING,
    Aircraft,
    Fuselage,
    GeometryError,
    LiftingSurface,
    Section,
    example_aircraft,
)
from aircraft.lateral import LateralAnalyzer, analyze_lateral
from aircraft.mesh import build_mesh
from aircraft.optimize import apply_variables, build_variables
from aircraft.strip import SectionData, SectionPolar, SectionPolarBank, reynolds_levels
from aircraft.vlm import VLMError, VLMSolver, horseshoe_velocity
from aircraft.xflr5 import XflrImportError, import_plane
from core.config import Analysis3DConfig, ConfigurationOptimizerConfig


# --------------------------------------------------------------------------- #
# Apoio
# --------------------------------------------------------------------------- #


def rectangular_wing(span: float = 4.0, aspect_ratio: float = 8.0,
                     n_span: int = 24, n_chord: int = 4) -> LiftingSurface:
    """Asa retangular sem torção."""
    chord = span / aspect_ratio
    return LiftingSurface(
        name="asa", kind=SURFACE_WING,
        sections=[Section(0.0, chord), Section(span / 2.0, chord)],
        n_span=n_span, n_chord=n_chord,
    )


def elliptical_wing(span: float = 4.0, root_chord: float = 0.5,
                    n_span: int = 40) -> LiftingSurface:
    """Asa de planta aproximadamente elíptica."""
    half = span / 2.0
    stations = np.linspace(0.0, half, 25)
    sections = [
        Section(float(y), float(root_chord * math.sqrt(max(1e-9, 1 - (y / half) ** 2))))
        for y in stations[:-1]
    ]
    sections.append(Section(float(half), 0.004))
    return LiftingSurface(
        name="asa", kind=SURFACE_WING, sections=sections, n_span=n_span, n_chord=4
    )


def solve(surface: LiftingSurface, alpha: float = 5.0):
    """Resolve uma asa isolada."""
    aircraft = Aircraft(name="t", surfaces=[surface])
    aircraft.validate()
    mesh = build_mesh(aircraft)
    solver = VLMSolver(
        mesh, surface.area, surface.mean_aerodynamic_chord, surface.span
    )
    return solver.solve(alpha)


def flat_polar(name: str, cl_max: float = 1.5, cd0: float = 0.012) -> SectionPolar:
    """Polar de seção sintética, monotônica até o estol."""
    alpha = np.arange(-8.0, 16.01, 0.5)
    cl = np.clip(0.3 + 0.11 * alpha, None, cl_max)
    cd = cd0 + 0.010 * (cl - 0.5) ** 2
    return SectionPolar(
        airfoil=name, reynolds=300_000.0, cl=cl, cd=cd,
        cm=-0.05 * np.ones_like(cl), cl_max=cl_max, cl_min=float(cl.min()),
    )


def bank_with(cl_max_root: float = 1.5, cl_max_tip: float = 1.5) -> SectionPolarBank:
    """Banco com dois perfis de ``clmax`` controlável."""
    return SectionPolarBank(
        {
            "RAIZ": SectionData("RAIZ", [flat_polar("RAIZ", cl_max_root)]),
            "PONTA": SectionData("PONTA", [flat_polar("PONTA", cl_max_tip)]),
        }
    )


# --------------------------------------------------------------------------- #
# Geometria
# --------------------------------------------------------------------------- #


class TestGeometry:
    """Áreas, cordas médias e validação."""

    def test_area_de_asa_retangular(self):
        wing = rectangular_wing(span=4.0, aspect_ratio=8.0)
        assert wing.area == pytest.approx(4.0 * 0.5)
        assert wing.aspect_ratio == pytest.approx(8.0)

    def test_corda_media_de_asa_retangular_e_a_propria_corda(self):
        wing = rectangular_wing()
        assert wing.mean_aerodynamic_chord == pytest.approx(0.5)

    def test_corda_media_de_asa_afilada(self):
        """Fórmula fechada do trapézio: (2/3)·c_r·(1+λ+λ²)/(1+λ)."""
        root, tip = 0.4, 0.2
        wing = LiftingSurface(
            "asa", SURFACE_WING, [Section(0.0, root), Section(1.0, tip)]
        )
        taper = tip / root
        expected = (2.0 / 3.0) * root * (1 + taper + taper**2) / (1 + taper)
        assert wing.mean_aerodynamic_chord == pytest.approx(expected, rel=1e-9)

    def test_diedro_acumula_altura(self):
        wing = LiftingSurface(
            "asa", SURFACE_WING,
            [Section(0.0, 0.3, dihedral=5.0), Section(1.0, 0.3)],
        )
        assert wing.dihedral_height(1.0) == pytest.approx(math.tan(math.radians(5.0)))
        assert wing.dihedral_height(0.0) == pytest.approx(0.0)

    def test_secoes_fora_de_ordem_sao_rejeitadas(self):
        wing = LiftingSurface(
            "asa", SURFACE_WING, [Section(1.0, 0.3), Section(0.5, 0.3)]
        )
        with pytest.raises(GeometryError):
            wing.validate()

    def test_aeronave_sem_asa_e_rejeitada(self):
        tail = LiftingSurface(
            "cauda", SURFACE_HTAIL, [Section(0.0, 0.2), Section(0.3, 0.2)]
        )
        with pytest.raises(GeometryError):
            Aircraft(surfaces=[tail]).validate()

    def test_ida_e_volta_pelo_yaml(self, tmp_path: Path):
        original = example_aircraft()
        path = original.save(tmp_path / "aviao.yaml")
        restored = Aircraft.load(path)
        assert restored.reference_area == pytest.approx(original.reference_area)
        assert restored.airfoil_names() == original.airfoil_names()
        assert len(restored.surfaces) == len(original.surfaces)

    def test_volume_de_cauda_positivo(self):
        assert example_aircraft().tail_volume() > 0

    def test_fuselagem_desestabiliza(self):
        """O momento de Munk é positivo: fuselagem sempre desestabiliza."""
        fuselage = Fuselage(length=1.0, max_width=0.12)
        assert fuselage.pitching_moment_slope(0.66, 0.30) > 0
        assert fuselage.parasite_cd(0.66) > 0


class TestMesh:
    """Discretização."""

    def test_area_dos_paineis_bate_com_a_das_faixas(self):
        mesh = build_mesh(example_aircraft())
        assert mesh.area.sum() == pytest.approx(mesh.strip_area.sum())

    def test_malha_simetrica(self):
        mesh = build_mesh(Aircraft(surfaces=[rectangular_wing()]))
        assert mesh.strip_y.sum() == pytest.approx(0.0, abs=1e-9)

    def test_ferraduras_orientadas_no_mesmo_sentido(self):
        """Se as metades tivessem sentidos opostos, a esteira se cancelaria."""
        mesh = build_mesh(Aircraft(surfaces=[rectangular_wing()]))
        assert np.all(mesh.vortex_b[:, 1] > mesh.vortex_a[:, 1])


# --------------------------------------------------------------------------- #
# VLM
# --------------------------------------------------------------------------- #


class TestVLM:
    """Aferição do solver contra resultados conhecidos."""

    def test_biot_savart_reproduz_vortice_bidimensional(self):
        a = np.array([[0.0, -1000.0, 0.0]])
        b = np.array([[0.0, 1000.0, 0.0]])
        point = np.array([[0.25, 0.0, 0.0]])
        velocity = horseshoe_velocity(point, a, b, np.array([1.0, 0.0, 0.0]))[0, 0]
        # O filamento tem 2000 m, não infinito: a diferença é de 0,03 %.
        assert velocity[2] == pytest.approx(-1.0 / (2 * math.pi * 0.25), rel=1e-3)

    def test_limite_bidimensional_da_placa_plana(self):
        """Envergadura enorme com uma ferradura: cl deve tender a 2π·sin α."""
        wing = LiftingSurface(
            "asa", SURFACE_WING,
            [Section(0.0, 1.0), Section(500.0, 1.0)],
            n_span=2, n_chord=1, symmetric=False, span_distribution="uniform",
        )
        result = solve(wing, alpha=5.0)
        assert result.cl == pytest.approx(
            2 * math.pi * math.sin(math.radians(5)), rel=5e-3
        )

    def test_asa_eliptica_tem_eficiencia_proxima_de_um(self):
        """O teste mais importante: e ≈ 1 é a assinatura do arrasto induzido correto."""
        result = solve(elliptical_wing(), alpha=5.0)
        assert result.oswald == pytest.approx(1.0, abs=0.06)

    def test_asa_retangular_e_menos_eficiente_que_a_eliptica(self):
        rectangular = solve(rectangular_wing(n_span=30), alpha=5.0)
        elliptical = solve(elliptical_wing(), alpha=5.0)
        assert rectangular.oswald < elliptical.oswald

    def test_arrasto_induzido_cresce_com_o_quadrado_do_cl(self):
        wing = rectangular_wing()
        low = solve(wing, alpha=2.0)
        high = solve(wing, alpha=4.0)
        ratio = high.cdi / low.cdi
        expected = (high.cl / low.cl) ** 2
        assert ratio == pytest.approx(expected, rel=0.05)

    def test_inclinacao_da_curva_de_sustentacao_cresce_com_o_alongamento(self):
        slopes = []
        for aspect_ratio in (4.0, 8.0, 16.0):
            wing = rectangular_wing(aspect_ratio=aspect_ratio)
            a, b = solve(wing, 0.0), solve(wing, 2.0)
            slopes.append((b.cl - a.cl) / math.radians(2.0))
        assert slopes == sorted(slopes)
        # Sempre abaixo do valor bidimensional 2π.
        assert all(s < 2 * math.pi for s in slopes)

    def test_sustentacao_e_praticamente_linear_com_alpha(self):
        wing = rectangular_wing()
        values = [solve(wing, a).cl for a in (0.0, 2.0, 4.0, 6.0)]
        differences = np.diff(values)
        # A esteira acompanha o escoamento, então a curva não é exatamente
        # reta; o desvio na faixa linear fica abaixo de 5 %.
        assert np.allclose(differences, differences[0], rtol=0.05)

    def test_distribuicao_simetrica_em_asa_simetrica(self):
        result = solve(rectangular_wing(n_span=12), alpha=5.0)
        gamma = result.strip_gamma
        assert gamma[:12] == pytest.approx(gamma[12:], rel=1e-6)

    def test_circulacao_maxima_na_raiz(self):
        """Numa asa retangular a carga é máxima no centro e cai para a ponta."""
        result = solve(rectangular_wing(n_span=20), alpha=5.0)
        half = result.strip_gamma[:20]
        assert half[0] > half[-1]
        assert np.argmax(half) < 3

    def test_convergencia_com_o_refino_da_malha(self):
        values = [solve(rectangular_wing(n_span=n), 5.0).cl for n in (12, 24, 48)]
        assert abs(values[2] - values[1]) < abs(values[1] - values[0]) + 1e-3

    def test_torcao_negativa_alivia_a_ponta(self):
        """É o mecanismo pelo qual o washout adia o estol da ponta."""
        plain = LiftingSurface(
            "asa", SURFACE_WING,
            [Section(0.0, 0.4), Section(2.0, 0.4)], n_span=20, n_chord=3,
        )
        twisted = LiftingSurface(
            "asa", SURFACE_WING,
            [Section(0.0, 0.4), Section(2.0, 0.4, twist=-4.0)], n_span=20, n_chord=3,
        )
        a = solve(plain, 6.0).strip_cl
        b = solve(twisted, 6.0).strip_cl
        assert b[19] < a[19]        # a ponta é descarregada
        # A raiz também perde um pouco — a esteira muda para toda a asa. O que
        # importa é a **redistribuição**: a ponta passa a carregar menos em
        # relação à raiz, que é o mecanismo pelo qual o washout adia o estol
        # de ponta.
        assert (b[19] / b[0]) < (a[19] / a[0])


# --------------------------------------------------------------------------- #
# Faixas viscosas
# --------------------------------------------------------------------------- #


class TestStrip:
    """Banco de polares e interpolação."""

    def test_reynolds_cobre_as_cordas_presentes(self):
        levels = reynolds_levels([0.2, 0.4], velocity=14.0, kinematic_viscosity=1.5e-5)
        assert len(levels) == 3
        low, high = 0.2 * 14.0 / 1.5e-5, 0.4 * 14.0 / 1.5e-5
        assert low / 1.07 <= levels[0] <= low            # piso da grade: cobre a menor corda
        assert high <= levels[-1] <= high * 1.07          # teto da grade: cobre a maior
        assert levels == sorted(levels)

    def test_reynolds_em_grade_fixa_reaproveitam_o_cache(self):
        a = reynolds_levels([0.2, 0.4], velocity=14.0, kinematic_viscosity=1.5e-5)
        b = reynolds_levels([0.2008, 0.3985], velocity=14.03, kinematic_viscosity=1.5e-5)
        assert a == b                                     # mudança pequena: mesmos níveis

    def test_interpolacao_em_reynolds(self):
        data = SectionData(
            "P", [flat_polar("P", cl_max=1.4), flat_polar("P", cl_max=1.8)]
        )
        data.polars[0].reynolds, data.polars[1].reynolds = 100_000.0, 400_000.0
        assert data.cl_max_at(100_000.0) == pytest.approx(1.4)
        assert data.cl_max_at(400_000.0) == pytest.approx(1.8)
        middle = data.cl_max_at(200_000.0)
        assert 1.4 < middle < 1.8

    def test_fora_da_faixa_nao_extrapola(self):
        data = SectionData("P", [flat_polar("P", 1.5)])
        assert data.cl_max_at(10.0) == pytest.approx(1.5)
        assert data.cl_max_at(1e9) == pytest.approx(1.5)

    def test_mistura_entre_perfis_vizinhos(self):
        bank = bank_with(cl_max_root=1.2, cl_max_tip=1.8)
        assert bank.cl_max("RAIZ", "PONTA", 0.0, 3e5) == pytest.approx(1.2)
        assert bank.cl_max("RAIZ", "PONTA", 1.0, 3e5) == pytest.approx(1.8)
        assert bank.cl_max("RAIZ", "PONTA", 0.5, 3e5) == pytest.approx(1.5)

    def test_perfil_ausente_cai_no_vizinho(self):
        bank = bank_with()
        assert math.isfinite(bank.cl_max("RAIZ", "INEXISTENTE", 0.5, 3e5))


# --------------------------------------------------------------------------- #
# Análise
# --------------------------------------------------------------------------- #


def wing_with_airfoils(tip_cl_max: float = 1.5, twist: float = 0.0) -> Aircraft:
    """Asa afilada com perfis nomeados nas duas pontas."""
    wing = LiftingSurface(
        "asa", SURFACE_WING,
        [
            Section(0.0, 0.35, airfoil="RAIZ"),
            Section(1.10, 0.25, twist=twist, airfoil="PONTA"),
        ],
        n_span=16, n_chord=3,
    )
    aircraft = Aircraft(name="teste", surfaces=[wing], cg_x=0.08)
    aircraft.validate()
    return aircraft


class TestAnalysis:
    """Polar 3D, estol e estabilidade."""

    def test_polar_tem_todos_os_pontos(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=8.0, alpha_step=2.0)
        polar = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(), settings
        ).run()
        assert len(polar.points) == 5
        assert polar.alpha.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0]

    def test_arrasto_e_soma_das_parcelas(self):
        settings = Analysis3DConfig(alpha_min=4.0, alpha_max=6.0, alpha_step=2.0)
        polar = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(), settings, parasite_cd=0.02
        ).run()
        for point in polar.points:
            assert point.cd == pytest.approx(
                point.cd_induced + point.cd_viscous + point.cd_parasite
            )
            assert point.cd_parasite == pytest.approx(0.02)

    def test_estol_detectado_e_localizado(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=22.0, alpha_step=1.0)
        polar = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(1.2, 1.2), settings
        ).run()
        assert math.isfinite(polar.stall_alpha)
        assert math.isfinite(polar.stall_relative)
        assert 0.0 <= polar.stall_relative <= 1.0

    def test_ponta_com_clmax_menor_estola_primeiro_na_ponta(self):
        """A verificação central do método da seção crítica."""
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=16.0, alpha_step=1.0)
        weak_tip = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(cl_max_root=1.8, cl_max_tip=1.0), settings
        ).run()
        strong_tip = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(cl_max_root=1.0, cl_max_tip=1.8), settings
        ).run()
        assert weak_tip.stall_relative > strong_tip.stall_relative

    def test_washout_empurra_o_estol_para_dentro(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=24.0, alpha_step=1.0)
        plain = AircraftAnalyzer(
            wing_with_airfoils(twist=0.0), bank_with(1.3, 1.1), settings
        ).run()
        washed = AircraftAnalyzer(
            wing_with_airfoils(twist=-6.0), bank_with(1.3, 1.1), settings
        ).run()
        assert math.isfinite(plain.stall_relative)
        assert math.isfinite(washed.stall_relative)
        assert washed.stall_relative < plain.stall_relative
        # E o estol é adiado: o washout troca CLmax por docilidade.
        assert washed.stall_alpha > plain.stall_alpha

    def test_sem_viscosidade_avisa_e_nao_detecta_estol(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=10.0, alpha_step=2.0)
        polar = AircraftAnalyzer(wing_with_airfoils(), None, settings).run()
        assert not math.isfinite(polar.stall_alpha)
        assert any("viscoso" in w for w in polar.warnings)

    def test_cg_avancado_aumenta_a_margem_estatica(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=8.0, alpha_step=2.0)
        margins = []
        for cg in (0.12, 0.06):
            plane = example_aircraft()
            plane.cg_x = cg
            margins.append(
                AircraftAnalyzer(plane, None, settings).run().static_margin
            )
        assert margins[1] > margins[0]

    def test_margem_estatica_negativa_gera_aviso(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=8.0, alpha_step=2.0)
        plane = example_aircraft()
        plane.cg_x = 0.60  # CG bem atrás do ponto neutro
        polar = AircraftAnalyzer(plane, None, settings).run()
        assert polar.static_margin < 0
        assert any("instável" in w for w in polar.warnings)

    def test_ponto_neutro_independe_do_cg(self):
        """O ponto neutro é da aeronave; só a margem depende de onde está o CG."""
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=8.0, alpha_step=2.0)
        points = []
        for cg in (0.06, 0.10):
            plane = example_aircraft()
            plane.cg_x = cg
            points.append(AircraftAnalyzer(plane, None, settings).run().neutral_point)
        assert points[0] == pytest.approx(points[1], abs=0.02)


# --------------------------------------------------------------------------- #
# XFLR5
# --------------------------------------------------------------------------- #


XFLR5_XML = """<?xml version="1.0"?>
<explane>
 <Units><length_unit_to_meter>0.001</length_unit_to_meter></Units>
 <Plane>
  <Name>Importado</Name>
  <Inertia><CoG_x>85.0</CoG_x><CoG_z>0.0</CoG_z></Inertia>
  <wing>
   <Name>Main Wing</Name><Type>MAINWING</Type><Symetric>true</Symetric>
   <Position>0.0,0.0,0.0</Position><Tilt_angle>1.0</Tilt_angle>
   <Sections>
    <Section><y_position>0</y_position><Chord>320</Chord><xOffset>0</xOffset>
     <Dihedral>2</Dihedral><Twist>0</Twist>
     <x_number_of_panels>7</x_number_of_panels><y_number_of_panels>10</y_number_of_panels>
     <Left_Side_FoilName>E423</Left_Side_FoilName>
     <Right_Side_FoilName>E423</Right_Side_FoilName></Section>
    <Section><y_position>1100</y_position><Chord>220</Chord><xOffset>50</xOffset>
     <Dihedral>2</Dihedral><Twist>-2</Twist>
     <x_number_of_panels>7</x_number_of_panels><y_number_of_panels>10</y_number_of_panels>
     <Left_Side_FoilName>E423</Left_Side_FoilName>
     <Right_Side_FoilName>NACA 2412</Right_Side_FoilName></Section>
   </Sections>
  </wing>
  <wing>
   <Name>Elevator</Name><Type>ELEVATOR</Type><Symetric>true</Symetric>
   <Position>750,0,20</Position><Tilt_angle>-1.5</Tilt_angle>
   <Sections>
    <Section><y_position>0</y_position><Chord>180</Chord>
     <Right_Side_FoilName>NACA0009</Right_Side_FoilName></Section>
    <Section><y_position>320</y_position><Chord>140</Chord><xOffset>20</xOffset>
     <Right_Side_FoilName>NACA0009</Right_Side_FoilName></Section>
   </Sections>
  </wing>
 </Plane>
</explane>"""


class TestXflr5Import:
    """Leitura de planos do XFLR5."""

    @pytest.fixture()
    def plane_file(self, tmp_path: Path) -> Path:
        path = tmp_path / "plano.xml"
        path.write_text(XFLR5_XML, encoding="utf-8")
        return path

    def test_unidades_sao_convertidas(self, plane_file):
        """Milímetros lidos como metros passariam despercebidos nos coeficientes."""
        aircraft, _ = import_plane(plane_file)
        assert aircraft.reference_span == pytest.approx(2.2, abs=1e-6)
        assert aircraft.wing.sections[0].chord == pytest.approx(0.32)

    def test_tipos_de_superficie(self, plane_file):
        aircraft, _ = import_plane(plane_file)
        assert aircraft.wing.name == "Main Wing"
        assert aircraft.horizontal_tail is not None
        assert aircraft.horizontal_tail.incidence == pytest.approx(-1.5)

    def test_perfis_e_torcao(self, plane_file):
        aircraft, warnings = import_plane(plane_file)
        assert aircraft.wing.sections[1].twist == pytest.approx(-2.0)
        assert "E423" in aircraft.airfoil_names()
        assert any("perfis diferentes" in w for w in warnings)

    def test_cg_importado(self, plane_file):
        aircraft, _ = import_plane(plane_file)
        assert aircraft.cg_x == pytest.approx(0.085)

    def test_arquivo_ausente(self, tmp_path: Path):
        with pytest.raises(XflrImportError):
            import_plane(tmp_path / "nao_existe.xml")

    def test_xml_sem_superficies(self, tmp_path: Path):
        path = tmp_path / "vazio.xml"
        path.write_text("<explane><Plane><Name>x</Name></Plane></explane>", "utf-8")
        with pytest.raises(XflrImportError):
            import_plane(path)

    def test_sem_unidade_declarada_avisa(self, tmp_path: Path):
        path = tmp_path / "sem_unidade.xml"
        path.write_text(XFLR5_XML.replace(
            "<Units><length_unit_to_meter>0.001</length_unit_to_meter></Units>", ""
        ), "utf-8")
        _, warnings = import_plane(path)
        assert any("unidade" in w for w in warnings)


# --------------------------------------------------------------------------- #
# Otimização de configuração
# --------------------------------------------------------------------------- #


class TestConfigurationVariables:
    """Montagem e aplicação das variáveis de projeto."""

    def test_torcao_da_raiz_fica_de_fora(self):
        """Torção da raiz e incidência da asa são a mesma coisa."""
        variables = build_variables(example_aircraft(), ConfigurationOptimizerConfig())
        twists = [v for v in variables if v.kind == "twist"]
        assert twists
        assert all(v.section > 0 for v in twists)

    def test_variaveis_cobrem_asa_e_profundor(self):
        variables = build_variables(example_aircraft(), ConfigurationOptimizerConfig())
        kinds = {v.kind for v in variables}
        assert "chord" in kinds
        assert "elevator" in kinds

    def test_aplicar_nao_altera_o_original(self):
        original = example_aircraft()
        config = ConfigurationOptimizerConfig()
        variables = build_variables(original, config)
        values = [v.initial + 0.01 for v in variables]
        modified = apply_variables(original, variables, values)
        assert modified is not original
        assert original.wing.sections[1].chord != modified.wing.sections[1].chord

    def test_escala_de_envergadura(self):
        original = example_aircraft()
        config = ConfigurationOptimizerConfig(
            optimize_twist=False, optimize_chord=False,
            optimize_elevator=False, optimize_span=True,
        )
        variables = build_variables(original, config)
        assert len(variables) == 1
        modified = apply_variables(original, variables, [1.10])
        assert modified.reference_span == pytest.approx(
            original.reference_span * 1.10, rel=1e-9
        )


# --------------------------------------------------------------------------- #
# Curvatura do perfil
# --------------------------------------------------------------------------- #


def naca4(m: float, p: float, t: float, n: int = 200) -> np.ndarray:
    """Coordenadas de um NACA de 4 dígitos, para conferir o alpha_L0."""
    x = (1.0 - np.cos(np.linspace(0.0, math.pi, n))) / 2.0
    camber = np.where(
        x < p,
        m / max(p, 1e-9) ** 2 * (2 * p * x - x**2),
        m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2),
    )
    thickness = 5 * t * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
        + 0.2843 * x**3 - 0.1015 * x**4
    )
    upper = np.column_stack([x, camber + thickness])
    lower = np.column_stack([x, camber - thickness])
    return np.vstack([upper[::-1], lower[1:]])


class TestCamber:
    """A curvatura do perfil entrando no método de vórtices."""

    def test_alpha_l0_bate_com_a_teoria_de_perfil_fino(self):
        from xfoil.geometry import Airfoil

        casos = (
            ("NACA0012", (0.0, 0.3, 0.12), 0.0),
            ("NACA2412", (0.02, 0.4, 0.12), -2.1),
            ("NACA4412", (0.04, 0.4, 0.12), -4.1),
        )
        for nome, (m, p, t), esperado in casos:
            valor = Airfoil(nome, naca4(m, p, t)).zero_lift_angle()
            assert valor == pytest.approx(esperado, abs=0.15)

    def test_perfil_sem_curvatura_nao_muda_nada(self):
        aeronave = Aircraft(surfaces=[rectangular_wing(n_span=8, n_chord=3)])
        plana = build_mesh(aeronave)
        cambada = build_mesh(aeronave, {"": 0.0})
        assert np.allclose(plana.normal, cambada.normal)

    def test_curvatura_entra_como_torcao_efetiva(self):
        """Regressão: sem isto o CL de uma asa cambada sai baixo demais."""
        aeronave = Aircraft(surfaces=[rectangular_wing(n_span=10, n_chord=4)])
        nome = aeronave.wing.sections[0].airfoil
        plana = solve_aircraft(aeronave)
        malha = build_mesh(aeronave, {nome: -3.0})
        asa = aeronave.wing
        solver = VLMSolver(
            malha, asa.area, asa.mean_aerodynamic_chord, asa.span,
            cg=(aeronave.cg_x, 0.0, aeronave.cg_z),
        )
        cambada = solver.solve(4.0)
        assert cambada.cl > plana.cl
        # Três graus de curvatura equivalem a três graus de ângulo de ataque.
        deslocada = solve_aircraft(aeronave, alpha=7.0)
        assert cambada.cl == pytest.approx(deslocada.cl, rel=0.02)

    def test_alpha_l0_da_polar_tem_preferencia(self):
        """A polar inclui a camada limite; a geometria é o recurso."""
        from aircraft.strip import SectionPolar

        alpha = np.array([-4.0, 0.0, 4.0, 8.0])
        polar = SectionPolar(
            airfoil="P", reynolds=3e5,
            cl=np.array([-0.2, 0.2, 0.6, 1.0]),
            cd=np.full(4, 0.01), cm=np.zeros(4),
            cl_max=1.0, cl_min=-0.2, alpha=alpha,
        )
        assert polar.zero_lift_angle == pytest.approx(-2.0, abs=1e-9)

    def test_polar_que_nao_cruza_zero_nao_extrapola(self):
        from aircraft.strip import SectionPolar

        polar = SectionPolar(
            airfoil="P", reynolds=3e5,
            cl=np.array([0.3, 0.6, 0.9]), cd=np.full(3, 0.01),
            cm=np.zeros(3), cl_max=0.9, cl_min=0.3,
            alpha=np.array([0.0, 4.0, 8.0]),
        )
        assert polar.zero_lift_angle == 0.0


# --------------------------------------------------------------------------- #
# Estabilidade látero-direcional
# --------------------------------------------------------------------------- #


def lateral_case(
    dihedral: float = 0.0,
    fin_height: float = 0.0,
    fin_x: float = 1.20,
    cg_x: float = 0.20,
    n_span: int = 16,
) -> Aircraft:
    """Asa reta, opcionalmente com diedro e com uma deriva atrás do CG."""
    wing = LiftingSurface(
        "asa", SURFACE_WING,
        [
            Section(0.0, 0.65, dihedral=dihedral, airfoil="R"),
            Section(1.25, 0.65, dihedral=dihedral, airfoil="R"),
        ],
        n_span=n_span, n_chord=4,
    )
    surfaces = [wing]
    if fin_height > 0:
        surfaces.append(
            LiftingSurface(
                "deriva", "vtail",
                [Section(0.0, 0.30, airfoil="R"),
                 Section(fin_height, 0.25, airfoil="R")],
                position=(fin_x, 0.0, 0.0), symmetric=False,
                n_span=5, n_chord=4,
            )
        )
    aircraft = Aircraft(name="lateral", surfaces=surfaces, cg_x=cg_x)
    aircraft.validate()
    return aircraft


class TestLateralStability:
    """Derivadas látero-direcionais, conferidas contra o que a física exige."""

    def test_asa_reta_sem_diedro_nao_tem_efeito_diedro(self):
        r"""Regressão: a esteira alinhada com a derrapagem inventava Cl_beta.

        Com a esteira seguindo o escoamento derrapado, os filamentos livres
        passavam raspando os pontos de controle de trás e apareciam alguns
        centésimos de ``Cl_beta`` numa asa que, por construção, não tem
        nenhum — e o valor mudava conforme a malha refinava, em vez de
        convergir. A esteira alinhada com o eixo ``x`` elimina isso.
        """
        valores = [
            analyze_lateral(lateral_case(n_span=n), 4.0).cl_beta
            for n in (8, 16, 24)
        ]
        for valor in valores:
            assert abs(valor) < 1e-6

    def test_diedro_estabiliza_em_rolamento(self):
        """``Cl_beta`` negativo e proporcional ao diedro."""
        valores = [analyze_lateral(lateral_case(d), 4.0).cl_beta for d in (3, 6, 9)]
        assert all(v < 0 for v in valores)
        assert valores[1] == pytest.approx(2 * valores[0], rel=0.05)
        assert valores[2] == pytest.approx(3 * valores[0], rel=0.05)

    def test_deriva_atras_do_cg_da_estabilidade_direcional(self):
        sem = analyze_lateral(lateral_case(), 4.0)
        com = analyze_lateral(lateral_case(fin_height=0.35), 4.0)
        assert sem.cn_beta == pytest.approx(0.0, abs=2e-3)
        assert com.cn_beta > 0.01
        assert com.cy_beta < 0.0

    def test_braco_maior_da_mais_estabilidade_direcional(self):
        curto = analyze_lateral(lateral_case(fin_height=0.30, fin_x=0.6), 4.0)
        longo = analyze_lateral(lateral_case(fin_height=0.30, fin_x=1.4), 4.0)
        assert longo.cn_beta > curto.cn_beta > 0

    def test_deriva_a_frente_do_cg_desestabiliza(self):
        """O caso do endplate montado à frente: o sinal precisa inverter."""
        frente = analyze_lateral(
            lateral_case(fin_height=0.35, fin_x=0.0, cg_x=0.60), 4.0
        )
        assert frente.cn_beta < 0
        assert not frente.directionally_stable

    def test_amortecimento_em_rolamento_e_negativo_e_converge(self):
        valores = [
            analyze_lateral(lateral_case(n_span=n), 4.0).cl_p for n in (8, 16, 24)
        ]
        assert all(v < -0.2 for v in valores)
        assert max(valores) - min(valores) < 0.02

    def test_guinada_gera_rolamento(self):
        """``Cl_r`` positivo: a asa que avança sustenta mais.

        Ele só aparece porque a força de Kutta-Joukowski usa a velocidade
        incidente com a rotação. Com o escoamento não perturbado puro, uma
        asa sem torção daria ``Cl_r`` exatamente zero.
        """
        assert analyze_lateral(lateral_case(), 4.0).cl_r > 0.01

    def test_derrapagem_e_antissimetrica(self):
        """Espelhar a derrapagem tem de espelhar a resposta, e só."""
        aircraft = lateral_case(dihedral=4.0, fin_height=0.30)
        mesh = build_mesh(aircraft)
        solver = VLMSolver(
            mesh, aircraft.reference_area, aircraft.reference_chord,
            aircraft.reference_span, cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
        )
        mais = solver.solve(4.0, +3.0)
        menos = solver.solve(4.0, -3.0)
        assert mais.cl == pytest.approx(menos.cl, rel=1e-9)
        assert mais.cy == pytest.approx(-menos.cy, abs=1e-12)
        assert mais.croll == pytest.approx(-menos.croll, abs=1e-12)
        assert mais.cn == pytest.approx(-menos.cn, abs=1e-12)

    def test_avisos_apontam_o_problema(self):
        frente = analyze_lateral(
            lateral_case(fin_height=0.35, fin_x=0.0, cg_x=0.60), 4.0
        )
        assert any("instável" in aviso for aviso in frente.warnings())

    def test_varredura_confirma_a_reta_perto_da_origem(self):
        """A derivada é a tangente: as duas têm de coincidir em beta pequeno."""
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        derivadas = analisador.evaluate(4.0)
        varredura = analisador.sweep(
            4.0, beta_max=10.0, beta_step=2.5, derivatives=derivadas
        )
        for beta, cn in zip(varredura.beta, varredura.cn):
            if beta == 0:
                assert cn == pytest.approx(0.0, abs=1e-12)
                continue
            tangente = derivadas.cn_beta * math.radians(beta)
            assert cn == pytest.approx(tangente, rel=0.05)

    def test_varredura_detecta_onde_a_reta_deixa_de_valer(self):
        """Em derrapagem grande a curva se afasta da tangente, por cos(beta)."""
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        varredura = analisador.sweep(4.0, beta_max=40.0, beta_step=2.0)
        assert 5.0 < varredura.linear_limit_deg < 40.0
        distante = float(varredura.cn[-1])
        tangente = varredura.derivatives.cn_beta * math.radians(
            float(varredura.beta[-1])
        )
        assert abs(distante) < abs(tangente)

    def test_varredura_e_o_sinal_da_derivada_concordam(self):
        """Uma aeronave estável tem de guinar contra a derrapagem em toda a faixa."""
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35, dihedral=4.0))
        varredura = analisador.sweep(4.0, beta_max=20.0, beta_step=5.0)
        assert all(valor >= -1e-12 for valor in varredura.cn)
        assert all(valor <= 1e-12 for valor in varredura.croll)
        assert all(valor <= 1e-12 for valor in varredura.cy)

    def test_vento_de_traves_vira_derrapagem_geometrica(self):
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        caso = analisador.crosswind(4.0, crosswind_ms=4.0, speed_ms=12.0)
        assert caso.beta_deg == pytest.approx(
            math.degrees(math.atan2(4.0, 12.0)), rel=1e-9
        )
        # Aeronave estável: guina contra o vento e rola para longe dele.
        assert caso.yaw_moment_nm > 0
        assert caso.roll_moment_nm < 0
        assert caso.side_force_n < 0

    def test_vento_mais_forte_pede_mais_leme(self):
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        fraco = analisador.crosswind(4.0, crosswind_ms=2.0, speed_ms=12.0)
        forte = analisador.crosswind(4.0, crosswind_ms=6.0, speed_ms=12.0)
        assert forte.beta_deg > fraco.beta_deg
        assert forte.yaw_moment_nm > fraco.yaw_moment_nm

    def test_velocidade_maior_reduz_a_derrapagem(self):
        """O mesmo vento incomoda menos quanto mais rápido se rotaciona."""
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        devagar = analisador.crosswind(4.0, crosswind_ms=4.0, speed_ms=8.0)
        depressa = analisador.crosswind(4.0, crosswind_ms=4.0, speed_ms=18.0)
        assert depressa.beta_deg < devagar.beta_deg

    def test_derrapagem_fora_da_faixa_linear_avisa(self):
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        caso = analisador.crosswind(
            4.0, crosswind_ms=8.0, speed_ms=10.0, linear_limit_deg=10.0,
        )
        assert not caso.within_linear
        assert any("faixa" in aviso for aviso in caso.warnings())

    def test_velocidade_nula_e_recusada(self):
        analisador = LateralAnalyzer(lateral_case(fin_height=0.35))
        with pytest.raises(ValueError, match="positiva"):
            analisador.crosswind(4.0, crosswind_ms=4.0, speed_ms=0.0)

    def test_contribuicao_por_superficie_soma_o_total(self):
        derivadas = analyze_lateral(lateral_case(fin_height=0.35), 4.0)
        assert derivadas.shares
        total = sum(s.cn_beta for s in derivadas.shares)
        assert total == pytest.approx(derivadas.cn_beta, rel=1e-6)


# --------------------------------------------------------------------------- #
# Superfícies verticais e junções
# --------------------------------------------------------------------------- #


def wing_with_endplates(
    height: float = 0.30, n_span: int = 6, root_z: float = 0.0
) -> Aircraft:
    """Asa com um par de *endplates* nas pontas.

    ``root_z`` desce a raiz do *endplate*: com valor negativo ele atravessa o
    plano da asa, ficando parte acima e parte abaixo — a configuração real de
    quem usa a deriva como placa de ponta.
    """
    wing = LiftingSurface(
        "asa", SURFACE_WING,
        [Section(0.0, 0.65, airfoil="RAIZ"), Section(1.25, 0.65, airfoil="RAIZ")],
        n_span=14, n_chord=3,
    )
    endplate = LiftingSurface(
        "endplate", "vtail",
        [Section(0.0, 0.65, airfoil="RAIZ"), Section(height, 0.50, airfoil="RAIZ")],
        position=(0.0, 1.25, root_z), symmetric=True, n_span=n_span, n_chord=3,
    )
    aircraft = Aircraft(name="endplate", surfaces=[wing, endplate], cg_x=0.15)
    aircraft.validate()
    return aircraft


class TestVerticalSurfaces:
    """Derivas, *endplates* e as junções que eles criam."""

    def test_endplate_simetrico_nao_gera_paineis_coincidentes(self):
        """A causa exata de uma matriz de influência singular."""
        mesh = build_mesh(wing_with_endplates())
        controls = np.round(mesh.control, 9)
        unique = np.unique(controls, axis=0)
        assert unique.shape[0] == controls.shape[0]

    def test_endplate_fica_nas_duas_pontas(self):
        mesh = build_mesh(wing_with_endplates())
        vertical_y = mesh.strip_y[mesh.strip_vertical]
        assert vertical_y.min() == pytest.approx(-1.25)
        assert vertical_y.max() == pytest.approx(+1.25)

    def test_deriva_central_nao_e_duplicada(self):
        """Espelhar uma deriva sobre a linha de centro daria duas cópias iguais."""
        wing = rectangular_wing(n_span=8, n_chord=2)
        fin = LiftingSurface(
            "deriva", "vtail",
            [Section(0.0, 0.20), Section(0.25, 0.15)],
            position=(0.8, 0.0, 0.0), symmetric=True, n_span=4, n_chord=2,
        )
        aircraft = Aircraft(surfaces=[wing, fin])
        aircraft.validate()
        mesh = build_mesh(aircraft)
        controls = np.round(mesh.control, 9)
        assert np.unique(controls, axis=0).shape[0] == controls.shape[0]

    def test_solucao_e_estavel_com_a_malha(self):
        """Sem o núcleo dos filamentos, este resultado oscilava e trocava de sinal."""
        values = [
            solve_aircraft(wing_with_endplates(n_span=n)).cl for n in (6, 12, 20)
        ]
        assert all(v > 0.2 for v in values)
        assert max(values) - min(values) < 0.05

    def test_endplate_reduz_o_arrasto_induzido(self):
        """O efeito físico de um endplate: menos CDi para o mesmo CL."""
        plain = solve_aircraft(
            Aircraft(surfaces=[wing_with_endplates().surfaces[0]])
        )
        with_endplate = solve_aircraft(wing_with_endplates(height=0.40))
        assert (with_endplate.cdi / with_endplate.cl**2) < (plain.cdi / plain.cl**2)

    def test_endplate_que_cruza_o_plano_da_asa_nao_explode_o_cdi(self):
        r"""Regressão: o corte de ramo do ``arctan2`` na folha de Trefftz.

        Com o *endplate* atravessando o plano da asa, cada faixa da asa fica
        "cruzada" pelo trecho vertical da esteira, e o ângulo subtendido era
        calculado como diferença de dois ``arctan2`` em lados opostos do corte
        de ramo. Sobrava um :math:`2\pi`: o trecho passava a induzir uma
        velocidade enorme sobre a asa inteira, o CDi subia duas ordens de
        grandeza e o fator de Oswald caía para centésimos — enquanto o CL,
        que não usa o plano de Trefftz, continuava perfeitamente normal.
        """
        acima = solve_aircraft(wing_with_endplates(height=0.40))
        cruzado = solve_aircraft(
            wing_with_endplates(height=0.40, root_z=-0.20)
        )
        assert cruzado.cdi == pytest.approx(acima.cdi, rel=0.6)
        assert 0.5 < cruzado.oswald < 2.5

    def test_folha_de_esteira_e_simetrica_entre_os_dois_lados(self):
        """Os dois *endplates* devem induzir a mesma velocidade na raiz."""
        from aircraft.vlm import _sheet_velocity

        root = np.array([[0.0, 0.0]])
        esquerdo = _sheet_velocity(
            root, np.array([-1.25, -0.03]), np.array([-1.25, 0.03]), 1.0
        )
        direito = _sheet_velocity(
            root, np.array([+1.25, -0.03]), np.array([+1.25, 0.03]), -1.0
        )
        # Espelhar inverte ``v_y`` e preserva ``v_z``.
        assert esquerdo[0, 1] == pytest.approx(direito[0, 1], abs=1e-12)
        assert abs(esquerdo[0, 1]) < 0.01

    def test_endplate_maior_carrega_mais(self):
        low = solve_aircraft(wing_with_endplates(height=0.10)).cl
        high = solve_aircraft(wing_with_endplates(height=0.50)).cl
        assert high > low

    def test_solucao_implausivel_e_rejeitada(self):
        """Melhor um erro claro do que uma polar contaminada em silêncio."""
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=4.0, alpha_step=2.0)
        analyzer = AircraftAnalyzer(wing_with_endplates(), bank_with(), settings)
        analyzer.IMPLAUSIBLE_CL = 0.01  # força a detecção
        with pytest.raises(VLMError, match="cl local"):
            analyzer.run()

    def test_matriz_singular_gera_erro_explicativo(self):
        """Duas superfícies exatamente sobrepostas."""
        wing = rectangular_wing(n_span=6, n_chord=2)
        clone = rectangular_wing(n_span=6, n_chord=2)
        clone.name = "copia"
        aircraft = Aircraft(surfaces=[wing, clone])
        aircraft.validate()
        mesh = build_mesh(aircraft)
        solver = VLMSolver(mesh, wing.area, wing.mean_aerodynamic_chord, wing.span)
        with pytest.raises(VLMError, match="singular"):
            solver.solve(5.0)


def solve_aircraft(aircraft: Aircraft, alpha: float = 6.0):
    """Resolve uma aeronave inteira e devolve a solução do VLM."""
    mesh = build_mesh(aircraft)
    wing = aircraft.wing
    return VLMSolver(
        mesh, wing.area, wing.mean_aerodynamic_chord, wing.span,
        cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
    ).solve(alpha)


FLYING_WING_XML = """<?xml version="1.0"?>
<explane><Units><length_unit_to_meter>0.001</length_unit_to_meter></Units><Plane>
<Name>aviao_teste</Name><Inertia><CoG_x>300</CoG_x></Inertia>
 <wing><Name>Main Wing</Name><Type>MAINWING</Type><Symetric>true</Symetric>
  <Position>0,0,0</Position><Tilt_angle>2</Tilt_angle>
  <Sections>
   <Section><y_position>0</y_position><Chord>800</Chord><Twist>0</Twist>
    <Right_Side_FoilName>E325</Right_Side_FoilName>
    <y_number_of_panels>12</y_number_of_panels>
    <x_number_of_panels>6</x_number_of_panels></Section>
   <Section><y_position>1250</y_position><Chord>450</Chord><xOffset>300</xOffset>
    <Twist>-2</Twist><Right_Side_FoilName>E325</Right_Side_FoilName>
    <y_number_of_panels>12</y_number_of_panels>
    <x_number_of_panels>6</x_number_of_panels></Section>
  </Sections></wing>
 <wing><Name>Fin dir</Name><Type>FIN</Type><isFin>true</isFin>
  <Symetric>true</Symetric><isDoubleFin>false</isDoubleFin><isSymFin>false</isSymFin>
  <Position>500,1250,0</Position>
  <Sections>
   <Section><y_position>0</y_position><Chord>300</Chord>
    <Right_Side_FoilName>NACA0009</Right_Side_FoilName>
    <y_number_of_panels>5</y_number_of_panels>
    <x_number_of_panels>3</x_number_of_panels></Section>
   <Section><y_position>180</y_position><Chord>220</Chord><xOffset>40</xOffset>
    <Right_Side_FoilName>NACA0009</Right_Side_FoilName>
    <y_number_of_panels>5</y_number_of_panels>
    <x_number_of_panels>3</x_number_of_panels></Section>
  </Sections></wing>
 <wing><Name>Fin esq</Name><Type>FIN</Type><isFin>true</isFin>
  <Symetric>true</Symetric><isDoubleFin>false</isDoubleFin><isSymFin>false</isSymFin>
  <Position>500,-1250,0</Position>
  <Sections>
   <Section><y_position>0</y_position><Chord>300</Chord>
    <Right_Side_FoilName>NACA0009</Right_Side_FoilName>
    <y_number_of_panels>5</y_number_of_panels>
    <x_number_of_panels>3</x_number_of_panels></Section>
   <Section><y_position>180</y_position><Chord>220</Chord><xOffset>40</xOffset>
    <Right_Side_FoilName>NACA0009</Right_Side_FoilName>
    <y_number_of_panels>5</y_number_of_panels>
    <x_number_of_panels>3</x_number_of_panels></Section>
  </Sections></wing>
</Plane></explane>"""


class TestFlyingWingWithFins:
    """Asa voadora com fins de ponta — a configuração que quebrava o solver."""

    @pytest.fixture()
    def plane(self, tmp_path: Path) -> Aircraft:
        path = tmp_path / "aviao_teste.xml"
        path.write_text(FLYING_WING_XML, encoding="utf-8")
        aircraft, _ = import_plane(path)
        return aircraft

    def test_fins_declaradas_separadamente_nao_sao_espelhadas(self, plane):
        """``Symetric=true`` numa fin do XFLR5 não significa espelhar em y."""
        fins = [s for s in plane.surfaces if s.kind == "vtail"]
        assert len(fins) == 2
        assert not any(f.symmetric for f in fins)
        assert sorted(round(f.position[1], 3) for f in fins) == [-1.25, 1.25]

    def test_malha_sem_paineis_coincidentes(self, plane):
        mesh = build_mesh(plane)
        controls = np.round(mesh.control, 9)
        assert np.unique(controls, axis=0).shape[0] == controls.shape[0]

    def test_resolve_e_da_resultado_plausivel(self, plane):
        result = solve_aircraft(plane, alpha=6.0)
        assert 0.2 < result.cl < 1.2
        assert 0.0 < result.cdi < 0.1
        assert np.max(np.abs(result.strip_cl)) < 2.5

    def test_fin_declarada_como_par_vira_duas(self, tmp_path: Path):
        """``isDoubleFin`` é o marcador que realmente pede espelhamento."""
        path = tmp_path / "par.xml"
        path.write_text(
            FLYING_WING_XML
            .replace("<isDoubleFin>false</isDoubleFin>", "<isDoubleFin>true</isDoubleFin>", 1),
            encoding="utf-8",
        )
        aircraft, _ = import_plane(path)
        fins = [s for s in aircraft.surfaces if s.kind == "vtail"]
        assert fins[0].symmetric is True


# --------------------------------------------------------------------------- #
# Efeito solo pelo método das imagens
# --------------------------------------------------------------------------- #


class TestGroundEffect:
    """Plano de solo resolvido por imagens."""

    def _wing(self) -> Aircraft:
        aircraft = Aircraft(surfaces=[rectangular_wing(n_span=20, n_chord=4)])
        aircraft.validate()
        return aircraft

    def _solve(self, height, alpha: float = 5.0):
        aircraft = self._wing()
        mesh = build_mesh(aircraft)
        wing = aircraft.wing
        return VLMSolver(
            mesh, wing.area, wing.mean_aerodynamic_chord, wing.span,
            ground_height=height,
        ).solve(alpha)

    def test_perto_do_chao_sustenta_mais(self):
        """O efeito que um fator sobre o arrasto induzido não captura."""
        free = self._solve(None)
        ground = self._solve(0.25)
        assert ground.cl > free.cl * 1.02

    def test_perto_do_chao_o_induzido_cai(self):
        free = self._solve(None)
        ground = self._solve(0.25)
        assert (ground.cdi / ground.cl**2) < (free.cdi / free.cl**2)

    def test_efeito_cresce_ao_aproximar_do_solo(self):
        values = [self._solve(h).cl for h in (2.0, 1.0, 0.5, 0.25)]
        assert values == sorted(values)

    def test_longe_do_chao_converge_para_ar_livre(self):
        """A verificação que mostra que o sistema-imagem está consistente."""
        free = self._solve(None)
        far = self._solve(50.0)
        assert far.cl == pytest.approx(free.cl, rel=2e-3)
        assert far.cdi == pytest.approx(free.cdi, rel=5e-3)

    def test_altura_registrada_na_solucao(self):
        assert self._solve(0.3).ground_height == pytest.approx(0.3)
        assert self._solve(None).ground_height is None

    def test_altura_nao_positiva_e_ar_livre(self):
        assert self._solve(0.0).ground_height is None

    def test_polar_em_efeito_solo_avisa(self):
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=6.0, alpha_step=3.0)
        polar = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(), settings, ground_height=0.25
        ).run()
        assert polar.ground_height == pytest.approx(0.25)
        assert any("efeito solo" in w for w in polar.warnings)

    def test_efeito_solo_antecipa_o_estol_em_angulo(self):
        """Resultado pouco intuitivo, e é justamente por isso que vale calcular.

        Perto do chão a asa carrega mais para o mesmo ângulo, então a seção
        crítica alcança o próprio ``clmax`` **antes** — o estol acontece em
        ângulo menor. Um fator empírico sobre o arrasto induzido não teria como
        mostrar isso, porque não mexe na distribuição de sustentação.
        """
        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=20.0, alpha_step=0.5)
        free = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(1.3, 1.3), settings
        ).run()
        ground = AircraftAnalyzer(
            wing_with_airfoils(), bank_with(1.3, 1.3), settings, ground_height=0.25
        ).run()

        assert ground.stall_alpha < free.stall_alpha
        # E, para um mesmo ângulo dentro da faixa linear, sustenta bem mais.
        free_at_8 = next(p for p in free.points if abs(p.alpha - 8.0) < 1e-6)
        ground_at_8 = next(p for p in ground.points if abs(p.alpha - 8.0) < 1e-6)
        assert ground_at_8.cl > free_at_8.cl * 1.10

    def test_polar_em_solo_nao_recebe_fator_empirico(self):
        """Aplicar Wieselsberger sobre uma polar já em efeito solo contaria duas vezes."""
        from aircraft.performance_link import Polar3DAerodynamics

        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=16.0, alpha_step=2.0)
        plane = wing_with_airfoils()
        polar = AircraftAnalyzer(
            plane, bank_with(1.2, 1.2), settings, ground_height=0.25
        ).run()
        aero = Polar3DAerodynamics.from_aircraft_polar(
            polar, plane, in_ground_effect=True, wing_height_m=0.25
        )
        assert aero.ground_source == "imagens"
        assert aero.ground_factor == pytest.approx(1.0)

    def test_polar_de_ar_livre_ainda_aceita_o_fator(self):
        from aircraft.performance_link import Polar3DAerodynamics

        settings = Analysis3DConfig(alpha_min=0.0, alpha_max=16.0, alpha_step=2.0)
        plane = wing_with_airfoils()
        polar = AircraftAnalyzer(plane, bank_with(1.2, 1.2), settings).run()
        aero = Polar3DAerodynamics.from_aircraft_polar(
            polar, plane, in_ground_effect=True, wing_height_m=0.25
        )
        assert aero.ground_source == "wieselsberger"
        assert 0.0 < aero.ground_factor < 1.0
