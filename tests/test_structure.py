"""Testes do módulo estrutural: cargas, seções, dimensionamento e massa."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.analysis import AeroPoint, AircraftAnalyzer, StripState
from aircraft.geometry import SURFACE_WING, Aircraft, Fuselage, LiftingSurface, Section
from core.config import Analysis3DConfig, StructureConfig
from structure.analysis import analyze_structure, build_candidates
from structure.loads import GRAVITY, build_loads, critical_point
from structure.mass import estimate_empty_mass
from structure.materials import (
    MATERIALS,
    Material,
    get_material,
    resolve_catalog,
    summary_line,
)
from structure.sections import (
    BoxSection,
    EllipticTubeSection,
    SolidRodSection,
    TubeSection,
    tube_family,
)
from structure.spar import SizingCriteria, evaluate_section, size_spar, _deflection


# --------------------------------------------------------------------------- #
# Apoio
# --------------------------------------------------------------------------- #


def sample_aircraft(half_span: float = 1.25, chord: float = 0.65) -> Aircraft:
    """Asa retangular simples, com fuselagem."""
    wing = LiftingSurface(
        "asa", SURFACE_WING,
        [Section(0.0, chord, airfoil="R"), Section(half_span, chord, airfoil="R")],
        n_span=12, n_chord=3,
    )
    aircraft = Aircraft(
        name="teste", surfaces=[wing], cg_x=0.2,
        fuselage=Fuselage(length=0.8, max_width=0.12),
        empty_mass_kg=3.0,
    )
    aircraft.validate()
    return aircraft


def uniform_point(aircraft: Aircraft, cl: float = 0.8) -> AeroPoint:
    """Ponto de polar com ``cl`` uniforme — o caso analítico."""
    wing = aircraft.wing
    stations = np.linspace(0.02, wing.half_span - 0.02, 20)
    strips = [
        StripState(
            y=float(y), chord=wing.interpolate(float(y))[0],
            area=0.05, cl=cl, cl_max=1.4, cd=0.01,
            reynolds=3e5, margin=0.6, surface=0,
        )
        for y in stations
    ]
    return AeroPoint(
        alpha=5.0, cl=cl, cd=0.03, cd_induced=0.02, cd_viscous=0.01,
        cd_parasite=0.0, cm=-0.02, oswald=0.9, stalled=False,
        critical_strip=0, min_margin=0.6, strips=strips,
    )


# --------------------------------------------------------------------------- #
# Materiais
# --------------------------------------------------------------------------- #


class TestMaterials:
    def test_catalogo_e_consistente(self):
        for material in MATERIALS.values():
            material.validate()
            assert material.tensile_allowable > material.shear_allowable

    def test_material_desconhecido_lista_as_opcoes(self):
        with pytest.raises(KeyError, match="carbono_unidirecional"):
            get_material("kriptonita")

    def test_serializacao_ida_e_volta(self):
        original = get_material("balsa")
        assert Material.from_dict(original.to_dict()) == original

    def test_material_proprio_entra_no_catalogo(self):
        catalogo = resolve_catalog(
            {
                "carbono_da_equipe": {
                    "name": "Carbono ensaiado",
                    "young_modulus": 95e9,
                    "shear_modulus": 4.5e9,
                    "tensile_allowable": 520e6,
                    "shear_allowable": 40e6,
                    "density": 1580,
                }
            }
        )
        assert get_material("carbono_da_equipe", catalogo).name == "Carbono ensaiado"
        # O catálogo padrão continua intacto.
        assert "carbono_da_equipe" not in MATERIALS

    def test_material_proprio_substitui_o_padrao_de_mesma_chave(self):
        """Quem ensaiou o próprio material quer o número dele valendo."""
        catalogo = resolve_catalog(
            {
                "balsa": {
                    "young_modulus": 4.2e9,
                    "shear_modulus": 0.25e9,
                    "tensile_allowable": 18e6,
                    "shear_allowable": 2.5e6,
                    "density": 145,
                }
            }
        )
        assert get_material("balsa", catalogo).density == pytest.approx(145)
        assert MATERIALS["balsa"].density == pytest.approx(160)

    def test_material_proprio_incompleto_diz_o_que_falta(self):
        with pytest.raises(ValueError, match="shear_modulus"):
            resolve_catalog({"meu": {"young_modulus": 1e9}})

    def test_material_proprio_invalido_e_recusado(self):
        with pytest.raises(ValueError):
            resolve_catalog(
                {
                    "meu": {
                        "young_modulus": -1e9,
                        "shear_modulus": 1e9,
                        "tensile_allowable": 1e6,
                        "shear_allowable": 1e6,
                        "density": 100,
                    }
                }
            )

    def test_resumo_sai_em_unidades_de_bancada(self):
        linha = summary_line(get_material("carbono_tecido"))
        assert "70.0" in linha and "450" in linha and "1.55" in linha


class TestCustomMaterialsInConfig:
    """O caminho do material próprio da configuração até o dimensionamento."""

    def test_longarina_pode_usar_material_proprio(self):
        config = StructureConfig()
        config.custom_materials = {
            "carbono_da_equipe": {
                "name": "Carbono ensaiado",
                "young_modulus": 95e9,
                "shear_modulus": 4.5e9,
                "tensile_allowable": 520e6,
                "shear_allowable": 40e6,
                "density": 1580,
            }
        }
        config.spar.material = "carbono_da_equipe"
        config.validate()
        candidatas = build_candidates(config)
        assert candidatas
        assert all(
            c.materials()[0][1].name == "Carbono ensaiado" for c in candidatas
        )

    def test_material_inexistente_e_apontado_na_validacao(self):
        config = StructureConfig()
        config.spar.material = "adamantium"
        with pytest.raises(Exception, match="não existe"):
            config.validate()

    def test_secao_declara_o_papel_de_cada_material(self):
        carbono = get_material("carbono_unidirecional")
        balsa = get_material("balsa")
        papeis = dict(
            (papel, material.name)
            for papel, material in BoxSection(
                0.02, 0.03, 0.0015, 0.003, carbono, balsa
            ).materials()
        )
        assert papeis["mesas"] == carbono.name
        assert papeis["alma"] == balsa.name


# --------------------------------------------------------------------------- #
# Seções
# --------------------------------------------------------------------------- #


class TestSections:
    def test_inercia_do_tubo_bate_com_a_formula(self):
        material = get_material("aluminio_6061t6")
        tube = TubeSection(0.020, 0.001, material)
        esperado = math.pi / 64.0 * (0.020**4 - 0.018**4)
        assert tube.inertia == pytest.approx(esperado, rel=1e-12)
        assert tube.torsional_stiffness == pytest.approx(
            material.shear_modulus * 2.0 * esperado, rel=1e-12
        )

    def test_caixa_e_mais_eficiente_que_barra_de_mesma_massa(self):
        """A razão de ser da longarina em caixa."""
        carbono = get_material("carbono_unidirecional")
        caixa = BoxSection(0.020, 0.030, 0.001, 0.001, carbono, carbono)
        lado = math.sqrt(caixa.area)
        barra = SolidRodSection(lado, lado, carbono)
        assert barra.mass_per_length == pytest.approx(
            caixa.mass_per_length, rel=1e-9
        )
        assert caixa.bending_stiffness > 3.0 * barra.bending_stiffness

    def test_secao_mista_usa_o_material_critico(self):
        """A alma de balsa pode limitar antes das mesas de carbono."""
        carbono = get_material("carbono_unidirecional")
        balsa = get_material("balsa")
        mista = BoxSection(0.020, 0.030, 0.0015, 0.003, carbono, balsa)
        so_carbono = BoxSection(0.020, 0.030, 0.0015, 0.003, carbono, carbono)
        assert mista.allowable_moment < so_carbono.allowable_moment

    def test_parede_fina_e_limitada_pela_flambagem(self):
        """Sem isto o dimensionamento escolheria sempre o tubo mais fino."""
        material = get_material("carbono_tecido")
        grosso = TubeSection(0.020, 0.002, material)
        fino = TubeSection(0.060, 0.0002, material)
        assert grosso.allowable_stress == pytest.approx(
            material.tensile_allowable
        )
        assert fino.allowable_stress < material.tensile_allowable
        assert fino.buckling_stress < grosso.buckling_stress

    def test_eliptico_ganha_do_circular_na_direcao_da_flexao(self):
        material = get_material("carbono_tecido")
        circular = TubeSection(0.020, 0.001, material)
        eliptico = EllipticTubeSection(0.014, 0.028, 0.001, material)
        assert eliptico.mass_per_length < circular.mass_per_length * 1.1
        assert eliptico.bending_stiffness > circular.bending_stiffness

    def test_dimensoes_invalidas_sao_recusadas(self):
        material = get_material("pinho")
        with pytest.raises(ValueError):
            TubeSection(-0.01, 0.001, material)
        with pytest.raises(ValueError, match="mesas não cabem"):
            BoxSection(0.02, 0.010, 0.006, 0.002, material)


# --------------------------------------------------------------------------- #
# Cargas
# --------------------------------------------------------------------------- #


class TestLoads:
    def test_sustentacao_integra_o_peso_majorado(self):
        aircraft = sample_aircraft()
        loads = build_loads(
            uniform_point(aircraft), aircraft, total_mass_kg=10.0,
            load_factor=3.0, safety_factor=1.0,
        )
        total = float(np.trapezoid(loads.lift_per_length, loads.y))
        assert total == pytest.approx(0.5 * 3.0 * 10.0 * GRAVITY, rel=1e-6)

    def test_momento_na_raiz_bate_com_o_analitico(self):
        r"""Carga uniforme numa viga em balanço: :math:`M = wL^2/2`."""
        aircraft = sample_aircraft(half_span=1.0)
        loads = build_loads(
            uniform_point(aircraft), aircraft, total_mass_kg=10.0,
            load_factor=1.0, safety_factor=1.0,
        )
        # A tolerância de 3 % é a diferença esperada: a carga é uniforme nas
        # faixas, mas o prolongamento até a ponta física leva o carregamento a
        # zero no último trecho, como na asa real.
        carga = float(loads.lift_per_length[0])
        assert loads.root_moment == pytest.approx(carga * 1.0**2 / 2.0, rel=0.03)
        assert loads.root_shear == pytest.approx(carga * 1.0, rel=0.03)

    def test_fator_de_seguranca_escala_tudo(self):
        aircraft = sample_aircraft()
        simples = build_loads(
            uniform_point(aircraft), aircraft, 10.0, safety_factor=1.0
        )
        dobrado = build_loads(
            uniform_point(aircraft), aircraft, 10.0, safety_factor=2.0
        )
        assert dobrado.root_moment == pytest.approx(2.0 * simples.root_moment)

    def test_alivio_inercial_reduz_a_flexao(self):
        aircraft = sample_aircraft()
        sem = build_loads(uniform_point(aircraft), aircraft, 10.0)
        com = build_loads(
            uniform_point(aircraft), aircraft, 10.0, distributed_mass_kg=1.5
        )
        assert com.root_moment < sem.root_moment

    def test_cortante_zera_na_ponta(self):
        aircraft = sample_aircraft()
        loads = build_loads(uniform_point(aircraft), aircraft, 10.0)
        assert loads.shear[-1] == pytest.approx(0.0, abs=1e-9)
        assert loads.moment[-1] == pytest.approx(0.0, abs=1e-9)

    def test_ponto_critico_e_o_de_maior_sustentacao(self):
        aircraft = sample_aircraft()
        baixo = uniform_point(aircraft, cl=0.4)
        alto = uniform_point(aircraft, cl=1.0)
        assert critical_point([baixo, alto]) is alto
        assert critical_point([baixo, alto], target_cl=0.4) is baixo

    def test_sem_asa_a_mensagem_e_clara(self):
        aircraft = sample_aircraft()
        vazio = uniform_point(aircraft)
        vazio.strips = []
        with pytest.raises(ValueError, match="faixas suficientes"):
            build_loads(vazio, aircraft, 10.0)


# --------------------------------------------------------------------------- #
# Dimensionamento
# --------------------------------------------------------------------------- #


class TestSpar:
    def test_flecha_bate_com_a_viga_em_balanco(self):
        r"""Carga uniforme: :math:`w = qL^4/8EI` na ponta."""
        comprimento, carga, rigidez = 1.0, 10.0, 100.0
        y = np.linspace(0.0, comprimento, 501)
        momento = carga * (comprimento - y) ** 2 / 2.0
        flecha = _deflection(momento, y, rigidez)
        assert flecha[-1] == pytest.approx(
            carga * comprimento**4 / (8.0 * rigidez), rel=1e-6
        )

    def test_escolhe_a_mais_leve_que_passa(self):
        aircraft = sample_aircraft()
        loads = build_loads(uniform_point(aircraft), aircraft, 10.0)
        material = get_material("carbono_tecido")
        candidatas = tube_family(material, [12, 16, 20, 25, 30], [0.5, 1.0, 2.0])
        escolhida = size_spar(candidatas, loads)
        assert escolhida.passed
        mais_leves = [
            c for c in candidatas
            if c.mass_per_length < escolhida.section.mass_per_length
        ]
        for candidata in mais_leves:
            assert not evaluate_section(candidata, loads, SizingCriteria()).passed

    def test_margem_negativa_reprova(self):
        aircraft = sample_aircraft()
        loads = build_loads(uniform_point(aircraft), aircraft, 10.0)
        frágil = TubeSection(0.008, 0.0005, get_material("balsa"))
        resultado = evaluate_section(frágil, loads, SizingCriteria())
        assert not resultado.passed
        assert resultado.bending_margin < 0
        assert any("flexão" in nota for nota in resultado.notes)

    def test_catalogo_insuficiente_explica_o_que_faltou(self):
        aircraft = sample_aircraft()
        loads = build_loads(uniform_point(aircraft), aircraft, 30.0)
        candidatas = tube_family(get_material("balsa"), [8, 10], [0.5])
        with pytest.raises(ValueError, match="chegou mais perto"):
            size_spar(candidatas, loads)

    def test_limite_de_flecha_manda_quando_a_resistencia_sobra(self):
        """Carbono resiste de sobra e ainda assim pode ser flexível demais."""
        aircraft = sample_aircraft()
        loads = build_loads(uniform_point(aircraft), aircraft, 10.0)
        material = get_material("carbono_tecido")
        candidatas = tube_family(
            material, [10, 12, 14, 16, 20, 25, 30, 35, 40, 45], [1.0, 2.0]
        )
        folgada = size_spar(candidatas, loads, SizingCriteria())
        apertada = size_spar(
            candidatas, loads, SizingCriteria(max_tip_deflection_fraction=0.01)
        )
        assert apertada.section.mass_per_length >= folgada.section.mass_per_length
        assert apertada.tip_deflection_fraction <= 0.01 + 1e-9

    def test_secao_que_nao_cabe_no_perfil_e_reprovada(self):
        aircraft = sample_aircraft(chord=0.20)
        loads = build_loads(uniform_point(aircraft), aircraft, 10.0)
        gorda = TubeSection(0.050, 0.002, get_material("carbono_tecido"))
        resultado = evaluate_section(gorda, loads, SizingCriteria())
        assert not resultado.passed
        assert any("encaixe" in nota for nota in resultado.notes)


# --------------------------------------------------------------------------- #
# Massa
# --------------------------------------------------------------------------- #


class TestMass:
    def test_orcamento_soma_com_contingencia(self):
        aircraft = sample_aircraft()
        orcamento = estimate_empty_mass(
            aircraft, spar_mass_kg=0.3, fixed_items={"motor": 0.2},
            contingency=0.10,
        )
        assert orcamento.total == pytest.approx(orcamento.subtotal * 1.10)
        assert orcamento.rows()[-1]["item"] == "TOTAL (massa vazia)"

    def test_asa_maior_pesa_mais(self):
        pequena = estimate_empty_mass(sample_aircraft(half_span=1.0))
        grande = estimate_empty_mass(sample_aircraft(half_span=2.0))
        assert grande.total > pequena.total

    def test_itens_informados_aparecem_como_informados(self):
        orcamento = estimate_empty_mass(
            sample_aircraft(), fixed_items={"bateria": 0.4}
        )
        bateria = [i for i in orcamento.items if i.name == "bateria"]
        assert bateria and bateria[0].source == "informado"


# --------------------------------------------------------------------------- #
# Integração
# --------------------------------------------------------------------------- #


class TestStructureAnalysis:
    def test_fluxo_completo(self):
        aircraft = sample_aircraft()
        settings = Analysis3DConfig(
            alpha_min=0.0, alpha_max=8.0, alpha_step=4.0, viscous=False
        )
        polar = AircraftAnalyzer(aircraft, None, settings).run()
        config = StructureConfig(enabled=True)
        resultado = analyze_structure(aircraft, polar, config, total_mass_kg=10.0)
        assert resultado.spar.passed
        assert resultado.empty_mass_kg > 0
        assert resultado.loads.root_moment > 0

    def test_envergadura_maior_exige_longarina_mais_pesada(self):
        """O termo que faltava para a otimização ter um ótimo interior."""
        settings = Analysis3DConfig(
            alpha_min=0.0, alpha_max=8.0, alpha_step=4.0, viscous=False
        )
        config = StructureConfig(enabled=True)
        massas = []
        for half_span in (1.0, 1.5):
            aircraft = sample_aircraft(half_span=half_span)
            polar = AircraftAnalyzer(aircraft, None, settings).run()
            resultado = analyze_structure(
                aircraft, polar, config, total_mass_kg=10.0
            )
            massas.append(resultado.spar.mass_kg)
        assert massas[1] > massas[0]

    def test_catalogo_respeita_as_familias_pedidas(self):
        config = StructureConfig()
        config.spar.kinds = ["box"]
        candidatas = build_candidates(config)
        assert candidatas
        assert all(isinstance(c, BoxSection) for c in candidatas)

    def test_familia_desconhecida_e_recusada_na_validacao(self):
        config = StructureConfig()
        config.spar.kinds = ["treliça"]
        with pytest.raises(Exception, match="não é reconhecido"):
            config.validate()
