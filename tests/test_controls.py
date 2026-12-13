"""Testes das superfícies de controle: geometria, malha, VLM e autoridade."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.controls import (
    LINEAR_DEFLECTION_LIMIT,
    ControlAnalyzer,
    classify_controls,
    deflection_warnings,
)
from aircraft.geometry import (
    SURFACE_WING,
    Aircraft,
    ControlSurface,
    Fuselage,
    GeometryError,
    LiftingSurface,
    Section,
)
from aircraft.analysis import AircraftAnalyzer
from aircraft.mesh import build_mesh
from core.config import Analysis3DConfig
from aircraft.vlm import VLMError, VLMSolver


# --------------------------------------------------------------------------- #
# Apoio
# --------------------------------------------------------------------------- #


def plane_with_controls(
    aileron: bool = True,
    elevator: bool = True,
    rudder: bool = True,
    hinge: float = 0.75,
) -> Aircraft:
    """Convencional com os três comandos, para os testes de sinal."""
    wing = LiftingSurface(
        "asa", SURFACE_WING,
        [Section(0.0, 0.50, airfoil="R"), Section(1.20, 0.50, airfoil="R")],
        n_span=12, n_chord=4,
        controls=(
            [ControlSurface("aileron", hinge, 0.7, 1.2, antisymmetric=True,
                            max_deflection=18.0)]
            if aileron else []
        ),
    )
    tail = LiftingSurface(
        "profundor", "htail",
        [Section(0.0, 0.25, airfoil="R"), Section(0.35, 0.22, airfoil="R")],
        position=(1.10, 0.0, 0.05), n_span=6, n_chord=4,
        controls=(
            [ControlSurface("profundor", 0.65, 0.0, 0.35, max_deflection=20.0)]
            if elevator else []
        ),
    )
    fin = LiftingSurface(
        "deriva", "vtail",
        [Section(0.0, 0.28, airfoil="R"), Section(0.32, 0.22, airfoil="R")],
        position=(1.10, 0.0, 0.05), symmetric=False, n_span=5, n_chord=4,
        controls=(
            [ControlSurface("leme", 0.60, 0.0, 0.32, max_deflection=25.0)]
            if rudder else []
        ),
    )
    aircraft = Aircraft(
        # CG a 20 % da corda: estável com folga. A 36 % (valor antigo) a
        # aeronave era quase neutra e o sinal da trimagem dependia de detalhes
        # da esteira do VLM.
        name="controles", surfaces=[wing, tail, fin], cg_x=0.10,
    )
    aircraft.validate()
    return aircraft


def solver_for(aircraft: Aircraft) -> VLMSolver:
    mesh = build_mesh(aircraft)
    return VLMSolver(
        mesh, aircraft.reference_area, aircraft.reference_chord,
        aircraft.reference_span, cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
    )


# --------------------------------------------------------------------------- #
# Geometria
# --------------------------------------------------------------------------- #


class TestControlGeometry:
    def test_serializacao_ida_e_volta(self):
        original = plane_with_controls()
        copia = Aircraft.from_dict(original.to_dict())
        copia.validate()
        nomes = [c.name for s in copia.surfaces for c in s.controls]
        assert nomes == ["aileron", "profundor", "leme"]
        assert copia.to_dict() == original.to_dict()

    def test_dobradica_fora_da_corda_e_recusada(self):
        with pytest.raises(GeometryError, match="hinge_chord"):
            ControlSurface("x", 1.5, 0.0, 0.3).validate(1.0)

    def test_trecho_fora_da_superficie_e_recusado(self):
        with pytest.raises(GeometryError, match="sai da superfície"):
            ControlSurface("x", 0.7, 0.0, 2.0).validate(1.0)

    def test_comandos_sobrepostos_sao_permitidos(self):
        """É disso que um elevon precisa: arfagem e rolamento no mesmo trecho."""
        wing = LiftingSurface(
            "asa", SURFACE_WING,
            [Section(0.0, 0.5, airfoil="R"), Section(1.0, 0.5, airfoil="R")],
            controls=[
                ControlSurface("elevon_arfagem", 0.75, 0.3, 1.0),
                ControlSurface("elevon_rolamento", 0.75, 0.3, 1.0,
                               antisymmetric=True),
            ],
        )
        aeronave = Aircraft(surfaces=[wing])
        aeronave.validate()
        malha = build_mesh(aeronave)
        arfagem = malha.control_panels("elevon_arfagem")
        rolamento = malha.control_panels("elevon_rolamento")
        # Os mesmos painéis obedecem aos dois comandos.
        assert arfagem.sum() > 0
        assert np.array_equal(arfagem, rolamento)

    def test_nome_repetido_na_mesma_superficie_e_recusado(self):
        wing = LiftingSurface(
            "asa", SURFACE_WING,
            [Section(0.0, 0.5, airfoil="R"), Section(1.0, 0.5, airfoil="R")],
            controls=[
                ControlSurface("elevon", 0.75, 0.0, 0.4),
                ControlSurface("elevon", 0.75, 0.5, 1.0),
            ],
        )
        with pytest.raises(GeometryError, match="duas vezes"):
            Aircraft(surfaces=[wing]).validate()


# --------------------------------------------------------------------------- #
# Malha
# --------------------------------------------------------------------------- #


class TestControlMesh:
    def test_so_os_paineis_atras_da_dobradica_obedecem(self):
        mesh = build_mesh(plane_with_controls(hinge=0.75))
        movidos = mesh.control_panels("aileron")
        # Com dobradiça a 75 % e quatro painéis de corda, só o último obedece.
        assert movidos.sum() > 0
        assert movidos.sum() < mesh.n_panels

    def test_dobradica_mais_a_frente_move_mais_paineis(self):
        atras = build_mesh(plane_with_controls(hinge=0.80))
        frente = build_mesh(plane_with_controls(hinge=0.30))
        assert (
            frente.control_panels("aileron").sum()
            > atras.control_panels("aileron").sum()
        )

    def test_comando_antissimetrico_tem_sinais_opostos(self):
        mesh = build_mesh(plane_with_controls())
        mascara = mesh.control_panels("aileron")
        sinais = mesh.control_sign("aileron")[mascara]
        assert set(np.sign(sinais)) == {-1.0, 1.0}

    def test_comando_simetrico_tem_o_mesmo_sinal_dos_dois_lados(self):
        """Um profundor inteiro não pode se comportar como aileron."""
        mesh = build_mesh(plane_with_controls())
        mascara = mesh.control_panels("profundor")
        sinais = mesh.control_sign("profundor")[mascara]
        assert set(np.sign(sinais)) == {1.0}

    def test_eixo_da_dobradica_acompanha_a_envergadura(self):
        mesh = build_mesh(plane_with_controls())
        eixos = mesh.control_hinge("profundor")[mesh.control_panels("profundor")]
        # Quase paralelo a ``y``: o que falta é o enflechamento do afilamento,
        # que aparece como uma componente pequena em ``x``.
        assert np.all(eixos[:, 1] > 0.98)
        assert np.all(np.abs(eixos[:, 0]) < 0.2)

    def test_eixo_da_deriva_e_vertical(self):
        mesh = build_mesh(plane_with_controls())
        eixos = mesh.control_hinge("leme")[mesh.control_panels("leme")]
        assert np.all(eixos[:, 2] > 0.9)

    def test_aeronave_sem_comandos_nao_ganha_estruturas(self):
        mesh = build_mesh(
            plane_with_controls(aileron=False, elevator=False, rudder=False)
        )
        assert mesh.control_names == []
        assert mesh.control_masks == []
        assert not mesh.control_panels("qualquer").any()


# --------------------------------------------------------------------------- #
# Resposta do VLM
# --------------------------------------------------------------------------- #


class TestDeflectionResponse:
    def test_profundor_para_baixo_sustenta_mais_e_abaixa_o_nariz(self):
        solver = solver_for(plane_with_controls())
        neutro = solver.solve(4.0)
        baixo = solver.solve(4.0, deflections={"profundor": +8.0})
        cima = solver.solve(4.0, deflections={"profundor": -8.0})
        assert baixo.cl > neutro.cl > cima.cl
        assert baixo.cm < neutro.cm < cima.cm

    def test_resposta_e_quase_linear_em_deflexao_pequena(self):
        solver = solver_for(plane_with_controls())
        base = solver.solve(4.0).cm
        pequeno = solver.solve(4.0, deflections={"profundor": 2.0}).cm - base
        dobro = solver.solve(4.0, deflections={"profundor": 4.0}).cm - base
        assert dobro == pytest.approx(2.0 * pequeno, rel=0.02)

    def test_aileron_rola_sem_mudar_a_sustentacao(self):
        solver = solver_for(plane_with_controls())
        neutro = solver.solve(4.0)
        defletido = solver.solve(4.0, deflections={"aileron": 10.0})
        assert defletido.cl == pytest.approx(neutro.cl, abs=2e-3)
        assert abs(defletido.croll) > 0.01

    def test_aileron_inverte_com_a_deflexao(self):
        solver = solver_for(plane_with_controls())
        direita = solver.solve(4.0, deflections={"aileron": +10.0})
        esquerda = solver.solve(4.0, deflections={"aileron": -10.0})
        assert direita.croll == pytest.approx(-esquerda.croll, rel=1e-9)

    def test_leme_gera_forca_lateral_e_guinada(self):
        solver = solver_for(plane_with_controls())
        neutro = solver.solve(3.0)
        defletido = solver.solve(3.0, deflections={"leme": 10.0})
        assert abs(defletido.cy) > abs(neutro.cy) + 1e-3
        assert abs(defletido.cn) > 1e-4

    def test_comando_inexistente_e_apontado(self):
        solver = solver_for(plane_with_controls())
        with pytest.raises(VLMError, match="não existe"):
            solver.solve(4.0, deflections={"spoiler": 5.0})

    def test_deflexao_nula_nao_muda_nada(self):
        solver = solver_for(plane_with_controls())
        neutro = solver.solve(4.0)
        zerado = solver.solve(4.0, deflections={"profundor": 0.0})
        assert zerado.cl == pytest.approx(neutro.cl, rel=1e-12)


# --------------------------------------------------------------------------- #
# Eficácia e autoridade
# --------------------------------------------------------------------------- #


class TestControlAuthority:
    def test_sinais_seguem_a_convencao_aeronautica(self):
        derivadas = {
            d.name: d for d in ControlAnalyzer(plane_with_controls()).derivatives(4.0)
        }
        # Profundor para baixo: mais sustentação, nariz para baixo.
        assert derivadas["profundor"].cl_delta > 0
        assert derivadas["profundor"].cm_delta < 0
        # Aileron positivo (bordo de fuga para baixo à direita): rola à esquerda.
        assert derivadas["aileron"].croll_delta < 0
        # Leme positivo (bordo de fuga à direita): nariz à direita.
        assert derivadas["leme"].cn_delta > 0
        assert derivadas["leme"].cy_delta < 0

    def test_cada_comando_domina_o_seu_eixo(self):
        papeis = classify_controls(
            ControlAnalyzer(plane_with_controls()).derivatives(4.0)
        )
        assert papeis == {
            "pitch": "profundor", "roll": "aileron", "yaw": "leme"
        }

    def test_superficie_maior_e_mais_eficaz(self):
        """Dobradiça mais à frente = superfície maior = mais momento."""
        pequeno = ControlAnalyzer(plane_with_controls(hinge=0.85))
        grande = ControlAnalyzer(plane_with_controls(hinge=0.55))
        assert abs(grande.derivative("aileron", 4.0).croll_delta) > abs(
            pequeno.derivative("aileron", 4.0).croll_delta
        )

    def test_trimagem_anula_o_momento(self):
        analisador = ControlAnalyzer(plane_with_controls())
        trim = analisador.trim(5.0, "profundor")
        assert abs(trim.residual) < 1e-3
        conferencia = analisador.solver.solve(
            5.0, deflections={"profundor": trim.deflection}
        )
        assert conferencia.cm == pytest.approx(0.0, abs=1e-3)

    def test_alpha_maior_pede_mais_profundor_para_cima(self):
        """Comportamento de uma aeronave estaticamente estável."""
        analisador = ControlAnalyzer(plane_with_controls())
        baixo = analisador.trim(2.0, "profundor").deflection
        alto = analisador.trim(10.0, "profundor").deflection
        assert alto < baixo

    def test_curso_insuficiente_e_apontado(self):
        aeronave = plane_with_controls()
        for surface in aeronave.surfaces:
            for control in surface.controls:
                control.max_deflection = 0.3
        trim = ControlAnalyzer(aeronave).trim(10.0, "profundor")
        assert not trim.within_limit
        assert trim.usage > 1.0
        avisos = deflection_warnings([], [trim])
        assert any("não equilibra" in aviso for aviso in avisos)

    def test_rolamento_cresce_com_a_deflexao(self):
        analisador = ControlAnalyzer(plane_with_controls())
        pouco = analisador.roll_rate(4.0, "aileron", deflection=5.0)
        muito = analisador.roll_rate(4.0, "aileron", deflection=10.0)
        assert abs(muito.rate_deg_s) > abs(pouco.rate_deg_s)
        assert muito.helix_angle == pytest.approx(2.0 * pouco.helix_angle, rel=1e-6)

    def test_rolamento_e_proporcional_a_velocidade(self):
        r"""O ângulo de hélice não depende de :math:`V`; a taxa, sim."""
        analisador = ControlAnalyzer(plane_with_controls())
        devagar = analisador.roll_rate(4.0, "aileron", 10.0, speed_ms=10.0)
        depressa = analisador.roll_rate(4.0, "aileron", 10.0, speed_ms=20.0)
        assert depressa.helix_angle == pytest.approx(devagar.helix_angle, rel=1e-9)
        assert depressa.rate_deg_s == pytest.approx(
            2.0 * devagar.rate_deg_s, rel=1e-9
        )

    def test_leme_equilibra_a_derrapagem(self):
        analisador = ControlAnalyzer(plane_with_controls())
        solucao = analisador.balance_yaw(4.0, 8.0, "leme")
        assert abs(solucao.residual) < 1e-3
        assert abs(solucao.deflection) > 0.5

    def test_comando_sem_efeito_no_eixo_e_recusado(self):
        analisador = ControlAnalyzer(plane_with_controls())
        with pytest.raises(VLMError, match="não produz"):
            analisador.trim(4.0, "aileron")

    def test_aviso_de_deflexao_fora_da_faixa_linear(self):
        derivadas = ControlAnalyzer(plane_with_controls()).derivatives(4.0)
        avisos = deflection_warnings(
            derivadas, None, {"profundor": LINEAR_DEFLECTION_LIMIT + 5.0}
        )
        assert any("otimista" in aviso for aviso in avisos)

    def test_sem_deflexao_grande_nao_ha_aviso_de_linearidade(self):
        derivadas = ControlAnalyzer(plane_with_controls()).derivatives(4.0)
        avisos = deflection_warnings(derivadas, None, {"profundor": 5.0})
        assert not any("otimista" in aviso for aviso in avisos)

    def test_aeronave_sem_comandos_e_reconhecida(self):
        analisador = ControlAnalyzer(
            plane_with_controls(aileron=False, elevator=False, rudder=False)
        )
        assert not analisador.has_controls()
        assert analisador.derivatives(4.0) == []


# --------------------------------------------------------------------------- #
# Polar trimada por comando
# --------------------------------------------------------------------------- #


def flying_wing(limit: float = 15.0) -> Aircraft:
    """Asa voadora com elevon, sem empenagem — o caso do usuário."""
    wing = LiftingSurface(
        "asa", SURFACE_WING,
        [
            Section(0.0, 0.75, airfoil="R"),
            Section(1.25, 0.56, offset=0.15, twist=-2.0, airfoil="R"),
        ],
        n_span=14, n_chord=5,
        controls=[
            ControlSurface("elevon", 0.75, 0.3, 1.25, max_deflection=limit)
        ],
    )
    # Ponto neutro em x ≈ 0,221 m: CG em 0,20 dá ~3 % de margem.
    aircraft = Aircraft(name="voadora", surfaces=[wing], cg_x=0.20)
    aircraft.validate()
    return aircraft


def sweep_config() -> Analysis3DConfig:
    return Analysis3DConfig(
        alpha_min=0.0, alpha_max=12.0, alpha_step=3.0, viscous=False
    )


class TestTrimmedPolar:
    def test_cada_ponto_sai_equilibrado(self):
        polar = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        assert all(abs(p.cm) < 1e-4 for p in polar.points)
        assert any(abs(p.deflection) > 1e-6 for p in polar.points)

    def test_equilibra_o_momento_total_e_nao_so_o_potencial(self):
        """Regressão: o alvo tem de incluir fuselagem e momento de perfil.

        Mirar só no ``Cm`` do VLM deixava um resíduo que crescia com o ângulo
        de ataque — o momento de Munk da fuselagem não depende da deflexão,
        mas desloca o ponto de equilíbrio. A polar saía chamada de trimada sem
        estar.
        """
        aeronave = flying_wing()
        aeronave.fuselage = Fuselage(
            length=0.9, max_width=0.14, extra_cd0=0.015, munk_factor=1.0
        )
        aeronave.validate()
        polar = AircraftAnalyzer(
            aeronave, None, sweep_config(), trim_control="auto"
        ).run()
        assert all(abs(p.cm) < 1e-5 for p in polar.points)
        # E a fuselagem realmente pesa: sem ela a deflexão seria outra.
        sem_fuselagem = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        assert polar.points[-1].deflection != pytest.approx(
            sem_fuselagem.points[-1].deflection, abs=1e-3
        )

    def test_comando_escolhido_automaticamente(self):
        analisador = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        )
        assert analisador.trim_control == "elevon"

    def test_comando_pelo_nome(self):
        analisador = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="elevon"
        )
        assert analisador.trim_control == "elevon"

    def test_comando_inexistente_nao_quebra_a_analise(self):
        """Melhor a polar com comandos neutros do que exceção no meio da varredura."""
        analisador = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="spoiler"
        )
        assert analisador.trim_control == ""
        assert analisador.run().points

    def test_alpha_maior_pede_elevon_para_cima(self):
        polar = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        deflexoes = [p.deflection for p in polar.points]
        assert deflexoes[-1] < deflexoes[0]

    def test_trimar_reduz_o_cl_em_alpha_alto(self):
        """O efeito que motiva tudo isto: o elevon para cima descarrega a asa."""
        solta = AircraftAnalyzer(flying_wing(), None, sweep_config()).run()
        trimada = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        assert trimada.points[-1].cl < solta.points[-1].cl

    def test_margem_estatica_sobrevive_a_trimagem(self):
        """A margem é definida com o comando fixo, e não pode virar zero."""
        solta = AircraftAnalyzer(flying_wing(), None, sweep_config()).run()
        trimada = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        assert trimada.static_margin == pytest.approx(
            solta.static_margin, abs=0.01
        )
        assert trimada.static_margin > 0

    def test_alpha_de_equilibrio_e_o_de_comando_neutro(self):
        solta = AircraftAnalyzer(flying_wing(), None, sweep_config()).run()
        trimada = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        assert trimada.trim_alpha == pytest.approx(solta.trim_alpha, abs=0.3)

    def test_curso_insuficiente_vira_aviso(self):
        polar = AircraftAnalyzer(
            flying_wing(limit=0.2), None, sweep_config(), trim_control="auto"
        ).run()
        assert any(p.trim_clamped for p in polar.points)
        assert any("satura" in aviso for aviso in polar.warnings)

    def test_deflexao_saturada_respeita_o_limite(self):
        limite = 0.2
        polar = AircraftAnalyzer(
            flying_wing(limit=limite), None, sweep_config(), trim_control="auto"
        ).run()
        assert all(abs(p.deflection) <= limite + 1e-9 for p in polar.points)

    def test_deflexao_aparece_na_tabela_exportada(self):
        polar = AircraftAnalyzer(
            flying_wing(), None, sweep_config(), trim_control="auto"
        ).run()
        assert "deflexao_trim" in polar.points[0].to_row()

    def test_sem_comando_a_polar_fica_como_antes(self):
        polar = AircraftAnalyzer(flying_wing(), None, sweep_config()).run()
        assert all(p.deflection == 0.0 for p in polar.points)
        assert any(abs(p.cm) > 1e-6 for p in polar.points)


class TestElevonMixing:
    """Elevon: o mesmo trecho responde à arfagem e ao rolamento."""

    @staticmethod
    def _elevon_wing() -> Aircraft:
        wing = LiftingSurface(
            "asa", SURFACE_WING,
            [
                Section(0.0, 0.75, airfoil="R"),
                Section(1.25, 0.56, offset=0.15, twist=-2.0, airfoil="R"),
            ],
            n_span=14, n_chord=5,
            controls=[
                ControlSurface("elevon_arfagem", 0.75, 0.3, 1.25,
                               max_deflection=20.0),
                ControlSurface("elevon_rolamento", 0.75, 0.3, 1.25,
                               antisymmetric=True, max_deflection=15.0),
            ],
        )
        aircraft = Aircraft(name="elevon", surfaces=[wing], cg_x=0.22)
        aircraft.validate()
        return aircraft

    def test_cada_metade_do_elevon_domina_um_eixo(self):
        derivadas = ControlAnalyzer(self._elevon_wing()).derivatives(4.0)
        papeis = classify_controls(derivadas)
        assert papeis["pitch"] == "elevon_arfagem"
        assert papeis["roll"] == "elevon_rolamento"

    def test_os_dois_comandos_nao_se_contaminam(self):
        """Simétrico não rola; antissimétrico não arfa."""
        derivadas = {
            d.name: d
            for d in ControlAnalyzer(self._elevon_wing()).derivatives(4.0)
        }
        assert abs(derivadas["elevon_arfagem"].croll_delta) < 1e-6
        assert abs(derivadas["elevon_rolamento"].cm_delta) < 1e-6

    def test_deflexoes_se_somam_no_mesmo_painel(self):
        """Arfagem e rolamento juntos: um lado sobe mais que o outro desce."""
        aeronave = self._elevon_wing()
        solver = solver_for(aeronave)
        so_arfagem = solver.solve(4.0, deflections={"elevon_arfagem": -6.0})
        juntos = solver.solve(
            4.0,
            deflections={"elevon_arfagem": -6.0, "elevon_rolamento": 8.0},
        )
        # A arfagem se preserva e o rolamento aparece.
        assert juntos.cm == pytest.approx(so_arfagem.cm, rel=0.05)
        assert abs(juntos.croll) > 0.01
        assert abs(so_arfagem.croll) < 1e-6

    def test_polar_trimada_usa_o_comando_de_arfagem(self):
        polar = AircraftAnalyzer(
            self._elevon_wing(), None,
            Analysis3DConfig(alpha_min=0.0, alpha_max=12.0, alpha_step=4.0,
                             viscous=False),
            trim_control="auto",
        ).run()
        assert all(abs(p.cm) < 1e-5 for p in polar.points)
        assert polar.points[-1].deflection < 0
