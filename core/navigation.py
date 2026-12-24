"""Navegação das etapas do programa (comum às interfaces Tkinter e PySide6).

``NAVIGATION`` é o projeto completo; ``REPORT_NAVIGATION`` é o fluxo do
relatório de aerodinâmica, na ordem de projeto. Cada nó é ``(rótulo, chave)``
ou ``(rótulo, (nós…))``; a chave é o nome do atributo da página.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

Node = Tuple[str, Union[str, Sequence["Node"]]]

NAVIGATION: Sequence[Tuple[str, Sequence[Node]]] = (
    ("Perfil (2D)", (("Seleção (TOPSIS)", "selection_tab"), ("Otimização", "optimization_tab"),
                     ("Sensibilidade construtiva", "sensitivity_tab"),
                     ("Ferramentas de um perfil", (("Editor de perfil", "editor_tab"), ("Flape", "flap_tab"),
                                                   ("Túnel × XFOIL", "tunnel_tab"),
                                                   ("Escoamento 2D", "flow_tab"))))),
    ("Pré-dimensionamento", (("Pré-dimensionamento", "design_tab"),)),
    ("Aeronave (3D)", (("Geometria", "geometry_page"),
                       ("Aerodinâmica", (("Polar e estabilidade", "aircraft_tab"), ("Polar de arrasto", "drag_tab"),
                                         ("Estol", "stall_tab"), ("Hélice (esteira)", "slipstream_tab"),
                                         ("Winglet / endplate", "winglet_tab"))),
                       ("Estabilidade", (("Estabilidade estática", "static_page"),
                                         ("Ventos laterais", "crosswind_page"),
                                         ("Esteira × profundor", "tail_wake_tab"),
                                         ("Estabilidade dinâmica", "dynamics_page"))),
                       ("Controle", (("Autoridade de controle", "control_page"),
                                     ("Charneira e servos", "hinge_tab"))),
                       ("Desempenho", (("Desempenho em voo", "flight_tab"),)),
                       ("Cargas", (("Peso e balanceamento", "wb_page"), ("Diagrama V-n", "vn_page"))),
                       ("Estruturas", (("Estrutura", "structure_page"),)))),
    ("Missão", (("Decolagem", "takeoff_page"), ("Carga útil", "mission_tab"))),
    ("Validação", (("CFD (OpenFOAM)", "openfoam_tab"),)),
)

#: Navegação da interface PySide6: a do projeto mais os estudos 3D, que só
#: existem nela (a interface clássica segue com ``NAVIGATION``).
QT_NAVIGATION: Sequence[Tuple[str, Sequence[Node]]] = (
    ("Início", (("Painel do projeto", "home_page"), ("Comparar versões", "compare_page"))),
    NAVIGATION[0], NAVIGATION[1],
    ("Aeronave (3D)", (("Geometria", "geometry_page"),
                       ("Vista 3D e exportação", "view3d_tab"),
                       ("Aerodinâmica", (("Polar e estabilidade", "aircraft_tab"), ("Polar de arrasto", "drag_tab"),
                                         ("Estol", "stall_tab"), ("Corrigir o estol", "stall_fix_tab"),
                                         ("Hélice (esteira)", "slipstream_tab"),
                                         ("Winglet / endplate", "winglet_tab"),
                                         ("Convergência do VLM", "vlm_conv_tab"), ("XFLR5 e AVL", "xflr_tab"),
                                         ("Painéis 3D (espessura)", "panel3d_tab"))),
                       ("Estabilidade", (("Estabilidade estática", "static_page"),
                                         ("Ventos laterais", "crosswind_page"),
                                         ("Esteira × profundor", "tail_wake_tab"),
                                         ("Estabilidade dinâmica", "dynamics_page"),
                                         ("Robustez e limites", "robust_tab"))),
                       ("Controle", (("Autoridade de controle", "control_page"),
                                     ("Dimensionar comandos", "control_sizing_tab"),
                                     ("Charneira e servos", "hinge_tab"))),
                       ("Desempenho", (("Desempenho em voo", "flight_tab"), ("Hélice (BEMT / APC)", "propeller_tab"),
                                       ("Simulação 6-DOF", "sim6dof_tab"),
                                       ("Voo simulado em 3D", "flight_show_tab"))),
                       ("Cargas", (("Peso e balanceamento", "wb_page"), ("Diagrama V-n", "vn_page"))),
                       ("Estruturas", (("Estrutura", "structure_page"),
                                       ("Aeroelasticidade", "aeroelastic_tab"))),
                       ("Projeto", (("Otimização e Pareto", "pareto_tab"),)))),
    NAVIGATION[3],
    ("Validação", (("Voo real", "flight_log_tab"),
                   ("Ensaios de túnel", "validation_tab"), ("Asas em túnel (3D)", "validation3d_tab"),
                   ("CFD (OpenFOAM)", "openfoam_tab"),
                   ("CFD 3D da aeronave", "cfd3d_tab"))),
)

#: Navegação do modo relatório (mesmo formato de ``sidebar.NAVIGATION``).
REPORT_NAVIGATION: Sequence = (
    ("Perfil (2D)", (("Seleção de perfis (TOPSIS)", "selection_tab"),
                     ("Otimização de perfis", "optimization_tab"),
                     ("Sensibilidade construtiva", "sensitivity_tab"))),
    ("Validação 2D", (("CFD 2D (OpenFOAM)", "openfoam_tab"),)),
    ("Aeronave (3D)", (("Geometria", "geometry_page"),
                       ("Polar de arrasto", "drag_tab"),
                       ("Esteira da hélice", "slipstream_tab"),
                       ("Winglet / endplate", "winglet_tab"),
                       ("Estol", "stall_tab"))),
    ("Estabilidade e controle", (("Downwash no profundor", "tail_wake_tab"),
                                 ("Estabilidade estática", "static_page"),
                                 ("Ventos laterais", "crosswind_page"),
                                 ("Autoridade de controle", "control_page"),
                                 ("Estabilidade dinâmica", "dynamics_page"))),
    ("Desempenho", (("Decolagem", "takeoff_page"),
                    ("Cruzeiro e envelope", "flight_tab"))),
    ("Fechamento", (("Painel do relatório", "report_page"),
                    ("Análise completa (tudo)", "aircraft_tab"))),
)

#: Modo relatório na interface PySide6: o mesmo fluxo com o painel no topo.
QT_REPORT_NAVIGATION: Sequence = (QT_NAVIGATION[0],) + tuple(REPORT_NAVIGATION)

MODE_PROJECT = "projeto"
MODE_REPORT = "relatorio"
MODE_LABELS = {MODE_PROJECT: "Projeto completo", MODE_REPORT: "Relatório de aerodinâmica"}


def first_item(group: Sequence[Node]) -> str:
    for node in group:
        if isinstance(node[1], str):
            return node[1]
        return first_item(node[1])
    return "home"


def labels() -> dict:
    """``{chave: rótulo}`` de todas as páginas das duas navegações."""
    out: dict = {}

    def walk(nodes):
        for label, item in nodes:
            if isinstance(item, str):
                out.setdefault(item, label)
            else:
                walk(item)

    for _group, nodes in tuple(REPORT_NAVIGATION) + tuple(NAVIGATION) + tuple(QT_NAVIGATION):
        walk(nodes)
    return out
