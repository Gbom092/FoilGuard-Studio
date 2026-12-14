"""Ajuda dos campos: dica ao passar o mouse, faixa típica e validação na hora.

Cada entrada de :data:`HELP` é ``rótulo do campo -> (texto, mínimo, máximo)``.
O texto diz o que o campo faz e o que acontece se ele sobe ou desce; os
limites são os **plausíveis**, não os aceitos: um valor fora deles fica
marcado com ⚠ (e a dica diz por quê), mas a execução não é impedida, porque
há casos legítimos fora da faixa usual. ``None`` deixa o lado livre.

As dicas são anexadas sem mexer nas abas: :func:`attach_all` percorre a janela
e procura os :class:`~gui.widgets.LabeledEntry` e as caixas de marcar pelo
rótulo. Um campo sem entrada aqui continua funcionando, só sem dica.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, Optional, Tuple

Help = Tuple[str, Optional[float], Optional[float]]

_COST = " Mais alto = mais preciso e mais lento."

HELP: Dict[str, Help] = {
    # ---------------- XFOIL e faixa de α (Início) ---------------- #
    "Reynolds (análise 2D)": ("Reynolds de corda das polares 2D: V·c/ν. Aeromodelo de AeroDesign: 1,5e5 a 6e5. "
                              "Reynolds baixo derruba CLmax e aumenta o arrasto.", 3e4, 3e6),
    "Reynolds": ("Reynolds de corda V·c/ν (ν ≈ 1,5e-5 m²/s ao nível do mar).", 3e4, 3e6),
    "Ncrit": ("Nível de turbulência do escoamento livre no modelo eⁿ. 9 = túnel/ar calmo; 5 a 7 = ar com "
              "rajadas ou superfície menos lisa (transição mais cedo).", 1, 14),
    "Painéis": ("Pontos do perfil no XFOIL. 160 a 300 é o usual." + _COST, 80, 400),
    "Iterações": ("Iterações máximas do laço viscoso por α. Pouco = mais casos sem convergir.", 50, 2000),
    "Mach": ("Correção de compressibilidade. Aeromodelo: 0 a 0,1; deixe 0 se não souber.", 0, 0.6),
    "Timeout [s]": ("Tempo máximo de uma polar antes de o XFOIL ser encerrado.", 10, 3600),
    "Alpha inicial [°]": ("Primeiro α da polar. Começar negativo ajuda o XFOIL a convergir.", -20, 5),
    "Alpha final [°]": ("Último α da polar. Precisa passar do estol para medir CLmax.", 8, 30),
    "Passo [°]": ("Passo de α. 0,25° é fino; 0,5° corta o tempo pela metade e ainda pega o CLmax.", 0.05, 2),
    "Referência de [°]": ("Início da faixa de α onde CLref, CDref e CMref são medidos (faixa de operação).",
                          -5, 10),
    "Referência até [°]": ("Fim da faixa de referência. Ela deve cobrir onde a asa voa de fato.", 0, 15),
    "Processos paralelos": ("Quantas polares rodam ao mesmo tempo. 0 = automático (núcleos − 1).", 0, 64),
    "Tolerância": ("Tolerância de convergência. Menor = mais preciso e mais lento.", None, None),

    # ---------------- Seleção ---------------- #
    "Nº de vencedores": ("Quantos perfis do topo do ranking ganham figuras e cópia em outputs/winners.", 1, 20),
    "Vencedores com figuras": ("Perfis do topo que recebem as figuras de escoamento no relatório.", 0, 10),
    "Fases (nome Re peso; …)": ("Fases de voo: cada métrica vira a média ponderada das polares nestes Reynolds. "
                                "Ex.: decolagem 2e5 0.4; cruzeiro 4e5 0.6. Cada fase = uma polar a mais por perfil.",
                                None, None),
    "Dispersão dos pesos [%]": ("Quanto os pesos variam no ranking com incerteza (log-normal). 25 % = você não tem "
                                "certeza dos pesos além de ±¼.", 0, 100),
    "Ruído das métricas [%]": ("Erro relativo assumido nas métricas do XFOIL no ranking com incerteza. "
                               "3 a 5 % é realista para CLmax.", 0, 30),
    "Sorteios": ("Sorteios de Monte Carlo do ranking com incerteza." + _COST, 50, 20000),
    "Espessura mín. na longarina [%]": ("Filtro: perfis mais finos que isto na posição da longarina saem do "
                                        "ranking. 0 = sem filtro.", 0, 30),
    "Longarina x/c": ("Posição da longarina em fração da corda (0,25 a 0,35 é o usual).", 0.1, 0.6),
    "|CMref| máximo": ("Filtro: perfis com |CM| acima disto saem do ranking (custo de trimagem). 0 = sem filtro.",
                       0, 0.3),
    "Bordo de fuga mín. [%]": ("Filtro/restrição: espessura mínima do bordo de fuga, em % da corda. "
                               "Balsa costuma pedir ≥ 0,5 %.", 0, 3),
    "Curvatura máx. [1/c]": ("Curvatura máxima da superfície; limita formas que o revestimento não copia. "
                             "0 = sem limite.", 0, 500),
    "Peso mínimo": ("Peso mínimo que o otimizador dos pesos pode dar a um critério.", 0, 1),
    "Peso máximo": ("Peso máximo que o otimizador dos pesos pode dar a um critério.", 0, 1),

    # ---------------- Otimização ---------------- #
    "Ordem CST": ("Coeficientes por superfície na parametrização CST. 6 a 8 descreve bem; mais = busca maior.",
                  3, 14),
    "Gerações sem melhoria": ("Para a busca após este número de gerações sem melhorar.", 3, 100),
    "Iterações máx.": ("Teto de iterações. Na otimização são as gerações da busca (30 a 100 é o usual); no CFD, "
                       "as iterações do solver por ângulo (3000 a 10000 com transição)." + _COST, 5, 50000),
    "Máx. iterações": ("Iterações máximas." + _COST, 5, 5000),
    "Espessura máx. [c]": ("Restrição: espessura máxima, fração da corda (0,12 = 12 %).", 0.04, 0.3),
    "Espessura mín. [c]": ("Restrição: espessura mínima, fração da corda. Garante espaço para a longarina.",
                           0.03, 0.25),
    "Camber máx. [c]": ("Restrição: arqueamento máximo, fração da corda.", 0, 0.12),
    "Camber mín. [c]": ("Restrição: arqueamento mínimo, fração da corda.", -0.05, 0.1),
    "Espessura BF máx. [c]": ("Restrição: espessura máxima do bordo de fuga.", 0, 0.03),
    "Raio BA mín. [c]": ("Restrição: raio mínimo do bordo de ataque. Raio pequeno = estol abrupto.", 0, 0.05),
    "Tolerância CL [%]": ("Quanto o CL pode piorar em relação ao original sem penalidade.", 0, 30),
    "Tolerância CD [%]": ("Quanto o CD pode piorar em relação ao original sem penalidade.", 0, 30),
    "Tolerância CM [%]": ("Quanto o CM pode piorar em relação ao original sem penalidade.", 0, 100),
    "Caso rugoso: transição em x/c (0 = sem)": ("Otimização robusta: o candidato também é avaliado com a transição "
                                                "forçada aqui (asa suja/rugosa). 0,05 = logo após o BA.", 0, 0.5),
    "Caso BF grosso: espessura [%] (0 = sem)": ("Otimização robusta: o candidato também é avaliado com o bordo de "
                                                "fuga engrossado para este valor.", 0, 3),
    "Peso dos defeitos (modo média)": ("No modo média: J = (1 − w)·limpo + w·média dos defeitos.", 0, 1),
    "Pontos (nome Re peso; …)": ("Pontos de projeto do multiponto: o objetivo é a soma ponderada. "
                                 "Ex.: decolagem 2e5 0.5; cruzeiro 4e5 0.5.", None, None),
    "Extensão da rampa [c]": ("Comprimento da rampa de restrição, fração da corda.", 0, 1),

    # ---------------- Sensibilidade construtiva ---------------- #
    "Rugosidade [µm]": ("Altura de rugosidade equivalente. Filme termocontrátil liso: 5 a 20 µm; "
                        "pintura/lixa: 30 a 100 µm.", 0, 1000),
    "Rugosidade mínima [c]": ("Menor rugosidade sorteada, fração da corda.", 0, 0.01),
    "Rugosidade máxima [c]": ("Maior rugosidade sorteada, fração da corda.", 0, 0.01),
    "Faixas de α da transição da rugosidade": ("A posição da transição é recalculada em cada faixa de α a partir da "
                                               "camada-limite daquela faixa. 1 = uma posição para a polar toda.",
                                               1, 10),
    "Reamostragens do bootstrap (IC 95 %; 0 = desliga)": ("Reamostragens para o intervalo de confiança do "
                                                          "rendimento do lote e dos índices de Sobol." + _COST,
                                                          0, 5000),
    "Nº de realizações": ("Sorteios de Monte Carlo por perfil." + _COST, 3, 500),
    "Transição forçada no caso rugoso (x/c)": ("Onde a transição é forçada no caso rugoso.", 0, 0.5),
    "Altura do calombo [c]": ("Altura do abaulamento do revestimento entre nervuras, fração da corda.", 0, 0.02),
    "Largura [c]": ("Largura do defeito, fração da corda.", 0, 0.5),
    "Posição [c]": ("Posição do defeito ao longo da corda (0 = BA, 1 = BF).", 0, 1),
    "Início do degrau [c]": ("Onde começa o degrau/junta do revestimento.", 0, 1),
    "Chapeamento BA até [c]": ("Fim do chapeamento do bordo de ataque (balsa), fração da corda.", 0, 0.5),
    "Chapeamento BF desde [c]": ("Início do chapeamento do bordo de fuga, fração da corda.", 0.5, 1),
    "Turbulência no BA [%]": ("Intensidade de turbulência que chega ao bordo de ataque (hélice na frente: 1 a 3 %).",
                              0, 10),

    # ---------------- Missão, pista, propulsão ---------------- #
    "Pista [m]": ("Comprimento de pista disponível para decolar.", 10, 500),
    "Pista disponível [m]": ("Comprimento de pista disponível para decolar.", 10, 500),
    "Altitude [m]": ("Altitude-densidade do local da prova. Mais alto = ar menos denso = menos carga.", -100, 4000),
    "ΔT ISA [°C]": ("Diferença de temperatura em relação à atmosfera padrão (dia quente: +10 a +20 °C).", -30, 40),
    "Vento de proa [m/s]": ("Vento contra na decolagem; encurta a corrida.", -10, 15),
    "Atrito no pouso": ("Coeficiente de atrito das rodas no pouso (frenagem). Grama: 0,05 a 0,1 sem freio.", 0, 1),
    "Obstáculo no pouso [m]": ("Altura do obstáculo a transpor no pouso.", 0, 20),
    "Massa vazia [kg]": ("Massa da aeronave sem carga útil.", 0.1, 50),
    "Massa total [kg]": ("Massa de decolagem.", 0.1, 60),
    "Massa [kg]": ("Massa considerada na análise.", 0.1, 60),
    "Área alar [m²]": ("Área de referência da asa.", 0.05, 5),
    "Área asa [m²]": ("Área de referência da asa.", 0.05, 5),
    "Envergadura [m]": ("Envergadura total.", 0.3, 6),
    "Fator de Oswald": ("Eficiência de envergadura. Asa reta de aeromodelo: 0,7 a 0,85.", 0.4, 1),
    "Hélice [pol]": ("Diâmetro da hélice em polegadas.", 4, 30),
    "Passo [pol]": ("Passo da hélice em polegadas.", 2, 20),
    "Kv [RPM/V]": ("Constante do motor: rotação sem carga por volt.", 100, 5000),
    "Células LiPo": ("Número de células da bateria (3,7 V nominais cada).", 1, 12),
    "Células (S)": ("Número de células da bateria (3,7 V nominais cada).", 1, 12),
    "Bateria [mAh]": ("Capacidade da bateria.", 100, 20000),
    "Potência [W]": ("Potência máxima do conjunto.", 10, 5000),
    "Teto da busca [kg]": ("Maior carga útil testada na busca.", 0.5, 100),
    "V decolagem [m/s]": ("Velocidade de saída do chão.", 3, 40),
    "V_subida / V_estol": ("Velocidade de subida como múltiplo da de estol (1,2 a 1,3 é o usual).", 1, 2),
    "Margem sobre CLmax": ("Fração do CLmax usada na rotação. 0,8 a 0,9 deixa margem contra o estol.", 0.5, 1),
    "CLmax": ("Coeficiente de sustentação máximo da aeronave.", 0.5, 3),
    "Altura da asa ao solo [m]": ("Altura da asa ao chão na corrida; define o efeito solo.", 0, 2),

    # ---------------- Aeronave 3D e voo ---------------- #
    "Margem estática [%]": ("(ponto neutro − CG)/CMA. AeroDesign: 5 a 20 %. Menos = instável; mais = cauda "
                            "pesada e profundor sem autoridade.", -10, 50),
    "Margem estática mínima [%]": ("Menor margem estática aceita.", -10, 40),
    "CG em x [m]": ("Posição do centro de gravidade a partir do BA da raiz.", -2, 3),
    "Fator de carga n": ("Fator de carga de projeto.", 1, 10),
    "n máximo": ("Fator de carga positivo máximo do envelope.", 1, 10),
    "n mínimo": ("Fator de carga negativo do envelope.", -6, 0),
    "Fator de segurança": ("Fator de segurança estrutural (1,5 é o padrão aeronáutico).", 1, 4),
    "Rajada em VC [m/s]": ("Velocidade de rajada vertical em cruzeiro.", 0, 20),
    "Rajada em VD [m/s]": ("Velocidade de rajada vertical em mergulho.", 0, 15),
    "VD / VC": ("Velocidade de mergulho como múltiplo da de cruzeiro (1,25 a 1,5).", 1, 2),
    "V de cruzeiro [m/s] (0 = máx. L/D)": ("Velocidade de cruzeiro. 0 usa a de máxima eficiência.", 0, 60),
    "Incidência [°]": ("Ângulo de incidência da superfície em relação à fuselagem.", -10, 10),
    "diedro [°]": ("Ângulo de diedro do painel. Mais diedro = mais estabilidade de rolamento.", -15, 20),
    "torção [°]": ("Torção do painel (negativa = washout, estola depois na ponta).", -10, 5),
    "Torção máxima na ponta [°]": ("Maior washout testado no estudo.", -15, 0),
    "Fator sobre o clmax 2D": ("Redução do clmax 2D para o 3D (0,9 é o usual).", 0.5, 1.1),
    "Fator viscoso sobre o Ch": ("Correção viscosa do momento de charneira teórico (0,6 a 0,8).", 0.2, 1.2),
    "Braço do servo / braço do horn": ("Razão dos braços; < 1 reduz o curso e aumenta o torque disponível.",
                                       0.2, 3),
    "Interferência e frestas [%]": ("Acréscimo de arrasto parasita por interferência e frestas (5 a 15 %).",
                                    0, 50),
    "Fração laminar da fuselagem": ("Parte da fuselagem com camada-limite laminar.", 0, 1),
    "Diâmetro [m] (0 = da propulsão)": ("Diâmetro do disco da hélice. 0 usa o da aba de propulsão.", 0, 1),
    "Dobradiça x/c": ("Posição da charneira, fração da corda (0,7 a 0,8 é o usual).", 0.4, 0.95),
    "Flape: dobradiça x/c": ("Posição da charneira do flape, fração da corda.", 0.4, 0.95),
    "Altura da dobradiça (0 = intradorso, 1 = extradorso)": ("Posição vertical da charneira entre as superfícies. "
                                                             "0,5 = linha média.", 0, 1),
    "Deflexões [°]": ("Deflexões estudadas, separadas por espaço. Positivo = BF para baixo.", None, None),

    # ---------------- Editor e nervuras ---------------- #
    "Mistura (0 = base, 1 = segundo)": ("Mistura de espessura e arqueamento com o segundo perfil.", 0, 1),
    "Espessura máxima [%] (0 = manter)": ("Nova espessura máxima, % da corda. Escala a espessura inteira.", 0, 30),
    "Arqueamento máximo [%] (vazio = manter)": ("Novo arqueamento máximo, % da corda.", -5, 12),
    "Fator do raio do bordo de ataque": ("Multiplica o raio do BA (espessura × √f perto do nariz). "
                                         "> 1 suaviza o estol; < 1 reduz o arrasto.", 0.3, 3),
    "Espessura do bordo de fuga [%] (vazio = manter)": ("Nova espessura do BF, % da corda.", 0, 3),
    "Flape: deflexão [°] (0 = sem)": ("Deflexão aplicada ao perfil editado. Positivo = BF para baixo.", -30, 45),
    "Cordas [mm] (lista ou raiz ponta nº)": ("Lista de cordas (300 280 250) ou afilamento: raiz ponta quantidade "
                                             "(300 200 8).", None, None),
    "Diâmetro / largura da longarina [mm]": ("Diâmetro do tubo ou largura da longarina retangular.", 0, 60),
    "Altura da longarina [mm] (retângulo)": ("Altura da longarina retangular.", 0, 60),
    "Chapeamento a descontar [mm]": ("Espessura do revestimento: a nervura sai recuada por ela.", 0, 5),
    "Espessura mínima no bordo de fuga [mm]": ("Onde o perfil fica mais fino que isto, a nervura é cortada.",
                                               0, 5),
    "Reynolds do ensaio (0 = o do projeto)": ("Reynolds do ensaio em túnel. 0 usa o do projeto.", 0, 3e6),

    # ---------------- Figuras ---------------- #
    "Largura no documento [cm]": ("Largura com que a figura entra no relatório. A4 com margens de 2,5 cm: 16 cm "
                                  "na largura toda, 7,5 a 8 cm em duas colunas. As fontes ficam no tamanho real "
                                  "quando a figura entra com essa largura.", 6, 20),
    "Fonte dos eixos [pt]": ("Tamanho dos rótulos dos eixos; títulos saem 1 pt maiores, marcas e legenda 1 pt "
                             "menores. 10 pt combina com texto em 11 ou 12 pt.", 8, 12),

    # ---------------- CFD ---------------- #
    "y⁺ alvo": ("y⁺ da primeira célula. k-ω SST com transição: ≈ 1.", 0.1, 100),
    "Domínio [cordas]": ("Distância do perfil à fronteira do domínio. 20 a 50 cordas.", 5, 200),
    "Núcleos por ângulo (MPI)": ("Processos MPI por α no OpenFOAM.", 1, 64),
    "Ângulos em paralelo": ("Quantos α rodam ao mesmo tempo.", 1, 32),
    "Razão de refinamento r": ("Razão entre malhas no estudo de convergência (≥ 1,3).", 1.1, 3),
}

#: Ajuda de caixas de marcar, pelo texto (começo do texto).
CHECK_HELP: Dict[str, str] = {
    "Reaproveitar análises idênticas": "Polares já calculadas com os mesmos parâmetros não rodam de novo.",
    "Mover perfis com erro": "Perfis que falham ou repetem vão para subpastas e não atrasam a próxima execução.",
    "Gerar gráficos": "Desligar economiza tempo quando só o ranking interessa.",
    "Gerar relatório": "Relatório HTML autocontido com tudo da execução.",
    "Refazer casos sem convergir": "Casos que falharam rodam de novo com passo de α menor e mais iterações.",
    "Só a frente de Pareto": "Só perfis não dominados entram no TOPSIS.",
}


def help_for(label: str) -> Optional[Help]:
    return HELP.get(label.strip())


def _range_text(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None and hi is None:
        return ""
    if lo is None:
        return f"Faixa usual: até {hi:g}."
    if hi is None:
        return f"Faixa usual: a partir de {lo:g}."
    return f"Faixa usual: {lo:g} a {hi:g}."


def attach_all(root: tk.Misc) -> int:
    """Anexa dicas e validação de faixa a todos os campos conhecidos sob ``root``."""
    from gui.widgets import LabeledEntry, _attach_tooltip

    count = 0
    stack = [root]
    while stack:
        widget = stack.pop()
        try:
            children = widget.winfo_children()
        except tk.TclError:
            continue
        if isinstance(widget, LabeledEntry):
            if not getattr(widget, "_help_attached", False):
                info = help_for(widget.label_text)
                if info is not None:
                    text, lo, hi = info
                    full = " ".join(p for p in (text, _range_text(lo, hi)) if p)
                    for child in children:
                        if isinstance(child, (ttk.Label, ttk.Entry)):
                            _attach_tooltip(child, full)
                    widget.set_range(lo, hi)
                    count += 1
                widget._help_attached = True
            continue
        if isinstance(widget, ttk.Checkbutton) and not getattr(widget, "_help_attached", False):
            try:
                text = str(widget.cget("text"))
            except tk.TclError:
                text = ""
            for key, tip in CHECK_HELP.items():
                if text.startswith(key):
                    _attach_tooltip(widget, tip)
                    count += 1
                    break
            widget._help_attached = True
        stack.extend(children)
    return count
