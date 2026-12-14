"""Erros traduzidos: o que aconteceu e o que fazer.

Cada regra casa um trecho da mensagem técnica e devolve uma explicação curta
e a ação sugerida. A mensagem original continua no log da aba.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

#: (padrão, o que aconteceu, o que fazer)
RULES: List[Tuple[str, str, str]] = [
    (r"XFOIL não convergiu|did not converge|VISCAL:\s*Convergence failed",
     "O XFOIL não convergiu em alguns ângulos.",
     "Casos assim já são refeitos com passo de α menor. Se continuar: aumente as iterações ou os painéis "
     "(Início › Parâmetros do projeto), comece a faixa de α em valor negativo ou baixe o Ncrit."),
    (r"executável do XFOIL|xfoil.*(not found|não encontrado)|No such file.*xfoil|WinError 2",
     "O programa não achou o XFOIL.",
     "Use Ferramentas › Verificar ambiente, ou Ferramentas › Definir caminho do XFOIL, e aponte o xfoil.exe."),
    (r"timeout|Timeout|tempo limite|TimeoutExpired",
     "Uma polar passou do tempo máximo e foi encerrada.",
     "Aumente o Timeout em Início › Parâmetros do projeto ou reduza a faixa de α. Perfis muito finos ou com "
     "bordo de fuga aberto também travam o XFOIL."),
    (r"SIGFPE|floating point|Floating-point",
     "O XFOIL parou com erro numérico neste perfil.",
     "Normalmente é geometria ruim: tente mais painéis, feche o bordo de fuga no editor, ou tire o perfil."),
    (r"Nenhum perfil|nenhum perfil|No profiles|pasta.*vazia|empty folder",
     "Não há perfis para analisar.",
     "Confira a pasta de perfis e o filtro 'Apenas estes perfis' (os nomes são os dos arquivos, sem .dat)."),
    (r"(soma|sum).*(pesos|weights)|weights must",
     "Os pesos dos critérios não fecham.",
     "Ajuste os pesos na tabela de métricas; o programa normaliza, mas pelo menos um precisa ser positivo."),
    (r"objetivo|objective",
     "A otimização precisa de pelo menos um objetivo.",
     "Marque um objetivo em 'Objetivos da otimização'."),
    (r"se cruza|self.?intersect",
     "O perfil gerado se cruza.",
     "Reduza as mudanças (espessura, arqueamento, deflexão) ou mude uma de cada vez."),
    (r"Permission denied|PermissionError|being used by another process|WinError 32",
     "Um arquivo está aberto em outro programa ou sem permissão de escrita.",
     "Feche o Excel/visualizador que estiver com o arquivo de saída aberto e rode de novo."),
    (r"MemoryError|out of memory",
     "Faltou memória.",
     "Reduza processos paralelos, o tamanho da malha ou o número de amostras."),
    (r"ConfigError|inválid|invalid",
     "Algum campo tem valor inválido.",
     "Os campos com ⚠ mostram o problema ao passar o mouse."),
    (r"OpenFOAM|foamRun|simpleFoam|wsl",
     "Falha no OpenFOAM.",
     "Confira em Ferramentas › Verificar ambiente se o WSL e o OpenFOAM respondem, e o log do caso."),
]


def explain(message: str) -> Optional[Tuple[str, str]]:
    """``(o que aconteceu, o que fazer)`` para a primeira regra que casar."""
    text = str(message or "")
    for pattern, what, action in RULES:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return what, action
    return None


def friendly(message: str) -> str:
    """Mensagem para o usuário: explicação, ação e a mensagem original no fim."""
    hit = explain(message)
    if hit is None:
        return f"{message}\n\nO detalhamento completo está no log da aba."
    what, action = hit
    return f"{what}\n\nO que fazer: {action}\n\nMensagem técnica: {message}"
