"""Cores de estado da interface, seguras para daltonismo.

Estado nunca é só cor: vem sempre com símbolo (✓ ⚠ ✗ ● ○). As cores são da
paleta de Okabe e Ito, que continua distinguível nas formas comuns de
daltonismo: azul para "certo/feito", laranja para "atenção" e magenta escuro
para "erro" (vermelho e laranja se confundem; magenta e laranja, não).
"""

OK = "#1F5FA6"          # azul: concluído, disponível
WARN = "#B35400"        # laranja: atenção, desatualizado
ERROR = "#9E1F63"       # magenta escuro: erro, falhou
ON = "#2E6B30"          # verde escuro: opção ligada (sempre com ●)
OFF = "#888888"         # cinza: desligado (sempre com ○)
MUTED = "#666666"
