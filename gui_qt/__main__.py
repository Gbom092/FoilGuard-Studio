"""``python -m gui_qt [projeto.yaml]``: abre a interface nova (com o projeto, se indicado)."""

import sys

if __name__ == "__main__":
    # Processos filhos (XFOIL e otimização em paralelo) nascem por "spawn" e
    # reimportam este módulo: sem a guarda, cada um abriria outra janela.
    from gui_qt.app import main

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    raise SystemExit(main(sys.argv[:1], args[0] if args else None))
