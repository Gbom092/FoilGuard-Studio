"""Ações de "próximo passo" do painel de resultados, compartilhadas pelas abas."""

from __future__ import annotations

import shutil
from pathlib import Path
from tkinter import messagebox
from typing import Any, Iterable, List, Optional


def airfoil_file(result: Any, name: str) -> Optional[str]:
    """``.dat`` de origem de um perfil de um resultado de seleção/missão."""
    foil = (getattr(result, "airfoils", {}) or {}).get(name)
    src = getattr(foil, "source", None)
    if src and Path(src).is_file():
        return str(src)
    return None


def optimized_file_for(app: Any, result: Any, name: str) -> Optional[str]:
    from gui.active_profile import optimized_candidates

    for label, path in optimized_candidates(app, result):
        if f" {name}_optimized" in label or label.startswith(f"{name}_optimized"):
            return path
    return None


def open_in_editor(app: Any, spec: Optional[str]) -> None:
    if not spec:
        messagebox.showinfo("Editor", "Arquivo do perfil não encontrado.")
        return
    editor = getattr(app, "editor_tab", None)
    if editor is None:
        return
    editor.picker.var.set(spec)
    app.goto("editor_tab")
    try:
        editor._load()
    except Exception as exc:  # noqa: BLE001
        messagebox.showerror("Editor", f"Não foi possível abrir {spec}: {exc}")


def optimize_profiles(app: Any, folder: str, names: Iterable[str]) -> None:
    """Abre a Otimização já apontada para estes perfis (não roda sozinha)."""
    tab = getattr(app, "optimization_tab", None)
    names = [n for n in names if n]
    if tab is None or not names:
        return
    tab.folder_var.set(folder)
    tab.filter_var.set(", ".join(names))
    app.goto("optimization_tab")
    app.status.set(f"Otimização preparada para {', '.join(names)}: confira os ajustes e clique em ▶ Rodar.")


def copy_to_aircraft(app: Any, files: Iterable[Optional[str]]) -> None:
    """Copia ``.dat`` para a pasta de perfis 3D (a que a aeronave usa)."""
    dest = Path(app.app_config.runtime.inputs_dir) / "profiles_aircraft"
    dest.mkdir(parents=True, exist_ok=True)
    done: List[str] = []
    for f in files:
        if f and Path(f).is_file():
            target = dest / Path(f).name
            if Path(f).resolve() != target.resolve():
                shutil.copy2(f, target)
            done.append(target.stem)
    if done:
        messagebox.showinfo("Perfis 3D", f"Copiado(s) para {dest}:\n" + "\n".join(done) +
                            "\n\nEscolha-os nas seções da Geometria.")
    else:
        messagebox.showinfo("Perfis 3D", "Nenhum arquivo de perfil encontrado para copiar.")


def run_tab(app: Any, attr: str) -> None:
    """Abre a aba e roda (como o ▶ Rodar dela)."""
    tab = getattr(app, attr, None)
    if tab is None:
        return
    app.goto(attr)
    start = getattr(tab, "start", None)
    if callable(start):
        start()


def apply_washout(app: Any, tip_twist_deg: float) -> None:
    """Soma à asa uma torção linear de 0 na raiz até ``tip_twist_deg`` na ponta (como no estudo)."""
    tab = getattr(app, "aircraft_tab", None)
    plane = getattr(tab, "aircraft", None)
    if plane is None:
        return
    try:
        wing = plane.wing
    except Exception:  # noqa: BLE001
        messagebox.showerror("Washout", "A aeronave não tem asa principal.")
        return
    tip = max(abs(s.y) for s in wing.sections) or 1.0
    if not messagebox.askyesno(
            "Washout", f"Somar à asa '{wing.name}' uma torção linear de 0° na raiz a {tip_twist_deg:+.1f}° na "
                       "ponta? A geometria muda na subaba Geometria (dá para desfazer editando as seções)."):
        return
    for sec in wing.sections:
        sec.twist = float(sec.twist) + tip_twist_deg * abs(sec.y) / tip
    tab._refresh_all()
    app.goto("geometry_page")
    app.status.set(f"Washout de {tip_twist_deg:+.1f}° na ponta aplicado; rode Polar e estabilidade de novo.")
