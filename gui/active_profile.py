"""Perfil ativo do projeto e a barra fixa no topo da janela.

O perfil ativo é **um só** para o programa inteiro: o editor, o flape, o
túnel, o escoamento 2D, o CFD e as abas que leem uma pasta de perfis partem
dele quando o usuário não escolhe outro. Ele fica no bloco ``project`` da
configuração, então é salvo e reaberto com o projeto.

Quando uma etapa produz um perfil novo (vencedor da seleção, perfil
otimizado, perfil editado), a barra oferece trocá-lo, sem trocar sozinha:
"Usar como perfil ativo daqui pra frente?".
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Abas cujo resultado depende do perfil ativo (para marcar "desatualizado").
DEPENDS_ON_PROFILE = ("optimization_tab", "flap_tab", "sensitivity_tab", "tunnel_tab", "mission_tab")


class ActiveProfile:
    """Estado do perfil ativo (vive em ``app.active``)."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.changed_at: float = 0.0
        self._listeners: list[Callable[[], None]] = []
        self._cache: tuple[str, Any] = ("", None)

    # -- leitura ------------------------------------------------------- #
    @property
    def spec(self) -> str:
        return (self.app.app_config.project.active_airfoil or "").strip()

    @property
    def source(self) -> str:
        return (self.app.app_config.project.active_source or "").strip()

    def airfoil(self):
        """Geometria do perfil ativo, ou ``None`` se não houver ou não abrir."""
        spec = self.spec
        if not spec:
            return None
        if self._cache[0] == spec and self._cache[1] is not None:
            return self._cache[1]
        from pipelines.airfoil_tools import load_airfoil

        try:
            foil = load_airfoil(spec)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Perfil ativo '%s' não abre: %s", spec, exc)
            return None
        self._cache = (spec, foil)
        return foil

    def name(self) -> str:
        spec = self.spec
        if not spec:
            return ""
        return Path(spec).stem if spec.lower().endswith((".dat", ".txt")) else spec

    def dat_file(self) -> Optional[Path]:
        """``.dat`` do perfil ativo; um NACA é gravado em ``outputs/perfil_ativo``."""
        spec = self.spec
        if not spec:
            return None
        path = Path(spec)
        if path.is_file():
            return path
        foil = self.airfoil()
        if foil is None:
            return None
        folder = Path(self.app.app_config.runtime.outputs_dir) / "perfil_ativo"
        folder.mkdir(parents=True, exist_ok=True)
        return foil.to_dat(folder / f"{foil.name}.dat")

    # -- escrita ------------------------------------------------------- #
    def set(self, spec: str, source: str = "") -> bool:
        spec = str(spec or "").strip()
        if spec == self.spec:
            return True
        old = (self.app.app_config.project.active_airfoil, self.app.app_config.project.active_source)
        self.app.app_config.project.active_airfoil = spec
        self.app.app_config.project.active_source = source
        self._cache = ("", None)
        if spec and self.airfoil() is None:
            self.app.app_config.project.active_airfoil, self.app.app_config.project.active_source = old
            messagebox.showerror("Perfil ativo", f"Não foi possível abrir '{spec}'.")
            return False
        self.changed_at = time.time()
        for fn in list(self._listeners):
            try:
                fn()
            except Exception:  # noqa: BLE001
                logger.debug("listener do perfil ativo", exc_info=True)
        status = getattr(self.app, "status", None)
        if status is not None:
            status.set(f"Perfil ativo: {self.name() or '(nenhum)'}" + (f" ({source})" if source else ""))
        return True

    def remember(self, spec: Optional[str], source: str = "") -> None:
        """Guarda em silêncio o último perfil usado ou gerado (sem marcar abas como desatualizadas).

        Serve de valor inicial para as abas de um perfil só (editor, flape, túnel,
        escoamento 2D e CFD) quando o seletor delas ainda está vazio.
        """
        spec = str(spec or "").strip()
        if not spec or spec == self.spec:
            return
        old = (self.app.app_config.project.active_airfoil, self.app.app_config.project.active_source)
        self.app.app_config.project.active_airfoil = spec
        self.app.app_config.project.active_source = source
        self._cache = ("", None)
        if self.airfoil() is None:
            self.app.app_config.project.active_airfoil, self.app.app_config.project.active_source = old
            self._cache = ("", None)
            return
        for fn in list(self._listeners):
            try:
                fn()
            except Exception:  # noqa: BLE001
                logger.debug("listener do perfil ativo", exc_info=True)

    def subscribe(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def is_stale(self, tab: Any) -> bool:
        """``True`` se a aba rodou antes da última troca de perfil ativo."""
        when = getattr(tab, "last_success_at", None)
        return bool(when and self.changed_at and when < self.changed_at)


class ActiveProfileBar(ttk.Frame):
    """Barra do topo: projeto, perfil ativo, Reynolds e qualidade, com atalhos."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, padding=(8, 3))
        self.app = app
        self.text = tk.StringVar(value="")
        self.context = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.text, font=("", 9, "bold")).pack(side="left")
        ttk.Button(self, text="Trocar perfil…", command=self.choose, width=14).pack(side="left", padx=(10, 2))
        ttk.Button(self, text="Ver no editor", command=self.open_editor, width=13).pack(side="left", padx=2)
        ttk.Label(self, textvariable=self.context, foreground="#666666", font=("", 8)).pack(
            side="left", padx=12, fill="x", expand=True)

        # Faixa de oferta: aparece quando uma etapa produz um perfil novo.
        self.offer = ttk.Frame(master, padding=(8, 2), style="Offer.TFrame")
        self.offer_text = tk.StringVar(value="")
        ttk.Label(self.offer, textvariable=self.offer_text, style="Offer.TLabel").pack(side="left")
        # Lista de candidatos (vários perfis otimizados de uma vez), na ordem do ranking.
        self.choice = tk.StringVar(value="")
        self.choice_box = ttk.Combobox(self.offer, textvariable=self.choice, state="readonly", width=58)
        self.accept_button = ttk.Button(self.offer, text="Usar como perfil ativo", command=self._accept)
        self.accept_button.pack(side="left", padx=6)
        ttk.Button(self.offer, text="Ignorar", command=self.hide_offer).pack(side="left")
        self._pending: Optional[tuple[str, str]] = None
        self._candidates: list[tuple[str, str]] = []
        try:
            style = ttk.Style(self)
            style.configure("Offer.TFrame", background="#DCEBFA")
            style.configure("Offer.TLabel", background="#DCEBFA", foreground="#123B66")
        except tk.TclError:
            pass

    def refresh(self) -> None:
        from core.project import detect_quality, project_title

        cfg = self.app.app_config
        active = self.app.active
        name = active.name() or "nenhum (clique em Trocar perfil)"
        src = f" · da {active.source}" if active.source else ""
        re = f"{cfg.xfoil.reynolds:,.0f}".replace(",", ".")
        self.text.set(f"Projeto: {project_title(cfg, getattr(self.app, 'project_path', None))}   ·   "
                      f"Perfil ativo: {name}{src}   ·   Re {re}   ·   {detect_quality(cfg)}")

    def choose(self) -> None:
        win = tk.Toplevel(self)
        win.title("Perfil ativo")
        win.transient(self.winfo_toplevel())
        ttk.Label(win, text="NACA de 4 dígitos (ex.: NACA4412), arquivo .dat ou um perfil da última seleção:",
                  wraplength=420).pack(anchor="w", padx=10, pady=(10, 4))
        var = tk.StringVar(value=self.app.active.spec)
        row = ttk.Frame(win)
        row.pack(fill="x", padx=10)
        entry = ttk.Entry(row, textvariable=var, width=50)
        entry.pack(side="left", fill="x", expand=True)

        def browse():
            from gui import prefs

            path = filedialog.askopenfilename(parent=win, title="Perfil",
                                              initialdir=prefs.last_folder("perfis", ""),
                                              filetypes=[("Perfis", "*.dat *.txt"), ("Todos", "*.*")])
            if path:
                prefs.remember_folder("perfis", Path(path).parent)
                var.set(path)

        ttk.Button(row, text="Abrir…", command=browse).pack(side="left", padx=4)
        names = _selection_candidates(self.app)
        if names:
            ttk.Label(win, text="Da última seleção (vencedores primeiro):").pack(anchor="w", padx=10, pady=(8, 0))
            lb = tk.Listbox(win, height=min(8, len(names)), exportselection=False)
            for n, _p in names:
                lb.insert("end", n)
            lb.pack(fill="x", padx=10)
            lb.bind("<<ListboxSelect>>",
                    lambda _e: var.set(names[lb.curselection()[0]][1]) if lb.curselection() else None)
        btns = ttk.Frame(win)
        btns.pack(fill="x", padx=10, pady=10)

        def ok():
            source = "seleção" if any(var.get() == p for _n, p in names) else "escolha manual"
            if self.app.active.set(var.get(), source if var.get().strip() else ""):
                win.destroy()

        ttk.Button(btns, text="Usar", command=ok).pack(side="right")
        ttk.Button(btns, text="Nenhum", command=lambda: (self.app.active.set("", ""), win.destroy())).pack(
            side="right", padx=4)
        entry.focus_set()
        win.bind("<Return>", lambda _e: ok())

    def open_editor(self) -> None:
        if not self.app.active.spec:
            self.choose()
            return
        tab = getattr(self.app, "editor_tab", None)
        if tab is not None:
            tab.picker.var.set(self.app.active.spec)
            tab._load()
            self.app.goto("editor_tab")

    # -- oferta -------------------------------------------------------- #
    def propose(self, spec: str, source: str) -> None:
        """Oferece trocar o perfil ativo por ``spec`` (sem trocar sozinho)."""
        if not spec or str(spec) == self.app.active.spec:
            return
        self._candidates = []
        self.choice_box.pack_forget()
        self._pending = (str(spec), source)
        self.offer_text.set(f"Novo perfil da {source}: {Path(str(spec)).stem}. Usar daqui pra frente?")
        self.offer.grid(row=2, column=0, sticky="ew")

    def propose_many(self, candidates: list[tuple[str, str]], source: str) -> None:
        """Oferece escolher um entre vários perfis novos: ``[(rótulo, caminho)]``, o melhor primeiro."""
        candidates = [(label, spec) for label, spec in candidates if spec and spec != self.app.active.spec]
        if not candidates:
            return
        if len(candidates) == 1:
            self.propose(candidates[0][1], source)
            return
        self._candidates = candidates
        self._pending = None
        self.offer_text.set(f"{len(candidates)} perfis novos da {source} (melhor do ranking primeiro):")
        self.choice_box["values"] = [label for label, _spec in candidates]
        self.choice_box.current(0)
        self.choice_box.pack(side="left", padx=(6, 0), before=self.accept_button)
        self.offer.grid(row=2, column=0, sticky="ew")
        self._source = source

    def _accept(self) -> None:
        if self._candidates:
            k = max(0, self.choice_box.current())
            self.app.active.set(self._candidates[k][1], getattr(self, "_source", ""))
        elif self._pending:
            self.app.active.set(*self._pending)
        self.hide_offer()

    def hide_offer(self) -> None:
        self._pending = None
        self._candidates = []
        self.offer.grid_remove()


def _selection_candidates(app: Any) -> list[tuple[str, str]]:
    """``[(nome, caminho do .dat)]`` da última seleção, vencedores primeiro."""
    result = getattr(getattr(app, "selection_tab", None), "last_result", None)
    foils = dict(getattr(result, "airfoils", {}) or {})
    winners = list(getattr(result, "winners", []) or [])
    names = [n for n in winners if n in foils] + sorted(n for n in foils if n not in winners)
    out = []
    for n in names:
        src = getattr(foils[n], "source", None)
        if src and Path(src).is_file():
            out.append((n, str(src)))
    return out


def winner_file(result: Any) -> Optional[str]:
    """``.dat`` do vencedor de um resultado de seleção."""
    winners = list(getattr(result, "winners", []) or [])
    if not winners:
        return None
    foil = (getattr(result, "airfoils", {}) or {}).get(winners[0])
    src = getattr(foil, "source", None)
    if src and Path(src).is_file():
        return str(src)
    copied = [Path(p) for p in (getattr(result, "outputs", {}) or {}).get("winners", []) or []]
    for p in copied:
        if p.suffix.lower() == ".dat" and p.is_file():
            return str(p)
    return None


def gains_text(gains: dict, limit: int = 3) -> str:
    """Ganhos principais de um perfil otimizado, em texto curto (positivo = melhora)."""
    labels = {"CLmax": "CLmax", "CLref": "CL op.", "CL_CDref": "L/D", "CL_CDmax": "L/D máx",
              "CDref": "CD", "CDmin": "CDmin", "alpha_stall": "α estol", "payload_kg": "carga útil"}
    items = []
    for key, label in labels.items():
        try:
            g = float(gains.get(key))
        except (TypeError, ValueError):
            continue
        if g == g and abs(g) >= 0.5:
            items.append((abs(g), f"{label} {g:+.1f} %".replace(".", ",")))
    items.sort(reverse=True)
    return ", ".join(t for _a, t in items[:limit]) or "sem ganho relevante"


def optimized_candidates(app: Any, result: Any) -> list[tuple[str, str]]:
    """``[(rótulo, .dat)]`` dos perfis que melhoraram, na ordem do ranking final."""
    items = list(getattr(result, "results", []) or [])
    if not items:
        return []
    topsis = getattr(result, "topsis", None)
    order = [str(r["profile"]) for r in topsis.ranking()] if topsis is not None else []
    order += [r.profile for r in items if r.profile not in order]
    by_name = {r.profile: r for r in items}
    from iolayer.file_manager import safe_filename

    root = Path(app.app_config.runtime.outputs_dir)
    out = []
    for k, name in enumerate(order, start=1):
        r = by_name.get(name)
        if r is None or not getattr(r, "succeeded", True):
            continue
        hits = sorted(root.rglob(f"{safe_filename(r.profile)}_optimized.dat"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            out.append((f"{k}º {r.profile}_optimized: {gains_text(getattr(r, 'gains', {}) or {})}",
                        str(hits[0])))
    return out


def optimized_file(app: Any, result: Any) -> Optional[str]:
    """``.dat`` do melhor perfil otimizado (o 1º do ranking final)."""
    items = list(getattr(result, "results", []) or [])
    if not items:
        return None
    order = []
    topsis = getattr(result, "topsis", None)
    if topsis is not None:
        order = [str(r["profile"]) for r in topsis.ranking()]
    best = next((r for name in order for r in items if r.profile == name), items[0])
    if not getattr(best, "succeeded", True):
        return None
    from iolayer.file_manager import safe_filename

    root = Path(app.app_config.runtime.outputs_dir)
    hits = sorted(root.rglob(f"{safe_filename(best.profile)}_optimized.dat"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return str(hits[0]) if hits else None
