"""Janelas auxiliares: assistente de novo projeto, histórico e ambiente."""

from __future__ import annotations

import math
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, Any, List, Optional

from gui.widgets import PADDING, LabeledEntry


def _center(win: tk.Toplevel, parent: tk.Misc) -> None:
    win.update_idletasks()
    try:
        x = parent.winfo_rootx() + (parent.winfo_width() - win.winfo_width()) // 2
        y = parent.winfo_rooty() + max(40, (parent.winfo_height() - win.winfo_height()) // 3)
        win.geometry(f"+{max(0, x)}+{max(0, y)}")
    except tk.TclError:
        pass


# --------------------------------------------------------------------------- #
# Assistente de novo projeto
# --------------------------------------------------------------------------- #
class NewProjectWizard(tk.Toplevel):
    """Cinco perguntas que montam a configuração do projeto."""

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        from core.missions import mission_description, mission_names
        from core.project import QUALITY_LEVELS, QUALITY_TEXT

        self.app = app
        self.result = None
        self.title("Novo projeto")
        self.transient(app)
        self.resizable(False, False)
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Novo projeto", font=("", 13, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="As respostas preenchem a configuração; tudo pode ser mudado depois nas abas.",
                  foreground="#666666").grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 8))

        r = 2
        ttk.Label(body, text="1. Nome do projeto").grid(row=r, column=0, sticky="w", **PADDING)
        self.name = tk.StringVar(value="Novo projeto")
        ttk.Entry(body, textvariable=self.name, width=34).grid(row=r, column=1, sticky="w", **PADDING)

        r += 1
        ttk.Label(body, text="2. Missão / superfície").grid(row=r, column=0, sticky="nw", **PADDING)
        names = mission_names()
        self.mission = tk.StringVar(value="carga_maxima" if "carga_maxima" in names else (names[0] if names else ""))
        combo = ttk.Combobox(body, textvariable=self.mission, values=names, state="readonly", width=32)
        combo.grid(row=r, column=1, sticky="w", **PADDING)
        self.mission_text = tk.StringVar(value="")
        ttk.Label(body, textvariable=self.mission_text, wraplength=420, foreground="#555555", font=("", 8),
                  justify="left").grid(row=r + 1, column=0, columnspan=2, sticky="w", padx=8)

        def changed(_e=None):
            try:
                self.mission_text.set(mission_description(self.mission.get()))
            except Exception:  # noqa: BLE001
                self.mission_text.set("")
        combo.bind("<<ComboboxSelected>>", changed)
        changed()

        r += 2
        ttk.Label(body, text="3. Faixa de Reynolds do voo").grid(row=r, column=0, sticky="nw", **PADDING)
        re_box = ttk.Frame(body)
        re_box.grid(row=r, column=1, sticky="w")
        self.re_min = LabeledEntry(re_box, "decolagem", 200000, "float", width=10)
        self.re_max = LabeledEntry(re_box, "cruzeiro", 450000, "float", width=10)
        self.re_min.grid(row=0, column=0)
        self.re_max.grid(row=0, column=1)
        self.re_min.set_range(3e4, 3e6)
        self.re_max.set_range(3e4, 3e6)
        calc = ttk.Frame(body)
        calc.grid(row=r + 1, column=0, columnspan=2, sticky="w", padx=8)
        ttk.Label(calc, text="Não sabe? Re = V·c/ν:", font=("", 8)).pack(side="left")
        self.v_lo = tk.StringVar(value="11")
        self.v_hi = tk.StringVar(value="18")
        self.chord = tk.StringVar(value="0.35")
        for label, var in (("V decolagem [m/s]", self.v_lo), ("V cruzeiro", self.v_hi), ("corda [m]", self.chord)):
            ttk.Label(calc, text=label, font=("", 8)).pack(side="left", padx=(8, 2))
            ttk.Entry(calc, textvariable=var, width=6).pack(side="left")
        ttk.Button(calc, text="Calcular", command=self._calc_re).pack(side="left", padx=6)
        self.use_phases = tk.BooleanVar(value=True)
        ttk.Checkbutton(body, text="Ponderar a seleção pelas fases de voo (decolagem, subida, cruzeiro)",
                        variable=self.use_phases).grid(row=r + 2, column=0, columnspan=2, sticky="w", padx=8)

        r += 3
        ttk.Label(body, text="4. Pista disponível [m]").grid(row=r, column=0, sticky="w", **PADDING)
        self.runway = LabeledEntry(body, "", 60, "float", width=10)
        self.runway.grid(row=r, column=1, sticky="w")
        self.runway.set_range(10, 500)

        r += 1
        ttk.Label(body, text="5. Rápido ou preciso?").grid(row=r, column=0, sticky="nw", **PADDING)
        self.quality = tk.StringVar(value="Equilibrado")
        qbox = ttk.Frame(body)
        qbox.grid(row=r, column=1, sticky="w")
        for k, level in enumerate(QUALITY_LEVELS):
            ttk.Radiobutton(qbox, text=f"{level}: {QUALITY_TEXT[level]}", value=level,
                            variable=self.quality).grid(row=k, column=0, sticky="w", pady=1)

        r += 1
        btns = ttk.Frame(body)
        btns.grid(row=r, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(btns, text="Cancelar", command=self.destroy).pack(side="right")
        ttk.Button(btns, text="Criar projeto", command=self._ok).pack(side="right", padx=6)
        _center(self, app)
        self.grab_set()

    def _calc_re(self) -> None:
        from core.project import reynolds

        try:
            v_lo, v_hi, c = (float(x.get().replace(",", ".")) for x in (self.v_lo, self.v_hi, self.chord))
        except ValueError:
            messagebox.showerror("Reynolds", "Velocidades e corda precisam ser números.", parent=self)
            return
        self.re_min.set(f"{round(reynolds(v_lo, c), -3):.0f}")
        self.re_max.set(f"{round(reynolds(v_hi, c), -3):.0f}")

    def _ok(self) -> None:
        from core.project import WizardAnswers, apply_wizard

        answers = WizardAnswers(name=self.name.get(), mission=self.mission.get(),
                                re_min=self.re_min.get(0.0) or 0.0, re_max=self.re_max.get(0.0) or 0.0,
                                runway_m=self.runway.get(0.0) or 0.0, quality=self.quality.get(),
                                use_phases=bool(self.use_phases.get()))
        try:
            self.result = apply_wizard(self.app.app_config, answers)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Novo projeto", str(exc), parent=self)
            return
        self.destroy()


# --------------------------------------------------------------------------- #
# Histórico
# --------------------------------------------------------------------------- #
class HistoryWindow(tk.Toplevel):
    """Lista das execuções, com relatório, restauração e comparação de duas."""

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        self.app = app
        self.title("Histórico de execuções")
        self.geometry("1000x560")
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(fill="x")
        ttk.Label(top, text="Selecione uma execução, ou duas com Ctrl para comparar.").pack(side="left")
        self.filter = tk.StringVar(value="todas")
        self.combo = ttk.Combobox(top, textvariable=self.filter, state="readonly", width=26)
        self.combo.pack(side="right")
        ttk.Label(top, text="Aba:").pack(side="right", padx=4)
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self._fill())

        cols = ("quando", "aba", "perfil", "duração", "resumo")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", selectmode="extended")
        widths = (90, 160, 140, 70, 520)
        for c, w in zip(cols, widths):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, stretch=(c == "resumo"))
        self.tree.pack(fill="both", expand=True, padx=8)
        btns = ttk.Frame(self, padding=8)
        btns.pack(fill="x")
        for text, cmd in (("Abrir relatório", self._report), ("Abrir pasta", self._folder),
                          ("Comparar as duas selecionadas", self._compare),
                          ("Restaurar esta configuração", self._restore)):
            ttk.Button(btns, text=text, command=cmd).pack(side="left", padx=3)
        self.detail = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.detail, wraplength=960, justify="left", padding=(8, 0, 8, 8)).pack(
            fill="x")
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._show())
        self.tree.bind("<Double-1>", lambda _e: self._report())
        self._fill()

    def _records(self):
        from core.history import load_all

        return load_all(self.app.app_config.runtime.outputs_dir)

    def _fill(self) -> None:
        self.records = self._records()
        titles = sorted({r.title for r in self.records})
        self.combo["values"] = ["todas"] + titles
        want = self.filter.get()
        self.tree.delete(*self.tree.get_children())
        from core.cost import format_duration

        for i, r in enumerate(self.records):
            if want != "todas" and r.title != want:
                continue
            perfil = Path(r.active_airfoil).stem if r.active_airfoil else ""
            self.tree.insert("", "end", iid=str(i), values=(r.when, r.title, perfil, format_duration(r.seconds),
                                                            r.summary))
        if not self.records:
            self.detail.set("Nenhuma execução registrada ainda. Cada execução bem-sucedida entra aqui.")

    def _selected(self) -> List[Any]:
        return [self.records[int(i)] for i in self.tree.selection()]

    def _show(self) -> None:
        sel = self._selected()
        if len(sel) == 1:
            r = sel[0]
            nums = "; ".join(f"{k}: {v:.4g}" for k, v in r.numbers.items() if math.isfinite(v))
            self.detail.set(f"{r.summary}\n{nums}")

    def _report(self) -> None:
        sel = self._selected()
        if sel and sel[0].report and Path(sel[0].report).is_file():
            webbrowser.open(Path(sel[0].report).resolve().as_uri())
        elif sel:
            messagebox.showinfo("Histórico", "Esta execução não gerou relatório.", parent=self)

    def _folder(self) -> None:
        sel = self._selected()
        target = Path(sel[0].report).parent if sel and sel[0].report else Path(sel[0].path).parent if sel else None
        if target is not None and target.exists():
            webbrowser.open(target.resolve().as_uri())

    def _restore(self) -> None:
        sel = self._selected()
        if len(sel) != 1:
            messagebox.showinfo("Histórico", "Selecione uma execução.", parent=self)
            return
        if not messagebox.askyesno("Restaurar", "Trocar a configuração atual pela usada nesta execução? "
                                                "Os campos de todas as abas mudam.", parent=self):
            return
        self.app.open_project(sel[0].config_file, remember=False)

    def _compare(self) -> None:
        sel = self._selected()
        if len(sel) != 2:
            messagebox.showinfo("Comparar", "Selecione exatamente duas execuções (Ctrl + clique).", parent=self)
            return
        CompareWindow(self, *sorted(sel, key=lambda r: r.started))


class CompareWindow(tk.Toplevel):
    def __init__(self, master: tk.Misc, a: Any, b: Any) -> None:
        super().__init__(master)
        from core.config import AppConfig
        from core.history import config_diff
        from core.summaries import diff_numbers

        self.title("Comparação de execuções")
        self.geometry("880x560")
        ttk.Label(self, text=f"A: {a.title} em {a.when}    ×    B: {b.title} em {b.when}",
                  font=("", 10, "bold"), padding=8).pack(anchor="w")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        res = ttk.Frame(nb)
        nb.add(res, text="  Resultados  ")
        tree = ttk.Treeview(res, columns=("item", "A", "B", "B − A"), show="headings")
        for c, w in (("item", 300), ("A", 140), ("B", 140), ("B − A", 140)):
            tree.heading(c, text=c)
            tree.column(c, width=w)
        tree.pack(fill="both", expand=True)
        tree.insert("", "end", values=("perfil ativo", Path(a.active_airfoil).stem, Path(b.active_airfoil).stem, ""))
        for key, va, vb in diff_numbers(a.numbers, b.numbers):
            d = vb - va if math.isfinite(va) and math.isfinite(vb) else float("nan")
            tree.insert("", "end", values=(key, f"{va:.4g}", f"{vb:.4g}", "" if math.isnan(d) else f"{d:+.4g}"))
        ttk.Label(res, text=f"A: {a.summary}\n\nB: {b.summary}", wraplength=840, justify="left",
                  padding=6).pack(fill="x")

        cfg = ttk.Frame(nb)
        nb.add(cfg, text="  O que mudou na configuração  ")
        tree2 = ttk.Treeview(cfg, columns=("campo", "A", "B"), show="headings")
        for c, w in (("campo", 360), ("A", 220), ("B", 220)):
            tree2.heading(c, text=c)
            tree2.column(c, width=w)
        tree2.pack(fill="both", expand=True)
        try:
            rows = config_diff(AppConfig.load(a.config_file), AppConfig.load(b.config_file))
        except Exception as exc:  # noqa: BLE001
            rows = [("(não foi possível ler as configurações)", str(exc), "")]
        if not rows:
            rows = [("nenhuma diferença", "", "")]
        for path, va, vb in rows:
            tree2.insert("", "end", values=(path, str(va)[:60], str(vb)[:60]))

        curves = ttk.Frame(nb)
        nb.add(curves, text="  Curvas  ")
        CurveCompare(curves, a, b).pack(fill="both", expand=True)
        nb.select(curves if (getattr(a, "tables", None) and getattr(b, "tables", None)) else res)


def read_csv_columns(path: str) -> Dict[str, List[float]]:
    """Colunas numéricas de um CSV (vírgula ou ponto e vírgula; decimal com ponto ou vírgula)."""
    import csv

    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    dialect = ";" if text.count(";") > text.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=dialect))
    if len(rows) < 2:
        return {}
    head = [h.strip() for h in rows[0]]
    cols: Dict[str, List[float]] = {h: [] for h in head}
    for row in rows[1:]:
        for h, cell in zip(head, row):
            try:
                cols[h].append(float(cell.replace(",", ".") if dialect == ";" else cell))
            except ValueError:
                cols[h].append(float("nan"))
    return {h: v for h, v in cols.items() if v and sum(math.isfinite(x) for x in v) >= 2}


class CurveCompare(ttk.Frame):
    """Duas execuções na mesma figura: escolhe a tabela, o eixo x e o eixo y."""

    def __init__(self, master: tk.Misc, a: Any, b: Any) -> None:
        super().__init__(master)
        self.a, self.b = a, b
        ta = {Path(p).name: p for p in getattr(a, "tables", []) or [] if Path(p).is_file()}
        tb = {Path(p).name: p for p in getattr(b, "tables", []) or [] if Path(p).is_file()}
        self.common = sorted(set(ta) & set(tb))
        self.ta, self.tb = ta, tb
        if not self.common:
            ttk.Label(self, padding=12, wraplength=760, justify="left", text=(
                "Estas execuções não têm tabelas em comum guardadas. As cópias das tabelas entram no histórico "
                "a partir desta versão: rode de novo as duas situações para comparar as curvas.")).pack(anchor="w")
            return
        bar = ttk.Frame(self, padding=(6, 6))
        bar.pack(fill="x")
        self.table = tk.StringVar(value=self.common[0])
        self.xcol, self.ycol = tk.StringVar(), tk.StringVar()
        ttk.Label(bar, text="Tabela").pack(side="left")
        tcombo = ttk.Combobox(bar, textvariable=self.table, values=self.common, state="readonly", width=30)
        tcombo.pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="x").pack(side="left")
        self.xcombo = ttk.Combobox(bar, textvariable=self.xcol, state="readonly", width=14)
        self.xcombo.pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="y").pack(side="left")
        self.ycombo = ttk.Combobox(bar, textvariable=self.ycol, state="readonly", width=14)
        self.ycombo.pack(side="left", padx=4)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(7, 4.2), dpi=100, layout="constrained")
        self.ax = self.fig.add_subplot()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        tb_ = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        tb_.update()
        tb_.pack(fill="x")
        tcombo.bind("<<ComboboxSelected>>", lambda _e: self._load())
        self.xcombo.bind("<<ComboboxSelected>>", lambda _e: self._draw())
        self.ycombo.bind("<<ComboboxSelected>>", lambda _e: self._draw())
        self._load()

    def _load(self) -> None:
        try:
            self.da = read_csv_columns(self.ta[self.table.get()])
            self.db = read_csv_columns(self.tb[self.table.get()])
        except OSError:
            self.da, self.db = {}, {}
        cols = [c for c in self.da if c in self.db]
        self.xcombo["values"] = self.ycombo["values"] = cols
        if cols:
            prefer_x = next((c for c in cols if c.lower() in ("alpha", "alfa", "α", "y_m", "y", "v_ms")), cols[0])
            prefer_y = next((c for c in cols if c.upper() in ("CL", "CD", "CL_CD")), cols[min(1, len(cols) - 1)])
            self.xcol.set(prefer_x)
            self.ycol.set(prefer_y)
        self._draw()

    def _draw(self) -> None:
        self.ax.clear()
        x, y = self.xcol.get(), self.ycol.get()
        for data, label, colour, style in ((self.da, f"A ({self.a.when})", "#0072B2", "-"),
                                           (self.db, f"B ({self.b.when})", "#D55E00", "--")):
            if x in data and y in data:
                self.ax.plot(data[x], data[y], style, color=colour, marker="o", ms=3, label=label)
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.grid(alpha=0.3)
        if self.ax.lines:
            self.ax.legend()
        self.canvas.draw_idle()


# --------------------------------------------------------------------------- #
# Ambiente
# --------------------------------------------------------------------------- #
class EnvironmentWindow(tk.Toplevel):
    """Resultado da checagem do ambiente, com o que cada falta impede."""

    def __init__(self, app: Any, first_run: bool = False) -> None:
        super().__init__(app)
        self.app = app
        self.title("Verificar ambiente")
        self.geometry("1100x440")
        self.transient(app)
        intro = ("Primeira abertura: veja se está tudo pronto. Esta janela também fica em "
                 "Ferramentas › Verificar ambiente.") if first_run else "Estado das dependências do programa."
        ttk.Label(self, text=intro, padding=(10, 8)).pack(anchor="w")
        cols = ("", "item", "estado", "serve para", "como resolver")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=12)
        for c, w in zip(cols, (30, 100, 260, 220, 300)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, stretch=(c == "como resolver"))
        self.tree.pack(fill="both", expand=True, padx=10)
        self.summary = tk.StringVar(value="Verificando…")
        ttk.Label(self, textvariable=self.summary, font=("", 9, "bold"), padding=(10, 6)).pack(anchor="w")
        btns = ttk.Frame(self, padding=(10, 0, 10, 10))
        btns.pack(fill="x")
        ttk.Button(btns, text="Definir caminho do XFOIL…", command=self._xfoil).pack(side="left")
        ttk.Button(btns, text="Verificar de novo", command=self._run).pack(side="left", padx=6)
        ttk.Button(btns, text="Fechar", command=self.destroy).pack(side="right")
        _center(self, app)
        self._run()

    def _run(self) -> None:
        from core.environment import run_checks, summary

        self.tree.delete(*self.tree.get_children())
        self.summary.set("Verificando… (o OpenFOAM pode levar alguns segundos)")
        config = self.app.app_config

        box: dict = {}

        def work():
            try:
                box["checks"] = run_checks(config)
            except Exception as exc:  # noqa: BLE001
                box["error"] = str(exc)

        def poll():
            if not self.winfo_exists():
                return
            if "checks" in box:
                self._show(box["checks"], summary(box["checks"]))
            elif "error" in box:
                self.summary.set(f"Falha na checagem: {box['error']}")
            else:
                self.after(200, poll)

        threading.Thread(target=work, daemon=True).start()
        self.after(200, poll)

    def _show(self, checks, text: str) -> None:
        if not self.winfo_exists():
            return
        for c in checks:
            mark = "✓" if c.ok else ("✗" if c.required else "○")
            kind = "" if c.ok else (" (essencial)" if c.required else " (opcional)")
            self.tree.insert("", "end", values=(mark, c.name, c.detail[:80] + kind, c.needed_for,
                                                "" if c.ok else c.fix))
        self.summary.set(text + "   ✓ ok · ✗ falta essencial · ○ opcional ausente")

    def _xfoil(self) -> None:
        self.app._set_xfoil_path()
        self._run()


def ask_new_project(app: Any) -> Optional[Any]:
    win = NewProjectWizard(app)
    app.wait_window(win)
    return win.result
