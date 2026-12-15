"""Widgets reutilizáveis da interface (Tkinter).

Tkinter foi escolhido por vir na biblioteca padrão do Python: a ferramenta pode
ser instalada num computador de equipe sem nenhuma dependência gráfica extra,
o que importa mais em ambiente de competição do que o refinamento visual.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

PADDING = {"padx": 6, "pady": 3}


#: Largura máxima da dica de um campo, em pixels, antes de quebrar a linha.
TOOLTIP_WRAP = 215


class LabeledEntry(ttk.Frame):
    """Rótulo + campo de entrada com conversão e validação de tipo.

    Args:
        master: Widget pai.
        label: Texto do rótulo.
        value: Valor inicial.
        kind: ``float``, ``int`` ou ``str``.
        width: Largura do campo.
        tooltip: Texto de ajuda exibido abaixo do campo, com quebra de linha
            automática.
    """

    def __init__(
        self,
        master: tk.Misc,
        label: str,
        value: Any = "",
        kind: str = "float",
        width: int = 12,
        tooltip: str = "",
    ) -> None:
        super().__init__(master)
        self.kind = kind
        self.label_text = label
        self.range: Tuple[Optional[float], Optional[float]] = (None, None)
        self.variable = tk.StringVar(value="" if value is None else str(value))

        ttk.Label(self, text=label).grid(row=0, column=0, sticky="w", **PADDING)
        self.entry = ttk.Entry(self, textvariable=self.variable, width=width)
        self.entry.grid(row=0, column=1, sticky="w", **PADDING)
        # Marcador de valor inválido ou fora da faixa usual (validação na hora).
        self.warning = ttk.Label(self, text="⚠", foreground="#C25E00", font=("", 10, "bold"))
        self._warning_text = ""
        _attach_tooltip(self.warning, lambda: self._warning_text)
        self.variable.trace_add("write", lambda *_a: self._validate())
        if tooltip:
            # ``wraplength`` não é enfeite: sem ele a dica vira uma linha só,
            # e uma dica longa estica a coluna inteira do formulário — os
            # rótulos dos campos vizinhos aparecem cortados sem que fique
            # claro o motivo.
            ttk.Label(
                self, text=tooltip, foreground="#666666", font=("", 8),
                wraplength=TOOLTIP_WRAP, justify="left",
            ).grid(row=1, column=0, columnspan=2, sticky="w", padx=6)
        self.columnconfigure(1, weight=1)

    def set_range(self, lo: Optional[float], hi: Optional[float]) -> None:
        """Faixa plausível: fora dela o campo ganha um ⚠ (sem bloquear a execução)."""
        self.range = (lo, hi)
        self._validate()

    def problem(self) -> str:
        """Texto do problema do valor atual, ou ``""`` se estiver bom."""
        text = self.variable.get().strip()
        if not text or self.kind == "str":
            return ""
        value = self.get(default=None)
        if value is None:
            kind = "um número inteiro" if self.kind == "int" else "um número"
            return f"'{text}' não é {kind}."
        lo, hi = self.range
        if lo is not None and value < lo:
            return f"{value:g} está abaixo da faixa usual ({lo:g} a {hi:g})." if hi is not None else \
                f"{value:g} está abaixo do usual (mín. {lo:g})."
        if hi is not None and value > hi:
            return f"{value:g} está acima da faixa usual ({lo:g} a {hi:g})." if lo is not None else \
                f"{value:g} está acima do usual (máx. {hi:g})."
        return ""

    def _validate(self) -> None:
        msg = self.problem()
        self._warning_text = msg
        try:
            if msg:
                self.warning.grid(row=0, column=2, sticky="w")
            else:
                self.warning.grid_remove()
        except tk.TclError:
            pass

    def set_enabled(self, enabled: bool) -> None:
        """Habilita ou desabilita o campo, mantendo o rótulo legível."""
        self.entry.configure(state="normal" if enabled else "disabled")

    def get(self, default: Any = None) -> Any:
        """Valor convertido; devolve ``default`` se o texto for inválido."""
        text = self.variable.get().strip()
        if not text:
            return default
        try:
            if self.kind == "float":
                return float(text.replace(",", "."))
            if self.kind == "int":
                return int(float(text.replace(",", ".")))
            return text
        except ValueError:
            return default

    def set(self, value: Any) -> None:
        """Define o valor exibido."""
        self.variable.set("" if value is None else str(value))

    def is_valid(self) -> bool:
        """``True`` se o texto atual converte para o tipo esperado."""
        return self.get(default=None) is not None or not self.variable.get().strip()


class MetricsTable(ttk.Frame):
    """Tabela editável de métricas: seleção, critério, peso, alvo e limite.

    Permite ao usuário controlar todos os aspectos de cada critério do TOPSIS
    sem sair da interface, incluindo os critérios de alvo e de limite.
    """

    CRITERIA = ("benefit", "cost", "target", "min_bound", "max_bound")
    CRITERIA_LABELS = {
        "benefit": "benefício",
        "cost": "custo",
        "target": "alvo",
        "min_bound": "piso obrigatório",
        "max_bound": "teto obrigatório",
    }

    def __init__(
        self,
        master: tk.Misc,
        available: Mapping[str, str],
        on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master)
        self.available = dict(available)
        self.on_change = on_change
        self.rows: Dict[str, Dict[str, Any]] = {}
        self._build()

    def _build(self) -> None:
        headers = ("Usar", "Métrica", "Tipo", "Peso", "Alvo", "Limite")
        for column, text in enumerate(headers):
            ttk.Label(self, text=text, font=("", 9, "bold")).grid(
                row=0, column=column, sticky="w", padx=4, pady=(2, 4)
            )

        for index, (name, description) in enumerate(self.available.items(), start=1):
            enabled = tk.BooleanVar(value=False)
            criterion = tk.StringVar(value="benefit")
            weight = tk.StringVar(value="0.10")
            target = tk.StringVar(value="")
            bound = tk.StringVar(value="")

            ttk.Checkbutton(
                self, variable=enabled, command=self._changed
            ).grid(row=index, column=0, padx=4)

            label = ttk.Label(self, text=name, width=16)
            label.grid(row=index, column=1, sticky="w", padx=4)
            _attach_tooltip(label, description)

            combo = ttk.Combobox(
                self,
                textvariable=criterion,
                values=[self.CRITERIA_LABELS[c] for c in self.CRITERIA],
                width=16,
                state="readonly",
            )
            combo.set(self.CRITERIA_LABELS["benefit"])
            combo.grid(row=index, column=2, padx=4)
            combo.bind("<<ComboboxSelected>>", lambda _e: self._changed())

            ttk.Entry(self, textvariable=weight, width=8).grid(row=index, column=3, padx=4)
            ttk.Entry(self, textvariable=target, width=8).grid(row=index, column=4, padx=4)
            ttk.Entry(self, textvariable=bound, width=8).grid(row=index, column=5, padx=4)

            self.rows[name] = {
                "enabled": enabled,
                "criterion": criterion,
                "combo": combo,
                "weight": weight,
                "target": target,
                "bound": bound,
            }

    def _changed(self) -> None:
        if self.on_change:
            self.on_change()

    # ------------------------------------------------------------------ #
    def load(self, metrics: Mapping[str, Any]) -> None:
        """Preenche a tabela a partir das especificações da configuração."""
        for name, row in self.rows.items():
            spec = metrics.get(name)
            row["enabled"].set(spec is not None and getattr(spec, "enabled", True))
            if spec is None:
                row["combo"].set(self.CRITERIA_LABELS["benefit"])
                row["weight"].set("0.10")
                row["target"].set("")
                row["bound"].set("")
                continue
            row["combo"].set(
                self.CRITERIA_LABELS.get(spec.criterion, spec.criterion)
            )
            row["weight"].set(f"{spec.weight:.4g}")
            row["target"].set("" if spec.target is None else f"{spec.target:g}")
            row["bound"].set("" if spec.bound is None else f"{spec.bound:g}")

    def collect(self) -> Dict[str, Dict[str, Any]]:
        """Lê a tabela e devolve as especificações das métricas habilitadas.

        Returns:
            ``{métrica: {criterion, weight, target, bound}}``.
        """
        inverse = {v: k for k, v in self.CRITERIA_LABELS.items()}
        result: Dict[str, Dict[str, Any]] = {}
        for name, row in self.rows.items():
            if not row["enabled"].get():
                continue
            result[name] = {
                "criterion": inverse.get(row["combo"].get(), "benefit"),
                "weight": _to_float(row["weight"].get(), 0.1),
                "target": _to_float(row["target"].get(), None),
                "bound": _to_float(row["bound"].get(), None),
            }
        return result

    def normalize_weights(self) -> None:
        """Renormaliza os pesos das métricas habilitadas para somar 1."""
        enabled = [r for r in self.rows.values() if r["enabled"].get()]
        total = sum(_to_float(r["weight"].get(), 0.0) or 0.0 for r in enabled)
        if total <= 0:
            return
        for row in enabled:
            value = (_to_float(row["weight"].get(), 0.0) or 0.0) / total
            row["weight"].set(f"{value:.4f}")


class LogPanel(ttk.Frame):
    """Painel de log com rolagem automática e coloração por nível."""

    COLORS = {
        "DEBUG": "#888888",
        "INFO": "#1a1a1a",
        "WARNING": "#B8860B",
        "ERROR": "#9E1F63",
        "CRITICAL": "#9E1F63",
    }

    def __init__(self, master: tk.Misc, height: int = 12) -> None:
        super().__init__(master)
        self.text = tk.Text(self, height=height, wrap="none", state="disabled",
                            font=("Consolas", 9))
        scroll_y = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll_y.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        for level, color in self.COLORS.items():
            self.text.tag_configure(level, foreground=color)

    def append(self, level: str, message: str) -> None:
        """Acrescenta uma linha ao log."""
        self.text.configure(state="normal")
        self.text.insert("end", message + "\n", level)
        self.text.see("end")
        # Limita o buffer para não degradar a interface em lotes longos.
        if int(self.text.index("end-1c").split(".")[0]) > 3000:
            self.text.delete("1.0", "500.0")
        self.text.configure(state="disabled")

    def clear(self) -> None:
        """Limpa o painel."""
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")


class ProgressPanel(ttk.Frame):
    """Barra de progresso com contadores e cronômetro."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.stage = tk.StringVar(value="aguardando")
        self.current = tk.StringVar(value="—")
        self.counts = tk.StringVar(value="0 concluídos · 0 restantes · 0 falhas")
        self.elapsed = tk.StringVar(value="00:00")

        ttk.Label(self, text="Etapa:").grid(row=0, column=0, sticky="w", **PADDING)
        ttk.Label(self, textvariable=self.stage, font=("", 9, "bold")).grid(
            row=0, column=1, sticky="w", **PADDING
        )
        ttk.Label(self, text="Tempo:").grid(row=0, column=2, sticky="e", **PADDING)
        ttk.Label(self, textvariable=self.elapsed).grid(row=0, column=3, sticky="w", **PADDING)

        ttk.Label(self, text="Item atual:").grid(row=1, column=0, sticky="w", **PADDING)
        ttk.Label(self, textvariable=self.current).grid(
            row=1, column=1, columnspan=3, sticky="w", **PADDING
        )

        self.bar = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.bar.grid(row=2, column=0, columnspan=4, sticky="ew", padx=6, pady=(6, 2))

        ttk.Label(self, textvariable=self.counts, foreground="#555555").grid(
            row=3, column=0, columnspan=4, sticky="w", **PADDING
        )
        self.columnconfigure(1, weight=1)

    def update_progress(
        self, done: int, total: int, item: str, status: str, failures: int
    ) -> None:
        """Atualiza a barra e os contadores."""
        self.bar["maximum"] = max(1, total)
        self.bar["value"] = done
        self.current.set(f"{item} ({status})" if item else "—")
        self.counts.set(
            f"{done} concluídos · {max(0, total - done)} restantes · {failures} falhas"
        )

    def set_elapsed(self, seconds: float) -> None:
        """Atualiza o cronômetro."""
        minutes, secs = divmod(int(seconds), 60)
        hours, minutes = divmod(minutes, 60)
        self.elapsed.set(
            f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
        )

    def reset(self) -> None:
        """Zera o painel."""
        self.bar["value"] = 0
        self.stage.set("aguardando")
        self.current.set("—")
        self.counts.set("0 concluídos · 0 restantes · 0 falhas")
        self.elapsed.set("00:00")


class ScrollableFrame(ttk.Frame):
    """Container com rolagem para formulários longos.

    O conteúdo nunca é cortado: a largura acompanha o painel, mas não fica
    menor que a largura que os campos pedem; se o painel for mais estreito
    (tela pequena, fonte grande, escala do Windows), aparece a barra
    horizontal em vez de campos comidos. A roda do mouse rola só o formulário
    que está sob o ponteiro, e só quando ele é maior que a área visível.
    """

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        canvas = tk.Canvas(self, highlightthickness=0)
        self.canvas = canvas
        ysb = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        xsb = ttk.Scrollbar(self, orient="horizontal", command=canvas.xview)
        self.inner = ttk.Frame(canvas)
        self._window = canvas.create_window((0, 0), window=self.inner, anchor="nw")
        canvas.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        canvas._scrollable = self

        canvas.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        self._xsb = xsb
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.inner.bind("<Configure>", lambda _e: self._layout())
        canvas.bind("<Configure>", lambda _e: self._schedule_reflow())
        self._reflow_job = None
        self._reflow_width = -1
        self._natural_width = 0
        self._post_rw = 0
        self._in_reflow = False
        _install_wheel(self.winfo_toplevel())

    def required_width(self) -> int:
        """Largura que o formulário pede com os textos sem quebra extra."""
        return max(self._natural_width, self.inner.winfo_reqwidth()) if self._natural_width else \
            self.inner.winfo_reqwidth()

    # -- textos que se ajustam à largura -------------------------------- #
    def _schedule_reflow(self) -> None:
        self._layout()
        if self._reflow_job is not None:
            try:
                self.after_cancel(self._reflow_job)
            except tk.TclError:
                pass
        self._reflow_job = self.after(150, self._reflow)

    def _labels(self) -> list:
        found, stack = [], [self.inner]
        while stack:
            w = stack.pop()
            try:
                children = w.winfo_children()
            except tk.TclError:
                continue
            stack.extend(children)
            if w.winfo_class() in ("TLabel", "Label") and not str(w.cget("image")):
                if not hasattr(w, "_wrap_orig"):
                    wl = int(float(str(w.cget("wraplength") or 0) or 0))
                    w._wrap_orig = wl if wl > 0 else w.winfo_reqwidth()
                if w._wrap_orig >= 170:
                    found.append(w)
        return found

    def _overflow(self, w: tk.Misc, cw: int) -> int:
        try:
            return w.winfo_rootx() - self.inner.winfo_rootx() + w.winfo_reqwidth() - cw
        except tk.TclError:
            return 0

    def _worst_frame(self, cw: int, done: set):
        """Quadro mais interno (mais fundo na árvore) que ainda passa da borda."""
        best, best_depth = None, -1
        stack = [(self.inner, 0)]
        while stack:
            w, d = stack.pop()
            try:
                children = w.winfo_children()
            except tk.TclError:
                continue
            if not children or not w.winfo_ismapped():
                continue
            for c in children:
                stack.append((c, d + 1))
            if w is self.inner or isinstance(w, LabeledEntry) or str(w) in done:
                continue
            if w.winfo_class() not in ("TFrame", "Frame", "TLabelframe", "Labelframe"):
                continue
            if self._overflow(w, cw) > -14 and d > best_depth:
                best, best_depth = w, d
        return best

    def _shrink_inside(self, frame: tk.Misc, cw: int) -> bool:
        """Quebra os textos de ``frame``; ``True`` se isso bastou para caber."""
        labs = []
        stack = [frame]
        while stack:
            w = stack.pop()
            try:
                stack.extend(w.winfo_children())
            except tk.TclError:
                continue
            if w.winfo_class() in ("TLabel", "Label") and not str(w.cget("image")) and w.winfo_ismapped():
                if not hasattr(w, "_wrap_orig"):
                    wl = int(float(str(w.cget("wraplength") or 0) or 0))
                    w._wrap_orig = wl if wl > 0 else w.winfo_reqwidth()
                if w.winfo_reqwidth() > 100:
                    labs.append(w)
        if not labs:
            return False
        before = {str(l): l.cget("wraplength") for l in labs}
        for _ in range(5):
            for lab in labs:
                lab.configure(wraplength=max(100, int(lab.winfo_reqwidth() * 0.85)))
            self.inner.update_idletasks()
            self._layout()
            self.inner.update_idletasks()
            if self._overflow(frame, cw) <= -14 or self.inner.winfo_reqwidth() <= cw:
                return True
        # Não bastou: devolve os textos como estavam (o quadro vai virar coluna).
        for lab in labs:
            lab.configure(wraplength=before[str(lab)])
        self.inner.update_idletasks()
        self._layout()
        self.inner.update_idletasks()
        return False

    def _fit_labels(self, labels: list, cw: int) -> None:
        """Quebra só os textos que passam da borda visível, na largura que sobra."""
        for _ in range(3):
            changed = False
            ix = self.inner.winfo_rootx()
            for lab in labels:
                if not lab.winfo_ismapped():
                    continue
                x = lab.winfo_rootx() - ix
                if x + lab.winfo_reqwidth() > cw - 4:
                    target = max(120, cw - x - 12)
                    if target < int(float(str(lab.cget("wraplength")) or 0) or 10 ** 6):
                        lab.configure(wraplength=target)
                        changed = True
            if not changed:
                break
            self.inner.update_idletasks()
            self._layout()
            self.inner.update_idletasks()

    def _reflow(self) -> None:
        """Quebra os textos longos para caber na largura visível (sem cortar nada)."""
        self._reflow_job = None
        try:
            cw = self.canvas.winfo_width()
        except tk.TclError:
            return
        if cw < 50 or abs(cw - self._reflow_width) < 8:
            return
        self._reflow_width = cw
        labels = self._labels()
        self._in_reflow = True
        try:
            self._do_reflow(labels, cw)
        finally:
            self._in_reflow = False

    def _do_reflow(self, labels: list, cw: int) -> None:
        _restore_grids(self.inner)
        for lab in labels:
            lab.configure(wraplength=lab._wrap_orig)
        self.inner.update_idletasks()
        self._natural_width = self.inner.winfo_reqwidth()
        self._layout()
        self.inner.update_idletasks()
        if self.inner.winfo_reqwidth() > cw:
            self._fit_labels(labels, cw)
        # Ainda largo: começando pelo quadro mais interno que passa da borda,
        # primeiro quebra os textos dele; se não bastar, põe os campos dele
        # um embaixo do outro.
        done = set()
        for _ in range(60):
            if self.inner.winfo_reqwidth() <= cw:
                break
            frame = self._worst_frame(cw, done)
            if frame is None:
                break
            done.add(str(frame))
            if self._shrink_inside(frame, cw):
                continue
            if frame in _multi_column_forms(frame):
                _stack_grid(frame)
            elif frame in _packed_rows(frame):
                _stack_pack(frame)
            else:
                continue
            self.inner.update_idletasks()
            self._layout()
            self.inner.update_idletasks()
            self._fit_labels(labels, cw)
        self._post_rw = self.inner.winfo_reqwidth()
        self._layout()

    def _layout(self) -> None:
        canvas = self.canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        rw, rh = self.inner.winfo_reqwidth(), self.inner.winfo_reqheight()
        width = max(cw, rw)
        if int(canvas.itemcget(self._window, "width") or 0) != width:
            canvas.itemconfigure(self._window, width=width)
        # Região de rolagem nunca menor que a área visível: conteúdo curto fica no topo.
        canvas.configure(scrollregion=(0, 0, width, max(rh, ch)))
        # Conteúdo novo mais largo (caixa aberta, texto trocado): refaz o ajuste.
        if (rw > cw + 1 and not self._in_reflow and self._reflow_job is None and cw > 50
                and abs(rw - self._post_rw) > 8):
            self._reflow_width = -1
            self._reflow_job = self.after(150, self._reflow)
        if rw > cw + 1:
            if not self._xsb.winfo_manager():
                self._xsb.grid(row=1, column=0, sticky="ew")
        elif self._xsb.winfo_manager():
            self._xsb.grid_remove()
            canvas.xview_moveto(0)
        if rh <= ch:
            canvas.yview_moveto(0)


_INPUTS = ("TEntry", "Entry", "TCombobox", "TSpinbox", "Spinbox", "TCheckbutton", "TRadiobutton", "TButton")


def _is_input(w: tk.Misc) -> bool:
    return w.winfo_class() in _INPUTS or isinstance(w, LabeledEntry)


def _multi_column_forms(inner: tk.Misc) -> list:
    """Quadros com campos lado a lado em ``grid`` (candidatos a virar uma coluna)."""
    out, stack = [], [inner]
    while stack:
        w = stack.pop()
        try:
            children = w.winfo_children()
        except tk.TclError:
            continue
        stack.extend(children)
        if isinstance(w, LabeledEntry):
            continue
        try:
            slaves = w.grid_slaves()
        except tk.TclError:
            continue
        if len(slaves) < 3 or any(s.winfo_class() in ("Treeview", "Canvas", "Text", "Listbox") for s in slaves):
            continue
        if getattr(w, "_stacked", False):
            continue
        rows = {}
        for sl in slaves:
            info = sl.grid_info()
            rows.setdefault(int(info["row"]), []).append((int(info["column"]), sl))
        wide = any(sum(1 for c, sl in items if _is_input(sl)) >= 2 and max(c for c, _ in items) >= 1
                   for items in rows.values())
        if wide:
            out.append(w)
    return out


def _stack_grid(frame: tk.Misc) -> None:
    """Põe os campos de ``frame`` um embaixo do outro, cada dica junto do seu campo."""
    slaves = frame.grid_slaves()
    infos = []
    for sl in slaves:
        info = {k: v for k, v in sl.grid_info().items() if k != "in"}
        if not hasattr(sl, "_grid_orig"):
            sl._grid_orig = dict(info)
        infos.append((int(info["row"]), int(info["column"]), int(info.get("columnspan", 1)), sl, info))
    if not infos:
        return
    entries_mode = any(isinstance(sl, LabeledEntry) for *_x, sl, _i in infos)
    step = 1 if entries_mode else 2
    infos.sort(key=lambda t: (t[0], t[1]))
    # Faixas: uma linha com campos e as linhas seguintes só de texto (dicas).
    bands, current = [], None
    for row in sorted({t[0] for t in infos}):
        items = [t for t in infos if t[0] == row]
        has_input = any(_is_input(t[3]) or t[3].winfo_children() for t in items)
        if current is None or has_input:
            current = []
            bands.append(current)
        current.extend(items)
    new_row = 0
    for band in bands:
        groups, order = {}, []
        for r, c, cs, sl, info in band:
            key = ("span", r, c) if cs > step else c // step
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append((r, c, cs, sl, info))
        for key in order:
            items = groups[key]
            base_r = min(t[0] for t in items)
            span_rows = 0
            for r, c, cs, sl, info in items:
                col = 0 if isinstance(key, tuple) else c - key * step
                rr = new_row + (r - base_r)
                span_rows = max(span_rows, r - base_r + 1)
                opts = dict(info)
                opts.update(row=rr, column=col, columnspan=min(cs, step) if not isinstance(key, tuple) else step)
                sl.grid(**opts)
            new_row += span_rows
    frame._stacked = True


def _packed_rows(inner: tk.Misc) -> list:
    out, stack = [], [inner]
    while stack:
        w = stack.pop()
        try:
            stack.extend(w.winfo_children())
            slaves = w.pack_slaves()
        except tk.TclError:
            continue
        if len(slaves) >= 3 and not getattr(w, "_stacked", False) and all(
                sl.pack_info().get("side") == "left" for sl in slaves):
            out.append(w)
    return out


def _stack_pack(frame: tk.Misc) -> None:
    slaves = frame.pack_slaves()
    for sl in slaves:
        info = {k: v for k, v in sl.pack_info().items() if k != "in"}
        if not hasattr(sl, "_pack_orig"):
            sl._pack_orig = dict(info)
    for sl in slaves:
        sl.pack_forget()
    for sl in slaves:
        opts = dict(sl._pack_orig)
        opts.update(side="top", anchor="w")
        sl.pack(**opts)
    frame._stacked = True


def _restore_grids(inner: tk.Misc) -> None:
    """Desfaz ``_stack_grid`` (volta às colunas originais)."""
    stack = [inner]
    while stack:
        w = stack.pop()
        try:
            stack.extend(w.winfo_children())
        except tk.TclError:
            continue
        if getattr(w, "_stacked", False):
            for sl in w.grid_slaves():
                orig = getattr(sl, "_grid_orig", None)
                if orig:
                    sl.grid(**orig)
            packed = [sl for sl in w.pack_slaves() if getattr(sl, "_pack_orig", None)]
            for sl in packed:
                sl.pack_forget()
            for sl in packed:
                sl.pack(**sl._pack_orig)
            w._stacked = False


def _install_wheel(root: tk.Misc) -> None:
    """Roda do mouse: rola o formulário sob o ponteiro (Windows, macOS e Linux)."""
    if getattr(root, "_scroll_wheel_installed", False):
        return
    root._scroll_wheel_installed = True

    def target(event):
        try:
            w = root.winfo_containing(event.x_root, event.y_root)
        except (tk.TclError, KeyError):
            return None
        while w is not None:
            sf = getattr(w, "_scrollable", None)
            if sf is not None:
                return w
            if isinstance(w, (tk.Text, tk.Listbox, ttk.Treeview)) or getattr(w, "_own_wheel", False):
                return None  # esses rolam sozinhos
            try:
                w = w.master
            except AttributeError:
                return None
        return None

    def on_wheel(event, delta=None):
        canvas = target(event)
        if canvas is None:
            return
        if canvas._scrollable.inner.winfo_reqheight() <= canvas.winfo_height():
            return
        step = delta if delta is not None else (-1 if event.delta > 0 else 1) * max(1, abs(event.delta) // 120)
        canvas.yview_scroll(step, "units")

    root.bind_all("<MouseWheel>", on_wheel, add="+")
    root.bind_all("<Button-4>", lambda e: on_wheel(e, -1), add="+")
    root.bind_all("<Button-5>", lambda e: on_wheel(e, 1), add="+")


def install_tree_tooltips(root: tk.Misc) -> None:
    """Toda tabela (Treeview) mostra o texto inteiro da célula ao passar o mouse."""
    if getattr(root, "_tree_tips_installed", False):
        return
    root._tree_tips_installed = True
    state = {"tip": None, "key": None}

    def hide(_e=None):
        if state["tip"] is not None:
            try:
                state["tip"].destroy()
            except tk.TclError:
                pass
        state["tip"], state["key"] = None, None

    def motion(event):
        tree = event.widget
        try:
            row = tree.identify_row(event.y)
            col = tree.identify_column(event.x)
        except tk.TclError:
            return
        if not row or not col:
            hide()
            return
        key = (str(tree), row, col)
        if key == state["key"]:
            return
        hide()
        try:
            if col == "#0":
                text = tree.item(row, "text")
                width = tree.column("#0", "width")
            else:
                idx = int(col[1:]) - 1
                values = tree.item(row, "values")
                text = str(values[idx]) if idx < len(values) else ""
                cols = tree.cget("displaycolumns")
                cols = tree.cget("columns") if cols in ("#all", ("#all",)) else cols
                width = tree.column(cols[idx], "width")
        except (tk.TclError, ValueError, IndexError):
            return
        font = tkfont.nametofont("TkDefaultFont")
        if not text or font.measure(text) + 12 <= width:
            return
        tip = tk.Toplevel(tree)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 12}")
        tk.Label(tip, text=text, justify="left", wraplength=520, background="#FFFFE0", foreground="#000000",
                 relief="solid", borderwidth=1, padx=4, pady=2).pack()
        state["tip"], state["key"] = tip, key

    root.bind_class("Treeview", "<Motion>", motion, add="+")
    root.bind_class("Treeview", "<Leave>", hide, add="+")
    root.bind_class("Treeview", "<ButtonPress>", hide, add="+")


def _to_float(text: str, default: Optional[float]) -> Optional[float]:
    """Converte texto em float, devolvendo ``default`` se vazio ou inválido."""
    text = (text or "").strip().replace(",", ".")
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _attach_tooltip(widget: tk.Widget, text: Any) -> None:
    """Anexa uma dica de contexto a um widget (``text`` pode ser uma função)."""
    if not text:
        return

    tip: Dict[str, Optional[tk.Toplevel]] = {"window": None}

    def show(_event: tk.Event) -> None:
        if tip["window"] is not None:
            return
        content = text() if callable(text) else text
        if not content:
            return
        x = widget.winfo_rootx() + 20
        y = widget.winfo_rooty() + widget.winfo_height() + 4
        window = tk.Toplevel(widget)
        window.wm_overrideredirect(True)
        window.wm_geometry(f"+{x}+{y}")
        tk.Label(
            window, text=content, background="#FFFFE0", foreground="#1A1A1A", relief="solid",
            borderwidth=1, font=("", 8), justify="left", wraplength=340,
        ).pack()
        tip["window"] = window

    def hide(_event: tk.Event) -> None:
        window = tip["window"]
        if window is not None:
            window.destroy()
            tip["window"] = None

    widget.bind("<Enter>", show, add="+")
    widget.bind("<Leave>", hide, add="+")


def set_branch_enabled(widget: tk.Misc, enabled: bool) -> None:
    """Habilita ou desabilita um ramo inteiro da interface.

    Percorre os descendentes e age nos que aceitam ``state``. Rótulos ficam
    esmaecidos em vez de sumirem: o usuário precisa continuar vendo que aqueles
    campos existem e a que modelo pertencem — esconder faria a caixa parecer
    outra coisa a cada troca.

    Args:
        widget: Raiz do ramo.
        enabled: ``True`` habilita.
    """
    state = "normal" if enabled else "disabled"
    for child in widget.winfo_children():
        if isinstance(child, LabeledEntry):
            child.set_enabled(enabled)
            for label in child.winfo_children():
                if isinstance(label, ttk.Label):
                    label.configure(foreground="" if enabled else "#9A9A9A")
            continue
        if isinstance(child, ttk.Label):
            child.configure(foreground="" if enabled else "#9A9A9A")
        elif isinstance(child, (ttk.Entry, ttk.Button, ttk.Checkbutton, ttk.Combobox)):
            try:
                child.configure(state=state if not isinstance(child, ttk.Combobox)
                                else ("readonly" if enabled else "disabled"))
            except tk.TclError:  # pragma: no cover - widget sem 'state'
                pass
        set_branch_enabled(child, enabled)
