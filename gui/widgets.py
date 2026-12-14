"""Widgets reutilizáveis da interface (Tkinter).

Tkinter foi escolhido por vir na biblioteca padrão do Python: a ferramenta pode
ser instalada num computador de equipe sem nenhuma dependência gráfica extra,
o que importa mais em ambiente de competição do que o refinamento visual.
"""

from __future__ import annotations

import tkinter as tk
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
        "ERROR": "#C0392B",
        "CRITICAL": "#C0392B",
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
    """Container com rolagem vertical, para formulários longos."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.inner = ttk.Frame(canvas)

        self.inner.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        window = canvas.create_window((0, 0), window=self.inner, anchor="nw")
        canvas.bind(
            "<Configure>", lambda e: canvas.itemconfigure(window, width=e.width)
        )
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        canvas.bind_all(
            "<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"),
            add="+",
        )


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
