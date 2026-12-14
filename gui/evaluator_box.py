"""Caixa de escolha do avaliador aerodinâmico (XFOIL ou NeuralFoil)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from gui.widgets import PADDING

MODEL_SIZES = ("xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge")


class EvaluatorBox(ttk.LabelFrame):
    """Rádio XFOIL / NeuralFoil, tamanho da rede e um aviso do que muda.

    Args:
        master: Pai.
        xfoil_text: Texto da opção XFOIL.
        neural_text: Texto da opção NeuralFoil.
        note: Explicação curta mostrada embaixo.
    """

    def __init__(self, master: tk.Misc, xfoil_text: str, neural_text: str, note: str) -> None:
        super().__init__(master, text="Avaliador aerodinâmico")
        self.var = tk.StringVar(value="xfoil")
        ttk.Radiobutton(self, text=xfoil_text, value="xfoil", variable=self.var,
                        command=self._changed).grid(row=0, column=0, columnspan=3, sticky="w", **PADDING)
        ttk.Radiobutton(self, text=neural_text, value="neuralfoil", variable=self.var,
                        command=self._changed).grid(row=1, column=0, columnspan=3, sticky="w", **PADDING)
        ttk.Label(self, text="Tamanho da rede:").grid(row=2, column=0, sticky="w", padx=(26, 4), pady=2)
        self.model = tk.StringVar(value="xlarge")
        self.model_box = ttk.Combobox(self, textvariable=self.model, values=MODEL_SIZES, state="readonly", width=10)
        self.model_box.grid(row=2, column=1, sticky="w", pady=2)
        ttk.Label(self, text="maior = erra menos, um pouco mais lento", foreground="#666666",
                  font=("", 8)).grid(row=2, column=2, sticky="w", padx=6)
        self.status = tk.StringVar(value="")
        self.status_label = ttk.Label(self, textvariable=self.status, font=("", 8), wraplength=500, justify="left")
        self.status_label.grid(row=3, column=0, columnspan=3, sticky="w", padx=8)
        ttk.Label(self, text=note, foreground="#666666", font=("", 8), wraplength=500, justify="left").grid(
            row=4, column=0, columnspan=3, sticky="w", padx=8, pady=(0, 6))
        self._changed()

    def _changed(self) -> None:
        neural = self.var.get() == "neuralfoil"
        self.model_box.configure(state="readonly" if neural else "disabled")
        if not neural:
            self.status.set("")
            return
        from xfoil.neuralfoil_runner import neuralfoil_available

        ok, msg = neuralfoil_available()
        self.status.set(f"✓ {msg} instalado." if ok else f"⚠ {msg} A execução vai parar com erro.")
        try:
            self.status_label.configure(foreground="" if ok else "#B35400")
        except tk.TclError:
            pass

    def load(self, evaluator: str, model_size: str) -> None:
        self.var.set(evaluator or "xfoil")
        self.model.set(model_size or "xlarge")
        self._changed()

    def apply(self, config: Any, section: Any) -> None:
        section.evaluator = self.var.get()
        if self.var.get() == "neuralfoil":
            config.neuralfoil.model_size = self.model.get()
