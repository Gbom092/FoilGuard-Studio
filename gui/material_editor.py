"""Editor de materiais estruturais próprios.

Por que existe
--------------

O catálogo embutido traz valores típicos, e valor típico serve para começar,
não para dimensionar. Uma equipe que fez um ensaio de flexão em três pontos da
própria longarina tem um número melhor do que qualquer tabela — e precisa poder
usá-lo sem editar YAML na mão.

Um material com a mesma chave de um do catálogo padrão o **substitui**. É o
comportamento desejado: quem mediu o próprio carbono quer que o número dele
valha em todo lugar do programa, não que conviva com o da tabela.

Unidades
--------

O usuário digita em GPa, MPa e g/cm³, que é como as propriedades aparecem em
ficha técnica e em relatório de ensaio. A conversão para SI acontece na
gravação. Pedir Pascal seria pedir erro de ordem de grandeza.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable, Dict, Optional

from core.logging_setup import get_logger
from gui.widgets import PADDING, LabeledEntry
from structure.materials import MATERIALS, Material, normalize_key

logger = get_logger(__name__)

#: Conversão de cada campo da tela para o SI.
UNITS = {
    "young_modulus": ("E [GPa]", 1e9),
    "shear_modulus": ("G [GPa]", 1e9),
    "tensile_allowable": ("σ admissível [MPa]", 1e6),
    "shear_allowable": ("τ admissível [MPa]", 1e6),
    "density": ("densidade [g/cm³]", 1000.0),
}


class MaterialEditor(tk.Toplevel):
    """Janela de edição dos materiais próprios.

    Args:
        master: Janela pai.
        materials: Dicionário de materiais customizados da configuração,
            modificado no lugar.
        on_change: Chamado após qualquer alteração, para que os seletores da
            aba recarreguem a lista.
    """

    def __init__(
        self,
        master: tk.Misc,
        materials: Dict[str, Dict[str, float]],
        on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master)
        self.title("Materiais próprios")
        self.materials = materials
        self.on_change = on_change or (lambda: None)
        self.transient(master)

        self._build_list()
        self._build_form()
        self._build_reference()
        self._refresh_list()

    # ------------------------------------------------------------------ #
    def _build_list(self) -> None:
        box = ttk.LabelFrame(self, text="Materiais próprios")
        box.pack(fill="both", expand=True, padx=8, pady=6)

        self.listbox = tk.Listbox(box, height=6, exportselection=False)
        self.listbox.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        buttons = ttk.Frame(box)
        buttons.pack(side="left", fill="y", padx=6, pady=6)
        ttk.Button(buttons, text="Remover", command=self._remove).pack(
            fill="x", pady=2
        )
        ttk.Button(buttons, text="Duplicar do padrão", command=self._clone).pack(
            fill="x", pady=2
        )

    def _build_form(self) -> None:
        box = ttk.LabelFrame(self, text="Propriedades")
        box.pack(fill="x", padx=8, pady=6)

        self.key = LabeledEntry(
            box, "Nome-chave (sem espaço)", "carbono_da_equipe", "str", width=22
        )
        self.label = LabeledEntry(
            box, "Nome legível", "Carbono da equipe", "str", width=22
        )
        self.key.grid(row=0, column=0, sticky="ew")
        self.label.grid(row=0, column=1, sticky="ew")

        self.fields: Dict[str, LabeledEntry] = {}
        defaults = {
            "young_modulus": 70.0,
            "shear_modulus": 5.0,
            "tensile_allowable": 450.0,
            "shear_allowable": 60.0,
            "density": 1.55,
        }
        for index, (name, (text, _)) in enumerate(UNITS.items()):
            entry = LabeledEntry(box, text, defaults[name], "float", width=12)
            entry.grid(row=1 + index // 2, column=index % 2, sticky="ew")
            self.fields[name] = entry

        ttk.Button(
            box, text="Gravar material", command=self._save
        ).grid(row=4, column=0, columnspan=2, sticky="ew", **PADDING)

        for column in range(2):
            box.columnconfigure(column, weight=1)

        ttk.Label(
            box,
            text="Use tensões admissíveis de projeto, não a ruptura do corpo de "
                 "prova: a peça construída à mão, com fibra que não está "
                 "perfeitamente alinhada, não alcança o valor do ensaio de "
                 "material. Um material com a mesma chave de um do catálogo "
                 "padrão substitui o padrão.",
            foreground="#666666", font=("", 8), wraplength=460, justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 6))

    def _build_reference(self) -> None:
        box = ttk.LabelFrame(self, text="Catálogo padrão, para comparação")
        box.pack(fill="both", expand=True, padx=8, pady=6)

        columns = ("material", "E", "G", "sigma", "tau", "rho")
        headers = (
            "material", "E [GPa]", "G [GPa]",
            "σ [MPa]", "τ [MPa]", "ρ [g/cm³]",
        )
        tree = ttk.Treeview(box, columns=columns, show="headings", height=6)
        for column, header in zip(columns, headers):
            tree.heading(column, text=header)
            tree.column(column, width=110 if column == "material" else 70,
                        anchor="w" if column == "material" else "e")
        for key, material in sorted(MATERIALS.items()):
            tree.insert(
                "", "end",
                values=(
                    key,
                    f"{material.young_modulus / 1e9:.1f}",
                    f"{material.shear_modulus / 1e9:.2f}",
                    f"{material.tensile_allowable / 1e6:.0f}",
                    f"{material.shear_allowable / 1e6:.1f}",
                    f"{material.density / 1000.0:.2f}",
                ),
            )
        tree.pack(fill="both", expand=True, padx=6, pady=6)
        self.reference = tree

        ttk.Button(self, text="Fechar", command=self.destroy).pack(
            padx=8, pady=(0, 8), anchor="e"
        )

    # ------------------------------------------------------------------ #
    def _refresh_list(self) -> None:
        self.listbox.delete(0, "end")
        for key in sorted(self.materials):
            self.listbox.insert("end", key)

    def _on_select(self, _event: Any = None) -> None:
        selection = self.listbox.curselection()
        if not selection:
            return
        key = self.listbox.get(selection[0])
        data = self.materials.get(key, {})
        self.key.set(key)
        self.label.set(str(data.get("name", key)))
        for name, (_, factor) in UNITS.items():
            value = float(data.get(name, 0.0)) / factor
            self.fields[name].set(round(value, 4))

    def _clone(self) -> None:
        """Copia um material do catálogo padrão para servir de ponto de partida."""
        selection = self.reference.selection()
        if not selection:
            messagebox.showinfo(
                "Duplicar",
                "Escolha um material da tabela do catálogo padrão para copiar.",
                parent=self,
            )
            return
        key = self.reference.item(selection[0], "values")[0]
        material: Material = MATERIALS[key]
        self.key.set(f"{key}_da_equipe")
        self.label.set(f"{material.name} (medido)")
        for name, (_, factor) in UNITS.items():
            self.fields[name].set(round(getattr(material, name) / factor, 4))

    def _save(self) -> None:
        key = normalize_key(self.key.get("")).replace(" ", "_")
        if not key:
            messagebox.showerror(
                "Material", "Informe um nome-chave.", parent=self
            )
            return
        data: Dict[str, float] = {"name": self.label.get(key)}
        for name, (text, factor) in UNITS.items():
            value = self.fields[name].get(0.0)
            if value <= 0:
                messagebox.showerror(
                    "Material",
                    f"'{text}' precisa ser maior que zero.",
                    parent=self,
                )
                return
            data[name] = float(value) * factor
        self.materials[key] = data
        logger.info("Material próprio '%s' gravado.", key)
        self._refresh_list()
        self.on_change()

    def _remove(self) -> None:
        selection = self.listbox.curselection()
        if not selection:
            return
        key = self.listbox.get(selection[0])
        self.materials.pop(key, None)
        self._refresh_list()
        self.on_change()
