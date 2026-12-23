"""Temas claro e escuro da interface PySide6 (folha de estilo + cores dos gráficos).

As cores seguem as referências do projeto: azul-marinho no escuro, cinza-claro
com cartões brancos no claro, azul do escudo como cor de destaque. O estado
nunca é só cor: a barra lateral usa símbolos (✓ ⚠ ○ ·) e os botões têm texto.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class Palette:
    name: str
    window: str        # fundo da janela
    panel: str         # barra lateral e cabeçalho
    card: str          # cartões
    card_border: str
    field: str         # campos de texto
    field_border: str
    text: str
    muted: str
    accent: str        # botão principal, seleção
    accent_text: str
    accent_hover: str
    nav_selected: str  # item escolhido na barra lateral
    nav_selected_text: str
    header_row: str    # cabeçalho das tabelas
    grid: str          # grade dos gráficos
    ok: str
    warn: str
    error: str
    logo: str          # arquivo do logo para este fundo
    series: tuple      # cores das curvas


DARK = Palette(
    name="escuro", window="#0E1726", panel="#0B1422", card="#111D31", card_border="#22324D",
    field="#0D1828", field_border="#2A3D5C", text="#E6EDF7", muted="#8FA3BF", accent="#2F8FD8",
    accent_text="#FFFFFF", accent_hover="#47A3EA", nav_selected="#F2F6FB", nav_selected_text="#0E1726",
    header_row="#16243B", grid="#24354F", ok="#5FB3F2", warn="#F0A030", error="#E36FA8",
    logo="logo_full_white.png",
    series=("#F2F6FB", "#5FB3F2", "#F0A030", "#7ED3A6", "#E36FA8", "#B9A2F0", "#9FB3C8"),
)

LIGHT = Palette(
    name="claro", window="#F3F5F8", panel="#F8FAFC", card="#FFFFFF", card_border="#DCE2EA",
    field="#FFFFFF", field_border="#C9D2DE", text="#10233F", muted="#5E6E84", accent="#1F6FB5",
    accent_text="#FFFFFF", accent_hover="#2A82CC", nav_selected="#1F6FB5", nav_selected_text="#FFFFFF",
    header_row="#EEF2F7", grid="#E3E8EF", ok="#1F5FA6", warn="#B35400", error="#9E1F63",
    logo="logo_full_color.png",
    series=("#1F6FB5", "#E07B00", "#2E8B57", "#9E1F63", "#6A4FB3", "#5E6E84", "#00A0B0"),
)

THEMES: Dict[str, Palette] = {"escuro": DARK, "claro": LIGHT}


def register_assets() -> None:
    """Atalho ``fgassets:`` para os ícones da folha de estilo. O caminho da
    pasta não pode ir direto no ``url()``: com espaço ou acento (``Área de
    Trabalho``) o Qt para de ler ali e descarta o resto do estilo."""
    from PySide6.QtCore import QDir

    QDir.setSearchPaths("fgassets", [str(ASSETS)])


def stylesheet(p: Palette, base_pt: float = 10.0) -> str:
    """Folha de estilo Qt do tema."""
    big = base_pt + 6
    return f"""
* {{ font-size: {base_pt}pt; }}
QWidget {{ background: {p.window}; color: {p.text}; }}
/* Textos e agrupadores sem fundo próprio: num cartão, a cor da janela aparecia
   como uma faixa atrás deles. (.QWidget é só a classe QWidget, sem as filhas.) */
.QWidget, QLabel {{ background: transparent; }}
QMainWindow::separator {{ background: {p.card_border}; width: 1px; height: 1px; }}
QToolTip {{ background: {p.card}; color: {p.text}; border: 1px solid {p.card_border}; padding: 4px; }}

/* cabeçalho, barra de ferramentas e barra lateral */
#Header, #Toolbar {{ background: {p.panel}; border-bottom: 1px solid {p.card_border}; }}
#Header QLabel {{ background: transparent; }}
#HeaderInfo {{ color: {p.muted}; }}
#Sidebar {{ background: {p.panel}; border: none; border-right: 1px solid {p.card_border}; }}
#SidebarTitle {{ background: {p.card}; border: 1px solid {p.card_border}; border-radius: 6px;
                 padding: 8px 10px; font-weight: 600; font-size: {base_pt + 2}pt; }}
QTreeWidget#Nav {{ background: {p.panel}; border: none; outline: 0; padding: 4px; show-decoration-selected: 0; }}
QTreeWidget#Nav::branch {{ background: {p.panel}; }}
QTreeWidget#Nav::branch:has-children:closed {{ image: url(fgassets:right_{p.name}.svg); }}
QTreeWidget#Nav::branch:has-children:open {{ image: url(fgassets:down_{p.name}.svg); }}
QTreeWidget#Nav::item {{ padding: 5px 6px; border-radius: 6px; }}
QTreeWidget#Nav::item:selected {{ background: {p.nav_selected}; color: {p.nav_selected_text}; }}
QTreeWidget#Nav::item:hover:!selected {{ background: {p.card}; }}

/* página */
#PageTitle {{ font-size: {big}pt; font-weight: 600; background: transparent; }}
#Pill {{ color: {p.accent}; border: 1px solid {p.card_border}; border-radius: 4px; padding: 2px 8px;
         background: {p.card}; font-size: {base_pt - 0.5}pt; }}
#Card {{ background: {p.card}; border: 1px solid {p.card_border}; border-radius: 8px; }}
#CardBody {{ background: transparent; }}
#Card QLabel, #Card QCheckBox, #Card QRadioButton {{ background: transparent; }}
#CardTitle {{ font-weight: 600; font-size: {base_pt + 1.5}pt; background: transparent; }}
#CardToggle {{ background: transparent; border: none; text-align: left; font-weight: 600;
               font-size: {base_pt + 1.5}pt; padding: 0; color: {p.text}; }}
#Hint {{ color: {p.muted}; font-size: {base_pt - 1}pt; background: transparent; }}
#Muted {{ color: {p.muted}; background: transparent; }}
QFrame#Rule {{ background: {p.card_border}; max-height: 1px; min-height: 1px; border: none; }}

/* campos */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {p.field}; border: 1px solid {p.field_border}; border-radius: 5px; padding: 4px 6px;
    selection-background-color: {p.accent}; selection-color: {p.accent_text}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {p.accent}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {p.muted}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {p.muted}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url(fgassets:down_{p.name}.svg); width: 12px; height: 12px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 18px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 18px; border: none; background: transparent; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 18px; border: none; background: transparent; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url(fgassets:up_{p.name}.svg); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url(fgassets:down_{p.name}.svg); width: 10px;
    height: 10px; }}
QComboBox QAbstractItemView {{ background: {p.card}; border: 1px solid {p.card_border};
                               selection-background-color: {p.accent}; selection-color: {p.accent_text}; }}
QCheckBox, QRadioButton {{ spacing: 7px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; }}
QCheckBox::indicator {{ border: 1px solid {p.muted}; border-radius: 3px; background: {p.field}; }}
QRadioButton::indicator {{ border: 1px solid {p.muted}; border-radius: 8px; background: {p.field}; }}
QRadioButton::indicator:checked {{ border: 1px solid {p.accent};
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {p.accent}, stop:0.45 {p.accent},
                                stop:0.55 {p.field}, stop:1 {p.field}); }}
QCheckBox::indicator:checked {{ background: {p.accent}; border: 1px solid {p.accent};
                                image: url(fgassets:check.svg); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {p.card_border}; }}
QCheckBox::indicator:checked:disabled {{ background: {p.muted}; border-color: {p.muted}; }}
QListWidget {{ background: {p.field}; border: 1px solid {p.field_border}; border-radius: 6px; padding: 4px; outline: 0; }}
QListWidget::item {{ padding: 3px 2px; }}
QListWidget::item:selected {{ background: {p.header_row}; color: {p.text}; }}
QListWidget::indicator, QTableWidget::indicator, QTreeWidget::indicator {{ width: 15px; height: 15px;
    border: 1px solid {p.muted}; border-radius: 3px; background: {p.field}; }}
QListWidget::indicator:checked, QTableWidget::indicator:checked, QTreeWidget::indicator:checked {{
    background: {p.accent}; border: 1px solid {p.accent}; image: url(fgassets:check.svg); }}

/* botões */
QPushButton, QToolButton {{ background: {p.card}; border: 1px solid {p.field_border}; border-radius: 6px;
                            padding: 6px 12px; }}
QPushButton:hover, QToolButton:hover {{ border: 1px solid {p.accent}; }}
QPushButton:disabled {{ color: {p.muted}; border-color: {p.card_border}; }}
QPushButton#Primary {{ background: {p.accent}; color: {p.accent_text}; border: 1px solid {p.accent};
                       font-weight: 600; padding: 9px 14px; }}
QPushButton#Primary:hover {{ background: {p.accent_hover}; }}
QPushButton#Primary:disabled {{ background: {p.card_border}; color: {p.muted}; border-color: {p.card_border}; }}
QToolButton#Icon {{ padding: 5px; min-width: 26px; min-height: 26px; }}

/* tabelas */
QTableWidget, QTableView, QTreeWidget {{ background: {p.card}; alternate-background-color: {p.header_row};
    border: 1px solid {p.card_border}; border-radius: 6px; gridline-color: {p.card_border};
    selection-background-color: {p.accent}; selection-color: {p.accent_text}; }}
QHeaderView::section {{ background: {p.header_row}; color: {p.text}; border: none;
                        border-bottom: 1px solid {p.card_border}; padding: 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: {p.header_row}; border: none; }}

/* abas de baixo */
QTabWidget::pane {{ border: 1px solid {p.card_border}; border-radius: 6px; background: {p.card}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
QTabBar QToolButton {{ padding: 2px; border-radius: 4px; }}
QTabBar QToolButton::left-arrow {{ image: url(fgassets:left_{p.name}.svg); }}
QTabBar QToolButton::right-arrow {{ image: url(fgassets:right_{p.name}.svg); }}
QTabBar::tab {{ background: transparent; color: {p.muted}; padding: 7px 14px; border: none; margin-right: 2px; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom: 2px solid {p.accent}; }}
QTabBar::tab:hover:!selected {{ color: {p.text}; }}
QTabWidget > QWidget {{ background: {p.card}; }}

/* rolagem, divisores, progresso, barra de estado */
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p.card_border}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p.card_border}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSplitter::handle {{ background: transparent; }}
QProgressBar {{ background: {p.field}; border: 1px solid {p.card_border}; border-radius: 4px; height: 8px;
                text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 3px; }}
QStatusBar {{ background: {p.panel}; border-top: 1px solid {p.card_border}; color: {p.text}; }}
QStatusBar QLabel {{ background: transparent; }}
QMenuBar {{ background: {p.panel}; }}
QMenuBar::item:selected {{ background: {p.card}; }}
QMenu {{ background: {p.card}; border: 1px solid {p.card_border}; }}
QMenu::item:selected {{ background: {p.accent}; color: {p.accent_text}; }}
"""


def write_check_icon() -> None:
    """Ícone do visto das caixas de seleção (branco, desenhado em SVG)."""
    path = ASSETS / "check.svg"
    if not path.is_file():
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" '
                        'fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" '
                        'stroke-linejoin="round"/></svg>', encoding="utf-8")


def mpl_style(p: Palette) -> Dict[str, object]:
    """``rcParams`` do matplotlib para os gráficos dentro da interface."""
    from cycler import cycler

    return {
        "figure.facecolor": p.card, "axes.facecolor": p.card, "savefig.facecolor": p.card,
        "axes.edgecolor": p.muted, "axes.labelcolor": p.text, "axes.titlecolor": p.text,
        "xtick.color": p.muted, "ytick.color": p.muted, "text.color": p.text,
        "grid.color": p.grid, "axes.grid": True, "grid.linewidth": 0.8,
        "legend.facecolor": p.card, "legend.edgecolor": p.card_border, "legend.labelcolor": p.text,
        "axes.prop_cycle": cycler(color=list(p.series)), "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "lines.linewidth": 1.8,
    }
