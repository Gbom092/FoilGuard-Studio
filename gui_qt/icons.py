"""Ícones de traço simples em SVG, na cor do tema."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_PATHS = {
    "save": '<path d="M5 3h11l3 3v15H5z"/><path d="M8 3v6h8V3"/><rect x="8" y="13" width="8" height="6"/>',
    "export": '<path d="M12 15V3"/><path d="M7 8l5-5 5 5"/><path d="M4 14v6h16v-6"/>',
    "refresh": '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/>',
    "check": '<path d="M4 12.5l5 5L20 6.5"/>',
    "gear": '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1'
            'M16.6 16.6l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8'
           'M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/>',
    "moon": '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>',
    "doc": '<path d="M6 2.5h8l4 4V21.5H6z"/><path d="M14 2.5v4h4"/><path d="M9 12h6M9 16h6"/>',
    "play": '<path d="M7 4.5v15l12-7.5z" fill="CURRENT"/>',
    "pause": '<rect x="6" y="5" width="4" height="14" fill="CURRENT"/><rect x="14" y="5" width="4" height="14" fill="CURRENT"/>',
    "first": '<path d="M5 5v14"/><path d="M12.5 6v12l-6-6zM19.5 6v12l-6-6z" fill="CURRENT"/>',
    "last": '<path d="M19 5v14"/><path d="M11.5 6v12l6-6zM4.5 6v12l6-6z" fill="CURRENT"/>',
    "back": '<path d="M18 5.5v13"/><path d="M14.5 6v12l-9-6z" fill="CURRENT"/>',
    "next": '<path d="M6 5.5v13"/><path d="M9.5 6v12l9-6z" fill="CURRENT"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" fill="CURRENT"/>',
    "folder": '<path d="M3 6h6l2 2h10v11H3z"/>',
    "window": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18"/>',
}


def icon(name: str, color: str, size: int = 20) -> QIcon:
    body = _PATHS[name].replace("CURRENT", color)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    renderer.render(painter, QRectF(0, 0, size * 2, size * 2))
    painter.end()
    pix.setDevicePixelRatio(2.0)
    return QIcon(pix)
