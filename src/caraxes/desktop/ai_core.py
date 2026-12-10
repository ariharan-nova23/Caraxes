"""Animated, decorative Caraxes core visualization."""

from __future__ import annotations

import math

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QConicalGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget


class AICoreWidget(QWidget):
    """Draw a lightweight animated core without external assets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._phase = 0.0
        self._state = "idle"
        self.setObjectName("aiCore")
        self.setMinimumSize(220, 220)
        self.setMaximumSize(320, 320)
        self.setAccessibleName("Animated Caraxes AI core")

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)
        self._timer.start(40)

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def _advance(self) -> None:
        self._phase = (self._phase + (0.075 if self._state == "thinking" else 0.025)) % 1
        self.update()

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = self.rect().center()
        radius = min(self.width(), self.height()) * 0.42
        pulse = 1 + math.sin(self._phase * math.tau) * (
            0.035 if self._state == "thinking" else 0.015
        )
        accent = QColor("#ff637d") if self._state == "error" else QColor("#38d9ff")

        glow = QRadialGradient(center, radius * 1.15)
        glow.setColorAt(0, QColor(22, 157, 220, 38))
        glow.setColorAt(0.7, QColor(14, 102, 170, 15))
        glow.setColorAt(1, QColor(7, 12, 24, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(center, int(radius * 1.15), int(radius * 1.15))

        for index, scale in enumerate((0.94, 0.73, 0.51)):
            ring_gradient = QConicalGradient(center, self._phase * 360 + index * 75)
            ring_gradient.setColorAt(0, QColor(accent.red(), accent.green(), accent.blue(), 18))
            ring_gradient.setColorAt(0.35, accent)
            ring_gradient.setColorAt(0.68, QColor("#2369ff"))
            ring_gradient.setColorAt(1, QColor(accent.red(), accent.green(), accent.blue(), 18))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring_gradient, 1.0 + index * 0.45))
            extent = int(radius * scale * pulse)
            painter.drawEllipse(center, extent, extent)

        core_radius = int(radius * 0.29 * pulse)
        core_glow = QRadialGradient(center, core_radius * 1.7)
        core_glow.setColorAt(0, QColor(159, 245, 255, 220))
        core_glow.setColorAt(0.25, QColor(42, 189, 255, 180))
        core_glow.setColorAt(1, QColor(27, 105, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core_glow)
        painter.drawEllipse(center, int(core_radius * 1.7), int(core_radius * 1.7))
        painter.setBrush(QColor("#baf5ff"))
        painter.drawEllipse(center, max(2, core_radius // 4), max(2, core_radius // 4))
