"""Lightweight animated holographic core and voice waveform widgets."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QSizePolicy, QWidget


class AICoreWidget(QWidget):
    """Draw a gold holographic core with a simple original Caraxes sigil."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._phase = 0.0
        self._state = "idle"
        self.setObjectName("aiCore")
        self.setMinimumSize(300, 300)
        self.setMaximumSize(520, 520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Animated Caraxes AI core")

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._advance)

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _advance(self) -> None:
        speed = 0.055 if self._state in {"thinking", "listening", "processing"} else 0.025
        self._phase = (self._phase + speed) % 1
        self.update()

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = self.rect().center()
        radius = min(self.width(), self.height()) * 0.32
        active = self._state in {"thinking", "listening", "processing", "speaking"}
        pulse_size = 0.035 if active else 0.014
        pulse = 1 + math.sin(self._phase * math.tau) * pulse_size
        gold = QColor("#FFC857") if active else QColor("#D4AF37")

        glow = QRadialGradient(center, radius * 1.65)
        glow.setColorAt(0, QColor(212, 175, 55, 38))
        glow.setColorAt(0.58, QColor(167, 125, 33, 17))
        glow.setColorAt(1, QColor(8, 7, 6, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(center, int(radius * 1.65), int(radius * 1.65))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, scale in enumerate((1.0, 0.82, 0.63)):
            extent = int(radius * scale * pulse)
            alpha = 115 - index * 20
            painter.setPen(QPen(QColor(212, 175, 55, alpha), 1.1 + index * 0.35))
            painter.drawEllipse(center, extent, extent)

        self._draw_rotating_arcs(painter, center.x(), center.y(), radius, gold)
        self._draw_ticks(painter, center.x(), center.y(), radius)
        self._draw_particles(painter, center.x(), center.y(), radius, gold)
        self._draw_core(painter, center.x(), center.y(), radius, pulse, gold)
        self._draw_projection_platform(painter, center.x(), center.y(), radius, gold)

    def _draw_rotating_arcs(
        self,
        painter: QPainter,
        center_x: int,
        center_y: int,
        radius: float,
        gold: QColor,
    ) -> None:
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, (scale, offset, span) in enumerate(
            ((0.94, 0, 92), (0.77, 132, 74), (0.57, 245, 58))
        ):
            painter.save()
            painter.translate(center_x, center_y)
            painter.rotate(self._phase * (360 if index % 2 == 0 else -240) + offset)
            opacity = 205 if index == 0 else 150
            painter.setPen(QPen(QColor(gold.red(), gold.green(), gold.blue(), opacity), 1.5))
            extent = int(radius * scale)
            rect_x, rect_y = -extent, -extent
            painter.drawArc(rect_x, rect_y, extent * 2, extent * 2, 0, span * 16)
            painter.drawArc(rect_x, rect_y, extent * 2, extent * 2, 180 * 16, span * 12)
            painter.restore()
        painter.restore()

    @staticmethod
    def _draw_ticks(
        painter: QPainter,
        center_x: int,
        center_y: int,
        radius: float,
    ) -> None:
        painter.save()
        painter.translate(center_x, center_y)
        painter.setPen(QPen(QColor("#A77D21"), 1.0))
        for index in range(32):
            painter.save()
            painter.rotate(index * 11.25)
            long_tick = index % 4 == 0
            inner = radius * 1.03
            outer = inner + (10 if long_tick else 4)
            painter.drawLine(0, int(-inner), 0, int(-outer))
            painter.restore()
        painter.restore()

    def _draw_particles(
        self,
        painter: QPainter,
        center_x: int,
        center_y: int,
        radius: float,
        gold: QColor,
    ) -> None:
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(7):
            angle = self._phase * math.tau * (0.45 if index % 2 else -0.3)
            angle += index * math.tau / 7
            orbit = radius * (0.9 + (index % 3) * 0.12)
            x = center_x + math.cos(angle) * orbit
            y = center_y + math.sin(angle) * orbit
            alpha = 150 + (index % 3) * 35
            painter.setBrush(QColor(gold.red(), gold.green(), gold.blue(), alpha))
            painter.drawEllipse(int(x) - 2, int(y) - 2, 4, 4)
        painter.restore()

    @staticmethod
    def _draw_core(
        painter: QPainter,
        center_x: int,
        center_y: int,
        radius: float,
        pulse: float,
        gold: QColor,
    ) -> None:
        core_radius = int(radius * 0.34 * pulse)
        center = QPointF(center_x, center_y)
        core_glow = QRadialGradient(center, core_radius * 1.8)
        core_glow.setColorAt(0, QColor(255, 200, 87, 100))
        core_glow.setColorAt(0.55, QColor(212, 175, 55, 55))
        core_glow.setColorAt(1, QColor(212, 175, 55, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core_glow)
        painter.drawEllipse(center_x - int(core_radius * 1.8), center_y - int(core_radius * 1.8),
                            int(core_radius * 3.6), int(core_radius * 3.6))
        painter.setBrush(QColor("#17120B"))
        painter.setPen(QPen(QColor(gold.red(), gold.green(), gold.blue(), 205), 1.3))
        painter.drawEllipse(center_x - core_radius, center_y - core_radius,
                            core_radius * 2, core_radius * 2)

        painter.setPen(QPen(QColor("#FFC857"), max(2, int(radius * 0.018)),
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                            Qt.PenJoinStyle.RoundJoin))
        mark = radius * 0.2
        painter.drawArc(
            int(center_x - mark),
            int(center_y - mark),
            int(mark * 2),
            int(mark * 2),
            45 * 16,
            270 * 16,
        )
        painter.setPen(QPen(QColor("#D4AF37"), max(1, int(radius * 0.01))))
        painter.drawLine(
            int(center_x - mark * 0.2),
            int(center_y + mark * 0.72),
            int(center_x + mark * 0.7),
            int(center_y - mark * 0.62),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFC857"))
        painter.drawEllipse(center_x - 2, center_y - 2, 4, 4)

    @staticmethod
    def _draw_projection_platform(
        painter: QPainter,
        center_x: int,
        center_y: int,
        radius: float,
        gold: QColor,
    ) -> None:
        platform_y = center_y + int(radius * 1.12)
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(gold.red(), gold.green(), gold.blue(), 105), 1.2))
        painter.drawEllipse(
            int(center_x - radius * 0.88),
            platform_y - int(radius * 0.12),
            int(radius * 1.76),
            int(radius * 0.25),
        )
        painter.setPen(QPen(QColor(gold.red(), gold.green(), gold.blue(), 50), 1.0))
        painter.drawEllipse(
            int(center_x - radius * 0.68),
            platform_y - int(radius * 0.06),
            int(radius * 1.36),
            int(radius * 0.13),
        )
        painter.restore()


class VoiceWaveformWidget(QWidget):
    """State-reactive decorative waveform that does not access microphone audio."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = "idle"
        self._phase = 0.0
        self.setObjectName("voiceWaveform")
        self.setMinimumSize(120, 26)
        self.setMaximumHeight(34)
        self.setAccessibleName("Voice activity visualization")
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._advance)

    def set_state(self, state: str) -> None:
        self._state = state
        if state in {"listening", "processing", "speaking", "standby"}:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _advance(self) -> None:
        self._phase = (self._phase + 0.24) % math.tau
        self.update()

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        count = 25
        center_y = self.height() / 2
        step = self.width() / count
        active = self._state in {"listening", "processing", "speaking"}
        for index in range(count):
            wave = abs(math.sin(index * 0.48 + self._phase))
            envelope = 0.2 + wave * (0.75 if active else 0.22)
            height = max(3, int((self.height() - 4) * envelope))
            alpha = 230 if active else 100
            painter.setPen(QPen(QColor(212, 175, 55, alpha), 2.0, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap))
            x = int((index + 0.5) * step)
            painter.drawLine(x, int(center_y - height / 2), x, int(center_y + height / 2))
