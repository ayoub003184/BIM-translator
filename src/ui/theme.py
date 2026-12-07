"""Shared BIMT UI/UX theme, Poppins font loader, and vector brand mark."""

from __future__ import annotations

from PyQt6.QtCore import QByteArray, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QLabel

from src.utils import config

# Color tokens matching the clean white + soft-gray card + royal-blue pill UI
BG_WINDOW = "#FFFFFF"
BG_SURFACE = "#F4F5F7"
BG_CARD_INNER = "#FFFFFF"
BG_STAGE_DARK = "#111827"
BG_CONTROL_MUTED = "#E5E7EB"
BLUE_PRIMARY = "#2563EB"
BLUE_HOVER = "#1D4ED8"
BLUE_TINT = "#EFF6FF"
TEXT_PRIMARY = "#111827"
TEXT_BODY = "#374151"
TEXT_MUTED = "#6B7280"
BORDER_SUBTLE = "#E5E7EB"
SUCCESS_GREEN = "#16A34A"
WARNING_AMBER = "#D97706"
ERROR_RED = "#DC2626"

_FONTS_LOADED = False
FONT_FAMILY = "Poppins"


def ensure_fonts_loaded() -> str:
    """Register bundled Poppins TTF weights once and return the active font family."""
    global _FONTS_LOADED
    if not _FONTS_LOADED:
        fonts_dir = config.ASSETS_DIR / "fonts"
        if fonts_dir.is_dir():
            for font_file in sorted(fonts_dir.glob("Poppins-*.ttf")):
                QFontDatabase.addApplicationFont(str(font_file))
        _FONTS_LOADED = True
    return FONT_FAMILY


BIMT_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 44 44" width="44" height="44">
  <rect x="2" y="2" width="40" height="40" rx="12" fill="#2563EB"/>
  <path d="M13 24V15a2 2 0 0 1 4 0v7M17 22V12a2 2 0 0 1 4 0v10M21 22V13.5a2 2 0 0 1 4 0V22M25 23v-6.5a2 2 0 0 1 4 0V26c0 5-3.8 8.5-8.8 8.5-4.3 0-7.7-2.6-9.1-6.5l-1.4-4.1a2 2 0 0 1 3.7-1.4l1.1 2.5" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M31.5 13.5c2 2 2 5.2 0 7.2M34.8 11c3.4 3.4 3.4 8.8 0 12.2" fill="none" stroke="#DBEAFE" stroke-width="2" stroke-linecap="round"/>
</svg>"""


APP_STYLESHEET = f"""
QMainWindow, QWidget#AppCentral {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}}

QFrame#TopNavBar {{
    background-color: {BG_SURFACE};
    border-radius: 24px;
}}

QPushButton#NavTabButton {{
    background-color: transparent;
    color: {TEXT_BODY};
    border: none;
    border-radius: 16px;
    padding: 7px 20px;
    min-width: 96px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 14px;
    font-weight: 500;
}}
QPushButton#NavTabButton:hover {{
    background-color: {BG_CONTROL_MUTED};
    color: {TEXT_PRIMARY};
}}
QPushButton#NavTabButton:checked {{
    background-color: {BLUE_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}

QLabel#StatusBadgeIcon {{
    background-color: {BLUE_PRIMARY};
    color: #FFFFFF;
    border-radius: 17px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    font-weight: 700;
}}

QFrame#SectionCard {{
    background-color: {BG_SURFACE};
    border-radius: 18px;
}}

QFrame#InnerWhiteCard {{
    background-color: {BG_CARD_INNER};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 16px;
}}

QLabel#PageTitle {{
    color: {TEXT_PRIMARY};
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 28px;
    font-weight: 700;
}}

QLabel#CardTitle {{
    color: {TEXT_PRIMARY};
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 16px;
    font-weight: 700;
}}

QLabel#AccentStatus {{
    color: {BLUE_PRIMARY};
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 12px;
    font-weight: 500;
}}

QLabel#CameraStage {{
    background-color: {BG_STAGE_DARK};
    color: #CBD5E1;
    border-radius: 14px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 14px;
}}

QPushButton#PrimaryButton {{
    background-color: {BLUE_PRIMARY};
    color: #FFFFFF;
    border: 2px solid {TEXT_PRIMARY};
    border-radius: 17px;
    padding: 7px 20px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#PrimaryButton:hover {{
    background-color: {BLUE_HOVER};
}}
QPushButton#PrimaryButton:disabled {{
    background-color: #93C5FD;
    border-color: #CBD5E1;
}}

QPushButton#PrimaryPill {{
    background-color: {BLUE_PRIMARY};
    color: #FFFFFF;
    border: none;
    border-radius: 17px;
    padding: 7px 20px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#PrimaryPill:hover {{
    background-color: {BLUE_HOVER};
}}
QPushButton#PrimaryPill:disabled {{
    background-color: #93C5FD;
}}

QPushButton#SecondaryPill {{
    background-color: {BG_CONTROL_MUTED};
    color: {TEXT_PRIMARY};
    border: none;
    border-radius: 17px;
    padding: 7px 18px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton#SecondaryPill:hover {{
    background-color: #D1D5DB;
}}
QPushButton#SecondaryPill:disabled {{
    color: #9CA3AF;
}}

QPushButton#ModePill {{
    background-color: {BG_CARD_INNER};
    color: {TEXT_BODY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 17px;
    padding: 7px 20px;
    min-width: 120px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#ModePill:checked {{
    background-color: {BLUE_PRIMARY};
    color: #FFFFFF;
    border-color: {BLUE_PRIMARY};
    font-weight: 600;
}}

QPushButton#QuizOptionButton {{
    background-color: {BG_CARD_INNER};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 17px;
    padding: 9px 16px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#QuizOptionButton:hover {{
    border-color: {BLUE_PRIMARY};
    background-color: {BLUE_TINT};
}}
QPushButton#QuizOptionButton:disabled {{
    color: {TEXT_BODY};
}}

QComboBox {{
    background-color: {BG_CARD_INNER};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 17px;
    padding: 7px 16px;
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    min-height: 24px;
}}
QComboBox::drop-down {{
    border: none;
    width: 28px;
}}

QCheckBox {{
    color: {TEXT_BODY};
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 5px;
    border: 1px solid #9CA3AF;
    background-color: {BG_CARD_INNER};
}}
QCheckBox::indicator:checked {{
    background-color: {BLUE_PRIMARY};
    border-color: {BLUE_PRIMARY};
}}

QProgressBar {{
    background-color: {BG_CONTROL_MUTED};
    border: none;
    border-radius: 6px;
    height: 10px;
    text-align: center;
    font-size: 10px;
    color: {TEXT_PRIMARY};
}}
QProgressBar::chunk {{
    background-color: {BLUE_PRIMARY};
    border-radius: 6px;
}}

QStatusBar {{
    background-color: {BG_WINDOW};
    color: {TEXT_MUTED};
    border-top: 1px solid {BORDER_SUBTLE};
    font-family: "Poppins", "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}}
"""


def build_logo_pixmap(size: int = 36) -> QPixmap:
    """Render the BIMT communication logo, with the vector mark as fallback."""
    generated_logo = config.ASSETS_DIR / "bimt_logo_v2.png"
    if generated_logo.is_file():
        pixmap = QPixmap(str(generated_logo))
        if not pixmap.isNull():
            return pixmap.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(BIMT_LOGO_SVG.encode("utf-8")))
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return pixmap


def build_wordmark_label() -> QLabel:
    """Render the two-tone BIMT wordmark matching the reference logo style."""
    ensure_fonts_loaded()
    label = QLabel(
        f'<span style="color:{TEXT_PRIMARY}; font-weight:700;">BIM</span>'
        f'<span style="color:{BLUE_PRIMARY}; font-weight:700;">T</span>'
    )
    font = QFont(FONT_FAMILY, 19)
    font.setBold(True)
    label.setFont(font)
    return label


def build_brand_curve_pixmap(width: int = 62, height: int = 10) -> QPixmap:
    """Draw the signature subtle blue curved underline under the BIMT wordmark."""
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(BLUE_PRIMARY), 2.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawArc(4, -height, width - 8, height * 2 - 2, 200 * 16, 140 * 16)
    painter.end()
    return pixmap
