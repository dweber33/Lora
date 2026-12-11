"""Modern dark studio theme and typography for LoRA Studio."""

PALETTE = {
    "bg_canvas": "#0B1120",
    "bg_sidebar": "#0F172A",
    "bg_card": "#162033",
    "bg_card_hover": "#1D2A42",
    "bg_input": "#0F172A",
    "border": "#26344C",
    "border_focus": "#3B82F6",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#8B5CF6",
}

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE['bg_canvas']};
    color: {PALETTE['text_primary']};
    font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
}}

QLabel {{
    background: transparent;
}}

QFrame#Sidebar {{
    background-color: {PALETTE['bg_sidebar']};
    border-right: 1px solid {PALETTE['border']};
}}

QLabel#AppTitle {{
    font-size: 20px;
    font-weight: 700;
    color: {PALETTE['text_primary']};
    background: transparent;
}}

QLabel#AppSubtitle {{
    font-size: 11px;
    color: {PALETTE['text_secondary']};
    background: transparent;
}}

QLabel#PageTitle {{
    font-size: 22px;
    font-weight: 700;
    color: {PALETTE['text_primary']};
    background: transparent;
}}

QLabel#PageSubtitle {{
    font-size: 13px;
    color: {PALETTE['text_secondary']};
    background: transparent;
}}

QLabel#SectionTitle {{
    font-size: 15px;
    font-weight: 600;
    color: {PALETTE['text_primary']};
    background: transparent;
}}

QLabel#HelperText {{
    font-size: 12px;
    color: {PALETTE['text_secondary']};
    background: transparent;
}}

QFrame#Card {{
    background-color: {PALETTE['bg_card']};
    border: 1px solid {PALETTE['border']};
    border-radius: 12px;
}}

QFrame#InfoBanner {{
    background-color: #132238;
    border: 1px solid #254570;
    border-radius: 10px;
}}

QFrame#SuccessBanner {{
    background-color: #0D2922;
    border: 1px solid #16654F;
    border-radius: 10px;
}}

QFrame#WarningBanner {{
    background-color: #2B2110;
    border: 1px solid #785315;
    border-radius: 10px;
}}

QFrame#ErrorBanner {{
    background-color: #2D1519;
    border: 1px solid #7F1D1D;
    border-radius: 10px;
}}

QPushButton#NavButton {{
    text-align: left;
    padding: 11px 14px;
    border-radius: 9px;
    border: 1px solid transparent;
    background-color: transparent;
    color: {PALETTE['text_secondary']};
    font-size: 13px;
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: {PALETTE['bg_card']};
    color: {PALETTE['text_primary']};
}}

QPushButton#NavButton[active="true"] {{
    background-color: #1D3557;
    border: 1px solid {PALETTE['accent']};
    color: {PALETTE['text_primary']};
    font-weight: 600;
}}

QPushButton#PrimaryButton {{
    background-color: {PALETTE['accent']};
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    font-weight: 600;
    font-size: 13px;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {PALETTE['accent_hover']};
}}

QPushButton#PrimaryButton:disabled {{
    background-color: #1E3A5F;
    color: #64748B;
}}

QPushButton#SecondaryButton {{
    background-color: {PALETTE['bg_card']};
    color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 500;
}}

QPushButton#SecondaryButton:hover {{
    background-color: {PALETTE['bg_card_hover']};
    border-color: #3B4F71;
}}

QPushButton#DangerButton {{
    background-color: #991B1B;
    color: #FFFFFF;
    border: 1px solid #DC2626;
    border-radius: 8px;
    padding: 10px 18px;
    font-weight: 600;
}}

QPushButton#DangerButton:hover {{
    background-color: #B91C1C;
}}

QPushButton#DangerButton:disabled {{
    background-color: #3B1B1B;
    border-color: #4C2424;
    color: #7F5555;
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QPlainTextEdit {{
    background-color: {PALETTE['bg_input']};
    color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['border']};
    border-radius: 7px;
    padding: 7px 10px;
    selection-background-color: {PALETTE['accent']};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {{
    border: 1px solid {PALETTE['border_focus']};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {PALETTE['bg_card']};
    color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['border']};
    selection-background-color: {PALETTE['accent']};
}}

QCheckBox {{
    spacing: 8px;
    background: transparent;
}}

QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 1px solid {PALETTE['border']};
    background-color: {PALETTE['bg_input']};
}}

QCheckBox::indicator:checked {{
    background-color: {PALETTE['accent']};
    border-color: {PALETTE['accent']};
}}

QProgressBar {{
    background-color: {PALETTE['bg_input']};
    border: 1px solid {PALETTE['border']};
    border-radius: 7px;
    text-align: center;
    height: 22px;
    color: {PALETTE['text_primary']};
    font-weight: 600;
}}

QProgressBar::chunk {{
    background-color: {PALETTE['accent']};
    border-radius: 6px;
}}

QListWidget {{
    background-color: {PALETTE['bg_input']};
    border: 1px solid {PALETTE['border']};
    border-radius: 9px;
    padding: 4px;
    outline: none;
}}

QListWidget::item {{
    padding: 6px;
    border-radius: 6px;
}}

QListWidget::item:selected {{
    background-color: #1D3557;
    color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['accent']};
}}

QListWidget::item:selected:!active {{
    background-color: #1E293B;
    color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['accent']};
}}

QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollBar:vertical {{
    background: {PALETTE['bg_canvas']};
    width: 10px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical {{
    background: #334155;
    min-height: 28px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: #475569;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QToolTip {{
    background-color: #1E293B;
    color: #F8FAFC;
    border: 1px solid #3B82F6;
    padding: 6px 8px;
    border-radius: 6px;
    font-size: 12px;
}}
"""
