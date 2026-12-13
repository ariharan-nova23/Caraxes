"""Dark Caraxes desktop theme."""

DARK_THEME = """
QWidget {
    background: #080c14;
    color: #e8f1fb;
    font-family: "Segoe UI";
    font-size: 13px;
}
QMainWindow, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {
    background: #080c14;
}
QFrame#sidebar {
    background: #0b111c;
    border-right: 1px solid #182638;
}
QLabel#brandMark {
    color: #f0f7ff;
    font-size: 23px;
    font-weight: 700;
    letter-spacing: 3px;
}
QLabel#brandCaption, QLabel#eyebrow {
    color: #69dafa;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}
QPushButton#navButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    color: #8d9aae;
    padding: 11px 13px;
    text-align: left;
}
QPushButton#navButton:hover {
    background: #111d2b;
    color: #e5f5ff;
}
QPushButton#navButton:checked {
    background: #102434;
    border: 1px solid #1e5268;
    color: #72ddff;
}
QPushButton#navButton:disabled {
    color: #596575;
}
QFrame#topBar {
    background: #080c14;
    border-bottom: 1px solid #172335;
}
QLabel#connectionPill {
    background: #101c29;
    border: 1px solid #20384a;
    border-radius: 12px;
    color: #92a9be;
    padding: 6px 11px;
}
QLabel#pageTitle {
    color: #f0f6ff;
    font-size: 22px;
    font-weight: 600;
}
QLabel#heroTitle {
    color: #f5f8ff;
    font-size: 32px;
    font-weight: 600;
}
QLabel#bodyText, QLabel#mutedText {
    color: #91a0b3;
    font-size: 14px;
}
QLabel#mutedText {
    font-size: 12px;
}
QFrame#heroCard, QFrame#statusCard, QFrame#panelCard, QFrame#placeholderCard {
    background: #0d1420;
    border: 1px solid #1b2b3d;
    border-radius: 16px;
}
QFrame#heroCard {
    border-color: #1d3c50;
    background: #0b1521;
}
QLabel#cardTitle {
    color: #8192a8;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.4px;
}
QLabel#cardValue {
    color: #eaf5ff;
    font-size: 17px;
    font-weight: 600;
}
QLabel#cardDetail {
    color: #73859c;
    font-size: 11px;
}
QPushButton#primaryButton {
    background: #087da5;
    border: 1px solid #27b5dc;
    border-radius: 9px;
    color: #f4fcff;
    font-weight: 600;
    padding: 11px 17px;
}
QPushButton#primaryButton:hover {
    background: #0a93bb;
}
QPushButton#primaryButton:disabled {
    background: #183143;
    border-color: #29495c;
    color: #7892a6;
}
QPushButton#secondaryButton, QPushButton#utilityButton {
    background: #111c2a;
    border: 1px solid #27394b;
    border-radius: 8px;
    color: #b7c8da;
    padding: 9px 13px;
}
QPushButton#secondaryButton:hover, QPushButton#utilityButton:hover {
    border-color: #36708a;
    color: #d7f4ff;
}
QPushButton#utilityButton:checked {
    background: #102434;
    border-color: #27b5dc;
    color: #72ddff;
}
QPushButton#utilityButton:disabled {
    color: #718094;
    border-color: #202c3b;
}
QLineEdit#chatInput {
    background: #0c1420;
    border: 1px solid #26384a;
    border-radius: 10px;
    color: #eff7ff;
    padding: 13px 15px;
    selection-background-color: #14799a;
}
QLineEdit#chatInput:focus {
    border-color: #33bce1;
}
QFrame#messageBubble {
    background: #0f1b29;
    border: 1px solid #22384a;
    border-radius: 13px;
}
QFrame#messageBubble[role="user"] {
    background: #102636;
    border-color: #1d556e;
}
QFrame#messageBubble[role="error"] {
    background: #28151d;
    border-color: #673047;
}
QLabel#messageText {
    color: #e6eff9;
    font-size: 13px;
}
QLabel#messageMeta {
    color: #6f879c;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1px;
}
QScrollBar:vertical {
    background: #080c14;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #263b4e;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
