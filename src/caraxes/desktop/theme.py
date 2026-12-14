"""Cinematic charcoal and gold theme for the Caraxes desktop."""

DARK_THEME = """
QWidget {
    color: #F5F0E5;
    font-family: "Segoe UI";
    font-size: 13px;
}
QMainWindow, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {
    background: #080706;
}
QWidget#homePage, QWidget#chatPage, QWidget#settingsPage,
QWidget#memoryPage, QWidget#automationPage {
    background: #080706;
}
QFrame#sidebar {
    background: #100E0A;
    border-right: 1px solid #342714;
}
QLabel#brandMark {
    color: #F5F0E5;
    font-size: 23px;
    font-weight: 700;
    letter-spacing: 3px;
}
QLabel#brandCaption, QLabel#eyebrow {
    color: #D4AF37;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}
QPushButton#navButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    color: #A99D83;
    padding: 11px 13px;
    text-align: left;
}
QPushButton#navButton:hover {
    background: #20180D;
    border-color: #493919;
    color: #FFC857;
}
QPushButton#navButton:checked {
    background: #251B0D;
    border: 1px solid #6A5120;
    border-left: 3px solid #D4AF37;
    color: #FFC857;
}
QPushButton#navButton:disabled {
    color: #6C6455;
}
QFrame#topBar {
    background: #080706;
    border-bottom: 1px solid #2A2112;
}
QLabel#connectionPill {
    background: #17120B;
    border: 1px solid #493919;
    border-radius: 12px;
    color: #D6C7A7;
    padding: 6px 11px;
}
QLabel#pageTitle {
    color: #F5F0E5;
    font-size: 22px;
    font-weight: 600;
}
QLabel#heroTitle {
    color: #F5F0E5;
    font-size: 32px;
    font-weight: 600;
}
QLabel#bodyText, QLabel#mutedText {
    color: #A99D83;
    font-size: 14px;
}
QLabel#mutedText {
    font-size: 12px;
}
QFrame#heroCard, QFrame#statusCard, QFrame#panelCard, QFrame#placeholderCard,
QFrame#systemPanel, QFrame#interactionDock, QFrame#homeStage {
    background: #17120B;
    border: 1px solid #392B15;
    border-radius: 14px;
}
QFrame#heroCard {
    border-color: #5A431B;
    background: #100E0A;
}
QFrame#homeStage {
    background: #0D0B08;
    border-color: #302411;
}
QFrame#systemPanel {
    background: #100E0A;
    border-color: #493919;
}
QFrame#systemStatusRow {
    background: transparent;
    border: none;
    border-bottom: 1px solid #302411;
    border-radius: 0;
}
QFrame#interactionDock {
    background: #100E0A;
    border-color: #493919;
}
QLabel#cardTitle {
    color: #A99D83;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.4px;
}
QLabel#cardValue {
    color: #F5F0E5;
    font-size: 17px;
    font-weight: 600;
}
QLabel#cardDetail {
    color: #A99D83;
    font-size: 11px;
}
QLabel#systemValue {
    color: #F5F0E5;
    font-size: 13px;
    font-weight: 600;
}
QLabel#systemDetail {
    color: #A99D83;
    font-size: 10px;
}
QLabel#coreCaption {
    color: #D4AF37;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}
QPushButton#primaryButton {
    background: #A77D21;
    border: 1px solid #D4AF37;
    border-radius: 8px;
    color: #080706;
    font-weight: 700;
    padding: 11px 17px;
}
QPushButton#primaryButton:hover {
    background: #D4AF37;
    border-color: #FFC857;
}
QPushButton#primaryButton:disabled {
    background: #302411;
    border-color: #493919;
    color: #8A7B5D;
}
QPushButton#secondaryButton, QPushButton#utilityButton {
    background: #20180D;
    border: 1px solid #493919;
    border-radius: 8px;
    color: #D6C7A7;
    padding: 9px 13px;
}
QPushButton#secondaryButton:hover, QPushButton#utilityButton:hover {
    background: #2A200F;
    border-color: #A77D21;
    color: #FFC857;
}
QPushButton#utilityButton:checked {
    background: #302411;
    border-color: #D4AF37;
    color: #FFC857;
}
QPushButton#utilityButton:disabled {
    color: #726852;
    border-color: #302719;
}
QPushButton#micButton {
    background: #A77D21;
    border: 2px solid #D4AF37;
    border-radius: 26px;
    color: #080706;
    font-size: 12px;
    font-weight: 700;
    min-width: 52px;
    max-width: 52px;
    min-height: 52px;
    max-height: 52px;
}
QPushButton#micButton:hover {
    background: #D4AF37;
    border-color: #FFC857;
}
QPushButton#micButton:disabled {
    background: #302411;
    border-color: #493919;
    color: #8A7B5D;
}
QLineEdit#chatInput {
    background: #0D0B08;
    border: 1px solid #493919;
    border-radius: 9px;
    color: #F5F0E5;
    padding: 12px 14px;
    selection-background-color: #A77D21;
}
QLineEdit#chatInput:focus {
    border-color: #D4AF37;
}
QFrame#messageBubble {
    background: #17120B;
    border: 1px solid #392B15;
    border-radius: 12px;
}
QFrame#messageBubble[role="user"] {
    background: #21190D;
    border-color: #6A5120;
}
QFrame#messageBubble[role="error"] {
    background: #24150D;
    border-color: #80531F;
}
QLabel#messageText {
    color: #F5F0E5;
    font-size: 13px;
}
QLabel#messageMeta {
    color: #B49A5C;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1px;
}
QScrollBar:vertical {
    background: #080706;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #60491D;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #A77D21;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
