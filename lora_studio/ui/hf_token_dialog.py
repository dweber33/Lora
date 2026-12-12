"""Step-by-step beginner guide & live verifier for Hugging Face Read tokens."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.system_info import (
    detect_hf_token,
    save_hf_token,
    validate_hf_token_format,
    verify_hf_token,
)
from lora_studio.ui.theme import PALETTE

HF_CREATE_READ_TOKEN_URL = "https://huggingface.co/settings/tokens/new?tokenType=read"


class _TokenVerifyWorker(QThread):
    finished_result = Signal(object)  # Dict[str, Any]

    def __init__(self, token: str, model_repo: str = "", parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._token = token
        self._model_repo = model_repo

    def run(self) -> None:
        self.finished_result.emit(verify_hf_token(self._token, model_repo=self._model_repo))


class HFTokenGuideDialog(QDialog):
    """Plain-English 3-step guide telling beginners the exact clicks needed on Hugging Face."""

    def __init__(
        self,
        *,
        model_name: str = "",
        model_repo: str = "",
        requires_token: bool = False,
        current_token: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model_name = model_name
        self.model_repo = model_repo.strip()
        self.requires_token = requires_token
        self.saved_token: str = ""
        self._verify_worker: Optional[_TokenVerifyWorker] = None

        self.setWindowTitle("How to Get a Free Hugging Face Token (2-Minute Guide)")
        self.setMinimumWidth(650)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        title = QLabel("How to Set Up Your Hugging Face Token")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        # Top clarity banner: do they even need a token for their current model?
        need_banner = QFrame()
        need_banner.setObjectName("WarningBanner" if requires_token else "SuccessBanner")
        nb_lay = QVBoxLayout(need_banner)
        nb_lay.setContentsMargins(14, 10, 14, 10)
        if requires_token:
            need_txt = (
                f"<b>Your selected model ({model_name}) is gated</b> — it requires a free Hugging Face account, "
                "accepting its license once, and a simple <b>Read</b> token so LoRA Studio can download it."
            )
        else:
            need_txt = (
                f"<b>Good news: your selected model ({model_name or 'current model'}) does NOT require a token!</b><br/>"
                "SD 1.5, SDXL, Qwen 2.5, Whisper, and SpeechT5 are all open models. "
                "You only need a token if you switch to gated models like <b>FLUX.1-dev</b> or <b>Llama 3.2</b>."
            )
        need_lbl = QLabel(need_txt)
        need_lbl.setWordWrap(True)
        need_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_primary']}; background: transparent;")
        nb_lay.addWidget(need_lbl)
        root.addWidget(need_banner)

        # Step 1: Accept the model's license page (crucial for FLUX.1-dev / Llama 3.2!)
        s1_card = QFrame()
        s1_card.setObjectName("Card")
        s1_lay = QVBoxLayout(s1_card)
        s1_lay.setContentsMargins(14, 12, 14, 12)
        s1_lay.setSpacing(6)

        s1_hdr = QHBoxLayout()
        s1_title = QLabel("Step 1 — Accept the Model License (Gated Models Only)")
        s1_title.setObjectName("SectionTitle")
        s1_hdr.addWidget(s1_title, 1)

        if self.model_repo and "/" in self.model_repo:
            open_repo_btn = QPushButton(f"Open {model_name or 'Model'} License Page ↗")
            open_repo_btn.setObjectName("SecondaryButton")
            open_repo_btn.clicked.connect(
                lambda: QDesktopServices.openUrl(QUrl(f"https://huggingface.co/{self.model_repo}"))
            )
            s1_hdr.addWidget(open_repo_btn)
        s1_lay.addLayout(s1_hdr)

        s1_body = QLabel(
            "Sign in to Hugging Face, open the model's page (for example <b>FLUX.1-dev</b> or <b>Llama 3.2</b>), "
            "and click <b>'Agree and access repository'</b>. Without this click, even a valid token will be denied."
        )
        s1_body.setWordWrap(True)
        s1_body.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']}; background: transparent;")
        s1_lay.addWidget(s1_body)

        # Quick links for the two built-in gated models
        quick_links = QHBoxLayout()
        quick_links.setSpacing(8)
        for lbl, url in (
            ("FLUX.1-dev Page ↗", "https://huggingface.co/black-forest-labs/FLUX.1-dev"),
            ("Llama 3.2 3B Page ↗", "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct"),
        ):
            b = QPushButton(lbl)
            b.setObjectName("CompactSecondary")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, u=url: QDesktopServices.openUrl(QUrl(u)))
            quick_links.addWidget(b)
        quick_links.addStretch()
        s1_lay.addLayout(quick_links)
        root.addWidget(s1_card)

        # Step 2: Exact clicks on Hugging Face's Create Token form
        s2_card = QFrame()
        s2_card.setObjectName("Card")
        s2_lay = QVBoxLayout(s2_card)
        s2_lay.setContentsMargins(14, 12, 14, 12)
        s2_lay.setSpacing(6)

        s2_hdr = QHBoxLayout()
        s2_title = QLabel("Step 2 — Create a Simple 'Read' Token (What to Fill In)")
        s2_title.setObjectName("SectionTitle")
        s2_hdr.addWidget(s2_title, 1)

        open_tok_btn = QPushButton("Open Hugging Face Token Page ↗")
        open_tok_btn.setObjectName("PrimaryButton")
        open_tok_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(HF_CREATE_READ_TOKEN_URL)))
        s2_hdr.addWidget(open_tok_btn)
        s2_lay.addLayout(s2_hdr)

        s2_body = QLabel(
            "Hugging Face shows lots of advanced checkboxes by default — <b>you can ignore almost all of them!</b><br/><br/>"
            "1. <b>Token type:</b> Click the <b>Read</b> tab at the top "
            "<i>(you do NOT need Write or Fine-grained)</i>.<br/>"
            "2. <b>Token name:</b> Type any nickname you like, such as <code>LoRA Studio</code>.<br/>"
            "3. <b>Everything else (Write, Webhooks, Inference, Billing, Orgs):</b> Leave <b>unchecked / blank</b>.<br/>"
            "   <i>(If Hugging Face keeps you on Fine-grained, ONLY check "
            "'Read access to contents of all public gated repos you can access'.)</i><br/>"
            "4. Click <b>Create token</b>, then copy the secret code starting with <b><code>hf_...</code></b>."
        )
        s2_body.setWordWrap(True)
        s2_body.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']}; background: transparent;")
        s2_lay.addWidget(s2_body)
        root.addWidget(s2_card)

        # Step 3: Paste, Verify & Save right inside the guide
        s3_card = QFrame()
        s3_card.setObjectName("Card")
        s3_lay = QVBoxLayout(s3_card)
        s3_lay.setContentsMargins(14, 12, 14, 12)
        s3_lay.setSpacing(8)

        s3_title = QLabel("Step 3 — Paste & Verify Your Token Here")
        s3_title.setObjectName("SectionTitle")
        s3_lay.addWidget(s3_title)

        tok_row = QHBoxLayout()
        tok_row.setSpacing(8)
        self.token_edit = QLineEdit(current_token)
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        existing = detect_hf_token()
        self.token_edit.setPlaceholderText(
            "✓ Existing token already saved (paste a new hf_... token to replace it)"
            if existing
            else "Paste your secret token starting with hf_..."
        )
        tok_row.addWidget(self.token_edit, 1)

        self.show_check = QCheckBox("Show")
        self.show_check.toggled.connect(
            lambda checked: self.token_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        tok_row.addWidget(self.show_check)

        self.verify_btn = QPushButton("Verify Token")
        self.verify_btn.setObjectName("SecondaryButton")
        self.verify_btn.clicked.connect(self._run_verify)
        tok_row.addWidget(self.verify_btn)
        s3_lay.addLayout(tok_row)

        self.verify_status_lbl = QLabel(
            "Tip: Your token is saved privately in your local Hugging Face cache (~/.cache/huggingface/token) — never in project files."
        )
        self.verify_status_lbl.setWordWrap(True)
        self.verify_status_lbl.setObjectName("MutedText")
        s3_lay.addWidget(self.verify_status_lbl)
        root.addWidget(s3_card)

        # Footer buttons
        footer = QHBoxLayout()
        footer.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("SecondaryButton")
        close_btn.clicked.connect(self.reject)
        footer.addWidget(close_btn)

        self.save_use_btn = QPushButton("Save && Use Token")
        self.save_use_btn.setObjectName("SuccessButton")
        self.save_use_btn.clicked.connect(self._on_save_and_use)
        footer.addWidget(self.save_use_btn)
        root.addLayout(footer)

    def _run_verify(self) -> None:
        if self._verify_worker is not None and self._verify_worker.isRunning():
            return
        tok = self.token_edit.text().strip() or (detect_hf_token() or "")
        ok_fmt, fmt_msg = validate_hf_token_format(tok)
        if not ok_fmt:
            self.verify_status_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['warning_soft']}; background: transparent;")
            self.verify_status_lbl.setText(fmt_msg)
            return
        self.verify_btn.setEnabled(False)
        self.verify_status_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['accent_soft']}; background: transparent;")
        self.verify_status_lbl.setText("Checking token with Hugging Face…")
        worker = _TokenVerifyWorker(tok, model_repo=self.model_repo if self.requires_token else "", parent=self)
        worker.finished_result.connect(self._on_verify_finished)
        self._verify_worker = worker
        worker.start()

    def _on_verify_finished(self, res: Dict[str, Any]) -> None:
        self.verify_btn.setEnabled(True)
        if res.get("ok") and not res.get("needs_license"):
            color = PALETTE["success_soft"]
        elif res.get("needs_license"):
            color = PALETTE["warning_soft"]
        else:
            color = PALETTE["danger_soft"]
        self.verify_status_lbl.setStyleSheet(f"font-size: 12px; color: {color}; background: transparent;")
        self.verify_status_lbl.setText(str(res.get("message", "")))

    def _on_save_and_use(self) -> None:
        tok = self.token_edit.text().strip()
        if not tok:
            if detect_hf_token():
                self.accept()
                return
            self.verify_status_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['warning_soft']}; background: transparent;")
            self.verify_status_lbl.setText("Paste your 'hf_...' token first, or click Close if your model doesn't need one.")
            return
        ok_fmt, fmt_msg = validate_hf_token_format(tok)
        if not ok_fmt:
            self.verify_status_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['warning_soft']}; background: transparent;")
            self.verify_status_lbl.setText(fmt_msg)
            return
        save_hf_token(tok)
        self.saved_token = tok
        self.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._verify_worker is not None and self._verify_worker.isRunning():
            self._verify_worker.wait(1500)
        super().closeEvent(event)
