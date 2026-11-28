"""Smoke tests for the PyQt6 AppWindow, QuizView, PracticeView, and preview assets."""

import os
import subprocess
import sys

import numpy as np

from src.utils import config
from src.utils.translations import format_bilingual, get_english_speech
from src.utils.vocabulary import load_vocabulary


def test_all_dictionary_sign_previews_exist():
    entries = load_vocabulary()
    missing = [
        entry["preview_asset"]
        for entry in entries
        if not (config.PROJECT_ROOT / entry["preview_asset"]).is_file()
    ]
    assert missing == [], f"Missing sign preview GIFs: {missing[:5]}"


def test_app_window_creates_all_three_pages_and_interacts_cleanly():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from src.ui.app_window import AppWindow
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    window = AppWindow()
    assert window.pages.count() == 3
    assert not hasattr(window.translation_view, "sentence_builder")
    assert not hasattr(window.translation_view, "sentence_label")

    # Quiz page: Sign -> Word answer flow & Word -> Sign mode switch
    window.show_page(1)
    assert window.pages.currentIndex() == 1
    window.quiz_page.sign_to_word_btn.click()
    window.quiz_page._on_option_clicked(0)
    assert window.quiz_page.engine.stats.attempts == 1
    window.quiz_page.next_btn.click()
    window.quiz_page.word_to_sign_btn.click()
    window.quiz_page._on_option_clicked(1)
    assert window.quiz_page.engine.stats.attempts == 2
    window.quiz_page.reset_btn.click()
    assert window.quiz_page.engine.stats.attempts == 0

    # Practice page: target selection & hint toggle (no physical camera opened)
    window.show_page(2)
    assert window.pages.currentIndex() == 2
    window.practice_page.hint_checkbox.setChecked(True)
    assert not window.practice_page.hint_preview.isHidden()
    assert window.practice_page.hint_preview.has_media
    window.practice_page.random_btn.click()

    window.show_page(0)
    assert window.pages.currentIndex() == 0

    window.close()
    app.processEvents()


def test_bilingual_translation_helpers_and_video_preview(tmp_path):
    assert format_bilingual("terima_kasih", "Terima kasih") == "Thank you (Terima kasih)"
    assert get_english_speech("ada", "Ada") == "Have"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from src.ui.quiz_view import _PreviewWidget
    from PyQt6.QtWidgets import QApplication
    import cv2

    app = QApplication.instance() or QApplication([])
    mp4_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (64, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    widget = _PreviewWidget()
    assert widget._load_video_frames(mp4_path) is True
    assert len(widget._video_frames) == 5
    widget.clear_preview()
    widget.deleteLater()
    app.processEvents()


def test_fresh_process_main_loads_real_model_before_qt():
    if not config.MODEL_PATH.is_file():
        return
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    code = (
        "import main; "
        "from PyQt6.QtWidgets import QApplication; "
        "from src.utils.model_adapter import ModelAdapter; "
        "app = QApplication([]); "
        "w = main.AppWindow(); "
        "assert isinstance(w.adapter, ModelAdapter), w.translation_view.model_status_label.text(); "
        "w.close()"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(config.PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
