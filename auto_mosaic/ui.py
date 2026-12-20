from __future__ import annotations

import queue
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from auto_mosaic.domain import EffectType, ImageMode, PREVIEW_VIEWS, PROCESSING_RANGES, TARGET_LABELS, ProcessingResult, ProcessingSettings
from auto_mosaic.image_ops import (
    apply_effect,
    load_image_bgr,
    paint_mask_stroke,
    visualize_detection,
)
from auto_mosaic.model_catalog import required_model_paths
from auto_mosaic.pipeline import MosaicPipeline
from auto_mosaic.mask_selection import mask_iou
from auto_mosaic.sidecar import save_sidecar, sidecar_path
from auto_mosaic.ui_style import APP_STYLE, section_label
from auto_mosaic.settings_ui import AdvancedSettingsSection, add_mask_smoothing
from auto_mosaic.platform_support import (
    application_root, resource_root, default_output_dir, command_key, option_key, file_manager_name,
)


APP_NAME = "FY175AutoMosaic"
MAX_IMAGES = 100
PREVIEW_ZOOM_LEVELS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


class MaskPreviewLabel(QLabel):
    edit_frame_width = 4
    stroke_requested = Signal(QPointF, QPointF, bool)
    stroke_started = Signal()
    stroke_finished = Signal()
    region_requested = Signal(QPointF, bool)
    zoom_requested = Signal(QPointF, int)

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.mask_editing = False
        self.image_rect = QRectF()
        self.pan_offset = QPointF()
        self.pan_position: QPointF | None = None
        self.show_edit_frame = False
        self.last_position: QPointF | None = None
        self.brush_position: QPointF | None = None
        self.brush_diameter = 0.0
        self.brush_erasing = False
        self.zoom_enabled = False

    def set_zoom_enabled(self, enabled: bool) -> None:
        self.zoom_enabled = enabled

    def wheelEvent(self, event) -> None:
        wheel_delta = event.angleDelta().y()
        if self.zoom_enabled and wheel_delta != 0 and not self.image_rect.isEmpty():
            self.zoom_requested.emit(event.position(), 1 if wheel_delta > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)

    def set_mask_editing(self, editing: bool, *, show_frame: bool | None = None) -> None:
        self.show_edit_frame = editing if show_frame is None else show_frame
        self.update()
        if self.mask_editing == editing:
            return
        self.mask_editing = editing
        self.last_position = None
        self.setMouseTracking(editing)
        if not editing:
            self.brush_position = None
        self._update_cursor()

    def _update_cursor(self) -> None:
        if self.pan_position is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor if self.mask_editing else Qt.CursorShape.ArrowCursor)

    def reset_position(self) -> None:
        self.pan_offset = QPointF()
        self.pan_position = None
        self.brush_position = None
        self.image_rect = QRectF()
        self._update_cursor()
        self.update()

    def place_pixmap(self, pixmap: QPixmap, zoom_anchor: tuple[QPointF, QPointF] | None = None) -> None:
        self.setPixmap(pixmap)
        self.image_rect = QRectF(0, 0, pixmap.width(), pixmap.height())
        if zoom_anchor is not None:
            position, normalized = zoom_anchor
            self.pan_offset = QPointF(
                position.x() - self.width() / 2 + (0.5 - normalized.x()) * pixmap.width(),
                position.y() - self.height() / 2 + (0.5 - normalized.y()) * pixmap.height(),
            )
        self._position_image()

    def _position_image(self) -> None:
        def bounded_offset(offset: float, viewport: int, image: float) -> float:
            # Keep a strip within reach, even after dragging beyond the viewport.
            visible = min(32, viewport / 2, image / 2)
            limit = (viewport + image) / 2 - visible
            return max(-limit, min(limit, offset))

        self.pan_offset = QPointF(
            bounded_offset(self.pan_offset.x(), self.width(), self.image_rect.width()),
            bounded_offset(self.pan_offset.y(), self.height(), self.image_rect.height()),
        )
        centered = QPointF((self.width() - self.image_rect.width()) / 2,
                           (self.height() - self.image_rect.height()) / 2)
        self.image_rect.moveTopLeft((centered + self.pan_offset).toPoint())
        if self.brush_position is not None and not self.image_rect.contains(self.brush_position):
            self.brush_position = None
        self.update()

    def _pan_to(self, position: QPointF) -> None:
        self.pan_offset += position - self.pan_position
        self.pan_position = position
        self._position_image()

    def set_brush_diameter(self, diameter: float) -> None:
        self.brush_diameter = max(1.0, diameter)
        self.update()

    def _set_brush_position(self, position: QPointF, erase: bool) -> None:
        self.brush_position = position if self.image_rect.contains(position) else None
        self.brush_erasing = erase
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.pan_position is not None:
            event.accept()
            return
        if (event.button() == Qt.MouseButton.RightButton and not self.image_rect.isEmpty()
                and not (event.buttons() & Qt.MouseButton.LeftButton)):
            self.pan_position = event.position()
            self.brush_position = None
            self._update_cursor()
            self.update()
            event.accept()
            return
        if (
            self.mask_editing
            and event.button() == Qt.MouseButton.LeftButton
            and self.image_rect.contains(event.position())
        ):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.last_position = None
                self.brush_position = None
                self.update()
                self.region_requested.emit(
                    event.position(),
                    bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier),
                )
                event.accept()
                return
            self.last_position = event.position()
            self.stroke_started.emit()
            erase = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._set_brush_position(self.last_position, erase)
            self.stroke_requested.emit(self.last_position, self.last_position, erase)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.pan_position is not None:
            self._pan_to(event.position())
            event.accept()
            return
        if self.mask_editing:
            current = event.position()
            erase = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._set_brush_position(current, erase)
            if (
                self.last_position is not None
                and event.buttons() & Qt.MouseButton.LeftButton
            ):
                self.stroke_requested.emit(self.last_position, current, erase)
                self.last_position = current
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.pan_position is not None:
            if event.button() == Qt.MouseButton.RightButton:
                self._pan_to(event.position())
                self.pan_position = None
                self._update_cursor()
                if self.mask_editing:
                    self._set_brush_position(event.position(), bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
            event.accept()
            return
        if self.mask_editing and event.button() == Qt.MouseButton.LeftButton:
            self.last_position = None
            self.stroke_finished.emit()
            self._set_brush_position(
                event.position(),
                bool(event.modifiers() & Qt.KeyboardModifier.AltModifier),
            )
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self.brush_position = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull() or self.image_rect.isEmpty():
            super().paintEvent(event)
        else:
            QFrame.paintEvent(self, event)
            image_painter = QPainter(self)
            if self.show_edit_frame:
                half = self.edit_frame_width / 2
                image_painter.setPen(QPen(QColor("#ff3b30"), self.edit_frame_width))
                image_painter.drawRect(self.image_rect.adjusted(-half, -half, half, half))
            image_painter.drawPixmap(self.image_rect.topLeft(), pixmap)
            image_painter.end()

        if (
            not self.mask_editing
            or self.brush_position is None
            or self.brush_diameter <= 0
        ):
            return
        radius = self.brush_diameter / 2
        circle = QRectF(
            self.brush_position.x() - radius,
            self.brush_position.y() - radius,
            self.brush_diameter,
            self.brush_diameter,
        )
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outer_pen = QPen(QColor(0, 0, 0, 210))
        outer_pen.setWidthF(3.0)
        painter.setPen(outer_pen)
        painter.drawEllipse(circle)
        inner_pen = QPen(QColor("#ff6b5f" if self.brush_erasing else "#f5f7fa"))
        inner_pen.setWidthF(1.2)
        painter.setPen(inner_pen)
        painter.drawEllipse(circle)
        painter.end()


class AutoMosaicWindow(QMainWindow):
    def _notice(self, kind, title, text):
        """Agent sessions receive notifications as data instead of modal dialogs."""
        if getattr(self, "agent_notice", None) is not None:
            self.agent_notice(kind, title, text)
        else:
            getattr(QMessageBox, kind)(self, title, text)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QIcon(str(resource_root() / "assets" / "app.ico")))
        self.resize(1260, 790)
        self.setMinimumSize(980, 650)
        self.setAcceptDrops(True)

        self.app_root = application_root()
        self.model_dir = resource_root() / "models"
        self.pipeline = MosaicPipeline(self.model_dir)
        # CUDA retains native resources for calling threads. Reuse one worker
        # across images, saves and point selection instead of creating a thread
        # for every operation (which grows process memory on repeated inference).
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-worker")
        self._closing = Event()
        self.image_paths: list[Path] = []
        self.manual_review_paths: list[Path] = []
        self.current_result: ProcessingResult | None = None
        self.preview_rgb: np.ndarray | None = None
        self.mask_edit_active = False
        self.mask_edit_dirty = False
        self.mask_edit_source_path: Path | None = None
        self.edited_mask: np.ndarray | None = None
        self.mask_edit_original_bgr: np.ndarray | None = None
        self.mask_edit_embedding: tuple[list[np.ndarray], tuple[int, int]] | None = None
        self.mask_undo_history = deque()
        self.edit_detection_masks: list[np.ndarray] | None = None
        self._mask_candidates = {}
        self._mask_inner_ranges = {}
        self._candidate_detections = []
        self._mask_stroke_active = False
        self._mask_stroke_recorded = False
        self.preview_zoom_index = 0
        self.busy = False
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.analysis_generation = 0

        self.mask_undo_shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Undo), self)
        self.mask_undo_shortcut.activated.connect(self._undo_mask_edit)
        self.mask_undo_shortcut.setEnabled(False)
        self._build_layout()
        self._apply_style()
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll_events)
        self.poll_timer.start(100)
        self._update_model_status()
        self.video_window = None
        self.layer_windows = []

    def _open_layer_mode(self, path: Path | None = None) -> None:
        from auto_mosaic.layer_ui import LayerMosaicWindow

        try:
            settings = self._settings()
        except ValueError as error:
            self._notice("warning", "設定", str(error))
            return
        window = LayerMosaicWindow(self.model_dir, settings)
        self.layer_windows.append(window)
        window.destroyed.connect(lambda: self.layer_windows.remove(window))
        window.show()
        if path is not None:
            window.load_path(path)

    def _open_video_mode(self) -> None:
        from auto_mosaic.video_ui import VideoMosaicWindow

        if self.video_window is None:
            self.video_window = VideoMosaicWindow()
        self.video_window.show()
        self.video_window.raise_()
        self.video_window.activateWindow()

    def _build_layout(self) -> None:
        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        self.setCentralWidget(central)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(14, 10, 14, 10)
        toolbar_layout.setSpacing(8)
        toolbar_layout.addWidget(self._button("画像を追加", self._add_images))
        toolbar_layout.addWidget(self._button("選択を削除", self._remove_selected))
        toolbar_layout.addWidget(
            self._button("選択を除去（メモ）", self._remove_selected_to_manual)
        )
        toolbar_layout.addWidget(self._button("すべて消去", self._clear_images))
        toolbar_layout.addSpacing(12)
        self.restore_sidecar_button = self._button("マスク復元", lambda: self._restore_mask_settings())
        self.restore_sidecar_button.setObjectName("restoreMask")
        self.restore_sidecar_button.setFixedHeight(26)
        self.restore_sidecar_button.setToolTip(
            "保存したマスク範囲とモザイク／ぼかし設定を読み込みます。\n"
            "元画像の隣に.fyがあればすぐ復元し、なければファイル選択画面を開きます。\n"
            "保存時と同じ元画像にのみ復元できます。未保存の編集は置き換え前に確認します。\n"
            "元画像を開くときも、隣の.fyを自動で読み込みます。"
        )
        self.restore_sidecar_button.setEnabled(False)
        toolbar_layout.addWidget(self.restore_sidecar_button)
        toolbar_layout.addStretch(1)
        self.video_mode_button = self._button("動画モード(β)", self._open_video_mode)
        toolbar_layout.addWidget(self.video_mode_button)
        self.status_label = QLabel("画像を追加してください")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        toolbar_layout.addWidget(self.status_label, 1)
        root_layout.addWidget(toolbar)

        body = QWidget()
        body_layout = QGridLayout(body)
        body_layout.setContentsMargins(14, 14, 14, 14)
        body_layout.setHorizontalSpacing(12)
        body_layout.setColumnStretch(1, 1)
        root_layout.addWidget(body, 1)

        left = self._panel()
        left.setFixedWidth(230)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 10, 10)

        target_panel = QWidget()
        target_layout = QVBoxLayout(target_panel)
        target_layout.setContentsMargins(0, 0, 0, 0)
        target_layout.addWidget(self._section_label("処理対象画像"))
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.file_list.currentRowChanged.connect(self._on_selection_changed)
        target_layout.addWidget(self.file_list, 1)
        self.file_count_label = QLabel("0 / 100")
        self.file_count_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.file_count_label.setObjectName("muted")
        target_layout.addWidget(self.file_count_label)
        self.layer_mode_button = self._button("レイヤー画像(β)", lambda: self._open_layer_mode())
        target_layout.addWidget(self.layer_mode_button)

        manual_panel = QWidget()
        manual_layout = QVBoxLayout(manual_panel)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_header = QHBoxLayout()
        manual_header.addWidget(self._section_label("手動対応メモ"))
        manual_header.addStretch(1)
        clear_manual = self._button("クリア", self._clear_manual_review)
        clear_manual.setFixedHeight(26)
        manual_header.addWidget(clear_manual)
        manual_layout.addLayout(manual_header)
        self.manual_review_list = QListWidget()
        manual_layout.addWidget(self.manual_review_list, 1)

        self.list_splitter = QSplitter(Qt.Orientation.Vertical)
        self.list_splitter.setChildrenCollapsible(False)
        self.list_splitter.addWidget(target_panel)
        self.list_splitter.addWidget(manual_panel)
        self.list_splitter.setStretchFactor(0, 3)
        self.list_splitter.setStretchFactor(1, 1)
        self.list_splitter.setSizes([480, 180])
        left_layout.addWidget(self.list_splitter, 1)
        body_layout.addWidget(left, 0, 0)

        center = QFrame()
        center.setObjectName("previewPanel")
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        self.preview_label = MaskPreviewLabel("プレビュー")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(320, 320)
        self.preview_label.setObjectName("preview")
        self.preview_label.stroke_requested.connect(self._paint_mask_stroke)
        self.preview_label.stroke_started.connect(self._begin_mask_stroke)
        self.preview_label.stroke_finished.connect(self._finish_mask_stroke)
        self.preview_label.region_requested.connect(self._select_mask_region)
        self.preview_label.setToolTip(
            "右ドラッグで表示位置を移動\n"
            f"マスク編集中: 左ドラッグで追加 / {option_key()}+左ドラッグで削除\n"
            f"Shift+クリックでAI領域を追加 / {command_key()}+Shift+クリックで削除\n"
            "AI領域選択には現在のマスク閾値を使用します。\n"
            f"{command_key()}+Zで直前のマスク編集を元に戻します。"
        )
        self.preview_label.zoom_requested.connect(self._zoom_preview)
        center_layout.addWidget(self.preview_label, 1)
        preview_bar = QFrame()
        preview_bar.setObjectName("previewBar")
        preview_bar_layout = QHBoxLayout(preview_bar)
        preview_bar_layout.setContentsMargins(10, 8, 10, 8)
        preview_bar_layout.setSpacing(4)
        self.preview_mode_group = QButtonGroup(self)
        self.preview_mode_buttons: dict[str, QPushButton] = {}
        for label in PREVIEW_VIEWS.values():
            button = QPushButton(label)
            button.setObjectName("previewMode")
            button.setCheckable(True)
            self.preview_mode_group.addButton(button)
            self.preview_mode_buttons[label] = button
            preview_bar_layout.addWidget(button, 1)
        self.preview_mode_buttons["処理結果"].setChecked(True)
        self.preview_mode_group.buttonClicked.connect(
            lambda button: self._on_preview_mode_changed(button.text())
        )
        self.mask_edit_button = self._button("マスクを編集", self._toggle_mask_edit)
        self.mask_edit_button.setEnabled(False)
        self.brush_size_label = QLabel("ブラシ")
        self.brush_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_size_slider.setRange(4, 100)
        self.brush_size_slider.setValue(20)
        self.brush_size_slider.setFixedWidth(100)
        self.brush_size_value = QLabel(f"{self.brush_size_slider.value()} px")
        self.brush_size_value.setObjectName("value")
        self.brush_size_slider.valueChanged.connect(self._on_brush_size_changed)
        for widget in (
            self.brush_size_label,
            self.brush_size_slider,
            self.brush_size_value,
        ):
            widget.setVisible(False)
        self.analyze_button = self._button("この画像を再解析", self._analyze_current)
        center_layout.addWidget(preview_bar)
        body_layout.addWidget(center, 0, 1)

        right = self._panel()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(14, 12, 14, 12)
        right_layout.setSpacing(7)

        self.advanced_settings = AdvancedSettingsSection()
        advanced = self.advanced_settings.settings_layout
        self.advanced_button = self.advanced_settings.toggle_button
        right_layout.addWidget(self.advanced_settings)
        advanced.addWidget(self._section_label("画像の種類"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["実写", "イラスト"])
        self.mode_combo.setCurrentText("イラスト")
        advanced.addWidget(self.mode_combo)
        advanced.addSpacing(8)

        advanced.addWidget(self._section_label("検出対象"))
        self.penis_check = QCheckBox(TARGET_LABELS["penis"])
        self.penis_check.setChecked(True)
        self.vagina_check = QCheckBox(TARGET_LABELS["vagina"])
        self.vagina_check.setChecked(True)
        advanced.addWidget(self.penis_check)
        advanced.addWidget(self.vagina_check)
        advanced.addSpacing(8)

        advanced.addWidget(self._section_label("検出閾値"))
        self.threshold_value = QLabel("0.25")
        self.threshold_value.setObjectName("value")
        self.threshold_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        advanced.addWidget(self.threshold_value)
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(*(round(v * 100) for v in PROCESSING_RANGES["confidence_threshold"][:2]))
        self.threshold_slider.setValue(25)
        self.threshold_slider.valueChanged.connect(
            lambda value: self.threshold_value.setText(f"{value / 100:.2f}")
        )
        advanced.addWidget(self.threshold_slider)
        advanced.addSpacing(8)

        mask_threshold_row = QHBoxLayout()
        mask_threshold_label = self._section_label("マスク閾値")
        mask_threshold_row.addWidget(mask_threshold_label)
        mask_threshold_row.addStretch(1)
        self.mask_threshold_spin = QDoubleSpinBox()
        self.mask_threshold_spin.setRange(*PROCESSING_RANGES["mask_threshold"][:2])
        self.mask_threshold_spin.setDecimals(1)
        self.mask_threshold_spin.setSingleStep(0.5)
        self.mask_threshold_spin.setValue(ProcessingSettings.mask_threshold)
        self.mask_threshold_spin.setKeyboardTracking(False)
        self.mask_threshold_spin.setAccessibleName("マスク閾値")
        self.mask_threshold_spin.setToolTip(
            "低いほど広く、高いほど狭く判定します。\n"
            f"初期値: {ProcessingSettings.mask_threshold:.1f}。変更後は「この画像を再解析」。\n"
            "編集中は次のShift+クリックによる領域選択に反映します。\n"
            "矩形補完になった対象には効きません。"
        )
        mask_threshold_label.setBuddy(self.mask_threshold_spin)
        mask_threshold_row.addWidget(self.mask_threshold_spin)
        advanced.addLayout(mask_threshold_row)

        mask_expansion_row = QHBoxLayout()
        mask_expansion_label = QLabel("マスク拡張")
        mask_expansion_row.addWidget(mask_expansion_label)
        mask_expansion_row.addStretch(1)
        self.mask_expansion_spin = QSpinBox()
        self.mask_expansion_spin.setRange(*PROCESSING_RANGES["mask_expansion"][:2])
        self.mask_expansion_spin.setSuffix(" px")
        self.mask_expansion_spin.setValue(ProcessingSettings.mask_expansion)
        self.mask_expansion_spin.setKeyboardTracking(False)
        self.mask_expansion_spin.setAccessibleName("マスク拡張")
        self.mask_expansion_spin.setToolTip(
            "判定した輪郭の周囲を、元画像のピクセル数で広げます。\n"
            f"初期値: {ProcessingSettings.mask_expansion} px。巻き込みが多い場合は小さくします。\n"
            "変更後は「この画像を再解析」。矩形補完には適用されません。"
        )
        mask_expansion_label.setBuddy(self.mask_expansion_spin)
        mask_expansion_row.addWidget(self.mask_expansion_spin)
        advanced.addLayout(mask_expansion_row)
        self.mask_smoothing_spin = add_mask_smoothing(advanced)
        self.mask_hint = QLabel("閾値：低いほど広く、高いほど狭く\n変更後は「この画像を再解析」")
        self.mask_hint.setObjectName("muted")
        self.mask_hint.setWordWrap(True)
        advanced.addWidget(self.mask_hint)
        right_layout.addWidget(self.analyze_button)
        right_layout.addWidget(self.mask_edit_button)
        self.mask_target_combo = QComboBox()
        self.mask_target_combo.setAccessibleName("切り替える検出対象")
        self.mask_target_combo.setToolTip("選んだ検出対象をプレビューの青い枠で表示します。")
        self.mask_target_combo.hide()
        self.mask_target_combo.currentIndexChanged.connect(self._on_mask_target_changed)
        right_layout.addWidget(self.mask_target_combo)
        self.next_mask_button = self._button("次のマスク候補", self._next_detection_mask)
        self.next_mask_button.setEnabled(False)
        self.next_mask_button.setToolTip(
            "選んだ検出対象のマスクを別の領域へ切り替えます。\n"
            "繰り返し押すと元の候補に戻ります。Ctrl+Zで取り消せます。"
        )
        right_layout.addWidget(self.next_mask_button)
        self.inner_mask_button = self._button("内側の範囲", self._inner_detection_mask)
        self.inner_mask_button.setEnabled(False)
        self.inner_mask_button.setToolTip(
            "選んだ検出対象のマスクを、より狭い内側の範囲へ切り替えます。\n"
            "もう一度押すと元の広い範囲に戻ります。Ctrl+Zで取り消せます。"
        )
        right_layout.addWidget(self.inner_mask_button)
        brush_row = QHBoxLayout()
        for widget in (
            self.brush_size_label,
            self.brush_size_slider,
            self.brush_size_value,
        ):
            brush_row.addWidget(widget)
        right_layout.addLayout(brush_row)
        right_layout.addSpacing(8)

        right_layout.addWidget(self._section_label("処理方法"))
        self.effect_combo = QComboBox()
        self.effect_combo.addItems(["モザイク", "ぼかし"])
        self.effect_combo.currentTextChanged.connect(self._on_effect_settings_changed)
        right_layout.addWidget(self.effect_combo)
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("サイズ"))
        size_row.addStretch(1)
        self.effect_size_value = QLabel("16 px")
        self.effect_size_value.setObjectName("value")
        size_row.addWidget(self.effect_size_value)
        right_layout.addLayout(size_row)
        self.effect_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.effect_size_slider.setRange(*PROCESSING_RANGES["effect_size"][:2])
        self.effect_size_slider.setValue(16)
        self.effect_size_slider.valueChanged.connect(self._on_effect_size_changed)
        right_layout.addWidget(self.effect_size_slider)
        right_layout.addSpacing(8)

        right_layout.addWidget(self._section_label("出力フォルダ"))
        output_row = QHBoxLayout()
        self.output_edit = QLineEdit(str(default_output_dir()))
        self.output_edit.setReadOnly(True)
        output_row.addWidget(self.output_edit, 1)
        browse = self._button("…", self._choose_output)
        browse.setFixedWidth(38)
        output_row.addWidget(browse)
        right_layout.addLayout(output_row)

        self.open_output_button = self._button(
            f"{file_manager_name()}で表示", self._open_output_folder
        )
        right_layout.addWidget(self.open_output_button)

        right_layout.addWidget(self._section_label("出力suffix"))
        self.suffix_edit = QLineEdit("_mosaic")
        self.suffix_edit.setPlaceholderText("空欄可")
        right_layout.addWidget(self.suffix_edit)
        right_layout.addStretch(1)

        settings_scroll = QScrollArea()
        settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings_scroll.setWidget(right)
        settings_panel = self._panel()
        settings_panel.setFixedWidth(285)
        settings_layout = QVBoxLayout(settings_panel)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(0)
        settings_layout.addWidget(settings_scroll, 1)
        actions = QWidget()
        actions_layout = QVBoxLayout(actions)
        actions_layout.setContentsMargins(14, 8, 14, 12)
        actions_layout.setSpacing(7)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        actions_layout.addWidget(self.progress)
        self.save_sidecar_check = QCheckBox(".fy保存")
        self.save_sidecar_check.setAccessibleName("マスクと設定を.fyに保存")
        self.save_sidecar_check.setToolTip(
            "「処理して保存」時に、マスク範囲とモザイク／ぼかし設定を保存します。\n"
            "保存先は元画像と同じフォルダです（例：sample.png.fy）。一括保存も対象です。\n"
            "チェックを付けるだけでは保存されません。既存の.fyは更新します。\n"
            "元画像を開き直すと自動復元し、範囲を保ったまま設定を変更できます。"
        )
        self.remove_after_process_check = QCheckBox("処理後にリストから除去")
        save_options = QHBoxLayout()
        save_options.setSpacing(6)
        save_options.addWidget(self.remove_after_process_check)
        save_options.addStretch(1)
        save_options.addWidget(self.save_sidecar_check)
        actions_layout.addLayout(save_options)
        self.process_current_button = self._button("表示中の1枚を処理して保存", self._process_current)
        self.process_current_button.setMinimumHeight(36)
        actions_layout.addWidget(self.process_current_button)
        actions_layout.addSpacing(7)
        self.copy_current_button = self._button("表示中の1枚を処理せず保存", self._copy_current)
        self.copy_current_button.setObjectName("copyCurrent")
        self.copy_current_button.setMinimumHeight(36)
        self.copy_current_button.setToolTip(
            "元ファイルをそのままコピーします。出力suffixは付けず、同名ファイルがある場合は連番を付けます。"
        )
        actions_layout.addWidget(self.copy_current_button)
        actions_layout.addSpacing(24)
        self.process_button = self._button("すべて処理して保存", self._process_all)
        self.process_button.setMinimumHeight(42)
        actions_layout.addWidget(self.process_button)
        settings_layout.addWidget(actions)
        body_layout.addWidget(settings_panel, 0, 2)

    def _apply_style(self) -> None:
        self.setStyleSheet(APP_STYLE)

    @staticmethod
    def _panel() -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        return panel

    @staticmethod
    def _section_label(text: str) -> QLabel:
        return section_label(text)

    @staticmethod
    def _button(text: str, callback) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(callback)
        return button

    def _add_images(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "処理する画像を選択",
            "",
            "画像 (*.png *.jpg *.jpeg *.psd *.clip);;すべてのファイル (*.*)",
        )
        self._add_image_paths(Path(raw_path) for raw_path in paths)

    def _add_image_paths(self, paths) -> int:
        existing = set(self.image_paths)
        added = 0
        for raw_path in paths:
            path = Path(raw_path).resolve()
            if path.is_file() and path.suffix.lower() in {".psd", ".clip"}:
                self._open_layer_mode(path)
                added += 1
                continue
            if (
                path.is_file()
                and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
                and path not in existing
                and len(self.image_paths) < MAX_IMAGES
            ):
                self.image_paths.append(path)
                item = QListWidgetItem(path.name)
                item.setToolTip(str(path))
                self.file_list.addItem(item)
                existing.add(path)
                added += 1
        self.file_count_label.setText(f"{len(self.image_paths)} / {MAX_IMAGES}")
        if self.image_paths and self.file_list.currentRow() < 0:
            self.file_list.setCurrentRow(0)
        return added

    @staticmethod
    def _has_supported_drop(event: QDragEnterEvent | QDropEvent) -> bool:
        return any(
            url.isLocalFile()
            and Path(url.toLocalFile()).suffix.lower() in {".png", ".jpg", ".jpeg", ".psd", ".clip"}
            for url in event.mimeData().urls()
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._has_supported_drop(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        added = self._add_image_paths(paths)
        if added:
            self.status_label.setText(f"{added}件の画像を追加しました")
            event.acceptProposedAction()
        else:
            event.ignore()

    def _remove_selected(self) -> None:
        rows = {self.file_list.row(item) for item in self.file_list.selectedItems()}
        self._remove_rows(rows, remember_for_manual_review=False)

    def _remove_selected_to_manual(self) -> None:
        rows = {self.file_list.row(item) for item in self.file_list.selectedItems()}
        self._remove_rows(rows, remember_for_manual_review=True)

    def _remove_processed_paths(self, paths: list[Path]) -> None:
        processed = set(paths)
        rows = {index for index, path in enumerate(self.image_paths) if path in processed}
        self._remove_rows(rows, remember_for_manual_review=False)

    def _remove_rows(self, rows, remember_for_manual_review: bool) -> None:
        rows = sorted(set(rows), reverse=True)
        if not rows:
            return
        next_row = rows[-1]
        if not self._confirm_discard_mask_edit("画像をリストから除去", refresh_after=False):
            return
        self.analysis_generation += 1
        removed_paths = [self.image_paths[row] for row in reversed(rows)]
        if remember_for_manual_review:
            for path in removed_paths:
                if path not in self.manual_review_paths:
                    self.manual_review_paths.append(path)
                    item = QListWidgetItem(path.name)
                    item.setToolTip(str(path))
                    self.manual_review_list.addItem(item)
        self.file_list.blockSignals(True)
        for row in rows:
            self.file_list.takeItem(row)
            del self.image_paths[row]
        self.file_list.clearSelection()
        self.file_list.setCurrentRow(-1)
        self.file_list.blockSignals(False)
        self.current_result = None
        self.file_count_label.setText(f"{len(self.image_paths)} / {MAX_IMAGES}")
        if next_row < len(self.image_paths):
            self.file_list.setCurrentRow(next_row)
        else:
            self.preview_zoom_index = 0
            self.preview_rgb = None
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.reset_position()
            self.preview_label.set_zoom_enabled(False)
            self.preview_label.setText("プレビュー")
            self.status_label.setText("画像を選択してください")

    def _clear_manual_review(self) -> None:
        self.manual_review_paths.clear()
        self.manual_review_list.clear()

    def _clear_images(self) -> None:
        if not self.image_paths:
            return
        if not self._confirm_discard_mask_edit("画像リストを消去", refresh_after=False):
            return
        self.image_paths.clear()
        self.file_list.clear()
        self.current_result = None
        self.preview_zoom_index = 0
        self.preview_rgb = None
        self.preview_label.setPixmap(QPixmap())
        self.preview_label.reset_position()
        self.preview_label.set_zoom_enabled(False)
        self.preview_label.setText("プレビュー")
        self.file_count_label.setText(f"0 / {MAX_IMAGES}")

    def _on_selection_changed(self, row: int) -> None:
        if 0 <= row < len(self.image_paths):
            next_path = self.image_paths[row]
            if (
                self.mask_edit_active
                and next_path != self.mask_edit_source_path
                and not self._confirm_discard_mask_edit(
                    "別の画像へ切り替え", refresh_after=False
                )
            ):
                if self.mask_edit_source_path in self.image_paths:
                    source_row = self.image_paths.index(self.mask_edit_source_path)
                    self.file_list.blockSignals(True)
                    self.file_list.clearSelection()
                    self.file_list.setCurrentRow(source_row)
                    self.file_list.item(source_row).setSelected(True)
                    self.file_list.blockSignals(False)
                return
            self.current_result = None
            self.preview_zoom_index = 0
            self.preview_label.reset_position()
            self._show_original(next_path)
            self.analysis_generation += 1
            generation = self.analysis_generation
            QTimer.singleShot(0, lambda: self._start_analysis(generation, False, restore_saved=True))

    def preview_mode(self) -> str:
        return self.preview_mode_group.checkedButton().text()

    def set_preview_mode(self, label: str) -> None:
        button = self.preview_mode_buttons[label]
        if not button.isChecked():
            button.setChecked(True)
            self._on_preview_mode_changed(label)

    def _on_preview_mode_changed(self, _value: str) -> None:
        self._update_mask_editor_interaction()
        self._update_mask_edit_controls()
        self._refresh_preview()

    def _on_brush_size_changed(self, value: int) -> None:
        self.brush_size_value.setText(f"{value} px")
        self._update_brush_display_size()

    def _on_effect_size_changed(self, value: int) -> None:
        self.effect_size_value.setText(f"{value} px")
        self._on_effect_settings_changed()

    def _on_effect_settings_changed(self, _value=None) -> None:
        if (not self.mask_edit_active and self.current_result is not None
                and self.current_result.restored_from_sidecar):
            reference = self.current_result
            reference.image_bgr = apply_effect(
                load_image_bgr(reference.source_path), reference.mask,
                EffectType.MOSAIC if self.effect_combo.currentText() == "モザイク" else EffectType.BLUR,
                self.effect_size_slider.value(),
            )
            self._refresh_preview()
        if self.mask_edit_active and self.preview_mode() == "処理結果":
            self._refresh_preview()

    def _toggle_mask_edit(self) -> None:
        if self.busy:
            return
        if self.mask_edit_active:
            self._confirm_discard_mask_edit("マスク編集を終了", refresh_after=True)
            return
        path = self._selected_path()
        if (
            path is None
            or self.current_result is None
            or self.current_result.source_path != path
        ):
            return
        self.mask_edit_active = True
        self.mask_edit_dirty = False
        self.mask_edit_source_path = path
        self.edited_mask = self.current_result.mask.copy()
        self.mask_edit_original_bgr = load_image_bgr(path)
        self._reset_mask_history()
        self.edit_detection_masks = [mask.copy() for mask in self.current_result.detection_masks]
        if self.preview_mode() not in {"検出範囲", "マスク範囲"}:
            self.set_preview_mode("マスク範囲")
        self._update_mask_editor_interaction()
        self._update_mask_edit_controls()
        self._refresh_preview()
        self.status_label.setText(
            f"マスク編集中: Shift+クリックで領域追加 / {command_key()}+Shift+クリックで領域削除"
        )

    def _confirm_discard_mask_edit(
        self, action: str, refresh_after: bool = True
    ) -> bool:
        if not self.mask_edit_active:
            return True
        if self.mask_edit_dirty:
            choice = QMessageBox.warning(
                self,
                "マスク編集の破棄",
                f"{action}すると、編集中のマスクは破棄されます。\n"
                "この操作を続けますか？",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice != QMessageBox.StandardButton.Discard:
                return False
        self._end_mask_edit(refresh_after)
        return True

    def _end_mask_edit(self, refresh_preview: bool) -> None:
        self.mask_edit_active = False
        self.mask_edit_dirty = False
        self.mask_edit_source_path = None
        self.edited_mask = None
        self.mask_edit_original_bgr = None
        self.mask_edit_embedding = None
        self._reset_mask_history()
        self._update_mask_editor_interaction()
        self._update_mask_edit_controls()
        if refresh_preview:
            self._refresh_preview()

    def _update_mask_edit_controls(self) -> None:
        path = self._selected_path()
        can_start = (
            not self.busy
            and self.current_result is not None
            and self.current_result.source_path == path
        )
        self.mask_edit_button.setText(
            "編集を終了（破棄）" if self.mask_edit_active else "マスクを編集"
        )
        self.mask_edit_button.setEnabled(
            not self.busy and (self.mask_edit_active or can_start)
        )
        detections = (self.current_result.detections if self.current_result is not None
                      and self.current_result.source_path == path else [])
        if detections != self._candidate_detections:
            self._candidate_detections = list(detections)
            self.mask_target_combo.blockSignals(True)
            self.mask_target_combo.clear()
            self.mask_target_combo.addItems([
                f"対象 {index + 1}: {item.class_name}"
                for index, item in enumerate(detections)
            ])
            self.mask_target_combo.blockSignals(False)
        self.mask_target_combo.setVisible(len(detections) > 1)
        self.mask_target_combo.setEnabled(not self.busy and not self._mask_stroke_active)
        owned = self.edit_detection_masks if self.mask_edit_active else (
            self.current_result.detection_masks if can_start else []
        )
        self.next_mask_button.setEnabled(
            can_start and not self._mask_stroke_active and bool(detections)
            and owned is not None and len(owned) == len(detections)
        )
        target_index = self.mask_target_combo.currentIndex()
        self.inner_mask_button.setEnabled(
            self.next_mask_button.isEnabled()
            and 0 <= target_index < len(detections)
            and detections[target_index].class_name == "vagina"
        )
        for widget in (
            self.brush_size_label,
            self.brush_size_slider,
            self.brush_size_value,
        ):
            widget.setVisible(self.mask_edit_active)
        for button in self.preview_mode_buttons.values():
            button.setEnabled(not self.busy)
        self.mode_combo.setEnabled(not self.mask_edit_active and not self.busy)
        self.penis_check.setEnabled(not self.mask_edit_active and not self.busy)
        self.vagina_check.setEnabled(not self.mask_edit_active and not self.busy)
        self.threshold_slider.setEnabled(not self.mask_edit_active and not self.busy)
        self.mask_threshold_spin.setEnabled(not self.busy)
        self.mask_hint.setText(
            "閾値：低いほど広く、高いほど狭く\n"
            + ("次の領域選択に反映" if self.mask_edit_active else "変更後は「この画像を再解析」")
        )
        self.mask_expansion_spin.setEnabled(not self.mask_edit_active and not self.busy)
        self.mask_smoothing_spin.setEnabled(not self.mask_edit_active and not self.busy)
        self.analyze_button.setEnabled(not self.mask_edit_active and not self.busy)
        self.process_current_button.setEnabled(not self.busy)
        self.copy_current_button.setEnabled(not self.busy)
        self.process_button.setEnabled(not self.mask_edit_active and not self.busy)
        self.save_sidecar_check.setEnabled(not self.busy)
        self.restore_sidecar_button.setEnabled(path is not None and not self.busy)
        self.mask_undo_shortcut.setEnabled(
            self.mask_edit_active and not self.busy
            and not self._mask_stroke_active and bool(self.mask_undo_history)
        )

    def _reset_mask_history(self) -> None:
        self.mask_undo_history.clear()
        self._mask_candidates.clear()
        self._mask_inner_ranges.clear()
        self.edit_detection_masks = None
        self._mask_stroke_active = False
        self._mask_stroke_recorded = False

    def _begin_mask_stroke(self) -> None:
        self._mask_stroke_active = True
        self._mask_stroke_recorded = False
        self._update_mask_edit_controls()

    def _finish_mask_stroke(self) -> None:
        self._mask_stroke_active = False
        self._mask_stroke_recorded = False
        self._update_mask_edit_controls()

    def _apply_mask_edit(self, candidate, owned=None, *, record_history=True) -> bool:
        old = self.edited_mask
        previous_owned = self.edit_detection_masks or []
        next_owned = [mask & candidate for mask in (previous_owned if owned is None else owned)]
        if np.array_equal(old, candidate) and len(previous_owned) == len(next_owned) and all(
            np.array_equal(a, b) for a, b in zip(previous_owned, next_owned)
        ):
            return False
        if record_history:
            packed = [np.packbits(mask).tobytes() for mask in [old, *previous_owned]]
            if sum(map(len, packed)) > 128 * 1024 * 1024:
                raise ValueError("マスクが大きすぎるため、元に戻せる状態で編集できません。")
            self.mask_undo_history.append((old.shape, packed, self.mask_edit_dirty))
            while len(self.mask_undo_history) > 20 or sum(
                sum(map(len, entry[1])) for entry in self.mask_undo_history
            ) > 128 * 1024 * 1024:
                self.mask_undo_history.popleft()
        self.edited_mask = candidate
        self.edit_detection_masks = next_owned
        self.mask_edit_dirty = True
        self._update_mask_edit_controls()
        self._refresh_preview()
        return True

    def _undo_mask_edit(self) -> None:
        if self.busy or self._mask_stroke_active or not self.mask_edit_active or not self.mask_undo_history:
            return
        shape, packed, dirty = self.mask_undo_history.pop()
        arrays = [
            np.unpackbits(np.frombuffer(mask, np.uint8), count=shape[0] * shape[1])
            .reshape(shape).astype(bool) for mask in packed
        ]
        self.edited_mask, self.edit_detection_masks = arrays[0], arrays[1:]
        self.mask_edit_dirty = dirty
        self._update_mask_edit_controls()
        self._refresh_preview()
        self.status_label.setText("マスク編集を元に戻しました")

    def _update_mask_editor_interaction(self) -> None:
        self.preview_label.set_mask_editing(
            self.mask_edit_active
            and not self.busy
            and self.preview_mode() in {"検出範囲", "マスク範囲"},
            show_frame=self.mask_edit_active,
        )
        self.preview_label.set_zoom_enabled(self.preview_rgb is not None)
        self._update_brush_display_size()

    def _zoom_preview(self, position: QPointF, direction: int) -> None:
        if (
            self.preview_rgb is None
            or self.preview_image_rect.isEmpty()
            or direction == 0
        ):
            return

        next_index = max(
            0,
            min(
                len(PREVIEW_ZOOM_LEVELS) - 1,
                self.preview_zoom_index + (1 if direction > 0 else -1),
            ),
        )
        if next_index == self.preview_zoom_index:
            return

        current_rect = self.preview_image_rect
        if current_rect.contains(position):
            display_anchor = position
            image_anchor = QPointF(
                (position.x() - current_rect.left()) / current_rect.width(),
                (position.y() - current_rect.top()) / current_rect.height(),
            )
        else:
            display_anchor = current_rect.center()
            image_anchor = QPointF(0.5, 0.5)

        self.preview_zoom_index = next_index
        self._render_preview((display_anchor, image_anchor))

    def _update_brush_display_size(self) -> None:
        if self.edited_mask is None or self.preview_image_rect.isEmpty():
            return
        image_width = self.edited_mask.shape[1]
        display_diameter = (
            self.brush_size_slider.value()
            * self.preview_image_rect.width()
            / max(1, image_width)
        )
        self.preview_label.set_brush_diameter(display_diameter)

    def _selected_path(self) -> Path | None:
        row = self.file_list.currentRow()
        return self.image_paths[row] if 0 <= row < len(self.image_paths) else None

    def _settings(self) -> ProcessingSettings:
        targets = set()
        if self.penis_check.isChecked():
            targets.add("penis")
        if self.vagina_check.isChecked():
            targets.add("vagina")
        if not targets:
            raise ValueError("検出対象を1つ以上選択してください。")
        return ProcessingSettings(
            mode=ImageMode.PHOTO if self.mode_combo.currentText() == "実写" else ImageMode.ILLUSTRATION,
            targets=frozenset(targets),
            confidence_threshold=self.threshold_slider.value() / 100,
            effect=EffectType.MOSAIC if self.effect_combo.currentText() == "モザイク" else EffectType.BLUR,
            effect_size=self.effect_size_slider.value(),
            mask_threshold=self.mask_threshold_spin.value(),
            mask_expansion=self.mask_expansion_spin.value(),
            mask_smoothing=self.mask_smoothing_spin.value(),
        )

    def _analyze_current(self) -> None:
        self.analysis_generation += 1
        self._start_analysis(self.analysis_generation, True)

    def _start_analysis(self, generation: int, report_errors: bool, *, restore_saved: bool = False) -> None:
        if generation != self.analysis_generation:
            return
        path = self._selected_path()
        if path is None:
            if report_errors:
                QMessageBox.information(self, APP_NAME, "画像を選択してください。")
            return
        try:
            settings = self._settings()
        except ValueError as error:
            if restore_saved:
                settings = None
            else:
                if report_errors:
                    QMessageBox.warning(self, "設定", str(error))
                else:
                    self.status_label.setText(str(error))
                return
        self._set_busy(True, "解析しています…")

        def work() -> None:
            try:
                if restore_saved:
                    restored = self.pipeline.restore(path)
                    if restored is not None:
                        self.events.put(("restored", (generation, *restored)))
                        return
                if settings is None:
                    raise ValueError("検出対象を1つ以上選択してください。")
                result = self.pipeline.analyze(path, settings)
                self.events.put(("analysis", (generation, result)))
            except Exception as error:
                self.events.put(("analysis_error", (generation, error, report_errors or restore_saved)))

        self._worker.submit(work)

    def _filename_suffix(self) -> str:
        suffix = self.suffix_edit.text()
        if any(character in suffix for character in '<>:"/\\|?*'):
            raise ValueError('suffixにファイル名として使えない文字（<>:"/\\|?*）が含まれています。')
        if suffix.endswith((" ", ".")):
            raise ValueError("suffixの末尾に空白またはピリオドは使用できません。")
        return suffix

    def _process_current(self) -> None:
        self._save_current()

    def _restore_settings(self, settings: ProcessingSettings) -> None:
        values = (
            (self.mode_combo, "setCurrentText", "実写" if settings.mode == ImageMode.PHOTO else "イラスト"),
            (self.penis_check, "setChecked", "penis" in settings.targets),
            (self.vagina_check, "setChecked", "vagina" in settings.targets),
            (self.threshold_slider, "setValue", round(settings.confidence_threshold * 100)),
            (self.mask_threshold_spin, "setValue", settings.mask_threshold),
            (self.mask_expansion_spin, "setValue", settings.mask_expansion),
            (self.mask_smoothing_spin, "setValue", settings.mask_smoothing),
            (self.effect_combo, "setCurrentText", "モザイク" if settings.effect == EffectType.MOSAIC else "ぼかし"),
            (self.effect_size_slider, "setValue", settings.effect_size),
        )
        for widget, setter, value in values:
            previous = widget.blockSignals(True)
            getattr(widget, setter)(value)
            widget.blockSignals(previous)
        self.threshold_value.setText(f"{settings.confidence_threshold:.2f}")
        self.effect_size_value.setText(f"{settings.effect_size} px")

    def _save_mask_settings(self) -> None:
        if self.busy or self.current_result is None or self.current_result.source_path != self._selected_path():
            return
        try:
            settings = self._settings()
            reference = self.current_result
            mask = (self.edited_mask if self.mask_edit_active else reference.mask).copy()
            owned = [item.copy() for item in (
                self.edit_detection_masks if self.mask_edit_active else reference.detection_masks
            ) or []]
        except Exception as error:
            self._notice("critical", "マスクと設定の保存", str(error))
            return
        self._set_busy(True, "マスクと設定を保存しています…")

        def work() -> None:
            try:
                result = self.pipeline.process_with_mask(
                    reference.source_path, mask, settings, reference.detections,
                    detection_masks=owned,
                )
                output = save_sidecar(result, settings)
                self.events.put(("sidecar_complete", (result, output)))
            except Exception as error:
                self.events.put(("error", error))

        self._worker.submit(work)

    def _restore_mask_settings(self, sidecar_file: Path | None = None) -> None:
        if self.busy:
            return
        path = self._selected_path()
        if path is None:
            return
        target = sidecar_file if sidecar_file is not None else sidecar_path(path)
        if sidecar_file is None and not target.exists():
            selected, _ = QFileDialog.getOpenFileName(
                self, "マスクと設定を復元", str(path.parent), "FYファイル (*.fy)",
            )
            if not selected:
                return
            target = Path(selected)
        self.analysis_generation += 1
        generation = self.analysis_generation
        self._set_busy(True, "マスクと設定を復元しています…")

        def work() -> None:
            try:
                restored = self.pipeline.restore(path, sidecar_file=target)
                self.events.put(("restored", (generation, *restored)))
            except Exception as error:
                self.events.put(("restore_error", (generation, error)))

        self._worker.submit(work)

    def _copy_current(self) -> None:
        if self.busy:
            return
        path = self._selected_path()
        if path is None:
            QMessageBox.information(self, APP_NAME, "画像を選択してください。")
            return
        output_dir = Path(self.output_edit.text())
        self._set_busy(True, f"{path.name}をコピーしています…")

        def work() -> None:
            try:
                output = self.pipeline.copy_original(path, output_dir)
                self.events.put(("copy_complete", output))
            except Exception as error:
                self.events.put(("error", error))

        self._worker.submit(work)

    def _save_current(self, output_path: Path | None = None) -> None:
        if self.busy:
            return
        path = self._selected_path()
        if path is None:
            QMessageBox.information(self, APP_NAME, "画像を選択してください。")
            return
        try:
            settings = self._settings()
            filename_suffix = self._filename_suffix()
        except ValueError as error:
            QMessageBox.warning(self, "設定", str(error))
            return
        output_dir = Path(self.output_edit.text())
        remove_after = self.remove_after_process_check.isChecked()
        save_mask_settings = self.save_sidecar_check.isChecked()
        needs_prepare = self.current_result is None or self.current_result.source_path != path
        restored_reference = (self.current_result if self.current_result is not None
                              and self.current_result.restored_from_sidecar
                              and self.current_result.source_path == path else None)
        edited_mask = self.edited_mask.copy() if self.mask_edit_active else None
        edit_reference = self.current_result if self.mask_edit_active else None
        edited_owned = self.edit_detection_masks
        if self.mask_edit_active and (
            edited_mask is None
            or edit_reference is None
            or self.mask_edit_source_path != path
        ):
            QMessageBox.warning(self, "マスク編集", "編集中のマスクを処理できません。")
            return
        self._set_busy(True, f"{path.name}を処理しています…")

        def work() -> None:
            try:
                if edited_mask is not None and edit_reference is not None:
                    result = self.pipeline.process_with_mask(
                        path,
                        edited_mask,
                        settings,
                        edit_reference.detections,
                        edit_reference.used_box_fallbacks,
                        edit_reference.below_threshold_detections,
                        edited_owned if edited_owned is not None else edit_reference.detection_masks,
                    )
                elif restored_reference is not None:
                    result = self.pipeline.process_with_mask(
                        path, restored_reference.mask, settings, restored_reference.detections,
                        detection_masks=restored_reference.detection_masks,
                    )
                    result.restored_from_sidecar = True
                else:
                    result = (self.pipeline.prepare(path, settings) if needs_prepare
                              else self.pipeline.analyze(path, settings))
                output = (self.pipeline.save(result, output_dir, filename_suffix, output_path=output_path)
                          if output_path is not None else self.pipeline.save(result, output_dir, filename_suffix))
                if save_mask_settings:
                    try:
                        save_sidecar(result, settings)
                    except Exception as error:
                        raise OSError(f"画像は保存済みです: {output}\n.fyの保存に失敗しました: {error}") from error
                self.events.put(
                    (
                        "single_complete",
                        (result, output, remove_after, edited_mask is not None, save_mask_settings),
                    )
                )
            except Exception as error:
                self.events.put(("error", error))

        self._worker.submit(work)

    def _process_all(self) -> None:
        if self.mask_edit_active:
            QMessageBox.information(
                self,
                "マスク編集",
                "編集中のマスクは「表示中の1枚を処理して保存」でのみ使用できます。",
            )
            return
        if not self.image_paths:
            QMessageBox.information(self, APP_NAME, "画像を追加してください。")
            return
        try:
            settings = self._settings()
            filename_suffix = self._filename_suffix()
        except ValueError as error:
            QMessageBox.warning(self, "設定", str(error))
            return
        output_dir = Path(self.output_edit.text())
        paths = list(self.image_paths)
        remove_after = self.remove_after_process_check.isChecked()
        save_mask_settings = self.save_sidecar_check.isChecked()
        self._set_busy(True, "一括処理を開始します…")

        def work() -> None:
            outputs: list[Path] = []
            completed_paths: list[Path] = []
            mask_sources: list[str] = []
            try:
                for index, path in enumerate(paths, start=1):
                    if self._closing.is_set():
                        return
                    self.events.put(("progress", (index - 1, len(paths), path.name)))
                    result = self.pipeline.prepare(path, settings)
                    outputs.append(self.pipeline.save(result, output_dir, filename_suffix))
                    if save_mask_settings:
                        try:
                            save_sidecar(result, settings)
                        except Exception as error:
                            raise OSError(f"画像は保存済みです: {outputs[-1]}\n.fyの保存に失敗しました: {error}") from error
                    completed_paths.append(path)
                    mask_sources.append("restored" if result.restored_from_sidecar else "reanalyzed")
                    # Do not keep the previous full-resolution result alive
                    # while preparing the next image.
                    del result
                self.events.put(("complete", (outputs, completed_paths, remove_after, mask_sources)))
            except Exception as error:
                self.events.put(
                    ("batch_error", (error, completed_paths, remove_after))
                )

        self._worker.submit(work)

    def _choose_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "出力フォルダを選択", self.output_edit.text()
        )
        if selected:
            self.output_edit.setText(selected)

    def _open_output_folder(self) -> None:
        output_dir = Path(self.output_edit.text())
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            QMessageBox.warning(
                self,
                "出力フォルダ",
                f"フォルダを作成できません。\n{error}",
            )
            return
        output_url = QUrl.fromLocalFile(str(output_dir.resolve()))
        if not QDesktopServices.openUrl(output_url):
            QMessageBox.warning(
                self,
                "出力フォルダ",
                f"{file_manager_name()}でフォルダを開けませんでした。",
            )

    def _show_original(self, path: Path) -> None:
        try:
            self._set_preview_bgr(load_image_bgr(path))
            self.status_label.setText(path.name)
        except Exception as error:
            self.status_label.setText(f"読み込みエラー: {error}")

    def _refresh_preview(self, _value: str | None = None) -> None:
        path = self._selected_path()
        if path is None:
            return
        mode = self.preview_mode()
        if mode == "元画像" or self.current_result is None:
            self._show_original(path)
        elif mode in {"検出範囲", "マスク範囲"}:
            original = (
                self.mask_edit_original_bgr
                if self.mask_edit_active and self.mask_edit_original_bgr is not None
                else load_image_bgr(path)
            )
            mask = (
                self.edited_mask
                if self.mask_edit_active and self.edited_mask is not None
                else self.current_result.mask
            )
            preview = visualize_detection(
                original,
                mask,
                self.current_result.detections,
                self.current_result.below_threshold_detections,
                show_detection_annotations=not self.mask_edit_active and mode == "検出範囲",
            )
            index = self.mask_target_combo.currentIndex()
            if len(self.current_result.detections) > 1 and 0 <= index < len(self.current_result.detections):
                x1, y1, x2, y2 = self.current_result.detections[index].box
                cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 180, 40), 2)
                cv2.putText(preview, f"#{index + 1}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 180, 40), 2, cv2.LINE_AA)
            self._set_preview_bgr(preview)
        elif self.mask_edit_active and self.edited_mask is not None:
            original = (
                self.mask_edit_original_bgr
                if self.mask_edit_original_bgr is not None
                else load_image_bgr(path)
            )
            effect = (
                EffectType.MOSAIC
                if self.effect_combo.currentText() == "モザイク"
                else EffectType.BLUR
            )
            self._set_preview_bgr(
                apply_effect(
                    original,
                    self.edited_mask,
                    effect,
                    self.effect_size_slider.value(),
                )
            )
        else:
            self._set_preview_bgr(self.current_result.image_bgr)

    def _on_mask_target_changed(self, _index):
        if self.current_result is not None:
            self.set_preview_mode("マスク範囲")
            self._refresh_preview()

    def _next_detection_mask(self):
        if not self.next_mask_button.isEnabled():
            return
        try:
            settings = self._settings()
        except ValueError as error:
            self.status_label.setText(str(error))
            return
        index = self.mask_target_combo.currentIndex()
        if not self.mask_edit_active:
            self._toggle_mask_edit()
        if not self.mask_edit_active or index < 0:
            return
        self.set_preview_mode("マスク範囲")
        key = (index, settings.mask_threshold, settings.mask_expansion, settings.mask_smoothing)
        if key in self._mask_candidates:
            candidates = [
                np.unpackbits(mask, count=self.edited_mask.size).reshape(self.edited_mask.shape).astype(bool)
                for mask in self._mask_candidates[key]
            ]
            self._apply_next_detection_mask(index, candidates)
            return
        image, embedding = self.mask_edit_original_bgr, self.mask_edit_embedding
        original = self.edit_detection_masks[index].copy()
        box = self.current_result.detections[index].box
        draft, generation = self.edited_mask, self.analysis_generation
        self._set_busy(True, "別のマスク候補を探しています…")

        def work():
            try:
                candidates, encoded = self.pipeline.detection_mask_alternatives(
                    image, box, original, settings, embedding,
                )
                self.events.put(("mask_candidates", (generation, draft, key, candidates, encoded)))
            except Exception as error:
                self.events.put(("mask_region_error", (generation, draft, error)))

        self._worker.submit(work)

    def _inner_detection_mask(self):
        if not self.inner_mask_button.isEnabled():
            return
        try:
            settings = self._settings()
        except ValueError as error:
            self.status_label.setText(str(error))
            return
        index = self.mask_target_combo.currentIndex()
        if not self.mask_edit_active:
            self._toggle_mask_edit()
        if not self.mask_edit_active or index < 0:
            return
        self.set_preview_mode("マスク範囲")
        key = (index, settings.mask_threshold, settings.mask_expansion, settings.mask_smoothing)
        if key in self._mask_inner_ranges:
            wide, inner = self._mask_inner_ranges[key]
            self._apply_inner_detection_mask(index, wide, inner)
            return
        image, embedding = self.mask_edit_original_bgr, self.mask_edit_embedding
        box = self.current_result.detections[index].box
        draft, generation = self.edited_mask, self.analysis_generation
        self._set_busy(True, "内側の範囲を探しています…")

        def work():
            try:
                wide, inner, encoded = self.pipeline.detection_inner_range(
                    image, box, settings, embedding,
                )
                self.events.put(("mask_inner_range", (generation, draft, key, wide, inner, encoded)))
            except Exception as error:
                self.events.put(("mask_region_error", (generation, draft, error)))

        self._worker.submit(work)

    def _apply_inner_detection_mask(self, index, wide, inner):
        if inner is None:
            self.status_label.setText("内側の範囲が見つかりません。Shift+クリックで領域を指定できます。")
            return
        owned = list(self.edit_detection_masks)
        current = owned[index]
        replacement = wide if mask_iou(current, inner) >= mask_iou(current, wide) else inner
        combined = self.edited_mask & ~current
        owned[index] = replacement
        for mask in owned:
            combined |= mask
        try:
            self._apply_mask_edit(combined, owned)
            label = "元の範囲" if replacement is wide else "内側の範囲"
            self.status_label.setText(
                f"対象 {index + 1}: {label}（Ctrl+Zで戻す）"
            )
        except ValueError as error:
            self.status_label.setText(str(error))

    def _apply_next_detection_mask(self, index, candidates):
        if len(candidates) < 2:
            self.status_label.setText("別のマスク候補が見つかりません。Shift+クリックで領域を指定できます。")
            return
        owned = list(self.edit_detection_masks)
        current = owned[index]
        # Infer the cursor from the actual mask, so Ctrl+Z also restores cycling.
        match = max(range(len(candidates)), key=lambda i: mask_iou(current, candidates[i]))
        next_index = (match + 1) % len(candidates)
        replacement = candidates[next_index]
        combined = self.edited_mask & ~current
        owned[index] = replacement
        for mask in owned:
            combined |= mask
        try:
            self._apply_mask_edit(combined, owned)
            self.status_label.setText(
                f"対象 {index + 1}: マスク候補 {next_index + 1}/{len(candidates)}（Ctrl+Zで戻す）"
            )
        except ValueError as error:
            self.status_label.setText(str(error))

    def _select_mask_region(self, position: QPointF, erase: bool) -> None:
        if (
            self.busy
            or not self.preview_label.mask_editing
            or self.edited_mask is None
            or self.mask_edit_original_bgr is None
            or not self.preview_image_rect.contains(position)
        ):
            return
        point = self._preview_point_to_mask(position)
        if point is None:
            return
        draft = self.edited_mask
        image = self.mask_edit_original_bgr
        embedding = self.mask_edit_embedding
        threshold = self.mask_threshold_spin.value()
        generation = self.analysis_generation
        self._set_busy(True, "クリック位置の領域を選択しています…")

        def work() -> None:
            try:
                region, encoded = self.pipeline.select_mask_region(
                    image, point, threshold, embedding
                )
                self.events.put(("mask_region", (generation, draft, erase, region, encoded)))
            except Exception as error:
                self.events.put(("mask_region_error", (generation, draft, error)))

        self._worker.submit(work)

    def _paint_mask_stroke(
        self, start: QPointF, end: QPointF, erase: bool
    ) -> None:
        if self.busy or not self.mask_edit_active or self.edited_mask is None:
            return
        start_point = self._preview_point_to_mask(start)
        end_point = self._preview_point_to_mask(end)
        if start_point is None or end_point is None:
            return
        candidate = self.edited_mask.copy()
        if paint_mask_stroke(
            candidate,
            start_point,
            end_point,
            self.brush_size_slider.value(),
            erase,
        ):
            try:
                self._apply_mask_edit(candidate, record_history=not self._mask_stroke_recorded)
                self._mask_stroke_recorded = self._mask_stroke_active
            except ValueError as error:
                self._notice("warning", "マスク編集", str(error))

    def _preview_point_to_mask(self, position: QPointF) -> tuple[int, int] | None:
        if self.edited_mask is None or self.preview_image_rect.isEmpty():
            return None
        rect = self.preview_image_rect
        height, width = self.edited_mask.shape
        x = int((position.x() - rect.left()) * width / rect.width())
        y = int((position.y() - rect.top()) * height / rect.height())
        return (
            max(0, min(width - 1, x)),
            max(0, min(height - 1, y)),
        )

    def _set_preview_bgr(self, image_bgr: np.ndarray) -> None:
        self.preview_rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        self.preview_label.set_zoom_enabled(True)
        self._render_preview()

    @property
    def preview_image_rect(self) -> QRectF:
        return self.preview_label.image_rect

    def _render_preview(
        self, zoom_anchor: tuple[QPointF, QPointF] | None = None
    ) -> None:
        if self.preview_rgb is None:
            return
        height, width, channels = self.preview_rgb.shape
        image = QImage(
            self.preview_rgb.data,
            width,
            height,
            width * channels,
            QImage.Format.Format_RGB888,
        ).copy()
        target = self.preview_label.size()
        available_width = max(1, target.width() - 20)
        available_height = max(1, target.height() - 20)
        base_pixmap = QPixmap.fromImage(image).scaled(
            available_width,
            available_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        zoom = PREVIEW_ZOOM_LEVELS[self.preview_zoom_index]
        pixmap = QPixmap.fromImage(image).scaled(
            max(1, round(base_pixmap.width() * zoom)),
            max(1, round(base_pixmap.height() * zoom)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.preview_label.place_pixmap(pixmap, zoom_anchor)
        self._update_brush_display_size()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.preview_rgb is not None:
            QTimer.singleShot(0, self._render_preview)

    def _set_busy(self, busy: bool, status: str) -> None:
        self.busy = busy
        self.remove_after_process_check.setEnabled(not busy)
        self._update_mask_editor_interaction()
        self._update_mask_edit_controls()
        self.status_label.setText(status)
        if not busy:
            self.progress.setValue(0)

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "mask_candidates":
                    generation, draft, key, candidates, embedding = payload
                    if generation != self.analysis_generation:
                        continue
                    self._set_busy(False, "マスク候補を取得しました")
                    if draft is not self.edited_mask:
                        continue
                    self.mask_edit_embedding = embedding
                    self._mask_candidates[key] = [np.packbits(mask) for mask in candidates]
                    # Keep per-target cycles without retaining full-resolution boolean arrays.
                    while sum(mask.nbytes for masks in self._mask_candidates.values()
                              for mask in masks) > 128 * 1024 * 1024:
                        del self._mask_candidates[next(iter(self._mask_candidates))]
                    self._apply_next_detection_mask(key[0], candidates)
                elif kind == "mask_inner_range":
                    generation, draft, key, wide, inner, embedding = payload
                    if generation != self.analysis_generation:
                        continue
                    self._set_busy(False, "内側の範囲を取得しました")
                    if draft is not self.edited_mask:
                        continue
                    self.mask_edit_embedding = embedding
                    self._mask_inner_ranges[key] = (wide, inner)
                    self._apply_inner_detection_mask(key[0], wide, inner)
                elif kind == "mask_region":
                    generation, draft, erase, region, embedding = payload
                    if generation != self.analysis_generation:
                        continue
                    if draft is not self.edited_mask:
                        self._set_busy(False, "領域選択を破棄しました")
                        continue
                    self.mask_edit_embedding = embedding
                    candidate = draft.copy()
                    candidate[region] = not erase
                    try:
                        changed = self._apply_mask_edit(candidate)
                    except ValueError as error:
                        self._set_busy(False, "領域選択エラー")
                        self._notice("warning", "マスク編集", str(error))
                        continue
                    status = "マスクに変更はありません"
                    if changed:
                        status = (
                            "選択領域をマスクから削除しました" if erase else
                            "選択領域をマスクに追加しました"
                        )
                    if not np.any(region):
                        status = "領域が見つかりません。マスク閾値を下げるか、クリック位置を変えてください。"
                    self._set_busy(False, status)
                elif kind == "mask_region_error":
                    generation, draft, error = payload
                    if generation != self.analysis_generation:
                        continue
                    self._set_busy(False, "領域選択エラー")
                    if draft is self.edited_mask:
                        self._notice("critical", "領域選択エラー", str(error))
                elif kind == "restored":
                    generation, result, settings = payload
                    if generation != self.analysis_generation:
                        continue
                    if self._selected_path() == result.source_path:
                        if self.mask_edit_active and not self._confirm_discard_mask_edit(
                            "保存済みマスクを復元", refresh_after=False,
                        ):
                            self._set_busy(False, "マスクの復元をキャンセルしました")
                            continue
                        self._restore_settings(settings)
                        self.current_result = result
                        self.set_preview_mode("処理結果")
                        self._refresh_preview()
                    self._set_busy(False, ".fyからマスクと設定を復元しました")
                elif kind == "restore_error":
                    generation, error = payload
                    if generation != self.analysis_generation:
                        continue
                    self._set_busy(False, "マスクの復元エラー")
                    self._notice("critical", "マスクの復元", str(error))
                elif kind == "sidecar_complete":
                    result, output = payload
                    result.restored_from_sidecar = True
                    if self._selected_path() == result.source_path:
                        self.current_result = result
                        self.mask_edit_dirty = False
                    self._set_busy(False, f"{output.name}にマスクと設定を保存しました")
                    self._notice("information", "完了", f"マスクと設定を保存しました。\n{output}")
                elif kind == "analysis":
                    generation, result = payload  # type: ignore[misc]
                    if generation != self.analysis_generation:
                        continue
                    if self._selected_path() == result.source_path:
                        self.current_result = result
                        self.set_preview_mode("処理結果")
                        self._refresh_preview()
                    detail = f"{len(result.detections)}件検出"
                    if result.used_box_fallbacks:
                        detail += f" / 矩形補完 {result.used_box_fallbacks}件"
                    self._set_busy(False, detail)
                elif kind == "analysis_error":
                    generation, error, report_errors = payload  # type: ignore[misc]
                    if generation != self.analysis_generation:
                        continue
                    self._set_busy(False, "解析エラー")
                    if report_errors:
                        self._notice("critical", "解析エラー", str(error))
                elif kind == "progress":
                    index, total, name = payload  # type: ignore[misc]
                    self.progress.setValue(int(index / total * 100))
                    self.status_label.setText(f"{index + 1}/{total}: {name}")
                elif kind == "complete":
                    outputs, completed_paths, remove_after, *_ = payload  # type: ignore[misc]
                    self.progress.setValue(100)
                    self._set_busy(False, f"{len(outputs)}件を書き出しました")
                    if remove_after:
                        self._remove_processed_paths(completed_paths)
                    self._notice(
                        "information",
                        "完了",
                        f"{len(outputs)}件を次のフォルダへ保存しました。\n{self.output_edit.text()}",
                    )
                elif kind == "copy_complete":
                    output = payload
                    self._set_busy(False, f"{output.name}をコピーしました")
                    self._notice("information", "完了", f"コピーしました。\n{output}")
                elif kind == "single_complete":
                    result, output, remove_after, used_edited_mask, saved_mask_settings = payload  # type: ignore[misc]
                    if used_edited_mask:
                        self._end_mask_edit(refresh_preview=False)
                    if saved_mask_settings:
                        result.restored_from_sidecar = True
                    if not remove_after and self._selected_path() == result.source_path:
                        self.current_result = result
                        self.set_preview_mode("処理結果")
                        self._refresh_preview()
                    self._set_busy(False, f"{output.name}を書き出しました")
                    if remove_after:
                        self._remove_processed_paths([result.source_path])
                    self._notice("information", "完了", f"保存しました。\n{output}")
                elif kind == "batch_error":
                    error, completed_paths, remove_after = payload  # type: ignore[misc]
                    self._set_busy(False, "一括処理エラー")
                    if remove_after:
                        self._remove_processed_paths(completed_paths)
                    self._notice(
                        "critical",
                        "処理エラー",
                        f"{len(completed_paths)}件の保存後にエラーが発生しました。\n{error}",
                    )
                elif kind == "error":
                    self._set_busy(False, "エラー")
                    self._notice("critical", "処理エラー", str(payload))
        except queue.Empty:
            pass

    def _update_model_status(self) -> None:
        missing = [path.name for path in required_model_paths(self.model_dir) if not path.exists()]
        if missing:
            self.status_label.setText(
                f"モデル未配置（{len(missing)}個）: scripts/download_models.py を実行してください"
            )

    def closeEvent(self, event) -> None:
        if self._confirm_discard_mask_edit("アプリを終了", refresh_after=False):
            self._closing.set()
            self.analysis_generation += 1
            self.poll_timer.stop()
            self._worker.shutdown(wait=False, cancel_futures=True)
            super().closeEvent(event)
        else:
            event.ignore()


def run() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="FY175AutoMosaic: local image processing")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--platform-smoke", action="store_true", help="Check native layers and video tools.")
    parser.add_argument("--video", action="store_true", help="Open video mode.")
    parser.add_argument("--agent-api", type=int, nargs="?", const=8765, metavar="PORT",
                        help="Start built-in local HTTP agent API (default 8765). GET / for all operations.")
    options = parser.parse_args()
    if options.video and options.agent_api is not None:
        parser.error("--agent-api supports image mode only; omit --video.")
    app = QApplication(sys.argv)
    if options.video and not options.smoke_test:
        from auto_mosaic.video_ui import VideoMosaicWindow
        window = VideoMosaicWindow()
    else:
        window = AutoMosaicWindow()
    smoke_test = options.smoke_test or options.platform_smoke
    if options.agent_api is not None:
        from auto_mosaic.agent_api import AgentServer

        server = AgentServer(window, options.agent_api)
        app.aboutToQuit.connect(server.close)
        if sys.stdout is not None:
            print(f"AGENT_API_READY {server.url} (GET / for capabilities)", flush=True)
    if not smoke_test:
        window.show()
    if smoke_test:
        if window.windowIcon().isNull():
            raise FileNotFoundError("Packaged application icon is missing")
        missing = [path for path in required_model_paths(window.model_dir) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Packaged models are missing: {missing}")
        if options.smoke_test:
            from auto_mosaic.smoke import run_model_smoke
            run_model_smoke(window.model_dir)
        if options.platform_smoke:
            from auto_mosaic.platform_smoke import run_platform_smoke
            run_platform_smoke()
        QTimer.singleShot(250, app.quit)
    raise SystemExit(app.exec())
