from __future__ import annotations

from typing import ClassVar

from PyQt6.QtCore import (
    QByteArray,
    QMetaObject,
    QPoint,
    Qt,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QPalette,
)
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QMenu,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..backend.workflow import InpaintMode
from ..bbox_prompt import empty_state, parse_prompt
from ..localization import translate as _
from ..model.jobs import JobKind
from ..model.model import DocumentModel, MaskSource, ProgressKind
from ..model.properties import Bind, Binding, bind
from ..model.root import root
from ..style import Arch
from ..settings import settings
from ..util import is_one, user_data_dir
from ..util import client_logger as log
from . import theme
from .context import ContextWidget
from .control import ControlListWidget
from .history import PreviewReel
from .live import LiveControls
from .region import RegionPromptWidget
from .bbox_prompt import BBoxPromptEditor
from .widget import (
    AdvancedSettingsWidget,
    ErrorBox,
    GenerateButton,
    LiveToggleButton,
    StrengthWidget,
    StyleSelectWidget,
    WorkspaceSelectWidget,
    create_wide_tool_button,
)


class ProgressBar(QProgressBar):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._model = root.active_model
        self._model_bindings: list[QMetaObject.Connection] = []
        self._palette = self.palette()
        self.setMinimum(0)
        self.setMaximum(1000)
        self.setTextVisible(False)
        self.setFixedHeight(6)

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model != model:
            Binding.disconnect_all(self._model_bindings)
            self._model = model
            self._model_bindings = [
                self._model.progress_changed.connect(self._update_progress),
                self._model.progress_kind_changed.connect(self._update_progress_kind),
            ]

    def _update_progress_kind(self):
        palette = self._palette
        if self._model.progress_kind is ProgressKind.upload:
            palette = self.palette()
            palette.setColor(QPalette.ColorRole.Highlight, QColor(theme.progress_alt))
        self.setPalette(palette)

    def _update_progress(self):
        if self._model.progress >= 0:
            self.setValue(int(self._model.progress * 1000))
        else:
            if self.value() >= 100:
                self.reset()
            self.setValue(min(99, self.value() + 2))


class GenerationWidget(QWidget):
    def __init__(self):
        super().__init__()
        self._model: DocumentModel = root.active_model
        self._model_bindings: list[QMetaObject.Connection | Binding] = []
        self._bbox_editor: BBoxPromptEditor | None = None
        self._bbox_document_id: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 2, 0)
        self.setLayout(layout)

        self.workspace_select = WorkspaceSelectWidget(self)
        self.style_select = StyleSelectWidget(self)

        style_layout = QHBoxLayout()
        style_layout.addWidget(self.workspace_select)
        style_layout.addWidget(self.style_select)
        layout.addLayout(style_layout)

        self.context = ContextWidget(self)

        self.generate_button = GenerateButton(JobKind.diffusion, self)
        self.live_button = LiveToggleButton(self)
        self.live_button.clicked.connect(self.toggle_live)

        self.strength_slider = StrengthWidget()

        generate_layout = QHBoxLayout()
        generate_layout.addWidget(self.generate_button, 1)
        generate_layout.addWidget(self.live_button)

        actions_layout = QVBoxLayout()
        actions_layout.addLayout(generate_layout)
        actions_layout.addWidget(self.strength_slider.widget())

        ctx_layout = QHBoxLayout()
        ctx_layout.addWidget(self.context)
        ctx_layout.addLayout(actions_layout)
        layout.addLayout(ctx_layout)

        self.progress_bar = ProgressBar(self)
        layout.addWidget(self.progress_bar)

        self.error_box = ErrorBox(self)
        layout.addWidget(self.error_box)

        self.preview_reel = PreviewReel(self)
        layout.addWidget(self.preview_reel)
        self.live_controls = LiveControls(self)
        layout.addWidget(self.live_controls)
        self.live_controls.hide()

        self.mode_area = QFrame(self)
        mode_layout = QVBoxLayout(self.mode_area)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(0)
        mode_layout.addLayout(header)
        self.prompt_frame = QFrame(self.mode_area)
        self.prompt_frame.setObjectName("GenerationPromptFrame")
        prompt_layout = QVBoxLayout(self.prompt_frame)
        prompt_layout.setContentsMargins(0, 0, 0, 0)
        prompt_layout.setSpacing(0)
        self.region_prompt = RegionPromptWidget(self.prompt_frame)
        prompt_layout.addWidget(self.region_prompt)
        mode_layout.addWidget(self.prompt_frame)
        layout.addWidget(self.mode_area)

        self.mode_button = QToolButton(self.mode_area)
        self.mode_button.setAutoRaise(True)
        self.mode_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.mode_button.setIcon(theme.icon("generation-mode", dark=False))
        self.mode_button.setToolTip(_("Toggle between Generate and Edit"))
        self.mode_button.clicked.connect(self.toggle_edit_mode)
        self.mode_menu_button = QToolButton(self.mode_area)
        self.mode_menu_button.setAutoRaise(True)
        self.mode_menu_button.setArrowType(Qt.ArrowType.DownArrow)
        self.mode_menu_button.setToolTip(_("Generation mode"))
        self.mode_menu_button.clicked.connect(self.show_inpaint_menu)
        self.inpaint_menu = self._create_inpaint_menu()
        self.add_region_button = create_wide_tool_button(
            "region-add", _("Add Region"), self.mode_area
        )
        self.add_region_button.setAutoRaise(True)
        self.bbox_prompt_button = QToolButton(self.mode_area)
        self.bbox_prompt_button.setAutoRaise(True)
        self.bbox_prompt_button.setText("BBox")
        self.bbox_prompt_button.setToolTip(_("Open the MOSS JSON / bounding-box prompt editor"))
        self.bbox_prompt_button.setVisible(False)
        header.addWidget(self.mode_button)
        header.addWidget(self.mode_menu_button)
        header.addStretch()
        header.addWidget(self.add_region_button)
        header.addWidget(self.bbox_prompt_button)

        settings_area = QScrollArea(self)
        settings_area.setWidgetResizable(True)
        settings_area.setFrameShape(QFrame.Shape.NoFrame)
        settings_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        settings_content = QWidget(settings_area)
        settings_layout = QVBoxLayout(settings_content)
        settings_layout.setContentsMargins(0, 0, 0, 0)

        self.control_list = ControlListWidget(self._model, settings_content)
        settings_layout.addWidget(self.control_list)

        self.advanced_settings = AdvancedSettingsWidget(settings_content)
        settings_layout.addWidget(self.advanced_settings)
        settings_layout.addStretch()

        settings_area.setWidget(settings_content)
        layout.addWidget(settings_area, 1)

        self.update_generate_options()
        self.update_live()
        settings.changed.connect(self._on_settings_changed)

    def _on_settings_changed(self, name: str, value: object):
        if name == "preview_reel_enabled":
            self.update_live()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._model != model:
            if self._bbox_editor is not None:
                self._bbox_editor.close()
                self._bbox_editor.deleteLater()
                self._bbox_editor = None
                self._bbox_document_id = None
            Binding.disconnect_all(self._model_bindings)
            self._model = model
            self._model_bindings = [
                bind(model, "workspace", self.workspace_select, "value", Bind.one_way),
                bind(model, "active_style", self.style_select, "value"),
                bind(model, "strength", self.strength_slider, "value"),
                bind(model, "error", self.error_box, "error", Bind.one_way),
                model.inpaint.mode_changed.connect(self.update_generate_options),
                model.strength_changed.connect(self.update_generate_options),
                model.document.selection_bounds_changed.connect(self.update_generate_options),
                model.document.layers.active_changed.connect(self.update_generate_options),
                model.regions.active_changed.connect(self.update_generate_options),
                model.mask_source_changed.connect(self.update_generate_options),
                model.active_style_changed.connect(self.update_generate_options),
                model.edit_mode_changed.connect(self.update_generate_options),
                model.live.is_active_changed.connect(self.update_live),
                self.add_region_button.clicked.connect(self.add_region),
                self.bbox_prompt_button.clicked.connect(self.open_bbox_editor),
                self.region_prompt.activated.connect(model.generate),
                self.generate_button.clicked.connect(model.generate),
                self.generate_button.ctrl_clicked.connect(model.generate_replace),
            ]
            self.region_prompt.regions = model.regions
            self.control_list.model = model
            self.context.model = model
            self.generate_button.model = model
            self.advanced_settings.model = model
            self.progress_bar.model = model
            self.strength_slider.model = model
            self.preview_reel.model_ = model
            self.live_controls.model = model
            self.update_generate_options()
            self.update_live()

    def toggle_live(self):
        self.model.live.is_active = not self.model.live.is_active

    def update_live(self):
        active = self.model.live.is_active
        self.live_button.setChecked(active)
        self.live_button.setIcon(theme.icon("pause" if active else "play"))
        self.generate_button.setEnabled(not active)
        self.preview_reel.setVisible(settings.preview_reel_enabled and not active)
        self.live_controls.setVisible(active)
        self.advanced_settings.setVisible(not active)

    _inpaint_text: ClassVar[dict[InpaintMode, str]] = {
        InpaintMode.automatic: _("Default (Auto-detect)"),
        InpaintMode.fill: _("Fill"),
        InpaintMode.expand: _("Expand"),
        InpaintMode.add_object: _("Add Content"),
        InpaintMode.remove_object: _("Remove Content"),
        InpaintMode.replace_background: _("Replace Background"),
    }

    def _mk_action(self, mode: InpaintMode, text: str, icon: str, is_edit: bool | None = False):
        action = QAction(text, self)
        action.setIcon(theme.icon(icon))
        action.setIconVisibleInMenu(True)
        action.triggered.connect(lambda: self.change_inpaint_mode(mode, is_edit))
        return action

    def _create_inpaint_menu(self):
        menu = QMenu(self)

        def add(mode: InpaintMode, text: str, icon: str, is_edit: bool | None = False):
            text = text or self._inpaint_text[mode]
            menu.addAction(self._mk_action(mode, text, icon, is_edit))

        add(InpaintMode.automatic, _("Generate"), "inpaint-automatic")
        add(InpaintMode.fill, "", "inpaint-fill")
        add(InpaintMode.expand, "", "inpaint-expand")
        add(InpaintMode.add_object, "", "inpaint-add_object")
        add(InpaintMode.remove_object, "", "inpaint-remove_object")
        add(InpaintMode.replace_background, "", "inpaint-replace_background")
        add(InpaintMode.add_object, _("Edit"), "edit", is_edit=True)
        return menu

    def show_inpaint_menu(self):
        pos = QPoint(0, self.mode_button.height())
        self.inpaint_menu.exec(self.mode_button.mapToGlobal(pos))

    def toggle_edit_mode(self):
        if self.model.can_toggle_edit:
            self.model.edit_mode = not self.model.edit_mode

    def change_inpaint_mode(self, mode: InpaintMode, is_edit: bool | None):
        self.model.inpaint.mode = mode
        if is_edit is not None:
            self.model.edit_mode = is_edit

    def add_region(self):
        self.model.regions.create_region_group()

    def open_bbox_editor(self):
        if not self.model.has_document or self.model.arch is not Arch.moss:
            return
        document = self.model.document
        document_id = getattr(document, "id", id(document))
        extent = document.extent
        editor_size_changed = self._bbox_editor is not None and (
            self._bbox_editor.width_px != extent.width
            or self._bbox_editor.height_px != extent.height
        )
        if (
            self._bbox_editor is not None
            and (self._bbox_document_id != document_id or editor_size_changed)
        ):
            self._bbox_editor.close()
            self._bbox_editor.deleteLater()
            self._bbox_editor = None
            self._bbox_document_id = None

        if self._bbox_editor is None:
            state = empty_state(extent.width, extent.height)
            annotation = document.find_annotation("moss_bbox_prompt")
            if annotation:
                try:
                    import json
                    state = json.loads(bytes(annotation.data()).decode("utf-8"))
                except (TypeError, ValueError, UnicodeDecodeError):
                    pass
            else:
                state = parse_prompt(
                    self.model.regions.positive, extent.width, extent.height
                ) or state
            try:
                background = document.get_image().to_pixmap().toImage()
            except Exception:
                background = None
            self._bbox_editor = BBoxPromptEditor(
                self, state, extent.width, extent.height, user_data_dir, background
            )
            self._bbox_document_id = document_id
            self._bbox_editor.state_changed.connect(
                lambda state, target=document: self._save_bbox_state(target, state)
            )
            self._bbox_editor.send_to_prompt.connect(
                lambda prompt, target=document: self._send_bbox_to_prompt(target, prompt)
            )
            self._bbox_editor.refresh_document_image.connect(
                lambda target=document: self._refresh_bbox_background(target)
            )

        self._bbox_editor.show()
        self._bbox_editor.raise_()
        self._bbox_editor.activateWindow()

    def _refresh_bbox_background(self, document):
        if (
            not self.model.has_document
            or self.model.arch is not Arch.moss
            or self.model.document != document
            or self._bbox_editor is None
        ):
            return
        try:
            image = document.get_image().to_pixmap().toImage()
            self._bbox_editor.set_document_background(image)
        except Exception as e:
            log.warning(f"Failed to refresh MOSS BBox background: {e}")

    def _save_bbox_state(self, document, state: dict):
        import json
        payload = json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8")
        document.annotate("moss_bbox_prompt", QByteArray(payload))

    def _send_bbox_to_prompt(self, source_document, prompt: str):
        if (
            not self.model.has_document
            or self.model.arch is not Arch.moss
            or self.model.document != source_document
        ):
            QMessageBox.warning(
                self,
                _("MOSS BBox prompt"),
                _("Switch back to the document associated with this BBox editor before sending."),
            )
            return
        extent = source_document.extent
        if self._bbox_editor is not None and (
            self._bbox_editor.width_px != extent.width
            or self._bbox_editor.height_px != extent.height
        ):
            QMessageBox.warning(
                self,
                _("MOSS BBox prompt"),
                _("The document size changed. Reopen the BBox editor to rescale its boxes."),
            )
            return
        # A BBox scene is a whole-image MOSS prompt. Always target the root/global
        # prompt rather than whichever Krita layer region happens to be selected.
        self.model.regions.active = None
        self.model.regions.positive = prompt

    def update_generate_options(self):
        is_moss = self.model.has_document and self.model.arch is Arch.moss
        self.bbox_prompt_button.setVisible(is_moss)
        if not is_moss and self._bbox_editor is not None:
            self._bbox_editor.close()
            self._bbox_editor.deleteLater()
            self._bbox_editor = None
            self._bbox_document_id = None
        if not self.model.has_document:
            return

        regions = self.model.regions
        self.region_prompt.regions = regions

        has_regions = len(regions) > 0
        has_active_region = regions.is_linked(self.model.layers.active)
        is_region_only = (
            has_regions and has_active_region and self.model.mask_source is MaskSource.region
        )
        is_edit = self.model.is_editing

        has_selection = (
            self.model.mask_source is MaskSource.selection
            and self.model.document.selection_bounds is not None
        )
        if not has_selection and not is_region_only:
            if is_edit:
                icon = "edit"
                text = _("Edit")
            elif is_one(self.model.strength):
                icon = "workspace-generation"
                text = _("Generate")
            else:
                icon = "refine"
                text = _("Refine")
        else:
            mode = self.model.resolve_inpaint_mode()
            text = _("Generate")
            if is_edit:
                text = _("Edit")
            elif self.model.strength < 1:
                text = _("Refine")
            if is_region_only:
                text += " " + _("Region")
            if is_one(self.model.strength) and not is_edit:
                if is_region_only:
                    icon = "generate-region"
                else:
                    icon = f"inpaint-{mode.name}"
                    text = self._inpaint_text[mode]
            elif not is_edit:
                if is_region_only:
                    icon = "refine-region"
                else:
                    icon = "refine"
            else:
                icon = "edit"

        self.generate_button.operation = text
        self.generate_button.setIcon(theme.icon(icon))

        can_use_inpaint_mode = has_selection and is_one(self.model.strength)
        actions = self.inpaint_menu.actions()
        for action in actions[1:-1]:
            action.setEnabled(can_use_inpaint_mode)
        actions[-1].setEnabled(self.model.can_edit)

        mode_text = _("Generate")
        mode_icon = "workspace-generation"
        color = theme.mode_generate
        if self.model.edit_mode or self.model.arch.is_edit:
            mode_text = _("Edit")
            mode_icon = "edit"
            color = theme.mode_edit
        elif has_selection and is_one(self.model.strength):
            mode = self.model.resolve_inpaint_mode()
            mode_text = self._inpaint_text[mode]
            mode_icon = f"inpaint-{mode.name}"
            color = theme.mode_inpaint
        self.prompt_frame.setStyleSheet(
            f"QFrame#GenerationPromptFrame {{ border: 1px solid {color}; }}"
        )
        self.region_prompt.set_focus_color(QColor(color).lighter(115).name())
        self.mode_button.setText(mode_text)
        self.mode_button.setIcon(theme.icon(mode_icon, dark=False))
        self.mode_button.setEnabled(self.model.can_toggle_edit)
        for button, corners, padding in (
            (self.mode_button, "border-top-left-radius: 3px;", "2px 5px"),
            (self.mode_menu_button, "border-top-right-radius: 3px;", "2px"),
        ):
            button.setStyleSheet(
                f"QToolButton {{ background: {color}; color: #202020; border: none;"
                f"padding: {padding}; {corners} }}"
                "QToolButton:hover { background: " + QColor(color).lighter(115).name() + "; }"
            )
        size = self.mode_button.sizeHint()
        for action in actions:
            self.mode_button.setText(action.text())
            self.mode_button.setIcon(action.icon())
            size = size.expandedTo(self.mode_button.sizeHint())
        size.setHeight(max(size.height(), self.mode_menu_button.sizeHint().height()))
        self.mode_button.setText(mode_text)
        self.mode_button.setIcon(theme.icon(mode_icon, dark=False))
        self.mode_button.setFixedSize(size)
        self.mode_menu_button.setFixedHeight(size.height())
