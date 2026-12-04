"""PyQt6 MOSS BBox prompt editor.

The editor ports the PxC PhotoCraft BBox workflow to Krita AI Diffusion.
Its model and JSON format live in ai_diffusion.bbox_prompt; this module owns
only Qt widgets, painting, and document-facing interactions.
"""
from __future__ import annotations

# fmt: off
import copy
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QImageReader,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..bbox_prompt import (
    GRID_SPACINGS,
    LABELS,
    MIN_BOX,
    apply_box_template,
    bbox_from_canvas_edges,
    bbox_group_bounds,
    bbox_indices_at_point,
    bbox_indices_intersecting_rect,
    bbox_offset,
    bbox_to_canvas_edges,
    build_prompt,
    load_box_templates,
    load_presets,
    load_ui_preferences,
    make_box_template,
    next_bbox_under_pointer,
    normalise_state,
    save_box_templates,
    save_presets,
    save_ui_preferences,
    snap_bbox_to_grid,
    snap_value,
    toggle_selection_index,
    type_outline_color,
    uniform_scale_bbox_group,
)


class CommitTextEdit(QPlainTextEdit):
    focus_lost = pyqtSignal()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.focus_lost.emit()


class BBoxCanvas(QWidget):
    selection_changed = pyqtSignal(object)
    document_changed = pyqtSignal()

    def __init__(self, editor: BBoxPromptEditor, parent: QWidget | None = None):
        super().__init__(parent)
        self.editor = editor
        self.setMinimumSize(320, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAutoFillBackground(False)
        self.background = QImage()
        self.show_background = True
        self.show_grid = False
        self.snap_grid = False
        self.grid_spacing = 32
        self.show_prompts = False
        self.selection: set[int] = set()
        self.primary = -1
        self._image_rect = QRectF()
        self._scale = 1.0
        self._drag: dict | None = None
        self._marquee: tuple[float, float, float, float] | None = None

    @property
    def state(self):
        return self.editor.state

    @property
    def width_px(self):
        return self.editor.width_px

    @property
    def height_px(self):
        return self.editor.height_px

    def set_background(self, image: QImage):
        self.background = image.copy() if not image.isNull() else QImage()
        self.update()

    def set_selection(self, indices, primary=None, notify=True):
        self.selection = {int(i) for i in indices if 0 <= int(i) < len(self.state["items"])}
        if primary in self.selection:
            self.primary = int(primary)
        elif self.selection:
            self.primary = max(self.selection)
        else:
            self.primary = -1
        self.update()
        if notify:
            self.selection_changed.emit((set(self.selection), self.primary))

    def _layout_image(self):
        margin = 14.0
        available_w = max(1.0, self.width() - 2 * margin)
        available_h = max(1.0, self.height() - 2 * margin)
        self._scale = min(available_w / self.width_px, available_h / self.height_px)
        w, h = self.width_px * self._scale, self.height_px * self._scale
        self._image_rect = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def image_to_widget(self, x, y):
        return QPointF(self._image_rect.left() + float(x) * self._scale,
                       self._image_rect.top() + float(y) * self._scale)

    def widget_to_image(self, point: QPointF):
        if not self._image_rect.contains(point):
            return None
        return ((point.x() - self._image_rect.left()) / self._scale,
                (point.y() - self._image_rect.top()) / self._scale)

    def _rect_for_bbox(self, bbox):
        left, top, right, bottom = bbox_to_canvas_edges(bbox, self.width_px, self.height_px)
        p1, p2 = self.image_to_widget(left, top), self.image_to_widget(right, bottom)
        return QRectF(p1, p2).normalized()

    @staticmethod
    def _handle_points(rect: QRectF):
        cx, cy = rect.center().x(), rect.center().y()
        return {
            "nw": QPointF(rect.left(), rect.top()), "n": QPointF(cx, rect.top()),
            "ne": QPointF(rect.right(), rect.top()), "e": QPointF(rect.right(), cy),
            "se": QPointF(rect.right(), rect.bottom()), "s": QPointF(cx, rect.bottom()),
            "sw": QPointF(rect.left(), rect.bottom()), "w": QPointF(rect.left(), cy),
        }

    def _active_indices(self):
        return sorted(
            i for i in self.selection
            if 0 <= i < len(self.state["items"])
            and not self.state["items"][i].get("locked", False)
        )

    def _active_bounds(self):
        indices = self._active_indices()
        if len(indices) >= 2:
            bounds = bbox_group_bounds(
                [self.state["items"][i]["bbox"] for i in indices],
                self.width_px, self.height_px,
            )
            if bounds:
                l, t, r, b = bounds
                return QRectF(self.image_to_widget(l, t), self.image_to_widget(r, b)).normalized()
        if len(indices) == 1:
            return self._rect_for_bbox(self.state["items"][indices[0]]["bbox"])
        return None

    def _handle_at(self, point: QPointF):
        bounds = self._active_bounds()
        if bounds is None:
            return None
        radius_sq = 13.0 * 13.0
        for handle, position in self._handle_points(bounds).items():
            dx, dy = position.x() - point.x(), position.y() - point.y()
            if dx * dx + dy * dy <= radius_sq:
                return handle
        return None

    def _hit_boxes(self, x, y):
        return bbox_indices_at_point(self.state["items"], x, y, self.width_px, self.height_px)

    def _clamped_widget_to_image(self, point: QPointF):
        return (
            max(0.0, min(float(self.width_px),
                         (point.x() - self._image_rect.left()) / self._scale)),
            max(0.0, min(float(self.height_px),
                         (point.y() - self._image_rect.top()) / self._scale)),
        )

    def paintEvent(self, _event):
        self._layout_image()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#202020"))
        painter.setPen(QPen(QColor("#5a5a5a"), 1))
        painter.setBrush(QColor("#292929"))
        painter.drawRect(self._image_rect)

        if self.show_background and not self.background.isNull():
            painter.drawImage(self._image_rect, self.background)

        if self.show_grid:
            painter.save()
            painter.setClipRect(self._image_rect)
            pen = QPen(QColor(220, 220, 220, 48), 1, Qt.PenStyle.DotLine)
            painter.setPen(pen)
            step = max(1, int(self.grid_spacing))
            x = 0
            while x <= self.width_px:
                p1, p2 = self.image_to_widget(x, 0), self.image_to_widget(x, self.height_px)
                painter.drawLine(p1, p2)
                x += step
            y = 0
            while y <= self.height_px:
                p1, p2 = self.image_to_widget(0, y), self.image_to_widget(self.width_px, y)
                painter.drawLine(p1, p2)
                y += step
            painter.restore()

        for index, item in enumerate(self.state["items"]):
            if not item.get("visible", True):
                continue
            rect = self._rect_for_bbox(item["bbox"])
            palette_colors = [
                QColor(value) for value in item.get("palette", [])
                if QColor(value).isValid()
            ]
            # The first MOSS palette colour controls the BBox itself. Without a
            # palette, retain the editor's existing type-specific outline colour.
            color = (
                palette_colors[0]
                if palette_colors
                else QColor(type_outline_color(item.get("label", "object")))
            )
            selected = index in self.selection
            pen = QPen(color, 2.4 if selected else 1.5)
            if item.get("locked", False):
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 36))
            painter.drawRect(rect)

            # Show the ordered palette as an inset band along the top edge.
            # Segment one is the primary colour; later segments are secondary
            # palette hints. The band is only an editor visualisation.
            band_width = max(0.0, rect.width() - 2.0)
            band_height = min(rect.height(), 7.0)
            if palette_colors and band_width > 0 and band_height > 0:
                band_left = rect.left() + 1.0
                band_top = rect.top() + 1.0
                segment_width = band_width / len(palette_colors)
                for palette_index, palette_color in enumerate(palette_colors):
                    segment_left = band_left + palette_index * segment_width
                    segment_right = (
                        band_left + band_width
                        if palette_index == len(palette_colors) - 1
                        else band_left + (palette_index + 1) * segment_width
                    )
                    painter.fillRect(
                        QRectF(segment_left, band_top,
                               segment_right - segment_left, band_height),
                        palette_color,
                    )

            caption = item.get("caption", "")
            title = f"{index + 1}. {item.get('label', 'object')}"
            if caption:
                title += f": {caption}"
            painter.setFont(QFont("Sans Serif", 8))
            painter.setPen(QColor("#ffffff"))
            painter.fillRect(QRectF(rect.left(), max(self._image_rect.top(), rect.top() - 19),
                                    min(260.0, max(100.0, rect.width())), 18),
                             QColor(0, 0, 0, 175))
            painter.drawText(QRectF(rect.left() + 4, max(self._image_rect.top(), rect.top() - 19),
                                    min(252.0, max(92.0, rect.width())), 18),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                             title[:70])
            if selected and len(self.selection) == 1 and not item.get("locked", False):
                painter.setPen(QPen(QColor("#ffffff"), 1))
                painter.setBrush(QColor("#202020"))
                for position in self._handle_points(rect).values():
                    painter.drawRect(QRectF(position.x() - 4, position.y() - 4, 8, 8))

            if self.show_prompts and caption and rect.width() > 36 and rect.height() > 24:
                painter.save()
                painter.setClipRect(rect.adjusted(3, 3, -3, -3))
                painter.setPen(QColor("#ffffff"))
                painter.setFont(QFont("Sans Serif", 8))
                painter.drawText(rect.adjusted(4, 4, -4, -4),
                                 Qt.TextFlag.TextWordWrap, caption)
                painter.restore()

        if len(self.selection) > 1:
            group_bounds = self._active_bounds()
            if group_bounds is not None:
                painter.setPen(QPen(QColor("#ffffff"), 1, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(group_bounds)
                painter.setPen(QPen(QColor("#ffffff"), 1))
                painter.setBrush(QColor("#202020"))
                for position in self._handle_points(group_bounds).values():
                    painter.drawRect(QRectF(position.x() - 4, position.y() - 4, 8, 8))

        if self._marquee:
            x1, y1, x2, y2 = self._marquee
            p1, p2 = self.image_to_widget(x1, y1), self.image_to_widget(x2, y2)
            painter.setPen(QPen(QColor("#e4e4e4"), 1, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(100, 160, 210, 30))
            painter.drawRect(QRectF(p1, p2).normalized())
        painter.end()

    def _snapshot(self):
        return copy.deepcopy(self.state)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.editor.show_canvas_context_menu(
                event.globalPosition().toPoint(), event.position()
            )
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return

        self._layout_image()
        self.setFocus()
        position = event.position()
        modifiers = event.modifiers()
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        control = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        point = self.widget_to_image(position)
        before = self._snapshot()

        # Ctrl+drag always draws a new box, even over an existing box or a handle.
        if control:
            if point is None:
                return
            x, y = point
            if self.snap_grid:
                x, y = snap_value(x, self.grid_spacing), snap_value(y, self.grid_spacing)
            self.set_selection(set(), -1)
            self._drag = {"kind": "draw", "start": (x, y), "before": before}
            self._marquee = (x, y, x, y)
            return

        # Shift has priority over resize handles. A short click toggles the topmost
        # hit box; a drag adds every intersected box to the existing selection.
        if shift:
            if point is None:
                return
            x, y = point
            hits = self._hit_boxes(x, y)
            self._drag = {
                "kind": "shift_pending",
                "start": (x, y),
                "press_xy": (position.x(), position.y()),
                "hit_indices": hits,
                "base_selection": set(self.selection),
                "before": before,
            }
            self._marquee = (x, y, x, y)
            return

        # Handle testing precedes the image rectangle test so handles on the
        # document edge remain usable from their outside half.
        handle = self._handle_at(position)
        if handle:
            indices = self._active_indices()
            bounds = self._active_bounds()
            if bounds is not None and indices:
                handle_anchor = self._handle_points(bounds)[handle]
                start_image = self._clamped_widget_to_image(position)
                originals = {i: list(self.state["items"][i]["bbox"]) for i in indices}
                self._drag = {
                    "kind": "group_resize" if len(indices) > 1 else "resize",
                    "handle": handle,
                    "start": start_image,
                    "handle_anchor": self._clamped_widget_to_image(handle_anchor),
                    "originals": originals,
                    "before": before,
                }
            return

        if point is None:
            return
        x, y = point
        hits = self._hit_boxes(x, y)
        if hits:
            target = self.primary if self.primary in hits else hits[0]
            self._drag = {
                "kind": "pending_box",
                "index": target,
                "indices": hits,
                "selected_at_press": self.primary,
                "selection_at_press": set(self.selection),
                "start": (x, y),
                "press_xy": (position.x(), position.y()),
                "before": before,
            }
            return

        if self.snap_grid:
            x = round(x / self.grid_spacing) * self.grid_spacing
            y = round(y / self.grid_spacing) * self.grid_spacing
        self.set_selection(set(), -1)
        self._drag = {"kind": "draw", "start": (x, y), "before": before}
        self._marquee = (x, y, x, y)

    def mouseMoveEvent(self, event):
        position = event.position()
        if not self._drag:
            if not self._image_rect.isNull() and self._handle_at(position):
                handle = self._handle_at(position)
                cursor = {
                    "nw": Qt.CursorShape.SizeFDiagCursor,
                    "se": Qt.CursorShape.SizeFDiagCursor,
                    "ne": Qt.CursorShape.SizeBDiagCursor,
                    "sw": Qt.CursorShape.SizeBDiagCursor,
                    "n": Qt.CursorShape.SizeVerCursor,
                    "s": Qt.CursorShape.SizeVerCursor,
                    "e": Qt.CursorShape.SizeHorCursor,
                    "w": Qt.CursorShape.SizeHorCursor,
                }.get(handle, Qt.CursorShape.ArrowCursor)
                self.setCursor(cursor)
            else:
                point = self.widget_to_image(position)
                if point is None:
                    self.setCursor(Qt.CursorShape.ArrowCursor)
                else:
                    hits = self._hit_boxes(*point)
                    if hits and self.state["items"][hits[0]].get("locked", False):
                        self.setCursor(Qt.CursorShape.ArrowCursor)
                    elif hits:
                        self.setCursor(Qt.CursorShape.SizeAllCursor)
                    else:
                        self.setCursor(Qt.CursorShape.CrossCursor)
            return

        point = self.widget_to_image(position)
        if point is None:
            point = self._clamped_widget_to_image(position)
        x, y = point
        drag = self._drag
        kind = drag["kind"]

        if kind == "shift_pending":
            dx = position.x() - drag["press_xy"][0]
            dy = position.y() - drag["press_xy"][1]
            if dx * dx + dy * dy < 9:
                return
            drag["kind"] = "marquee"
            kind = "marquee"

        if kind == "pending_box":
            dx = position.x() - drag["press_xy"][0]
            dy = position.y() - drag["press_xy"][1]
            if dx * dx + dy * dy < 9:
                return
            index = drag["index"]
            if self.state["items"][index].get("locked", False):
                drag["kind"] = "locked_pending"
                return
            keep_group = index in drag["selection_at_press"]
            if not keep_group:
                self.set_selection({index}, index)
            moving = {
                i for i in self.selection
                if not self.state["items"][i].get("locked", False)
            }
            if not moving:
                drag["kind"] = "locked_pending"
                return
            drag["kind"] = "move"
            drag["moving_indices"] = sorted(moving)
            drag["originals"] = {
                i: list(self.state["items"][i]["bbox"]) for i in moving
            }
            drag["anchor"] = index
            kind = "move"

        if kind in ("marquee", "shift_pending"):
            drag["kind"] = "marquee"
            self._marquee = (*drag["start"], x, y)
        elif kind == "draw":
            if self.snap_grid:
                x = round(x / self.grid_spacing) * self.grid_spacing
                y = round(y / self.grid_spacing) * self.grid_spacing
            self._marquee = (*drag["start"], x, y)
        elif kind == "move":
            dx = x - drag["start"][0]
            dy = y - drag["start"][1]
            if self.snap_grid:
                anchor_bbox = drag["originals"][drag["anchor"]]
                snapped_anchor = snap_bbox_to_grid(
                    bbox_offset(anchor_bbox, dx, dy, self.width_px, self.height_px),
                    self.grid_spacing, self.width_px, self.height_px,
                )
                original_edges = bbox_to_canvas_edges(
                    anchor_bbox, self.width_px, self.height_px
                )
                snapped_edges = bbox_to_canvas_edges(
                    snapped_anchor, self.width_px, self.height_px
                )
                dx = snapped_edges[0] - original_edges[0]
                dy = snapped_edges[1] - original_edges[1]
            for index, original in drag["originals"].items():
                self.state["items"][index]["bbox"] = bbox_offset(
                    original, dx, dy, self.width_px, self.height_px
                )
        elif kind in ("resize", "group_resize"):
            start_x, start_y = drag["start"]
            handle_x, handle_y = drag["handle_anchor"]
            corrected_pointer = (
                handle_x + x - start_x,
                handle_y + y - start_y,
            )
            if kind == "resize":
                index = next(iter(drag["originals"]))
                self.state["items"][index]["bbox"] = self.editor.resize_bbox(
                    drag["originals"][index], drag["handle"],
                    corrected_pointer[0], corrected_pointer[1],
                    drag["handle_anchor"],
                )
            else:
                scaled = uniform_scale_bbox_group(
                    drag["originals"], drag["handle"], corrected_pointer,
                    self.width_px, self.height_px,
                )
                for index, bbox in scaled.items():
                    self.state["items"][index]["bbox"] = bbox

        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self._drag:
            return
        drag = self._drag
        self._drag = None
        point = self.widget_to_image(event.position())
        if point is None:
            point = self._clamped_widget_to_image(event.position())
        x, y = point
        kind = drag["kind"]

        if kind == "draw":
            x1, y1 = drag["start"]
            if self.snap_grid:
                x = round(x / self.grid_spacing) * self.grid_spacing
                y = round(y / self.grid_spacing) * self.grid_spacing
            left, right = sorted((x1, x))
            top, bottom = sorted((y1, y))
            if right - left >= MIN_BOX and bottom - top >= MIN_BOX:
                item = {
                    "label": "object",
                    "caption": "",
                    "tags": [],
                    "bbox": bbox_from_canvas_edges(
                        left, top, right, bottom, self.width_px, self.height_px
                    ),
                    "locked": False,
                    "visible": True,
                    "include_in_prompt": True,
                }
                self.state["items"].append(item)
                index = len(self.state["items"]) - 1
                self.set_selection({index}, index)
        elif kind == "shift_pending":
            if drag["hit_indices"]:
                index = drag["hit_indices"][0]
                selection = toggle_selection_index(drag["base_selection"], index)
                primary = (
                    index if index in selection else (max(selection) if selection else -1)
                )
                self.set_selection(selection, primary)
        elif kind == "marquee":
            x1, y1 = drag["start"]
            rect = (min(x1, x), min(y1, y), max(x1, x), max(y1, y))
            hits = bbox_indices_intersecting_rect(
                self.state["items"], rect, self.width_px, self.height_px
            )
            selection = set(drag["base_selection"]) | hits
            primary = max(hits) if hits else self.primary
            self.set_selection(selection, primary)
        elif kind == "pending_box":
            next_index = next_bbox_under_pointer(
                drag["indices"], drag["selected_at_press"]
            )
            self.set_selection(
                {next_index} if next_index >= 0 else set(), next_index
            )
        elif kind == "locked_pending":
            index = drag["index"]
            self.set_selection({index}, index)

        self._marquee = None
        self.update()
        if drag["before"] != self.state:
            self.editor.commit_canvas_change(drag["before"])
        else:
            self.editor.refresh_selection_fields()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.editor.delete_selected()
            event.accept()
            return
        super().keyPressEvent(event)


class BBoxPromptEditor(QDialog):
    send_to_prompt = pyqtSignal(str)
    state_changed = pyqtSignal(dict)
    refresh_document_image = pyqtSignal()

    def __init__(
        self,
        parent: QWidget,
        state: dict,
        width: int,
        height: int,
        config_dir: str | Path,
        background_image: QImage | None = None,
    ):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("MOSS - JSON / Bounding boxes")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.resize(1180, 790)
        self.setMinimumSize(900, 620)

        self.width_px, self.height_px = max(1, int(width)), max(1, int(height))
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state = normalise_state(state, self.width_px, self.height_px)
        self.presets = load_presets(self.config_dir)
        self.box_templates = load_box_templates(self.config_dir)
        self.preferences = load_ui_preferences(self.config_dir)
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._clipboard: dict | None = None
        self._syncing = False
        self._field_before: dict | None = None
        self._field_timer = QTimer(self)
        self._field_timer.setSingleShot(True)
        self._field_timer.setInterval(450)
        self._field_timer.timeout.connect(self._finish_field_change)
        self._image_path = self.state.get("background_path", "")
        self._document_background = (
            background_image.copy()
            if background_image is not None and not background_image.isNull()
            else QImage()
        )
        self._build_ui()

        if self._image_path:
            reader = QImageReader(self._image_path)
            reader.setAutoTransform(True)
            imported_background = reader.read()
            if not imported_background.isNull():
                self.canvas.set_background(imported_background)
            elif not self._document_background.isNull():
                self.canvas.set_background(self._document_background)
        elif not self._document_background.isNull():
            self.canvas.set_background(self._document_background)
        self._apply_preferences()
        self.refresh_all()

        self._shortcuts = []
        for key, callback in (
            ("Ctrl+D", self.duplicate_selected),
            ("Ctrl+Z", self.undo),
            ("Ctrl+Y", self.redo),
            ("Ctrl+C", self.copy_selected),
            ("Ctrl+V", self.paste_box),
            ("Ctrl+A", self.select_all),
        ):
            shortcut_parent = self if key == "Ctrl+D" else self.canvas
            shortcut = QShortcut(QKeySequence(key), shortcut_parent)
            if key == "Ctrl+D":
                shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

    def _build_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        toolbar = QHBoxLayout()
        for label, callback in (
            ("Add box", self.add_box), ("Duplicate", self.duplicate_selected),
            ("Delete", self.delete_selected), ("Undo", self.undo), ("Redo", self.redo),
            ("Copy", self.copy_selected), ("Paste", self.paste_box), ("Clear all", self.clear_all),
        ):
            button = QPushButton(label, self)
            button.clicked.connect(callback)
            toolbar.addWidget(button)
        toolbar.addStretch()
        self.show_bg = QCheckBox("Show background", self)
        self.show_bg.setChecked(True)
        toolbar.addWidget(self.show_bg)
        self.import_bg_button = QPushButton("Import background…", self)
        self.refresh_bg_button = QPushButton("Use current Krita canvas", self)
        toolbar.addWidget(self.import_bg_button)
        toolbar.addWidget(self.refresh_bg_button)
        self.document_label = QLabel(f"Document: {self.width_px} × {self.height_px} px", self)
        toolbar.addWidget(self.document_label)
        root_layout.addLayout(toolbar)

        grid_row = QHBoxLayout()
        self.show_grid = QCheckBox("Show grid", self)
        self.snap_grid = QCheckBox("Snap to grid", self)
        self.grid_spacing = QComboBox(self)
        self.grid_spacing.addItems([str(n) for n in GRID_SPACINGS])
        grid_row.addWidget(self.show_grid)
        grid_row.addWidget(self.snap_grid)
        grid_row.addWidget(QLabel("Grid spacing", self))
        grid_row.addWidget(self.grid_spacing)
        grid_row.addStretch()
        root_layout.addLayout(grid_row)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.canvas = BBoxCanvas(self, self.splitter)
        self.splitter.addWidget(self.canvas)

        right = QWidget(self.splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        self.summary = CommitTextEdit(right)
        self.summary.setPlaceholderText("Describe the overall scene / composition")
        self.summary.setMaximumHeight(92)
        right_layout.addWidget(QLabel("Summary prompt", right))
        right_layout.addWidget(self.summary)

        self.detail_splitter = QSplitter(Qt.Orientation.Vertical, right)
        self.listing = QTreeWidget(self.detail_splitter)
        self.listing.setColumnCount(2)
        self.listing.setHeaderLabels(["State", "Bounding box"])
        self.listing.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.listing.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.listing.setMinimumHeight(125)
        self.detail_splitter.addWidget(self.listing)

        details = QWidget(self.detail_splitter)
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        self.fields = QWidget(details)
        form = QFormLayout(self.fields)
        form.setContentsMargins(0, 0, 0, 0)
        self.type_select = QComboBox(self.fields)
        self.type_select.addItems([x.title() for x in LABELS])
        self.caption = CommitTextEdit(self.fields)
        self.caption.setPlaceholderText("Prompt / visual description")
        self.caption.setMaximumHeight(105)
        self.tags = QLineEdit(self.fields)
        self.tags.setPlaceholderText("comma, separated, tags")

        palette_container = QWidget(self.fields)
        palette_layout = QVBoxLayout(palette_container)
        palette_layout.setContentsMargins(0, 0, 0, 0)
        palette_layout.setSpacing(3)
        self.palette_list = QListWidget(palette_container)
        self.palette_list.setFlow(QListView.Flow.LeftToRight)
        self.palette_list.setWrapping(True)
        self.palette_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.palette_list.setMovement(QListView.Movement.Static)
        self.palette_list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.palette_list.setIconSize(QSize(20, 20))
        self.palette_list.setSpacing(4)
        self.palette_list.setFixedHeight(52)
        self.palette_list.setToolTip(
            "The first colour controls the BBox. All colours appear in its top band."
        )
        palette_layout.addWidget(self.palette_list)
        palette_buttons = QHBoxLayout()
        self.palette_add = QPushButton("Add colour…", palette_container)
        self.palette_edit = QPushButton("Edit", palette_container)
        self.palette_remove = QPushButton("Remove", palette_container)
        self.palette_primary = QPushButton("Make primary", palette_container)
        palette_buttons.addWidget(self.palette_add)
        palette_buttons.addWidget(self.palette_edit)
        palette_buttons.addWidget(self.palette_remove)
        palette_buttons.addWidget(self.palette_primary)
        palette_layout.addLayout(palette_buttons)

        self.text_render_label = QLabel("Text to render", self.fields)
        self.text_render = CommitTextEdit(self.fields)
        self.text_render.setPlaceholderText("Exact text to render")
        self.text_render.setMaximumHeight(80)
        form.addRow("Type", self.type_select)
        form.addRow("Prompt", self.caption)
        form.addRow("Tags", self.tags)
        form.addRow("Palette colours", palette_container)
        form.addRow(self.text_render_label, self.text_render)
        details_layout.addWidget(self.fields)

        flags = QHBoxLayout()
        self.visible = QCheckBox("Visible on canvas", details)
        self.included = QCheckBox("Include in prompt", details)
        self.locked = QCheckBox("Locked", details)
        flags.addWidget(self.visible)
        flags.addWidget(self.included)
        flags.addWidget(self.locked)
        details_layout.addLayout(flags)

        template_row = QHBoxLayout()
        self.template_select = QComboBox(details)
        self.template_select.addItem("")
        self.template_select.addItems(sorted(self.box_templates))
        self.template_save = QPushButton("Save template…", details)
        self.template_apply = QPushButton("Apply", details)
        self.template_new = QPushButton("New box", details)
        self.template_rename = QPushButton("Rename", details)
        self.template_delete = QPushButton("Delete", details)
        template_row.addWidget(self.template_select, 1)
        template_row.addWidget(self.template_save)
        template_row.addWidget(self.template_apply)
        template_row.addWidget(self.template_new)
        template_row.addWidget(self.template_rename)
        template_row.addWidget(self.template_delete)
        details_layout.addLayout(template_row)

        preset_row = QHBoxLayout()
        self.preset_select = QComboBox(details)
        self.preset_select.addItem("")
        self.preset_select.addItems(sorted(self.presets))
        self.preset_save = QPushButton("Save preset…", details)
        self.preset_load = QPushButton("Load", details)
        self.preset_delete = QPushButton("Delete", details)
        preset_row.addWidget(self.preset_select, 1)
        preset_row.addWidget(self.preset_save)
        preset_row.addWidget(self.preset_load)
        preset_row.addWidget(self.preset_delete)
        details_layout.addLayout(preset_row)

        self.detail_splitter.addWidget(details)
        self.detail_splitter.setSizes([270, 360])
        right_layout.addWidget(self.detail_splitter, 1)
        self.splitter.addWidget(right)
        self.splitter.setSizes([760, 390])
        root_layout.addWidget(self.splitter, 1)

        footer = QHBoxLayout()
        self.show_prompts = QCheckBox("Show prompts inside boxes", self)
        footer.addWidget(self.show_prompts)
        footer.addStretch()
        self.send_button = QPushButton("Send to prompt", self)
        self.close_button = QPushButton("Close", self)
        footer.addWidget(self.send_button)
        footer.addWidget(self.close_button)
        root_layout.addLayout(footer)

        self.canvas.selection_changed.connect(self._canvas_selection_changed)
        self.show_bg.toggled.connect(self._toggle_background)
        self.show_grid.toggled.connect(self._toggle_grid)
        self.snap_grid.toggled.connect(self._toggle_grid)
        self.grid_spacing.currentTextChanged.connect(self._toggle_grid)
        self.show_prompts.toggled.connect(self._toggle_prompts)
        self.import_bg_button.clicked.connect(self.import_background)
        self.refresh_bg_button.clicked.connect(self.refresh_document_image.emit)
        self.summary.textChanged.connect(self._summary_changed)
        self.summary.focus_lost.connect(self._finish_field_change)
        self.caption.focus_lost.connect(self._finish_field_change)
        self.text_render.focus_lost.connect(self._finish_field_change)
        self.tags.editingFinished.connect(self._finish_field_change)
        self.palette_list.currentRowChanged.connect(self._palette_selection_changed)
        self.palette_list.itemDoubleClicked.connect(
            lambda _item: self.edit_palette_color()
        )
        self.palette_add.clicked.connect(self.add_palette_color)
        self.palette_edit.clicked.connect(self.edit_palette_color)
        self.palette_remove.clicked.connect(self.remove_palette_color)
        self.palette_primary.clicked.connect(self.make_palette_color_primary)
        self.listing.itemSelectionChanged.connect(self._list_selection_changed)
        self.listing.customContextMenuRequested.connect(self.show_list_context_menu)
        self.type_select.currentTextChanged.connect(self._type_changed)
        self.caption.textChanged.connect(self._caption_changed)
        self.tags.textEdited.connect(self._tags_changed)
        self.text_render.textChanged.connect(self._text_changed)
        self.visible.toggled.connect(self._visibility_changed)
        self.included.toggled.connect(self._included_changed)
        self.locked.toggled.connect(self._locked_changed)
        self.template_save.clicked.connect(self.save_box_template)
        self.template_apply.clicked.connect(self.apply_box_template)
        self.template_new.clicked.connect(self.create_box_from_template)
        self.template_select.currentTextChanged.connect(self._update_template_buttons)
        self.template_rename.clicked.connect(self.rename_box_template)
        self.template_delete.clicked.connect(self.delete_box_template)
        self.preset_save.clicked.connect(self.save_preset)
        self.preset_load.clicked.connect(self.load_preset)
        self.preset_delete.clicked.connect(self.delete_preset)
        self.send_button.clicked.connect(self._send_to_prompt)
        self.close_button.clicked.connect(self.close)

        self.setStyleSheet("""
            QDialog { background: #252525; color: #eeeeee; }
            QWidget { color: #eeeeee; }
            QPlainTextEdit, QLineEdit, QTreeWidget, QComboBox {
                background: #292929; color: #eeeeee; border: 1px solid #505050;
                selection-background-color: #3d657d;
            }
            QPushButton { background: #3b3b3b; border: 1px solid #555555;
                padding: 5px 8px; border-radius: 3px; }
            QPushButton:hover { background: #4a4a4a; }
            QPushButton:pressed { background: #315a70; }
            QTreeWidget::item { min-height: 23px; }
            QHeaderView::section { background: #353535; color: #eeeeee; padding: 4px; }
        """)

    def _apply_preferences(self):
        fraction = float(self.preferences.get("sash_fraction", 0.65))
        self.splitter.setSizes([round(1000 * fraction), round(1000 * (1 - fraction))])
        detail_fraction = float(self.preferences.get("detail_sash_fraction", 0.27))
        self.detail_splitter.setSizes([
            round(1000 * detail_fraction), round(1000 * (1 - detail_fraction))
        ])
        self.show_prompts.setChecked(bool(self.preferences.get("show_prompts", False)))
        self.show_grid.setChecked(bool(self.preferences.get("show_grid", False)))
        self.snap_grid.setChecked(bool(self.preferences.get("snap_grid", False)))
        spacing = str(self.preferences.get("grid_spacing", 32))
        self.grid_spacing.setCurrentText(spacing)
        self.canvas.show_background = self.show_bg.isChecked()
        self.canvas.show_grid = self.show_grid.isChecked()
        self.canvas.snap_grid = self.snap_grid.isChecked()
        self.canvas.grid_spacing = int(self.grid_spacing.currentText() or "32")
        self.canvas.show_prompts = self.show_prompts.isChecked()

    def _preferences_payload(self):
        sizes = self.splitter.sizes()
        total = sum(sizes) or 1
        detail_sizes = self.detail_splitter.sizes()
        detail_total = sum(detail_sizes) or 1
        return {
            "sash_fraction": sizes[0] / total,
            "detail_sash_fraction": detail_sizes[0] / detail_total,
            "show_prompts": self.show_prompts.isChecked(),
            "show_grid": self.show_grid.isChecked(),
            "snap_grid": self.snap_grid.isChecked(),
            "grid_spacing": int(self.grid_spacing.currentText() or "32"),
        }

    def closeEvent(self, event):
        self._finish_field_change()
        save_ui_preferences(self.config_dir, self._preferences_payload())
        event.accept()

    def _push_undo(self, before=None):
        snapshot = copy.deepcopy(before if before is not None else self.state)
        self._undo.append(snapshot)
        if len(self._undo) > 100:
            self._undo.pop(0)
        self._redo.clear()

    def _commit(self, before):
        if before == self.state:
            return
        self._push_undo(before)
        self.refresh_all()
        self.state_changed.emit(copy.deepcopy(self.state))

    def commit_canvas_change(self, before):
        self._commit(before)

    def undo(self):
        self._finish_field_change()
        if not self._undo:
            return
        self._redo.append(copy.deepcopy(self.state))
        self.state = self._undo.pop()
        self.state = normalise_state(self.state, self.width_px, self.height_px)
        self.refresh_all()
        self.state_changed.emit(copy.deepcopy(self.state))

    def redo(self):
        self._finish_field_change()
        if not self._redo:
            return
        self._undo.append(copy.deepcopy(self.state))
        self.state = self._redo.pop()
        self.state = normalise_state(self.state, self.width_px, self.height_px)
        self.refresh_all()
        self.state_changed.emit(copy.deepcopy(self.state))

    def _selected_indices(self):
        return sorted(self.canvas.selection)

    def _primary_item(self):
        index = self.canvas.primary
        return self.state["items"][index] if 0 <= index < len(self.state["items"]) else None

    def _new_item(self, bbox=None):
        if bbox is None:
            w = max(MIN_BOX, self.width_px // 5)
            h = max(MIN_BOX, self.height_px // 5)
            if self.canvas.snap_grid:
                w = max(self.canvas.grid_spacing, round(w / self.canvas.grid_spacing) * self.canvas.grid_spacing)
                h = max(self.canvas.grid_spacing, round(h / self.canvas.grid_spacing) * self.canvas.grid_spacing)
            cx, cy = self.width_px / 2, self.height_px / 2
            bbox = bbox_from_canvas_edges(cx - w / 2, cy - h / 2,
                                          cx + w / 2, cy + h / 2,
                                          self.width_px, self.height_px)
        if self.canvas.snap_grid:
            bbox = snap_bbox_to_grid(
                bbox, self.canvas.grid_spacing, self.width_px, self.height_px
            )
        return {"label": "object", "caption": "", "tags": [], "bbox": bbox,
                "locked": False, "visible": True, "include_in_prompt": True}

    def add_box(self):
        before = copy.deepcopy(self.state)
        self.state["items"].append(self._new_item())
        index = len(self.state["items"]) - 1
        self.canvas.set_selection({index}, index)
        self._commit(before)

    def duplicate_selected(self):
        indices = self._selected_indices()
        if not indices:
            return
        before = copy.deepcopy(self.state)
        dx, dy = max(8, self.width_px // 100), max(8, self.height_px // 100)
        clones = []
        for index in indices:
            item = copy.deepcopy(self.state["items"][index])
            item["bbox"] = bbox_offset(item["bbox"], dx, dy, self.width_px, self.height_px)
            if self.canvas.snap_grid:
                item["bbox"] = snap_bbox_to_grid(
                    item["bbox"], self.canvas.grid_spacing, self.width_px, self.height_px
                )
            item["locked"] = False
            item["visible"] = True
            clones.append(item)
        insert_at = max(indices) + 1
        self.state["items"][insert_at:insert_at] = clones
        created = set(range(insert_at, insert_at + len(clones)))
        self.canvas.set_selection(created, max(created))
        self._commit(before)

    def delete_selected(self):
        indices = [
            i for i in self._selected_indices()
            if not self.state["items"][i].get("locked", False)
        ]
        if not indices:
            return
        before = copy.deepcopy(self.state)
        for index in reversed(indices):
            del self.state["items"][index]
        self.canvas.set_selection(set(), -1)
        self._commit(before)

    def clear_all(self):
        if not any(not item.get("locked", False) for item in self.state["items"]):
            return
        before = copy.deepcopy(self.state)
        self.state["items"] = [
            item for item in self.state["items"] if item.get("locked", False)
        ]
        self.canvas.set_selection(set(), -1)
        self._commit(before)

    def copy_selected(self):
        item = self._primary_item()
        if item is not None:
            self._clipboard = copy.deepcopy(item)

    def paste_box(self):
        if not self._clipboard:
            return
        before = copy.deepcopy(self.state)
        item = copy.deepcopy(self._clipboard)
        item["bbox"] = bbox_offset(item["bbox"], 16, 16, self.width_px, self.height_px)
        if self.canvas.snap_grid:
            item["bbox"] = snap_bbox_to_grid(
                item["bbox"], self.canvas.grid_spacing, self.width_px, self.height_px
            )
        item["locked"] = False
        item["visible"] = True
        self.state["items"].append(item)
        index = len(self.state["items"]) - 1
        self.canvas.set_selection({index}, index)
        self._commit(before)

    def select_all(self):
        indices = set(range(len(self.state["items"])))
        self.canvas.set_selection(indices, max(indices) if indices else -1)

    def resize_bbox(self, original, handle, x, y, start=None):
        left, top, right, bottom = bbox_to_canvas_edges(
            original, self.width_px, self.height_px
        )
        if start is not None:
            dx, dy = x - start[0], y - start[1]
        else:
            dx = dy = 0.0
        if "w" in handle:
            left = max(0, min(right - MIN_BOX, left + dx))
        if "e" in handle:
            right = max(left + MIN_BOX, min(self.width_px, right + dx))
        if "n" in handle:
            top = max(0, min(bottom - MIN_BOX, top + dy))
        if "s" in handle:
            bottom = max(top + MIN_BOX, min(self.height_px, bottom + dy))
        if self.canvas.snap_grid:
            if "w" in handle:
                left = max(0, min(right - MIN_BOX, snap_value(left, self.canvas.grid_spacing)))
            if "e" in handle:
                right = max(left + MIN_BOX, min(self.width_px, snap_value(right, self.canvas.grid_spacing)))
            if "n" in handle:
                top = max(0, min(bottom - MIN_BOX, snap_value(top, self.canvas.grid_spacing)))
            if "s" in handle:
                bottom = max(top + MIN_BOX, min(self.height_px, snap_value(bottom, self.canvas.grid_spacing)))
        bbox = bbox_from_canvas_edges(
            left, top, right, bottom, self.width_px, self.height_px
        )
        return bbox

    def _canvas_selection_changed(self, selection):
        indices, primary = selection
        self._sync_list_selection(indices)
        self.refresh_selection_fields()

    def _sync_list_selection(self, indices):
        self._syncing = True
        self.listing.clearSelection()
        for i in indices:
            if i < self.listing.topLevelItemCount():
                self.listing.topLevelItem(i).setSelected(True)
        self._syncing = False

    def _list_selection_changed(self):
        if self._syncing:
            return
        indices = set()
        for item in self.listing.selectedItems():
            indices.add(int(item.data(0, Qt.ItemDataRole.UserRole)))
        self.canvas.set_selection(indices, max(indices) if indices else -1)

    def refresh_all(self):
        self._syncing = True
        self.summary.setPlainText(self.state["summary"]["caption"])
        self._syncing = False
        self._refresh_listing()
        self.refresh_selection_fields()
        self.canvas.update()

    def _refresh_listing(self):
        self._syncing = True
        self.listing.clear()
        for index, item in enumerate(self.state["items"]):
            markers = []
            if item.get("locked", False):
                markers.append("🔒")
            if not item.get("visible", True):
                markers.append("◉̸")
            if not item.get("include_in_prompt", True):
                markers.append("❌")
            state_text = " ".join(markers)
            caption = item.get("caption", "").strip()
            title = f"{index + 1}. {item.get('label', 'object').title()}"
            if caption:
                title += " — " + caption.replace("\n", " ")[:55]
            row = QTreeWidgetItem([state_text, title])
            row.setData(0, Qt.ItemDataRole.UserRole, index)
            self.listing.addTopLevelItem(row)
        self.canvas.set_selection(self.canvas.selection, self.canvas.primary, notify=False)
        self._sync_list_selection(self.canvas.selection)
        self._syncing = False

    def _palette_selection_changed(self, *_):
        self._update_palette_buttons()

    def _update_palette_buttons(self):
        editable = getattr(self, "_palette_editable", False)
        row = self.palette_list.currentRow()
        has_selection = 0 <= row < self.palette_list.count()
        self.palette_list.setEnabled(editable)
        self.palette_add.setEnabled(editable)
        self.palette_edit.setEnabled(editable and has_selection)
        self.palette_remove.setEnabled(editable and has_selection)
        self.palette_primary.setEnabled(editable and has_selection and row > 0)

    def _refresh_palette_controls(self, item):
        self.palette_list.clear()
        palette = item.get("palette", []) if item is not None else []
        for index, value in enumerate(palette):
            color = QColor(value)
            title = value.upper() if color.isValid() else value
            entry = QListWidgetItem(title)
            if color.isValid():
                swatch = QPixmap(20, 20)
                swatch.fill(color)
                entry.setIcon(QIcon(swatch))
            entry.setToolTip(
                f"{'Primary BBox colour' if index == 0 else 'Additional palette colour'}: {value}"
            )
            entry.setData(Qt.ItemDataRole.UserRole, index)
            self.palette_list.addItem(entry)
        self._update_palette_buttons()

    def refresh_selection_fields(self):
        item = self._primary_item()
        enabled = item is not None
        single_selection = len(self.canvas.selection) == 1
        self._palette_editable = (
            enabled and single_selection and not item.get("locked", False)
        ) if item is not None else False
        for widget in (self.type_select, self.caption, self.tags,
                       self.visible, self.locked):
            widget.setEnabled(enabled)
        selected_items = [self.state["items"][i] for i in self.canvas.selection]
        self.included.setEnabled(
            enabled and not any(item.get("locked", False) for item in selected_items)
        )
        self.template_select.setEnabled(bool(self.box_templates))
        self.template_save.setEnabled(enabled and len(self.canvas.selection) == 1)
        self._update_template_buttons()
        self._syncing = True
        if item is None:
            self.type_select.setCurrentIndex(0)
            self.caption.clear()
            self.tags.clear()
            self.text_render.clear()
            self.visible.setChecked(False)
            self.included.setChecked(False)
            self.locked.setChecked(False)
            self.text_render.setEnabled(False)
            self.text_render_label.hide()
            self.text_render.hide()
        else:
            self.type_select.setCurrentText(item.get("label", "object").title())
            self.caption.setPlainText(item.get("caption", ""))
            self.tags.setText(", ".join(item.get("tags", [])))
            is_text = item.get("label") == "text"
            self.text_render.setEnabled(is_text)
            self.text_render_label.setVisible(is_text)
            self.text_render.setVisible(is_text)
            self.text_render.setPlainText(item.get("text", "") if is_text else "")
            self.visible.setChecked(bool(item.get("visible", True)))
            self.included.setChecked(bool(item.get("include_in_prompt", True)))
            self.locked.setChecked(bool(item.get("locked", False)))
        self._refresh_palette_controls(item)
        self._syncing = False
        self._update_palette_buttons()

    def _update_template_buttons(self, *_):
        has_template = self.template_select.currentText() in self.box_templates
        self.template_new.setEnabled(has_template)
        self.template_rename.setEnabled(has_template)
        self.template_delete.setEnabled(has_template)
        primary = self._primary_item()
        self.template_save.setEnabled(
            self._primary_item() is not None and len(self.canvas.selection) == 1
        )
        self.template_apply.setEnabled(
            has_template
            and primary is not None
            and not primary.get("locked", False)
            and len(self.canvas.selection) <= 1
        )

    def _start_field_change(self):
        if self._field_before is None:
            self._field_before = copy.deepcopy(self.state)

    def _finish_field_change(self):
        self._field_timer.stop()
        if self._field_before is None:
            return
        before = self._field_before
        self._field_before = None
        if before != self.state:
            self._push_undo(before)
            self._refresh_listing()
            self.canvas.update()
            self.state_changed.emit(copy.deepcopy(self.state))

    def _summary_changed(self):
        if self._syncing:
            return
        self._start_field_change()
        self.state["summary"]["caption"] = self.summary.toPlainText()
        self._field_timer.start()

    def _caption_changed(self):
        if self._syncing:
            return
        item = self._primary_item()
        if item is None:
            return
        self._start_field_change()
        item["caption"] = self.caption.toPlainText()
        self._field_timer.start()

    def _tags_changed(self, value):
        if self._syncing:
            return
        item = self._primary_item()
        if item is None:
            return
        self._start_field_change()
        item["tags"] = [part.strip() for part in value.split(",") if part.strip()]
        self._field_timer.start()

    def _pick_palette_color(self, initial: QColor, title: str) -> QColor | None:
        if not initial.isValid():
            initial = QColor("#ffffff")
        dialog = QColorDialog(initial, self)
        dialog.setWindowTitle(title)
        dialog.setOption(QColorDialog.ColorDialogOption.ShowAlphaChannel, False)
        # Use Qt's own picker so a colour wheel is available consistently.
        dialog.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, True)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        color = dialog.currentColor()
        return color if color.isValid() else None

    def _palette_target(self):
        item = self._primary_item()
        if (
            item is None
            or len(self.canvas.selection) != 1
            or item.get("locked", False)
        ):
            return None
        return item

    def add_palette_color(self):
        self._finish_field_change()
        item = self._palette_target()
        if item is None:
            return
        palette = list(item.get("palette", []))
        initial = QColor(palette[-1]) if palette else QColor(
            type_outline_color(item.get("label", "object"))
        )
        color = self._pick_palette_color(initial, "Add palette colour")
        if color is None:
            return
        before = copy.deepcopy(self.state)
        palette.append(color.name())
        item["palette"] = palette
        self._commit(before)
        self.palette_list.setCurrentRow(len(palette) - 1)

    def edit_palette_color(self):
        self._finish_field_change()
        item = self._palette_target()
        if item is None:
            return
        palette = list(item.get("palette", []))
        row = self.palette_list.currentRow()
        if row < 0 or row >= len(palette):
            return
        color = self._pick_palette_color(
            QColor(palette[row]), "Edit palette colour"
        )
        if color is None:
            return
        before = copy.deepcopy(self.state)
        palette[row] = color.name()
        item["palette"] = palette
        self._commit(before)
        self.palette_list.setCurrentRow(row)

    def remove_palette_color(self):
        self._finish_field_change()
        item = self._palette_target()
        if item is None:
            return
        palette = list(item.get("palette", []))
        row = self.palette_list.currentRow()
        if row < 0 or row >= len(palette):
            return
        before = copy.deepcopy(self.state)
        palette.pop(row)
        if palette:
            item["palette"] = palette
        else:
            item.pop("palette", None)
        self._commit(before)
        if palette:
            self.palette_list.setCurrentRow(min(row, len(palette) - 1))

    def make_palette_color_primary(self):
        self._finish_field_change()
        item = self._palette_target()
        if item is None:
            return
        palette = list(item.get("palette", []))
        row = self.palette_list.currentRow()
        if row <= 0 or row >= len(palette):
            return
        before = copy.deepcopy(self.state)
        palette.insert(0, palette.pop(row))
        item["palette"] = palette
        self._commit(before)
        self.palette_list.setCurrentRow(0)

    def _text_changed(self):
        if self._syncing:
            return
        item = self._primary_item()
        if item is None or item.get("label") != "text":
            return
        self._start_field_change()
        item["text"] = self.text_render.toPlainText()
        self._field_timer.start()

    def _type_changed(self, value):
        if self._syncing:
            return
        item = self._primary_item()
        if item is None:
            return
        before = copy.deepcopy(self.state)
        item["label"] = value.lower()
        if value.lower() == "text":
            item.setdefault("text", "")
        else:
            item.pop("text", None)
        self._commit(before)
        self.refresh_selection_fields()

    def _visibility_changed(self, checked):
        self._set_item_flag("visible", bool(checked))

    def _included_changed(self, checked):
        self._set_item_flag("include_in_prompt", bool(checked))

    def _locked_changed(self, checked):
        self._set_item_flag("locked", bool(checked))

    def _set_item_flag(self, key, value):
        if self._syncing:
            return
        indices = self._selected_indices()
        if not indices:
            return
        before = copy.deepcopy(self.state)
        if key == "include_in_prompt" and any(
            self.state["items"][index].get("locked", False) for index in indices
        ):
            return
        for index in indices:
            self.state["items"][index][key] = value
        self._commit(before)

    def save_box_template(self):
        item = self._primary_item()
        if item is None:
            return
        name, ok = QInputDialog.getText(self, "Save BBox template", "Template name:")
        name = name.strip()
        if not ok or not name:
            return
        self.box_templates[name] = make_box_template(item, self.width_px, self.height_px)
        if not save_box_templates(self.config_dir, self.box_templates):
            QMessageBox.warning(self, "BBox templates", "Could not save box templates.")
            return
        self.template_select.clear()
        self.template_select.addItem("")
        self.template_select.addItems(sorted(self.box_templates))
        self.template_select.setEnabled(True)
        self.template_select.setCurrentText(name)

    def apply_box_template(self):
        item = self._primary_item()
        name = self.template_select.currentText()
        if (
            item is None
            or item.get("locked", False)
            or name not in self.box_templates
        ):
            return
        before = copy.deepcopy(self.state)
        index = self.canvas.primary
        self.state["items"][index] = apply_box_template(
            item, self.box_templates[name], self.width_px, self.height_px
        )
        self._commit(before)

    def create_box_from_template(self):
        name = self.template_select.currentText()
        if name not in self.box_templates:
            return
        before = copy.deepcopy(self.state)
        item = apply_box_template(None, self.box_templates[name],
                                   self.width_px, self.height_px)
        self.state["items"].append(item)
        index = len(self.state["items"]) - 1
        self.canvas.set_selection({index}, index)
        self._commit(before)

    def rename_box_template(self):
        old_name = self.template_select.currentText()
        if old_name not in self.box_templates:
            return
        new_name, ok = QInputDialog.getText(
            self, "Rename BBox template", "New template name:", text=old_name
        )
        new_name = new_name.strip()
        if not ok or not new_name:
            return
        if new_name != old_name:
            self.box_templates[new_name] = self.box_templates.pop(old_name)
            if not save_box_templates(self.config_dir, self.box_templates):
                QMessageBox.warning(self, "BBox templates", "Could not save box templates.")
                return
            self.template_select.clear()
            self.template_select.addItem("")
            self.template_select.addItems(sorted(self.box_templates))
            self.template_select.setEnabled(bool(self.box_templates))
            self.template_select.setCurrentText(new_name)

    def delete_box_template(self):
        name = self.template_select.currentText()
        if name not in self.box_templates:
            return
        answer = QMessageBox.question(
            self, "Delete BBox template", f"Delete template '{name}'?"
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        del self.box_templates[name]
        if not save_box_templates(self.config_dir, self.box_templates):
            QMessageBox.warning(self, "BBox templates", "Could not save box templates.")
            return
        self.template_select.removeItem(self.template_select.currentIndex())
        self.template_select.setEnabled(bool(self.box_templates))
        self._update_template_buttons()

    def save_preset(self):
        name, ok = QInputDialog.getText(self, "Save BBox preset", "Preset name:")
        name = name.strip()
        if not ok or not name:
            return
        self.presets[name] = copy.deepcopy(self.state)
        if not save_presets(self.config_dir, self.presets):
            QMessageBox.warning(self, "BBox presets", "Could not save presets.")
            return
        self.preset_select.clear()
        self.preset_select.addItem("")
        self.preset_select.addItems(sorted(self.presets))
        self.preset_select.setCurrentText(name)

    def load_preset(self):
        name = self.preset_select.currentText()
        if name not in self.presets:
            return
        before = copy.deepcopy(self.state)
        self.state = normalise_state(self.presets[name], self.width_px, self.height_px)
        self._load_state_background()
        self.canvas.set_selection(set(), -1)
        self._commit(before)

    def _load_state_background(self):
        self._image_path = self.state.get("background_path", "")
        if self._image_path:
            reader = QImageReader(self._image_path)
            reader.setAutoTransform(True)
            image = reader.read()
            if not image.isNull():
                self.canvas.set_background(image)
                return
        self._image_path = ""
        self.canvas.set_background(self._document_background)

    def set_document_background(self, image: QImage):
        if image.isNull():
            return
        self._document_background = image.copy()
        self._image_path = ""
        self.state.pop("background_path", None)
        self.show_bg.setChecked(True)
        self.canvas.set_background(self._document_background)
        self.state_changed.emit(copy.deepcopy(self.state))

    def delete_preset(self):
        name = self.preset_select.currentText()
        if name not in self.presets:
            return
        answer = QMessageBox.question(
            self, "Delete preset", f"Delete preset '{name}'?"
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        del self.presets[name]
        if not save_presets(self.config_dir, self.presets):
            QMessageBox.warning(self, "BBox presets", "Could not save presets.")
            return
        self.preset_select.removeItem(self.preset_select.currentIndex())

    def import_background(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import background image", "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            QMessageBox.warning(self, "Background image", "Could not load the selected image.")
            return
        self._image_path = path
        self.state["background_path"] = path
        self.show_bg.setChecked(True)
        self.canvas.set_background(image)
        self.state_changed.emit(copy.deepcopy(self.state))

    def _toggle_background(self, checked):
        self.canvas.show_background = bool(checked)
        self.canvas.update()

    def _toggle_grid(self, *_):
        self.canvas.show_grid = self.show_grid.isChecked()
        self.canvas.snap_grid = self.snap_grid.isChecked()
        self.canvas.grid_spacing = int(self.grid_spacing.currentText() or "32")
        self.canvas.update()

    def _toggle_prompts(self, checked):
        self.canvas.show_prompts = bool(checked)
        self.canvas.update()

    def show_canvas_context_menu(self, global_position, canvas_position=None):
        if canvas_position is not None:
            point = self.canvas.widget_to_image(canvas_position)
            if point is not None:
                hits = self.canvas._hit_boxes(*point)
                if hits and hits[0] not in self.canvas.selection:
                    self.canvas.set_selection({hits[0]}, hits[0])
        self._show_context_menu(global_position)

    def show_list_context_menu(self, position):
        row = self.listing.itemAt(position)
        if row is not None:
            index = int(row.data(0, Qt.ItemDataRole.UserRole))
            if index not in self.canvas.selection:
                self.canvas.set_selection({index}, index)
        self._show_context_menu(self.listing.viewport().mapToGlobal(position))

    def _show_context_menu(self, global_position):
        indices = self._selected_indices()
        selected_items = [self.state["items"][i] for i in indices]
        count = len(selected_items)
        any_unlocked = any(not item.get("locked", False) for item in selected_items)
        any_locked = any(item.get("locked", False) for item in selected_items)
        any_visible = any(item.get("visible", True) for item in selected_items)
        any_excluded = any(not item.get("include_in_prompt", True) for item in selected_items)

        menu = QMenu(self)
        menu.addAction(
            f"Duplicate{f' {count} boxes' if count > 1 else ''}",
            self.duplicate_selected,
        ).setEnabled(count > 0)
        menu.addAction(
            "Lock selected" if any_unlocked else "Unlock selected",
            self.toggle_lock_selected,
        ).setEnabled(count > 0)
        menu.addAction(
            "Hide selected" if any_visible else "Show selected",
            lambda: self._bulk_flag("visible", not any_visible),
        ).setEnabled(count > 0)
        menu.addAction(
            "Include in prompt" if any_excluded else "Hide from prompt",
            lambda: self._bulk_flag("include_in_prompt", any_excluded),
        ).setEnabled(count > 0 and not any_locked)
        menu.addSeparator()
        menu.addAction("Select all", self.select_all)
        menu.addAction("Show all boxes", lambda: self._set_all_visibility(True))
        menu.addAction("Hide all boxes", lambda: self._set_all_visibility(False))
        menu.addSeparator()
        menu.addAction(
            "Save selected as single-box template…", self.save_box_template
        ).setEnabled(count == 1)
        menu.addAction(
            "Apply selected single-box template", self.apply_box_template
        ).setEnabled(bool(self.template_select.currentText()) and count <= 1 and not any_locked)
        menu.addAction(
            "Create new box from template", self.create_box_from_template
        ).setEnabled(bool(self.template_select.currentText()))
        menu.addSeparator()
        menu.addAction("Delete selected", self.delete_selected).setEnabled(any_unlocked)
        menu.exec(global_position)

    def _set_all_visibility(self, visible: bool):
        if all(bool(item.get("visible", True)) == bool(visible) for item in self.state["items"]):
            return
        before = copy.deepcopy(self.state)
        for item in self.state["items"]:
            item["visible"] = bool(visible)
        self._commit(before)

    def toggle_lock_selected(self):
        indices = self._selected_indices()
        if not indices:
            return
        before = copy.deepcopy(self.state)
        lock = not all(self.state["items"][i].get("locked", False) for i in indices)
        for i in indices:
            self.state["items"][i]["locked"] = lock
        self._commit(before)

    def _bulk_flag(self, key, value):
        indices = self._selected_indices()
        if not indices:
            return
        before = copy.deepcopy(self.state)
        for i in indices:
            self.state["items"][i][key] = value
        self._commit(before)

    def _send_to_prompt(self):
        self._finish_field_change()
        self.send_to_prompt.emit(build_prompt(self.state, self.width_px, self.height_px))

