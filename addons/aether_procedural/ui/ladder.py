"""Step ladder: hold the middle mouse button over any Aether number, move up/down to pick a step
(100 ... 0.001), drag left/right to change the value by that step. Esc or right click restores it."""

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

FLOAT_STEPS = (100.0, 10.0, 1.0, 0.1, 0.01, 0.001)
INT_STEPS = (1000, 100, 10, 1)
_PIXELS_PER_STEP = 10
_items = []


def _target(context):
    prop = getattr(context, "property", None)
    if not prop:
        return None
    data, ident, index = prop
    if data is not None and ident and ("." in ident or "[" in ident):
        owner, _, ident = ident.rpartition(".")
        try:
            data = data.path_resolve(owner) if owner else data
        except (ValueError, TypeError):
            return None
    if data is None or not ident or not type(data).__module__.startswith("aether_"):
        return None
    rna = data.bl_rna.properties.get(ident)
    if rna is None or rna.type not in {"FLOAT", "INT"} or rna.is_readonly:
        return None
    if getattr(rna, "array_length", 0) > 0 and index < 0:
        return None
    return data, ident, index, rna


def _fmt(v, is_int):
    return f"{int(v):d}" if is_int else f"{v:.4f}".rstrip("0").rstrip(".")


class APR_OT_ladder(bpy.types.Operator):
    bl_idname = "aether_procedural.ladder"
    bl_label = "Step Ladder"
    bl_description = "Hold the middle mouse button on a number: up/down picks the step, left/right changes it"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    def invoke(self, context, event):
        t = _target(context)
        if t is None or context.region is None:
            return {"PASS_THROUGH"}
        self.data, self.ident, self.index, rna = t
        self.is_int = rna.type == "INT"
        self.lo, self.hi = rna.hard_min, rna.hard_max
        self.steps = INT_STEPS if self.is_int else FLOAT_STEPS
        self.start = self._get()
        self.scale = context.preferences.view.ui_scale * context.preferences.system.pixel_size
        self.cell_h = int(22 * self.scale)
        self.cell_w = int(64 * self.scale)
        self.ox, self.oy = event.mouse_region_x, event.mouse_region_y
        self.row0 = self.steps.index(1)
        self.active = self.row0
        self.base_x, self.base_v = self.ox, self.start
        self.region = context.region
        self.handle = type(context.space_data).draw_handler_add(self._draw, (), context.region.type, "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("SCROLL_X")
        self.region.tag_redraw()
        return {"RUNNING_MODAL"}

    def _get(self):
        v = getattr(self.data, self.ident)
        return v[self.index] if self.index >= 0 else v

    def _set(self, v):
        v = min(max(v, self.lo), self.hi)
        if self.is_int:
            v = int(round(v))
        if self.index >= 0:
            arr = getattr(self.data, self.ident)
            arr[self.index] = v
        else:
            setattr(self.data, self.ident, v)

    def _finish(self, context):
        type(context.space_data).draw_handler_remove(self.handle, self.region.type)
        context.window.cursor_modal_restore()
        self.region.tag_redraw()

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._set(self.start)
            self._finish(context)
            return {"CANCELLED"}
        if event.type == "MIDDLEMOUSE" and event.value == "RELEASE":
            self._finish(context)
            return {"FINISHED"} if self._get() != self.start else {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            rel = self.region
            mx, my = event.mouse_x - rel.x, event.mouse_y - rel.y
            row = self.row0 - int(round((my - self.oy) / self.cell_h))
            row = min(max(row, 0), len(self.steps) - 1)
            if row != self.active:
                self.active = row
                self.base_x, self.base_v = mx, self._get()
            n = int((mx - self.base_x) / (_PIXELS_PER_STEP * self.scale))
            self._set(self.base_v + n * self.steps[self.active])
            self.region.tag_redraw()
        return {"RUNNING_MODAL"}

    def _draw(self):
        region = bpy.context.region
        if region is None or region.as_pointer() != self.region.as_pointer():
            return
        w, h = self.cell_w, self.cell_h
        x0 = self.ox - w // 2
        top = self.oy + (self.row0 + 0.5) * h
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        font = 0
        blf.size(font, 11 * self.scale)
        value = _fmt(self._get(), self.is_int)
        pad = 6 * self.scale
        vx = x0 + w + 4 * self.scale
        vy = top - (self.active + 1) * h

        def rect(x, y, rw, col, rh=h):
            verts = ((x, y + 1), (x + rw, y + 1), (x + rw, y + rh - 1), (x, y + rh - 1))
            batch = batch_for_shader(shader, "TRIS", {"pos": verts}, indices=((0, 1, 2), (0, 2, 3)))
            shader.bind()
            shader.uniform_float("color", col)
            batch.draw(shader)

        rect(x0 - 2, top - len(self.steps) * h - 1, w + 4, (0.04, 0.04, 0.04, 0.95), len(self.steps) * h + 2)
        for i in range(len(self.steps)):
            col = (0.16, 0.55, 0.28, 1.0) if i == self.active else (0.20, 0.20, 0.20, 0.97)
            rect(x0, top - (i + 1) * h, w, col)
        rect(vx, vy, blf.dimensions(font, value)[0] + 2 * pad, (0.04, 0.04, 0.04, 0.92))
        for i, step in enumerate(self.steps):
            y = top - (i + 1) * h + h * 0.32
            text = _fmt(step, True) if step >= 1 else _fmt(step, False)
            tw, _th = blf.dimensions(font, text)
            blf.color(font, 1, 1, 1, 1 if i == self.active else 0.7)
            blf.position(font, x0 + (w - tw) / 2, y, 0)
            blf.draw(font, text)
        blf.color(font, 1, 1, 1, 1)
        blf.position(font, vx + pad, vy + h * 0.32, 0)
        blf.draw(font, value)
        gpu.state.blend_set("NONE")


CLASSES = (APR_OT_ladder,)


def register():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    km = kc.keymaps.new(name="User Interface", space_type="EMPTY")
    _items.append((km, km.keymap_items.new(APR_OT_ladder.bl_idname, "MIDDLEMOUSE", "PRESS")))


def unregister():
    for km, kmi in _items:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _items.clear()
