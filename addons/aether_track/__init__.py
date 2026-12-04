bl_info = {
    "name": "Aether Track",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "One-click camera tracking: video in, solved camera, lens and point cloud out, to scale",
    "category": "Motion Tracking",
}

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import build, ui_icon
from . import preset_ui

ADDON_DIR = os.path.dirname(os.path.abspath(__file__))
DEPS = os.path.join(ADDON_DIR, "_deps")
STAGES = {"track": (0.0, 0.3, "Tracking features"), "solve": (0.3, 0.65, "Solving camera"),
          "frames": (0.65, 0.75, "Solving every frame"), "refine": (0.75, 0.98, "Refining the whole shot")}


def cache_root():
    if bpy.data.filepath:
        base = os.path.splitext(bpy.path.abspath(bpy.data.filepath))[0] + "_aether_cache"
        return os.path.join(base, "track")
    return os.path.join(tempfile.gettempdir(), "aether_track")


def _refresh(self, context):
    build.refresh(context)


class AT_Settings(bpy.types.PropertyGroup):
    video: StringProperty(name="Video", subtype="FILE_PATH", description="Footage to track")
    quality: EnumProperty(name="Quality", default="BALANCED",
                          description="Tracking resolution and feature density (Fast for quick tests, Best for full HD accuracy)",
                          items=[
        ("FAST", "Fast", "960 px analysis, 1000 features"),
        ("BALANCED", "Balanced", "1280 px analysis, 1600 features"),
        ("BEST", "Best", "Full HD analysis, 2600 features, denser keyframes")])
    motion: EnumProperty(name="Camera Motion", default="AUTO",
                         description="Specify whether the camera translates in 3D space or rotates in place on a tripod",
                         items=[
        ("AUTO", "Auto", "Detect moving vs. tripod / nodal camera"),
        ("FREE", "Moving", "The camera travels through space"),
        ("TRIPOD", "Tripod", "The camera only rotates (pan / tilt on a tripod)")])
    lens_mode: EnumProperty(name="Lens", default="AUTO",
                            description="How the tracker solves camera focal length (Auto, fixed Prime, animated Zoom, or Known mm)",
                            items=[
        ("AUTO", "Auto", "Solve the focal length; switches to a per-frame focal when the footage zooms"),
        ("FIXED", "Prime", "One focal length for the whole shot"),
        ("ZOOM", "Zoom", "The lens zooms during the shot: solve the focal length of every frame"),
        ("KNOWN", "Known", "Use the focal length entered below")])
    rolling_shutter: EnumProperty(name="Rolling Shutter", default="AUTO",
                                  description="Compensate for CMOS rolling-shutter skew on handheld phones, drones, and mirrorless cameras",
                                  items=[
        ("AUTO", "Auto", "Measure the sensor readout and correct it (phones, drones, most video cameras)"),
        ("OFF", "Off", "Global shutter (cinema / global-shutter cameras, rendered footage)"),
        ("MANUAL", "Manual", "Use the readout time entered below")])
    readout: FloatProperty(name="Readout", default=0.5, min=-1.0, max=1.5, precision=3,
                           description="Sensor readout time as a fraction of the frame interval "
                                       "(top to bottom; negative if the sensor reads bottom to top)")
    refine: BoolProperty(name="Whole-Shot Refinement", default=True,
                         description="Refine every frame and every track together after the solve (most exact)")
    focal_mm: FloatProperty(name="Focal Length", default=28.0, min=1.0, soft_max=300.0, unit="CAMERA",
                            description="Focal length, full-frame equivalent unless the sensor width is changed")
    sensor_mm: FloatProperty(name="Sensor Width", default=36.0, min=1.0, soft_max=70.0,
                             description="Sensor size along the long side of the image (36 = full-frame equivalent)")
    use_range: BoolProperty(name="Frame Range", default=False, description="Track only part of the video")
    range_start: IntProperty(name="Start", default=0, min=0, description="First video frame (0-based)")
    range_end: IntProperty(name="End", default=240, min=1, description="Last video frame (0-based)")
    camera_height: FloatProperty(name="Camera Height", default=1.6, min=0.01, soft_max=100.0, unit="LENGTH",
                                 update=_refresh, description="Real height of the camera above the floor; "
                                                              "sets the scale of the whole scene")
    tripod_scale: FloatProperty(name="Scene Distance", default=10.0, min=0.01, soft_max=1000.0, unit="LENGTH",
                                update=_refresh, description="Tripod shots have no depth: distance of the point "
                                                             "sphere around the camera")
    show_points: BoolProperty(name="Points", default=True, update=_refresh,
                              description="Display the reconstructed 3D tracked feature point cloud in the viewport")
    point_size: FloatProperty(name="Point Size", default=0.015, min=0.0005, soft_max=0.2, unit="LENGTH",
                              update=_refresh, description="Display diameter of each 3D tracked feature point")
    add_floor: BoolProperty(name="Shadow Catcher Floor", default=True,
                            description="Generate a ground plane shadow catcher aligned to the solved floor")
    floor_size: FloatProperty(name="Floor Size", default=20.0, min=0.1, soft_max=500.0, unit="LENGTH",
                              update=_refresh, description="Width and depth of the generated shadow catcher floor plane")
    show_advanced: BoolProperty(name="Options", default=False, description="Expand or collapse advanced camera tracking options")
    # state
    cache_dir: StringProperty(default="", options={"HIDDEN"}, description="Internal tracking cache directory")
    running: BoolProperty(default=False, options={"HIDDEN"}, description="True while camera tracking is running")
    progress: FloatProperty(default=0.0, options={"HIDDEN"}, description="Current tracking progress (0..1)")
    status: StringProperty(default="", options={"HIDDEN"}, description="Current tracking stage message")
    result: StringProperty(default="", options={"HIDDEN"}, description="Summary of the latest camera track solve")


# --------------------------------------------------------------------------- tracking job

class _Job:
    def __init__(self, args):
        env = dict(os.environ)
        env["PYTHONNOUSERSITE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(ADDON_DIR, "engine", "worker.py"), json.dumps(args)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        self.q = queue.Queue()
        self.log = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()


class AT_OT_track(bpy.types.Operator):
    bl_idname = "aether_track.track"
    bl_label = "Track Camera"
    bl_description = "Track the video and build a matching 3D camera, lens and point cloud (Esc cancels)"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.mp4;*.mov;*.m4v;*.avi;*.mkv;*.mxf;*.webm;*.mts", options={"HIDDEN"})
    browse: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    _job = None
    _timer = None

    def invoke(self, context, event):
        s = context.scene.aether_track
        path = bpy.path.abspath(s.video) if s.video else ""
        if self.browse or not path or not os.path.isfile(path):
            self.filepath = path
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}
        return self._start(context, path)

    def execute(self, context):
        s = context.scene.aether_track
        if self.filepath:
            s.video = self.filepath
        path = bpy.path.abspath(s.video)
        if not os.path.isfile(path):
            self.report({"ERROR"}, "Choose a video file")
            return {"CANCELLED"}
        return self._start(context, path)

    def _start(self, context, path):
        s = context.scene.aether_track
        if s.running:
            self.report({"WARNING"}, "A track is already running")
            return {"CANCELLED"}
        out = os.path.join(cache_root(), time.strftime("solve_%Y%m%d_%H%M%S"))
        args = dict(video=path, out_dir=out, quality=s.quality, mode=s.motion,
                    focal_mm=s.focal_mm if s.lens_mode == "KNOWN" else None, sensor_mm=s.sensor_mm,
                    lens="FIXED" if s.lens_mode == "KNOWN" else s.lens_mode, refine=s.refine,
                    rolling_shutter=s.rolling_shutter if s.refine else "OFF", rs_value=s.readout,
                    sys_path=[DEPS] if os.path.isdir(DEPS) else [])
        if s.use_range:
            args["start"], args["end"] = s.range_start, max(s.range_start + 2, s.range_end)
        self._out = out
        self._job = _Job(args)
        s.running, s.progress, s.status, s.result = True, 0.0, "Starting…", ""
        self._t0 = time.time()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        s = context.scene.aether_track
        if event.type == "ESC" and self._job is not None:
            self._job.kill()
            return self._finish(context, cancelled=True)
        if event.type != "TIMER" or self._job is None:
            return {"PASS_THROUGH"}
        done = None
        while True:
            try:
                line = self._job.q.get_nowait()
            except queue.Empty:
                break
            if line is None:
                done = done or "EXIT"
                break
            self._job.log.append(line)
            if line.startswith("PROGRESS "):
                _, stage, i, n = line.split()
                a, b, label = STAGES.get(stage, (0, 1, stage))
                s.progress = a + (b - a) * min(1.0, int(i) / max(1, int(n)))
                s.status = f"{label}… {int(i)}/{int(n)}"
            elif line.startswith("DONE "):
                done = "DONE"
            elif line.startswith("ERROR "):
                done = "ERROR"
                s.status = line[6:]
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        if done:
            return self._finish(context, error=(done != "DONE"))
        return {"RUNNING_MODAL"}

    def _finish(self, context, cancelled=False, error=False):
        s = context.scene.aether_track
        context.window_manager.event_timer_remove(self._timer)
        s.running = False
        if cancelled:
            s.status = "Cancelled"
            self.report({"WARNING"}, "Tracking cancelled")
            return {"CANCELLED"}
        if error or not os.path.exists(os.path.join(self._out, "result.json")):
            tail = [l for l in self._job.log if not l.startswith("PROGRESS")][-12:]
            print("[Aether Track]\n" + "\n".join(tail))
            msg = s.status if s.status and not s.status.endswith("…") else "Tracking failed (see console)"
            s.status = msg
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        s.cache_dir = self._out
        try:
            meta = build.build(context, self._out)
        except Exception as e:
            s.status = f"Scene build failed: {e}"
            self.report({"ERROR"}, s.status)
            raise
        s.progress = 1.0
        s.result = json.dumps(meta)
        s.status = f"Solved in {time.time() - self._t0:.1f}s"
        self.report({"INFO"}, f"Camera solved: {meta['rms']:.2f} px error, {meta['focal_mm']:.1f} mm lens")
        return {"FINISHED"}


# --------------------------------------------------------------------------- tools

def _selected_points(context):
    pts = bpy.data.objects.get("AT_Points")
    if pts is None:
        return None, None
    if pts.mode == "EDIT":
        pts.update_from_editmode()
    import numpy as np
    n = len(pts.data.vertices)
    sel = np.zeros(n, bool)
    pts.data.vertices.foreach_get("select", sel)
    co = np.zeros(n * 3, np.float32)
    pts.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)[sel].astype(np.float64), pts


class AT_OT_set_distance(bpy.types.Operator):
    bl_idname = "aether_track.set_distance"
    bl_label = "Set Real Distance"
    bl_description = "Select two tracked points (Edit Mode on AT_Points) and enter their real distance " \
                     "to scale the scene exactly"
    bl_options = {"REGISTER", "UNDO"}

    distance: FloatProperty(name="Real Distance", default=1.0, min=1e-4, unit="LENGTH")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        import numpy as np
        s = context.scene.aether_track
        P, pts = _selected_points(context)
        if P is None or len(P) != 2:
            self.report({"ERROR"}, "Select exactly two points on AT_Points (Tab into Edit Mode)")
            return {"CANCELLED"}
        meta, data = build.load(s.cache_dir)
        if meta["tripod"]:
            self.report({"ERROR"}, "Tripod shots have no depth to scale")
            return {"CANCELLED"}
        raw = float(np.linalg.norm(P[0] - P[1]))
        s.camera_height = self.distance / raw * meta["height_raw"]
        self.report({"INFO"}, f"Scale set: camera height {s.camera_height:.3f} m")
        return {"FINISHED"}


class AT_OT_floor_from_selection(bpy.types.Operator):
    bl_idname = "aether_track.floor_from_selection"
    bl_label = "Floor from Selected Points"
    bl_description = "Select 3 or more tracked points that lie on the ground (Edit Mode on AT_Points)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        import numpy as np
        P, pts = _selected_points(context)
        if P is None or len(P) < 3:
            self.report({"ERROR"}, "Select at least three ground points on AT_Points (Tab into Edit Mode)")
            return {"CANCELLED"}
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c)
        build.apply_floor(context, Vt[-1], c)
        self.report({"INFO"}, "Floor set from selection")
        return {"FINISHED"}


class AT_OT_export(bpy.types.Operator):
    bl_idname = "aether_track.export"
    bl_label = "Export Camera"
    bl_description = "Export the solved camera (with animation, in world space) for other 3D apps"
    bl_options = {"REGISTER"}

    format: EnumProperty(name="Format", items=[("FBX", "FBX", ""), ("ABC", "Alembic", ""), ("USD", "USD", "")])
    filepath: StringProperty(subtype="FILE_PATH")

    def invoke(self, context, event):
        ext = {"FBX": ".fbx", "ABC": ".abc", "USD": ".usdc"}[self.format]
        base = os.path.splitext(bpy.path.abspath(bpy.data.filepath))[0] if bpy.data.filepath else \
            os.path.join(os.path.expanduser("~"), "tracked_camera")
        self.filepath = base + "_camera" + ext
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        cam = bpy.data.objects.get("AT_Camera")
        if cam is None:
            self.report({"ERROR"}, "Track a video first")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        keep = list(context.selected_objects)
        for ob in keep:
            ob.select_set(False)
        sel = [cam] + [o for o in (bpy.data.objects.get("AT_Points"),) if o is not None and self.format != "FBX"]
        for ob in sel:
            ob.select_set(True)
        context.view_layer.objects.active = cam
        sc = context.scene
        try:
            if self.format == "FBX":
                bpy.ops.export_scene.fbx(filepath=self.filepath, use_selection=True, object_types={"CAMERA"},
                                         bake_anim=True, bake_anim_use_all_actions=False,
                                         bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0.0)
            elif self.format == "ABC":
                bpy.ops.wm.alembic_export(filepath=self.filepath, selected=True, start=sc.frame_start,
                                          end=sc.frame_end)
            else:
                bpy.ops.wm.usd_export(filepath=self.filepath, selected_objects_only=True, export_animation=True)
        finally:
            for ob in sel:
                ob.select_set(False)
            for ob in keep:
                ob.select_set(True)
        self.report({"INFO"}, f"Exported {os.path.basename(self.filepath)}")
        return {"FINISHED"}


class AT_OT_view(bpy.types.Operator):
    bl_idname = "aether_track.view"
    bl_label = "Look Through Camera"
    bl_description = "View the scene through the solved camera, over the footage"

    def execute(self, context):
        cam = bpy.data.objects.get("AT_Camera")
        if cam is None:
            return {"CANCELLED"}
        context.scene.camera = cam
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
        return {"FINISHED"}


class AT_OT_clear(bpy.types.Operator):
    bl_idname = "aether_track.clear"
    bl_label = "Remove Track"
    bl_description = "Delete the tracked camera, points and floor from the scene (the cache stays on disk)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        for name in ("AT_Camera", "AT_Points", "AT_Floor", "AT_Solve", "AT_Scene"):
            ob = bpy.data.objects.get(name)
            if ob is not None:
                bpy.data.objects.remove(ob)
        s = context.scene.aether_track
        s.cache_dir, s.result, s.status, s.progress = "", "", "", 0.0
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

class AT_PT_track(bpy.types.Panel):
    bl_label = "Aether Track"
    bl_idname = "AT_PT_track"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("track")
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("track", context)

    def draw_header(self, context):
        self.layout.label(text="", icon_value=ui_icon.icon("track"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_track
        box = L.box()
        col = box.column(align=True)
        col.prop(s, "video", text="")
        col.row(align=True).prop(s, "quality", expand=True)
        box.separator(factor=0.3)
        if s.running:
            row = box.row()
            row.scale_y = 1.5
            row.progress(factor=s.progress, text=s.status or "Working…")
            preset_ui.hint(box, "Esc to cancel")
        else:
            row = preset_ui.go_row(box)
            preset_ui.go(row, "aether_track.track", "Track Camera" if s.video else "Choose Video & Track",
                         "TRACKING")
            if s.result:
                row.operator("aether_track.clear", text="", icon="TRASH")
            elif s.status:
                box.label(text=s.status, icon="ERROR" if "fail" in s.status.lower() or "not" in s.status.lower()
                          else "INFO")

        col = preset_ui.section_split(L, "aether_track_options", "Camera & Lens", "OUTLINER_OB_CAMERA",
                                      closed=True)
        if col is not None:
            col.prop(s, "motion")
            col.prop(s, "lens_mode")
            if s.lens_mode == "KNOWN":
                sub = col.column(align=True)
                sub.prop(s, "focal_mm")
                sub.prop(s, "sensor_mm", text="Sensor")
            col.prop(s, "refine")
            sub = col.column()
            sub.active = s.refine
            sub.prop(s, "rolling_shutter")
            if s.rolling_shutter == "MANUAL":
                sub.prop(s, "readout")
            col.prop(s, "use_range")
            if s.use_range:
                sub = col.column(align=True)
                sub.prop(s, "range_start")
                sub.prop(s, "range_end")
            col.prop(s, "add_floor")

        if not s.result:
            return
        meta = json.loads(s.result)
        rms = meta["rms"]
        icon = "CHECKMARK" if rms < 0.6 else ("INFO" if rms < 1.2 else "ERROR")
        header, body = L.panel("aether_track_result", default_closed=False)
        header.label(text=f"Solve Error  {rms:.3f} px", icon=icon)
        if body is not None:
            box = body.box()
            g = box.grid_flow(columns=2, even_columns=True)
            if meta.get("zoom"):
                g.label(text=f"Zoom  {meta['focal_min_mm']:.1f}-{meta['focal_max_mm']:.1f} mm")
            else:
                g.label(text=f"Lens  {meta['focal_mm']:.2f} mm")
            g.label(text="Tripod" if meta["tripod"] else "Moving camera")
            g.label(text=f"{meta['solved']}/{meta['frames']} frames")
            g.label(text=f"{meta['points']} points")
            g.label(text=f"{meta['keyframes']} keyframes")
            g.label(text=f"{meta['time_total']:.1f} s")
            rs = meta.get("rolling_shutter", 0.0)
            g.label(text=f"Rolling shutter  {rs:+.2f}" if rs else "Global shutter")
            if not meta["tripod"]:
                box.label(text="Floor detected" if meta["floor"] else "No floor found: set it from points",
                          icon="CHECKMARK" if meta["floor"] else "ERROR")

        col = preset_ui.section_split(L, "aether_track_scale", "Scale & Orientation", "EMPTY_ARROWS")
        if col is not None:
            if meta["tripod"]:
                col.prop(s, "tripod_scale")
            else:
                col.prop(s, "camera_height")
                row = col.row(align=True)
                row.operator("aether_track.set_distance", icon="DRIVER_DISTANCE")
                row.operator("aether_track.floor_from_selection", text="Floor from Points", icon="MESH_GRID")
            row = col.row(align=True, heading="Points")
            row.prop(s, "show_points", text="", icon="HIDE_OFF" if s.show_points else "HIDE_ON")
            row.prop(s, "point_size", text="Size")
            if bpy.data.objects.get("AT_Floor") is not None:
                col.prop(s, "floor_size")
        row = L.row(align=True)
        row.operator("aether_track.view", icon="VIEW_CAMERA")
        row.operator_menu_enum("aether_track.export", "format", text="Export", icon="EXPORT")


classes = (AT_Settings, AT_OT_track, AT_OT_set_distance, AT_OT_floor_from_selection, AT_OT_export, AT_OT_view,
           AT_OT_clear, AT_PT_track)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_track = bpy.props.PointerProperty(type=AT_Settings)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    del bpy.types.Scene.aether_track
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    ui_icon.unload()
