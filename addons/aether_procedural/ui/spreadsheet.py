"""Interactive Geometry Spreadsheet & Performance Monitor panels + Cancel Cook operator."""

import bpy
import numpy as np

from .. import cook
from . import panels, util


def _target_node(context):
    """Return (tree, node, entry) for the active node (or display node) in the active network."""
    _, tree = panels.active_network(context)
    if tree is None:
        return None, None, None
    n = tree.nodes.active
    if n is None or not hasattr(n, "cook"):
        n = cook.display_node(tree)
    if n is None:
        return tree, None, None
    return tree, n, cook.entry(n)


def _fmt_val(v):
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.3f}"
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return _fmt_val(v.item())
        return "(" + ", ".join(_fmt_val(x) for x in v.reshape(-1)[:4]) + ")"
    return str(v)[:18]


def _attr_summary(arr):
    a = np.asarray(arr)
    if a.size == 0:
        return "empty"
    if a.dtype == object:
        u = len(set(a.reshape(-1).tolist()[:500]))
        return f"str ({u} unique)"
    if a.dtype == bool:
        return f"{int(a.sum())}/{a.size} true"
    f = a.astype(np.float64)
    return f"min={f.min():.3g}  max={f.max():.3g}  avg={f.mean():.3g}"


def collect_spreadsheet(geo, elem="point", group_filter="", attr_filter="", sort_col="", sort_desc=False,
                        start=0, limit=25):
    """Build a structured dict of spreadsheet rows, columns, and stats (also used by headless tests)."""
    if geo is None:
        return {"count": 0, "columns": [], "rows": [], "stats": {}, "groups": [], "volumes": []}
    elem = elem if elem in ("point", "prim", "vertex", "detail") else "point"
    n = geo.count(elem)
    attrs = {}
    if elem == "point":
        attrs["P"] = geo.P
    for k, v in geo.attrs(elem).items():
        attrs[k] = v
    # Filter attribute names
    flt = (attr_filter or "").strip().lower()
    cols = [k for k in attrs if not flt or flt in k.lower()]
    # Build row index set
    if elem == "detail":
        indices = np.array([0], np.int64) if cols else np.zeros(0, np.int64)
    else:
        indices = np.arange(n, dtype=np.int64)
        gf = (group_filter or "").strip()
        if gf:
            gdict = geo.pgroups if elem == "point" else (geo.rgroups if elem == "prim" else {})
            if gf in gdict:
                indices = indices[np.asarray(gdict[gf], bool)]
    # Sort rows if requested
    sc = (sort_col or "").strip()
    if sc and elem != "detail" and len(indices) > 1:
        if sc in ("#", "id", "index"):
            if sort_desc:
                indices = indices[::-1]
        elif sc in attrs:
            a = np.asarray(attrs[sc])
            if len(a) >= n:
                sub = a[indices]
                if sub.ndim > 1:
                    key = np.linalg.norm(sub.astype(np.float64), axis=1)
                elif sub.dtype == object:
                    key = np.array([str(x) for x in sub])
                else:
                    key = sub
                order = np.argsort(key, kind="stable")
                if sort_desc:
                    order = order[::-1]
                indices = indices[order]
    total_filtered = len(indices)
    s0 = max(0, min(int(start), max(0, total_filtered - 1))) if total_filtered else 0
    page = indices[s0:s0 + max(1, int(limit))]
    rows = []
    for idx in page.tolist():
        vals = []
        for c in cols:
            a = attrs[c]
            if elem == "detail":
                vals.append(_fmt_val(a))
            elif idx < len(a):
                vals.append(_fmt_val(a[idx]))
            else:
                vals.append("-")
        rows.append((idx, vals))
    stats = {c: _attr_summary(attrs[c]) for c in cols[:8]}
    groups = sorted(geo.pgroups.keys() if elem == "point" else (geo.rgroups.keys() if elem == "prim" else []))
    return {
        "count": total_filtered,
        "total": n,
        "start": s0,
        "columns": cols,
        "rows": rows,
        "stats": stats,
        "groups": groups,
        "volumes": sorted(geo.volumes.keys()),
    }


# --------------------------------------------------------------------- Spreadsheet pane
MARKER = ".apr_spreadsheet"
_AXES = {2: ("x", "y"), 3: ("x", "y", "z"), 4: ("x", "y", "z", "w")}
CLASS_LABEL = (("point", "Points"), ("vertex", "Vertices"), ("prim", "Primitives"), ("detail", "Detail"))


def marker():
    t = bpy.data.texts.get(MARKER)
    if t is None:
        t = bpy.data.texts.new(MARKER)
        t.use_fake_user = True
    return t


def is_sheet_pane(context):
    sp = context.space_data
    return (sp is not None and sp.type == "PROPERTIES" and sp.use_pin_id and sp.pin_id is not None
            and sp.pin_id.name == MARKER)


def _raw(geo, elem, name):
    if elem == "point" and name == "P":
        return geo.P
    return geo.attrs(elem).get(name)


def sheet_columns(geo, elem, names):
    """[(header, attribute, component or None)] with vectors split into one column per component."""
    out = []
    for name in names:
        a = _raw(geo, elem, name)
        a = np.asarray(a) if a is not None else None
        width = 1
        if a is not None and a.dtype != object:
            if elem == "detail":
                width = a.size if 1 < a.size <= 4 else 1
            elif a.ndim > 1:
                width = min(a.shape[1], 4)
        if width == 1:
            out.append((name, name, None))
        else:
            axes = _AXES.get(width, tuple(str(i) for i in range(width)))
            out.extend((f"{name}[{ax}]", name, i) for i, ax in enumerate(axes))
    return out


def _cell(geo, elem, name, comp, idx):
    a = _raw(geo, elem, name)
    if a is None:
        return "-"
    a = np.asarray(a)
    if elem == "detail":
        v = a.reshape(-1)[comp] if comp is not None else (a.item() if a.size == 1 else a)
    else:
        if idx >= len(a):
            return "-"
        v = a[idx] if comp is None else a[idx][comp]
    return _fmt_val(v)


def _network_elsewhere(context):
    """A spreadsheet in another window or workspace follows the last network edited, else any open one."""
    from . import overlay
    tree = bpy.data.node_groups.get(overlay._LAST_ACTIVE.get("tree", ""))
    if tree is not None and tree.bl_idname == panels.TREE:
        return tree
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "NODE_EDITOR":
                s = a.spaces.active
                if s.tree_type == panels.TREE and s.edit_tree is not None:
                    return s.edit_tree
    return None


def _sheet_target(context):
    """The node the spreadsheet shows: the selected node of the network, else its display node."""
    _, tree = panels.active_network(context)
    if tree is None:
        tree = _network_elsewhere(context)
    if tree is None:
        return None, None
    n = tree.nodes.active
    if n is None or not hasattr(n, "cook") or not n.select:
        n = cook.display_node(tree) or (n if n is not None and hasattr(n, "cook") else None)
    return tree, n


def draw_sheet(layout, context):
    sc = context.scene
    tree, n = _sheet_target(context)
    if tree is None:
        layout.label(text="No Aether Procedural network", icon="INFO")
        return
    if n is None:
        layout.label(text=f"{tree.apr_path}: select a node", icon="INFO")
        return
    e = cook.entry(n)
    g = e.geo if e is not None else None

    head = layout.row(align=True)
    head.label(text=f"{tree.apr_path.rstrip('/')}/{n.name}", icon="NODE")
    if e is not None and e.ms:
        sub = head.row()
        sub.alignment = "RIGHT"
        sub.enabled = False
        sub.label(text=f"{e.ms:.1f} ms")
    head.operator("aether_procedural.spreadsheet_popup", text="", icon="WINDOW")
    if g is None:
        layout.label(text="Not cooked yet" if e is None or not e.error else e.error.splitlines()[0],
                     icon="ERROR" if e is not None and e.error else "INFO")
        return

    tabs = layout.row(align=True)
    tabs.scale_y = 1.15
    for cls, label in CLASS_LABEL:
        num = g.count(cls)
        tabs.prop_enum(sc, "apr_ss_class", cls, text=label if cls == "detail" else f"{label}  {num:,}")

    row = layout.row(align=True)
    row.prop(sc, "apr_ss_attr_filter", text="", icon="VIEWZOOM", placeholder="Attributes")
    if sc.apr_ss_class in ("point", "prim"):
        row.prop(sc, "apr_ss_group_filter", text="", icon="GROUP_VERTEX", placeholder="Group")

    elem = sc.apr_ss_class
    data = collect_spreadsheet(g, elem=elem, group_filter=sc.apr_ss_group_filter,
                               attr_filter=sc.apr_ss_attr_filter, sort_col=sc.apr_ss_sort_col,
                               sort_desc=sc.apr_ss_sort_desc, start=sc.apr_ss_start, limit=sc.apr_ss_limit)
    cols = sheet_columns(g, elem, data["columns"])
    if not cols:
        layout.label(text="No attributes on " + dict(CLASS_LABEL)[elem].lower(), icon="INFO")
        return

    scale = context.preferences.view.ui_scale * context.preferences.system.pixel_size
    region_w = context.region.width if context.region else 600
    fit = max(2, int((region_w - 70 * scale) / (78 * scale)))
    c0 = min(sc.apr_ss_col_start, max(0, len(cols) - fit))
    shown = cols[c0:c0 + fit]

    nav = layout.row(align=True)
    nav.label(text=f"{data['start']:,}-{data['start'] + len(data['rows']) - 1:,} of {data['count']:,}"
              if data["rows"] else "0 rows")
    sub = nav.row(align=True)
    sub.alignment = "RIGHT"
    for icon, delta in (("TRIA_UP_BAR", -10 ** 9), ("TRIA_UP", -sc.apr_ss_limit), ("TRIA_DOWN", sc.apr_ss_limit)):
        sub.operator("aether_procedural.ss_page", text="", icon=icon).rows = delta
    sub.separator()
    if len(cols) > fit:
        sub.operator("aether_procedural.ss_page", text="", icon="TRIA_LEFT").cols = -1
        sub.label(text=f"{c0 + 1}-{c0 + len(shown)}/{len(cols)}")
        sub.operator("aether_procedural.ss_page", text="", icon="TRIA_RIGHT").cols = 1

    box = layout.box()
    table = box.column(align=True)
    hdr = table.row(align=True)
    idx_col = hdr.row(align=True)
    idx_col.ui_units_x = 3
    sorted_by = sc.apr_ss_sort_col
    arrow = "TRIA_DOWN" if sc.apr_ss_sort_desc else "TRIA_UP"
    idx_col.operator("aether_procedural.ss_sort", text="#", icon=arrow if sorted_by == "#" else "NONE").col = "#"
    for header, name, _comp in shown:
        on = sorted_by == name and _comp in (None, 0)
        hdr.operator("aether_procedural.ss_sort", text=header, icon=arrow if on else "NONE").col = name
    for idx, _vals in data["rows"]:
        r = table.row(align=True)
        c = r.row(align=True)
        c.ui_units_x = 3
        c.enabled = False
        c.label(text=str(idx))
        for _header, name, comp in shown:
            r.label(text=_cell(g, elem, name, comp, idx))
    if data["groups"] or data["volumes"]:
        foot = layout.column(align=True)
        foot.enabled = False
        if data["groups"]:
            foot.label(text="Groups: " + ", ".join(data["groups"][:10]), icon="GROUP_VERTEX")
        if data["volumes"]:
            foot.label(text="Volumes: " + ", ".join(data["volumes"][:8]), icon="VOLUME_DATA")


class APR_PT_spreadsheet(bpy.types.Panel):
    """Geometry Spreadsheet pane: points, vertices, primitives and detail of the selected node"""
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Tool"
    bl_label = "Geometry Spreadsheet"
    bl_order = 0
    bl_options = {"HIDE_HEADER"}

    @classmethod
    def poll(cls, context):
        return is_sheet_pane(context)

    def draw(self, context):
        draw_sheet(self.layout, context)


class APR_OT_ss_sort(bpy.types.Operator):
    """Sort by this column (click again to reverse, a third time for natural order)"""
    bl_idname = "aether_procedural.ss_sort"
    bl_label = "Sort Column"
    bl_options = {"INTERNAL"}
    col: bpy.props.StringProperty()

    def execute(self, context):
        sc = context.scene
        if sc.apr_ss_sort_col != self.col:
            sc.apr_ss_sort_col, sc.apr_ss_sort_desc = self.col, False
        elif not sc.apr_ss_sort_desc:
            sc.apr_ss_sort_desc = True
        else:
            sc.apr_ss_sort_col, sc.apr_ss_sort_desc = "", False
        return {"FINISHED"}


class APR_OT_ss_page(bpy.types.Operator):
    """Scroll the spreadsheet by a page of rows or by one column"""
    bl_idname = "aether_procedural.ss_page"
    bl_label = "Scroll Spreadsheet"
    bl_options = {"INTERNAL"}
    rows: bpy.props.IntProperty()
    cols: bpy.props.IntProperty()

    def execute(self, context):
        sc = context.scene
        sc.apr_ss_start = max(0, sc.apr_ss_start + self.rows)
        sc.apr_ss_col_start = max(0, sc.apr_ss_col_start + self.cols)
        return {"FINISHED"}


class APR_OT_spreadsheet_pane(bpy.types.Operator):
    """Show the Geometry Spreadsheet pane under the scene view (adds it back if it was closed)"""
    bl_idname = "aether_procedural.spreadsheet_pane"
    bl_label = "Geometry Spreadsheet Pane"

    def execute(self, context):
        from . import workspace
        if workspace.sheet_area(context.screen) is not None:
            self.report({"INFO"}, "The Geometry Spreadsheet is already open in this layout")
            return {"CANCELLED"}
        if not workspace.ensure_sheet_pane(context.window, force=True):
            bpy.ops.aether_procedural.spreadsheet_window("INVOKE_DEFAULT")
        return {"FINISHED"}


class APR_OT_spreadsheet_here(bpy.types.Operator):
    """Turn this area into a Geometry Spreadsheet (switch it back with the editor type menu)"""
    bl_idname = "aether_procedural.spreadsheet_here"
    bl_label = "Geometry Spreadsheet Here"

    @classmethod
    def poll(cls, context):
        return context.area is not None and not is_sheet_pane(context)

    def execute(self, context):
        from . import workspace
        workspace.make_sheet(context.window, context.area)
        return {"FINISHED"}


class APR_OT_spreadsheet_window(bpy.types.Operator):
    """Open a Geometry Spreadsheet in its own window that you can move and resize anywhere"""
    bl_idname = "aether_procedural.spreadsheet_window"
    bl_label = "Geometry Spreadsheet Window"

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        from . import workspace
        wm = context.window_manager
        area = context.area or max(context.screen.areas, key=lambda a: a.width * a.height)
        before = {w.as_pointer() for w in wm.windows}
        region = next((r for r in area.regions if r.type == "WINDOW"), None)
        try:
            with context.temp_override(area=area, region=region):
                bpy.ops.screen.area_dupli("INVOKE_DEFAULT")
        except RuntimeError as e:
            self.report({"WARNING"}, f"Could not open a new window: {e}")
            return {"CANCELLED"}
        win = next((w for w in wm.windows if w.as_pointer() not in before), None)
        if win is None or not win.screen.areas:
            return {"CANCELLED"}
        workspace.make_sheet(win, win.screen.areas[0])
        return {"FINISHED"}


def _menu_entries(self, context):
    lay = self.layout
    lay.separator()
    lay.operator(APR_OT_spreadsheet_here.bl_idname, icon="SPREADSHEET")
    lay.operator(APR_OT_spreadsheet_window.bl_idname, icon="WINDOW")


_MENUS = ("TOPBAR_MT_window", "INFO_MT_area")


class APR_OT_spreadsheet_popup(bpy.types.Operator):
    """Open a wide floating Geometry Spreadsheet inspector for the active geometry node (Ctrl+Shift+S)"""
    bl_idname = "aether_procedural.spreadsheet_popup"
    bl_label = "Geometry Spreadsheet"

    @classmethod
    def poll(cls, context):
        return panels.active_network(context)[1] is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=760)

    def draw(self, context):
        draw_sheet(self.layout, context)

    def execute(self, context):
        return {"FINISHED"}


# --------------------------------------------------------------------- Performance Monitor
class APR_OT_perf_jump(bpy.types.Operator):
    """Select and focus this node in the active Aether Procedural network editor"""
    bl_idname = "aether_procedural.perf_jump"
    bl_label = "Jump to Node"
    bl_options = {"INTERNAL"}
    node_name: bpy.props.StringProperty(description="Name of the node to select and focus")
    tree_name: bpy.props.StringProperty(description="Name of the node tree containing the target node")

    def execute(self, context):
        sp, tree = panels.active_network(context)
        t = bpy.data.node_groups.get(self.tree_name) if self.tree_name else tree
        if t is None:
            return {"CANCELLED"}
        n = t.nodes.get(self.node_name)
        if n is None:
            return {"CANCELLED"}
        for x in t.nodes:
            x.select = (x == n)
        t.nodes.active = n
        if sp is not None and sp.edit_tree != t:
            try:
                sp.node_tree = t
            except Exception:
                pass
        return {"FINISHED"}


class APR_OT_cancel_cook(bpy.types.Operator):
    """Request cancellation of a currently running heavy cook"""
    bl_idname = "aether_procedural.cancel_cook"
    bl_label = "Cancel Cook"

    def execute(self, context):
        cook.request_cancel()
        self.report({"WARNING"}, "Requested cook cancellation")
        return {"FINISHED"}


class APR_PT_performance(bpy.types.Panel):
    """Performance Monitor: per-node cook times, bottleneck breakdown, and canvas heat overlay toggle"""
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "HEADER"
    bl_label = "Performance Monitor"

    @classmethod
    def poll(cls, context):
        return panels.active_network(context)[1] is not None

    def draw(self, context):
        lay = self.layout
        lay.ui_units_x = 14
        sc = context.scene
        _, tree = panels.active_network(context)

        top = lay.row(align=True)
        top.prop(sc, "apr_show_perf", text="Canvas Heat Badges", icon="TIME")
        top.operator("aether_procedural.recook", text="Profile", icon="FILE_REFRESH")
        if cook.STATE.get("cooking"):
            lay.operator("aether_procedural.cancel_cook", text="Cancel Cook", icon="CANCEL")

        rows = cook.cook_profile(tree)
        total = sum(r[1] for r in rows)
        lay.label(text=f"Network total: {total:.1f} ms  ({len(rows)} cooked nodes)")
        if not rows:
            lay.label(text="Cook the network to see timings", icon="INFO")
            return

        box = lay.box()
        col = box.column(align=True)
        for n, ms, cooks, err, pts, prims in rows[:12]:
            pct = (100.0 * ms / total) if total > 1e-6 else 0.0
            r = col.row(align=True)
            icon = "ERROR" if err else ("SORTTIME" if ms >= 30.0 else "NODE")
            op = r.operator("aether_procedural.perf_jump", text=f"{n.name}", icon=icon, emboss=False)
            op.node_name = n.name
            op.tree_name = n.id_data.name
            r.label(text=f"{ms:.1f} ms ({pct:.0f}%)")


CLASSES = (
    APR_PT_spreadsheet,
    APR_OT_ss_sort,
    APR_OT_ss_page,
    APR_OT_spreadsheet_pane,
    APR_OT_spreadsheet_here,
    APR_OT_spreadsheet_window,
    APR_OT_spreadsheet_popup,
    APR_OT_perf_jump,
    APR_OT_cancel_cook,
    APR_PT_performance,
)


def register():
    for name in _MENUS:
        menu = getattr(bpy.types, name, None)
        if menu is not None:
            menu.append(_menu_entries)
    bpy.types.Scene.apr_ss_class = bpy.props.EnumProperty(
        name="Class",
        description="Geometry domain inspected in the Geometry Spreadsheet (Points, Primitives, Vertices, or Detail)",
        items=[("point", "Pts", "Point attributes"), ("prim", "Prims", "Primitive attributes"),
               ("vertex", "Verts", "Vertex / corner attributes"), ("detail", "Detail", "Detail attributes")],
        default="point",
    )
    bpy.types.Scene.apr_ss_attr_filter = bpy.props.StringProperty(
        name="Attribute Filter", default="",
        description="Filter spreadsheet columns by substring match on attribute name",
    )
    bpy.types.Scene.apr_ss_group_filter = bpy.props.StringProperty(
        name="Group Filter", default="",
        description="Show only rows belonging to this point or primitive group",
    )
    bpy.types.Scene.apr_ss_sort_col = bpy.props.StringProperty(
        name="Sort Column", default="",
        description="Attribute name to sort spreadsheet rows by (empty = natural index order)",
    )
    bpy.types.Scene.apr_ss_sort_desc = bpy.props.BoolProperty(
        name="Descending", default=False,
        description="Sort spreadsheet rows in descending order instead of ascending",
    )
    bpy.types.Scene.apr_ss_start = bpy.props.IntProperty(
        name="Start Row", default=0, min=0,
        description="First row index shown on the current spreadsheet page",
    )
    bpy.types.Scene.apr_ss_limit = bpy.props.IntProperty(
        name="Rows", default=100, min=5, max=500,
        description="Maximum number of rows displayed per spreadsheet page",
    )
    bpy.types.Scene.apr_ss_col_start = bpy.props.IntProperty(
        name="First Column", default=0, min=0,
        description="First attribute column shown when the table is wider than the pane",
    )
    bpy.types.Scene.apr_show_perf = bpy.props.BoolProperty(
        name="Cook-Time Heat Overlay", default=False,
        description="Display color-coded millisecond cook-time pills beside cooked nodes on the network canvas",
    )


def unregister():
    for name in _MENUS:
        menu = getattr(bpy.types, name, None)
        if menu is not None:
            try:
                menu.remove(_menu_entries)
            except ValueError:
                pass
    for attr in ("apr_ss_class", "apr_ss_attr_filter", "apr_ss_group_filter", "apr_ss_sort_col",
                 "apr_ss_sort_desc", "apr_ss_start", "apr_ss_limit", "apr_ss_col_start", "apr_show_perf"):
        try:
            delattr(bpy.types.Scene, attr)
        except AttributeError:
            pass
