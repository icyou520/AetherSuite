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


def draw_spreadsheet_ui(layout, context, max_cols=5):
    sc = context.scene
    tree, n, e = _target_node(context)
    if tree is None:
        layout.label(text="No active Aether Procedural network", icon="INFO")
        return
    if n is None:
        layout.label(text="Select a geometry node to inspect geometry", icon="INFO")
        return
    hdr = layout.row(align=True)
    hdr.label(text=f"{n.name} ({n.bl_label})", icon="SPREADSHEET")
    hdr.operator("aether_procedural.spreadsheet_popup", text="Pop Out", icon="WINDOW")
    if e is None or e.geo is None:
        layout.label(text="Not cooked yet — click Re-Cook", icon="INFO")
        return
    g = e.geo
    summary = f"{g.npoints:,} pts  ·  {g.nprims:,} prims  ·  {g.nverts:,} verts"
    if g.npacked:
        summary += f"  ·  {g.npacked:,} packed"
    if g.nvolumes:
        summary += f"  ·  {g.nvolumes} VDB"
    layout.label(text=summary)

    row = layout.row(align=True)
    row.prop(sc, "apr_ss_class", expand=True)

    f_row = layout.row(align=True)
    f_row.prop(sc, "apr_ss_attr_filter", text="", icon="VIEWZOOM")
    f_row.prop(sc, "apr_ss_group_filter", text="", icon="GROUP_VERTEX")

    s_row = layout.row(align=True)
    s_row.prop(sc, "apr_ss_sort_col", text="Sort")
    s_row.prop(sc, "apr_ss_sort_desc", text="", icon="SORT_DESC" if sc.apr_ss_sort_desc else "SORT_ASC")

    data = collect_spreadsheet(
        g,
        elem=sc.apr_ss_class,
        group_filter=sc.apr_ss_group_filter,
        attr_filter=sc.apr_ss_attr_filter,
        sort_col=sc.apr_ss_sort_col,
        sort_desc=sc.apr_ss_sort_desc,
        start=sc.apr_ss_start,
        limit=sc.apr_ss_limit,
    )

    if data["groups"]:
        layout.label(text="Groups: " + ", ".join(data["groups"][:8]), icon="GROUP_VERTEX")
    if data["volumes"]:
        layout.label(text="VDB Grids: " + ", ".join(data["volumes"][:6]), icon="VOLUME_DATA")

    # Pagination controls
    p_row = layout.row(align=True)
    p_row.prop(sc, "apr_ss_start", text="Row")
    p_row.prop(sc, "apr_ss_limit", text="Show")
    p_row.label(text=f"/ {data['count']:,}")

    cols = data["columns"][:max_cols]
    if not cols:
        layout.label(text="(No attributes in this class)", icon="INFO")
        return

    # Table box
    box = layout.box()
    col_lay = box.column(align=True)
    h = col_lay.row(align=True)
    h.label(text="#")
    for c in cols:
        h.label(text=c)
    for idx, vals in data["rows"]:
        r = col_lay.row(align=True)
        r.label(text=str(idx))
        for val in vals[:max_cols]:
            r.label(text=val)

    # Numeric stats footer
    if data["stats"]:
        sbox = layout.box()
        scol = sbox.column(align=True)
        scol.label(text="Attribute Stats", icon="GRAPH")
        for c in cols[:4]:
            if c in data["stats"]:
                scol.label(text=f"{c}: {data['stats'][c]}")


class APR_PT_spreadsheet(bpy.types.Panel):
    """Interactive Geometry Spreadsheet showing Points, Primitives, Vertices, and Detail attributes"""
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Tool"
    bl_label = "Geometry Spreadsheet"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    @classmethod
    def poll(cls, context):
        return panels.active_network(context)[1] is not None

    def draw(self, context):
        draw_spreadsheet_ui(self.layout, context, max_cols=4)


class APR_OT_spreadsheet_popup(bpy.types.Operator):
    """Open a wide floating Geometry Spreadsheet inspector for the active geometry node (Ctrl+Shift+S)"""
    bl_idname = "aether_procedural.spreadsheet_popup"
    bl_label = "Geometry Spreadsheet"

    @classmethod
    def poll(cls, context):
        return panels.active_network(context)[1] is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=640)

    def draw(self, context):
        draw_spreadsheet_ui(self.layout, context, max_cols=7)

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
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Tool"
    bl_label = "Performance Monitor"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 3

    @classmethod
    def poll(cls, context):
        return panels.active_network(context)[1] is not None

    def draw(self, context):
        lay = self.layout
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
    APR_OT_spreadsheet_popup,
    APR_OT_perf_jump,
    APR_OT_cancel_cook,
    APR_PT_performance,
)


def register():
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
        name="Rows", default=20, min=5, max=100,
        description="Maximum number of rows displayed per spreadsheet page",
    )
    bpy.types.Scene.apr_show_perf = bpy.props.BoolProperty(
        name="Cook-Time Heat Overlay", default=False,
        description="Display color-coded millisecond cook-time pills beside cooked nodes on the network canvas",
    )


def unregister():
    for attr in ("apr_ss_class", "apr_ss_attr_filter", "apr_ss_group_filter", "apr_ss_sort_col",
                 "apr_ss_sort_desc", "apr_ss_start", "apr_ss_limit", "apr_show_perf"):
        try:
            delattr(bpy.types.Scene, attr)
        except AttributeError:
            pass
