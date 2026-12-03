"""Aether network editor behaviour: Tab menu, top-to-bottom wiring, knife cut, flags, info, layout, QOL."""

import math

import bpy
from bpy.props import BoolProperty, FloatVectorProperty, IntProperty, StringProperty

from .. import cook, nodes
from . import overlay, util

SPACING_Y = 100
SPACING_X = 270

# Quick node color swatches
SWATCHES = (
    ("Default", None),
    ("Slate", (0.28, 0.31, 0.36)),
    ("Crimson", (0.62, 0.18, 0.18)),
    ("Amber", (0.68, 0.45, 0.12)),
    ("Olive", (0.32, 0.48, 0.18)),
    ("Teal", (0.14, 0.48, 0.46)),
    ("Cobalt", (0.18, 0.36, 0.65)),
    ("Plum", (0.48, 0.22, 0.56)),
    ("Charcoal", (0.14, 0.15, 0.17)),
)


def _would_cycle(from_node, to_node):
    if from_node == to_node:
        return True
    seen = {from_node.name}
    stack = [from_node]
    while stack:
        cur = stack.pop()
        for s in cur.inputs:
            for l in s.links:
                if not cook.link_ok(l):
                    continue
                up = l.from_node
                if up == to_node:
                    return True
                if up.name not in seen:
                    seen.add(up.name)
                    stack.append(up)
    return False


def _clear_drag():
    d = overlay.DRAG_STATE
    d["mode"] = None
    d["snap"] = None
    d["cut_links"] = set()
    d["drop_link"] = None


# --------------------------------------------------------------------- Tab menu
def _pack_columns(sections, max_cols=4):
    """Pack [(title, items)] vertically into at most `max_cols` balanced columns so the menu stays on screen."""
    if not sections:
        return []
    ncols = min(max_cols, len(sections))
    cols = [[] for _ in range(ncols)]
    heights = [0] * ncols
    for title, items in sections:
        idx = min(range(ncols), key=lambda i: heights[i])
        cols[idx].append((title, items))
        heights[idx] += len(items) + 2
    return [c for c in cols if c]


class APR_MT_tab(bpy.types.Menu):
    """Tab menu: start typing to search every node"""
    bl_idname = "APR_MT_tab"
    bl_label = "Tab Menu"
    bl_options = {"SEARCH_ON_KEY_PRESS"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def draw(self, context):
        sp = util.apr_editor(context)
        ctx = sp.edit_tree.apr_context if sp else "GEO"
        cats = nodes.by_context(ctx)
        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"
        order = ["Object", "Objects", "Forces", "Solvers", "Aether Solvers", "Blender Solvers",
                 "Generate", "Terrain", "Modify", "Polygon", "Curve", "Deform", "Volume",
                 "Attribute", "Group", "Point", "Copy", "Utility",
                 "Import", "Blender", "Dynamics", "Fields", "Aether", "Code", "Aether Assets", "Misc"]
        sections = []
        for cat in sorted(cats, key=lambda c: order.index(c) if c in order else 99):
            sections.append((cat, [("NODE", c) for c in cats[cat]]))
        if ctx == "GEO":
            from .. import assets
            saved_assets = assets.list_assets()
            if saved_assets:
                sections.append(("Aether Assets", [("ASSET", h) for h in saved_assets]))
        if ctx == "SCENE":
            sections.append(("Primitives", [("SCENE", c) for c in starter_nodes()]))
            sections.append(("From Blender", [
                ("OBJ_RAW", ("Selected Objects", "OBJECT_DATA", "APR_GEO_objectimport")),
                ("OBJ_RAW", ("File", "FILE_3D", "APR_GEO_file")),
            ]))

        # Pack vertically into balanced columns (max 4 wide) so all categories stay visible on screen
        row = layout.row()
        for col_secs in _pack_columns(sections, max_cols=4):
            col = row.column()
            for si, (title, entries) in enumerate(col_secs):
                if si > 0:
                    col.separator()
                col.label(text=title)
                for kind, payload in entries:
                    if kind == "NODE":
                        op = col.operator("aether_procedural.add_node", text=payload.bl_label,
                                          icon=getattr(payload, "bl_icon", "NODE"))
                        op.type = payload.bl_idname
                    elif kind == "ASSET":
                        aname, apath = payload
                        col.operator("aether_procedural.add_asset", text=aname, icon="ASSET_MANAGER").filepath = apath
                    elif kind == "SCENE":
                        op = col.operator("aether_procedural.add_object", text=payload.bl_label,
                                          icon=getattr(payload, "bl_icon", "NODE"))
                        op.node_type = payload.bl_idname
                    else:
                        lbl, ico, sid = payload
                        col.operator("aether_procedural.add_object", text=lbl, icon=ico).node_type = sid


def starter_nodes():
    """Generator nodes (no inputs): at scene level each becomes '<name>_object' with that node inside."""
    return [c for c in nodes.by_context("GEO").get("Generate", []) if not c.INPUTS]


def node_class(idname):
    return next((c for c in nodes.classes() if c.bl_idname == idname), None)


def rename_node(n, name):
    from ..trees import child_path
    n.name = name
    if n.child is not None:
        n.child.name = n.child.apr_path = child_path(n.id_data, n.name)


def add_object(tree, geo_type, picks=(), location=(0.0, 0.0)):
    """One Geometry node per picked Blender object (Object Import inside), or one '<node>_object' node."""
    from ..trees import base_name, unique_name
    label = node_class(geo_type).bl_label
    made = []
    for k, src in enumerate(list(picks) or [None]):
        geo = tree.nodes.new("APR_SCN_geo")
        base = base_name(src.name) if src is not None else base_name(label) + "_object"
        rename_node(geo, unique_name(tree, base or "geo"))
        geo.location = (location[0], location[1] - k * 90)
        inner = geo.child.nodes.new(geo_type)
        inner.location = (0, 0)
        if src is not None:
            inner.object = src
            inner.transform = "WORLD"
            try:
                src.hide_set(True)
            except RuntimeError:
                pass
        inner.flag_display = inner.flag_render = True
        made.append(geo)
    return made


def node_help_text(cls):
    """Build a concise tooltip string for a node class."""
    if cls is None:
        return ""
    doc = " ".join((cls.__doc__ or "").split())
    parts = [doc] if doc else [cls.bl_label]
    cat = getattr(cls, "CATEGORY", "")
    ins = [x[0] if isinstance(x, tuple) else x for x in getattr(cls, "INPUTS", ())]
    meta = []
    if cat:
        meta.append(f"Category: {cat}")
    if ins:
        meta.append("Inputs: " + ", ".join(ins))
    if getattr(cls, "CHILD", None):
        meta.append(f"Contains {cls.CHILD} network (press I to dive inside)")
    if meta:
        parts.append(" | ".join(meta))
    return "\n".join(parts)


class APR_OT_add_object(bpy.types.Operator):
    """Add a Geometry object with this node already inside (object-level starter tools)"""
    bl_idname = "aether_procedural.add_object"
    bl_label = "Add Object"
    bl_options = {"REGISTER", "UNDO"}
    node_type: StringProperty(description="geometry node type to place inside the new Geometry object")

    @classmethod
    def description(cls, context, properties):
        if properties.node_type == "APR_GEO_objectimport":
            return "Wrap the currently selected 3D Viewport object(s) in Geometry nodes (live-linked via Object Import; originals are hidden, not deleted)"
        c = node_class(properties.node_type)
        if c is None:
            return cls.__doc__
        doc = " ".join((c.__doc__ or "").split())
        return f"Create a /scene Geometry container with a {c.bl_label} node inside.\n{doc}"

    @classmethod
    def poll(cls, context):
        sp = util.apr_editor(context)
        return sp is not None and sp.edit_tree.apr_context == "SCENE"

    def invoke(self, context, event):
        sp = util.apr_editor(context)
        if context.region and context.region.type == "WINDOW":
            sp.cursor_location_from_region(event.mouse_region_x, event.mouse_region_y)
        return self.execute(context)

    def execute(self, context):
        sp = util.apr_editor(context)
        tree = sp.edit_tree
        if node_class(self.node_type) is None:
            self.report({"ERROR"}, f"Unknown node type {self.node_type}")
            return {"CANCELLED"}
        picks = []
        if self.node_type == "APR_GEO_objectimport":
            picks = [o for o in context.selected_objects
                     if o.type in ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD")
                     and not o.get("apr_managed") and not o.get("apr_carrier")]
            if not picks and context.active_object is not None and not context.active_object.get("apr_managed"):
                picks = [context.active_object]
            if not picks:
                self.report({"WARNING"}, "Select one or more objects in the 3D Viewport first")
                return {"CANCELLED"}
        for o in tree.nodes:
            o.select = False
        made = add_object(tree, self.node_type, picks, tuple(sp.cursor_location))
        tree.nodes.active = made[-1]
        made[-1].select = True
        if picks:
            self.report({"INFO"}, f"Wrapped {len(picks)} object(s); the originals are hidden, not deleted")
        cook.schedule(tree)
        return {"FINISHED"}


def _free_spot(tree, x, y, skip):
    """Shift horizontally in SPACING_X steps if another node already sits at (x, y)."""
    for _ in range(12):
        hit = any(o != skip and abs(o.location.x - x) < 120 and abs(o.location.y - y) < 50 for o in tree.nodes)
        if not hit:
            return x, y
        x += SPACING_X
    return x, y


class APR_OT_add_node(bpy.types.Operator):
    """Add a node top-to-bottom. With a node selected it is wired below it and takes the display flag"""
    bl_idname = "aether_procedural.add_node"
    bl_label = "Add Node"
    bl_options = {"REGISTER", "UNDO"}
    type: StringProperty(description="Node class identifier to create")
    connect: BoolProperty(default=True, description="Automatically wire below the active selected node")

    @classmethod
    def description(cls, context, properties):
        c = node_class(properties.type)
        return node_help_text(c) if c is not None else cls.__doc__

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        sp = util.apr_editor(context)
        if context.region and context.region.type == "WINDOW":
            sp.cursor_location_from_region(event.mouse_region_x, event.mouse_region_y)
        return self.add(context, event)

    def execute(self, context):
        return self.add(context, None)

    def add(self, context, event):
        sp = util.apr_editor(context)
        tree = sp.edit_tree
        pending = overlay.DRAG_STATE.get("pending_wire")
        overlay.DRAG_STATE["pending_wire"] = None
        if pending is not None and pending[0] != tree.as_pointer():
            pending = None

        prev = tree.nodes.active if (self.connect and pending is None) else None
        if prev is not None and (not prev.select or not getattr(prev, "outputs", None) or not len(prev.outputs)):
            prev = None

        # Check if cursor is directly over an existing wire (for smart splice when no node is selected)
        splice_link = None
        if prev is None and pending is None and event is not None and context.region:
            splice_link, _ = util.wire_at(context, event.mouse_region_x, event.mouse_region_y, max_dist=18.0)

        try:
            n = tree.nodes.new(self.type)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        for o in tree.nodes:
            o.select = False
        n.select = True
        tree.nodes.active = n
        s = util.scale()
        placed = False
        entry = n.entry_node() if hasattr(n, "entry_node") else n

        if pending is not None:
            _, pnode_name, p_is_out, p_idx, p_stype, ploc = pending
            pnode = tree.nodes.get(pnode_name)
            entry.location = ploc
            if pnode is not None:
                if p_is_out and len(entry.inputs) and entry.inputs[0].bl_idname == p_stype:
                    tree.links.new(pnode.outputs[p_idx], entry.inputs[0])
                    if getattr(pnode, "flag_display", False):
                        n.flag_display = True
                        n.flag_render = True
                elif not p_is_out and len(n.outputs) and n.outputs[0].bl_idname == p_stype:
                    tree.links.new(n.outputs[0], pnode.inputs[p_idx])
            placed = True
        elif splice_link is not None and len(entry.inputs) and len(n.outputs) and \
                entry.inputs[0].bl_idname == splice_link.from_socket.bl_idname and \
                n.outputs[0].bl_idname == splice_link.to_socket.bl_idname:
            fs, ts = splice_link.from_socket, splice_link.to_socket
            tree.links.remove(splice_link)
            tree.links.new(fs, entry.inputs[0])
            tree.links.new(n.outputs[0], ts)
            entry.location = sp.cursor_location
            placed = True
        elif prev is not None and len(entry.inputs) and prev.outputs[0].bl_idname == entry.inputs[0].bl_idname:
            tree.links.new(prev.outputs[0], entry.inputs[0])
            h = prev.dimensions.y / s if prev.dimensions.y else 42
            tx, ty = _free_spot(tree, prev.location.x, prev.location.y - h - SPACING_Y * 0.65, entry)
            entry.location = (tx, ty)
            if getattr(prev, "flag_display", False):
                n.flag_display = True
                n.flag_render = True
            placed = True
        else:
            entry.location = sp.cursor_location

        if hasattr(n, "after_place"):
            n.after_place()
        cook.schedule(tree)
        if not placed and event is not None:
            try:
                bpy.ops.node.translate_attach_remove_on_cancel("INVOKE_DEFAULT")
            except RuntimeError:
                pass
        return {"FINISHED"}


class APR_OT_tab_menu(bpy.types.Operator):
    """Aether Tab menu"""
    bl_idname = "aether_procedural.tab_menu"
    bl_label = "Tab Menu"

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        overlay.DRAG_STATE["pending_wire"] = None
        bpy.ops.wm.call_menu(name="APR_MT_tab")
        return {"FINISHED"}


# --------------------------------------------------------------------- Top-to-bottom vertical wiring
_HOVER_TIMER_KEY = [None]


def _hover_redraw_tick(expected_key):
    if overlay.DRAG_STATE.get("hover_node") == expected_key:
        wm = bpy.context.window_manager
        if wm:
            for w in wm.windows:
                for a in w.screen.areas:
                    if a.type == "NODE_EDITOR":
                        a.tag_redraw()
    return None


class APR_OT_port_hover(bpy.types.Operator):
    """Passive hover tracking so top/bottom ports highlight and hovering nodes shows helper popups"""
    bl_idname = "aether_procedural.port_hover"
    bl_label = "Port Hover"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None and overlay.DRAG_STATE["mode"] is None

    def invoke(self, context, event):
        import time
        sp = util.apr_editor(context)
        tptr = sp.edit_tree.as_pointer()
        mx, my = event.mouse_region_x, event.mouse_region_y
        n, is_out, idx, _ = util.port_at(context, mx, my)
        new_port = (tptr, n.name, is_out, idx) if n is not None else None
        changed = False
        if overlay.DRAG_STATE["hover"] != new_port:
            overlay.DRAG_STATE["hover"] = new_port
            changed = True
        if new_port is not None:
            new_node = None
        else:
            hn, flag = util.node_at(context, event, flags=True)
            new_node = (tptr, hn.name) if (hn is not None and flag is None and hn.bl_idname != "APR_UI_note") else None
        if overlay.DRAG_STATE.get("hover_node") != new_node:
            overlay.DRAG_STATE["hover_node"] = new_node
            overlay.DRAG_STATE["hover_since"] = time.perf_counter()
            changed = True
            if new_node is not None and getattr(context.scene, "apr_node_tooltips", True):
                _HOVER_TIMER_KEY[0] = new_node
                bpy.app.timers.register(lambda k=new_node: _hover_redraw_tick(k), first_interval=0.30)
        if changed and context.region:
            context.region.tag_redraw()
        return {"PASS_THROUGH"}


class APR_OT_node_help(bpy.types.Operator):
    """Show a pop-up helper explaining what this node does, its inputs, and all its parameters (F1)"""
    bl_idname = "aether_procedural.node_help"
    bl_label = "Node Help"
    node: StringProperty(description="Node name (empty uses active node)")
    tree: StringProperty(description="Network tree name (empty uses active network)")

    @classmethod
    def poll(cls, context):
        from .panels import active_network
        return active_network(context)[1] is not None

    def _target(self, context):
        from .panels import active_network
        t = bpy.data.node_groups.get(self.tree) if self.tree else active_network(context)[1]
        if t is None:
            return None
        return t.nodes.get(self.node) if self.node else t.nodes.active

    def invoke(self, context, event):
        if self._target(context) is None:
            return {"CANCELLED"}
        return context.window_manager.invoke_popup(self, width=380)

    def execute(self, context):
        return {"FINISHED"}

    def draw(self, context):
        import textwrap
        n = self._target(context)
        if n is None:
            return
        lay = self.layout
        lay.label(text=f"{n.bl_label}  [{getattr(n, 'CATEGORY', 'Node')}]", icon=getattr(n, "bl_icon", "NODE") or "NODE")
        doc = " ".join((type(n).__doc__ or "").split())
        if doc:
            box = lay.box()
            for ln in textwrap.wrap(doc, width=54):
                box.label(text=ln)
        ins = [x[0] if isinstance(x, tuple) else x for x in getattr(n, "INPUTS", ())]
        outs = [x[0] if isinstance(x, tuple) else x for x in getattr(n, "OUTPUTS", ())]
        if ins or outs:
            row = lay.row()
            if ins:
                row.label(text="Inputs: " + ", ".join(ins), icon="IMPORT")
            if outs:
                row.label(text="Outputs: " + ", ".join(outs), icon="EXPORT")
        pnames = n.parm_names() if hasattr(n, "parm_names") else ()
        if pnames:
            pbox = lay.box()
            pbox.label(text="Parameters", icon="PROPERTIES")
            for pn in pnames[:22]:
                prop = n.bl_rna.properties.get(pn)
                if prop is None:
                    continue
                d = (prop.description or "").strip()
                txt = f"{prop.name}: {d}" if d else prop.name
                for i, ln in enumerate(textwrap.wrap(txt, width=54)):
                    pbox.label(text=("  " + ln) if i else ln)


class APR_OT_wire_drag(bpy.types.Operator):
    """Connect top/bottom node ports by dragging or click-click; drag into empty space for Tab Menu; Alt-click disconnects"""
    bl_idname = "aether_procedural.wire_drag"
    bl_label = "Wire Ports"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        sp = util.apr_editor(context)
        tree = sp.edit_tree
        n, is_out, idx, sock = util.port_at(context, event.mouse_region_x, event.mouse_region_y)
        if n is None:
            return {"PASS_THROUGH"}

        # Alt-click a port to disconnect all links on it
        if event.alt:
            removed = False
            for l in list(sock.links):
                tree.links.remove(l)
                removed = True
            if removed:
                cook.schedule(tree)
                if context.region:
                    context.region.tag_redraw()
            return {"FINISHED"}

        self._tree = tree
        self._start = (event.mouse_region_x, event.mouse_region_y)
        self._moved = False
        self._detached = None  # (from_node, from_idx, to_node, to_idx) if re-routing an existing single input

        # Dragging from a connected single-input port detaches it so you can re-route or drop to disconnect
        if not is_out and not getattr(sock, "is_multi_input", False):
            links = [l for l in sock.links if cook.link_ok(l)]
            if links:
                l = links[0]
                fn, fi = l.from_node, util.socket_index(l.from_socket)
                self._detached = (fn.name, fi, n.name, idx)
                tree.links.remove(l)
                cook.schedule(tree)
                n, is_out, idx, sock = fn, True, fi, fn.outputs[fi]

        d = overlay.DRAG_STATE
        d["mode"] = "WIRE"
        d["tree_ptr"] = tree.as_pointer()
        d["from_node"] = n.name
        d["is_output"] = is_out
        d["sock_index"] = idx
        d["sock_type"] = sock.bl_idname
        d["cursor"] = self._start
        d["snap"] = None
        context.window_manager.modal_handler_add(self)
        if context.region:
            context.region.tag_redraw()
        return {"RUNNING_MODAL"}

    def _compatible(self, n, is_out, idx, sock):
        d = overlay.DRAG_STATE
        if is_out == d["is_output"]:
            return False
        if n.name == d["from_node"]:
            return False
        if sock.bl_idname != d["sock_type"]:
            return False
        src = self._tree.nodes.get(d["from_node"])
        if src is None:
            return False
        fn, tn = (src, n) if d["is_output"] else (n, src)
        return not _would_cycle(fn, tn)

    def _update_snap(self, context, mx, my):
        d = overlay.DRAG_STATE
        d["cursor"] = (mx, my)
        n, is_out, idx, _ = util.port_at(context, mx, my, radius=util.PORT_HIT * 1.4, filter_fn=self._compatible)
        if n is not None:
            d["snap"] = (n.name, is_out, idx)
            return
        # Fall back to hovering over a compatible node body -> pick first free compatible socket
        bn, _ = util.node_at_xy(context, mx, my)
        if bn is not None and bn.name != d["from_node"]:
            want_out = not d["is_output"]
            coll = bn.outputs if want_out else bn.inputs
            pick = None
            for i, s in enumerate(coll):
                if self._compatible(bn, want_out, i, s):
                    if not s.is_linked or getattr(s, "is_multi_input", False):
                        pick = i
                        break
                    if pick is None:
                        pick = i
            if pick is not None:
                d["snap"] = (bn.name, want_out, pick)
                return
        d["snap"] = None

    def _finish(self, context, event):
        d = overlay.DRAG_STATE
        tree = self._tree
        src = tree.nodes.get(d["from_node"])
        snap = d["snap"]
        _clear_drag()
        if context.region:
            context.region.tag_redraw()
        if src is None:
            return {"CANCELLED"}
        if snap is not None:
            tn = tree.nodes.get(snap[0])
            if tn is not None:
                if d["is_output"]:
                    fs, ts = src.outputs[d["sock_index"]], tn.inputs[snap[2]]
                else:
                    fs, ts = tn.outputs[snap[2]], src.inputs[d["sock_index"]]
                # Avoid duplicate link to the same multi-input socket
                if not any(l.from_socket == fs and l.to_socket == ts for l in ts.links):
                    tree.links.new(fs, ts)
                cook.schedule(tree)
                return {"FINISHED"}
        # Dropped on empty space: if re-routing an existing wire, dropping disconnects it; otherwise pop Tab Menu!
        if self._detached is not None:
            cook.schedule(tree)
            return {"FINISHED"}
        sp = util.apr_editor(context)
        if sp is not None and context.region:
            sp.cursor_location_from_region(event.mouse_region_x, event.mouse_region_y)
            d["pending_wire"] = (tree.as_pointer(), src.name, d["is_output"], d["sock_index"],
                                 d["sock_type"], tuple(sp.cursor_location))
            bpy.ops.wm.call_menu(name="APR_MT_tab")
        return {"FINISHED"}

    def _cancel(self, context):
        if self._detached is not None:
            fn, fi, tn, ti = self._detached
            a, b = self._tree.nodes.get(fn), self._tree.nodes.get(tn)
            if a is not None and b is not None:
                self._tree.links.new(a.outputs[fi], b.inputs[ti])
                cook.schedule(self._tree)
        _clear_drag()
        if context.region:
            context.region.tag_redraw()
        return {"CANCELLED"}

    def modal(self, context, event):
        if event.type in ("RIGHTMOUSE", "ESC"):
            return self._cancel(context)
        if event.type == "MOUSEMOVE":
            mx, my = event.mouse_region_x, event.mouse_region_y
            if math.hypot(mx - self._start[0], my - self._start[1]) > 6:
                self._moved = True
            self._update_snap(context, mx, my)
            if context.region:
                context.region.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value == "RELEASE" and self._moved:
                return self._finish(context, event)
            if event.value == "PRESS":
                self._update_snap(context, event.mouse_region_x, event.mouse_region_y)
                return self._finish(context, event)
        return {"RUNNING_MODAL"}


class APR_OT_wire_cut(bpy.types.Operator):
    """Knife cut tool (Y): hold Y and sweep across wires, or tap Y and drag"""
    bl_idname = "aether_procedural.wire_cut"
    bl_label = "Cut Wires"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        sp = util.apr_editor(context)
        self._tree = sp.edit_tree
        self._dragging = True
        self._moved = False
        p = (event.mouse_region_x, event.mouse_region_y)
        d = overlay.DRAG_STATE
        d["mode"] = "CUT"
        d["tree_ptr"] = self._tree.as_pointer()
        d["cut_start"] = p
        d["cut_end"] = p
        d["cut_links"] = set()
        context.window.cursor_set("KNIFE")
        context.window_manager.modal_handler_add(self)
        if context.region:
            context.region.tag_redraw()
        return {"RUNNING_MODAL"}

    def _update_hits(self, context):
        d = overlay.DRAG_STATE
        a, b = d["cut_start"], d["cut_end"]
        hits = set()
        if context.region and math.hypot(b[0] - a[0], b[1] - a[1]) > 4:
            for l in self._tree.links:
                if cook.link_ok(l) and util.segment_hits_wire(context.region, l, a, b):
                    hits.add(l.as_pointer())
        d["cut_links"] = hits

    def _apply(self, context):
        hits = set(overlay.DRAG_STATE["cut_links"])
        _clear_drag()
        context.window.cursor_set("DEFAULT")
        if hits:
            for l in [l for l in self._tree.links if l.as_pointer() in hits]:
                self._tree.links.remove(l)
            cook.schedule(self._tree)
        if context.region:
            context.region.tag_redraw()
        return {"FINISHED"}

    def modal(self, context, event):
        d = overlay.DRAG_STATE
        if event.type in ("RIGHTMOUSE", "ESC"):
            _clear_drag()
            context.window.cursor_set("DEFAULT")
            if context.region:
                context.region.tag_redraw()
            return {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            p = (event.mouse_region_x, event.mouse_region_y)
            if self._dragging:
                d["cut_end"] = p
                if math.hypot(p[0] - d["cut_start"][0], p[1] - d["cut_start"][1]) > 8:
                    self._moved = True
                self._update_hits(context)
            else:
                d["cut_start"] = d["cut_end"] = p
            if context.region:
                context.region.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "Y" and event.value == "RELEASE":
            if self._moved:
                return self._apply(context)
            self._dragging = False  # tapped Y: wait for LMB drag
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            p = (event.mouse_region_x, event.mouse_region_y)
            if event.value == "PRESS":
                self._dragging = True
                self._moved = False
                d["cut_start"] = d["cut_end"] = p
                d["cut_links"] = set()
            elif event.value == "RELEASE" and self._dragging:
                return self._apply(context)
        return {"RUNNING_MODAL"}


# --------------------------------------------------------------------- flags
class APR_OT_flag(bpy.types.Operator):
    """Toggle a node flag (Q bypass, E template, R display, T render) on the node under the mouse"""
    bl_idname = "aether_procedural.flag"
    bl_label = "Toggle Flag"
    bl_options = {"UNDO"}
    flag: StringProperty(default="flag_display")

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        n, _ = util.node_at(context, event)
        if n is None:
            n = util.apr_editor(context).edit_tree.nodes.active
        if n is None or not hasattr(n, self.flag):
            return {"PASS_THROUGH"}
        _toggle(n, self.flag)
        return {"FINISHED"}


def _toggle(n, flag):
    v = not getattr(n, flag)
    if flag == "flag_display" and "SCENE" not in n.CONTEXTS:
        follow = n.id_data and any(getattr(o, "flag_render", False) and getattr(o, "flag_display", False)
                                   for o in n.id_data.nodes)
        n.flag_display = True
        if follow:
            n.flag_render = True
        return
    if flag == "flag_render" and not v:
        return
    setattr(n, flag, v)


class APR_OT_flag_click(bpy.types.Operator):
    """Click the coloured flag buttons beside a node"""
    bl_idname = "aether_procedural.flag_click"
    bl_label = "Flag Click"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        n, f = util.node_at(context, event, flags=True)
        if n is None or f is None:
            return {"PASS_THROUGH"}
        _toggle(n, f)
        return {"FINISHED"}


# --------------------------------------------------------------------- info popup
def _attr_desc(name, a):
    shape = "" if a.ndim < 2 else f"[{a.shape[1]}]"
    kind = {"f": "float", "i": "int", "b": "bool", "O": "string", "u": "int"}.get(a.dtype.kind, a.dtype.name)
    return f"{name}  {kind}{shape}"


class APR_OT_node_info(bpy.types.Operator):
    """Node info (middle-mouse): cook time, counts, attributes, groups, errors"""
    bl_idname = "aether_procedural.node_info"
    bl_label = "Node Info"
    node: StringProperty()

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        n, _ = util.node_at(context, event)
        if n is None:
            return {"PASS_THROUGH"}
        self.node = n.name
        return context.window_manager.invoke_popup(self, width=380)

    def execute(self, context):
        return {"FINISHED"}

    def draw(self, context):
        sp = util.apr_editor(context)
        n = sp.edit_tree.nodes.get(self.node) if sp else None
        lay = self.layout
        if n is None:
            return
        lay.label(text=f"{n.name}   ({n.bl_label})", icon=getattr(n, "bl_icon", "NODE"))
        e = cook.entry(n)
        if e is None or e.geo is None:
            lay.label(text="Not cooked yet (set the display flag or connect it downstream)")
            return
        g = e.geo
        col = lay.column(align=True)
        col.label(text=f"Cook time: {e.ms:.2f} ms   cooks: {e.cooks}" + ("   (time dependent)" if e.time_dep else ""))
        col.label(text=f"Points: {g.npoints:,}   Primitives: {g.nprims:,}   Vertices: {g.nverts:,}")
        if g.npacked:
            col.label(text=f"Packed Instances: {g.npacked:,}")
        if g.nvolumes:
            vd = ", ".join(f"{k} ({v.kind}, {v.active_voxels:,} vox)" for k, v in g.volumes.items())
            col.label(text=f"Volumes: {vd}")
        polys = int(g.closed.sum()) if g.nprims else 0
        col.label(text=f"Polygons: {polys:,}   Polylines: {g.nprims - polys:,}")
        lo, hi = g.bbox()
        col.label(text=f"Bounds: ({lo[0]:.3g}, {lo[1]:.3g}, {lo[2]:.3g}) - ({hi[0]:.3g}, {hi[1]:.3g}, {hi[2]:.3g})")
        if e.error:
            b = lay.box()
            b.alert = True
            for line in e.error.splitlines()[:8]:
                b.label(text=line, icon="ERROR")
        for w in e.warnings:
            lay.label(text=w, icon="INFO")
        box = lay.box()
        box.label(text="Attributes")
        for cls, d in (("Point", g.point), ("Vertex", g.vertex), ("Primitive", g.prim), ("Detail", g.detail)):
            names = [_attr_desc(k, v) for k, v in d.items()] if cls != "Detail" else list(d.keys())
            if cls == "Point":
                names = ["P  float[3]"] + names
            if names:
                box.label(text=f"{cls}: " + ",  ".join(names)[:180])
        if g.pgroups or g.rgroups:
            box.label(text="Groups: " + ", ".join([f"{k} (pt)" for k in g.pgroups] + [f"{k} (prim)" for k in g.rgroups]))


# --------------------------------------------------------------------- top-down centered layout
class APR_OT_layout(bpy.types.Operator):
    """Lay out the network top-down (L)"""
    bl_idname = "aether_procedural.layout"
    bl_label = "Layout Network"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        sel = [n for n in tree.nodes if n.select and hasattr(n, "CONTEXTS")]
        target = sel if len(sel) > 1 else [n for n in tree.nodes if hasattr(n, "CONTEXTS")]
        layout_nodes(tree, target)
        return {"FINISHED"}


def layout_nodes(tree, target):
    """Centered top-to-bottom tree layout: roots at top, children centered beneath parents."""
    if not target:
        return
    tset = {n.name for n in target}
    depth = {}

    def d(n, seen=()):
        if n.name in depth:
            return depth[n.name]
        best = 0
        for s in n.inputs:
            for l in s.links:
                if cook.link_ok(l) and l.from_node.name in tset and l.from_node.name not in seen:
                    best = max(best, d(l.from_node, seen + (n.name,)) + 1)
        depth[n.name] = best
        return best

    for n in target:
        d(n)

    rows = {}
    for n in target:
        rows.setdefault(depth[n.name], []).append(n)

    y0 = max(n.location.y for n in target)
    cx = sum(n.location.x for n in target) / len(target)
    placed_x = {}

    for r in sorted(rows):
        ns = rows[r]
        desired = {}
        for n in ns:
            pxs = [placed_x[l.from_node.name] for s in n.inputs for l in s.links
                   if cook.link_ok(l) and l.from_node.name in placed_x]
            desired[n.name] = (sum(pxs) / len(pxs)) if pxs else n.location.x
        ns.sort(key=lambda n: (desired[n.name], n.location.x))
        xs = [desired[n.name] for n in ns]
        if r == 0 and len(ns) > 1:
            start = cx - (len(ns) - 1) * SPACING_X * 0.5
            xs = [start + i * SPACING_X for i in range(len(ns))]
        else:
            # Spread overlaps while preserving parent centering
            for i in range(1, len(xs)):
                if xs[i] < xs[i - 1] + SPACING_X:
                    xs[i] = xs[i - 1] + SPACING_X
            if xs:
                shift = (sum(desired[n.name] for n in ns) / len(ns)) - (sum(xs) / len(xs))
                xs = [x + shift for x in xs]
        y = y0 - r * SPACING_Y
        for n, x in zip(ns, xs):
            n.location = (x, y)
            placed_x[n.name] = x


# --------------------------------------------------------------------- Network QOL operators
class APR_OT_duplicate_drag(bpy.types.Operator):
    """Alt-drag a node to duplicate it"""
    bl_idname = "aether_procedural.duplicate_drag"
    bl_label = "Duplicate Drag"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        n, _ = util.node_at(context, event)
        if n is None:
            return {"PASS_THROUGH"}
        tree = util.apr_editor(context).edit_tree
        if not n.select:
            for o in tree.nodes:
                o.select = False
            n.select = True
        tree.nodes.active = n
        return bpy.ops.node.duplicate_move("INVOKE_DEFAULT")


class APR_OT_parameter_pane(bpy.types.Operator):
    """Toggle the parameter sidebar of this network editor (P)"""
    bl_idname = "aether_procedural.parameter_pane"
    bl_label = "Parameter Pane"

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        sp = context.space_data
        sp.show_region_ui = not sp.show_region_ui
        return {"FINISHED"}


class APR_OT_home(bpy.types.Operator):
    """Frame all nodes in the network (H)"""
    bl_idname = "aether_procedural.home"
    bl_label = "Home Network"

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        bpy.ops.node.view_all()
        return {"FINISHED"}


class APR_OT_delete_reconnect(bpy.types.Operator):
    """Delete selected node(s) and reconnect their input to their outputs (smart delete)"""
    bl_idname = "aether_procedural.delete_reconnect"
    bl_label = "Delete & Reconnect"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        sel = [n for n in tree.nodes if n.select]
        if not sel:
            return {"CANCELLED"}
        for n in sel:
            up_sock = None
            if len(n.inputs):
                in_links = [l for l in n.inputs[0].links if cook.link_ok(l)]
                if in_links:
                    up_sock = in_links[0].from_socket
            if up_sock is not None and len(n.outputs):
                for l in list(n.outputs[0].links):
                    if cook.link_ok(l) and l.to_node not in sel:
                        if up_sock.bl_idname == l.to_socket.bl_idname:
                            tree.links.new(up_sock, l.to_socket)
            if up_sock is not None and getattr(n, "flag_display", False) and "SCENE" not in getattr(n, "CONTEXTS", ()):
                up_node = up_sock.node
                if hasattr(up_node, "flag_display"):
                    up_node.flag_display = True
                    if getattr(n, "flag_render", False):
                        up_node.flag_render = True
            tree.nodes.remove(n)
        cook.schedule(tree)
        return {"FINISHED"}


class APR_OT_quick_merge(bpy.types.Operator):
    """Wire all selected nodes into a new Merge node below them (Shift+M)"""
    bl_idname = "aether_procedural.quick_merge"
    bl_label = "Quick Merge"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        sp = util.apr_editor(context)
        return sp is not None and sp.edit_tree.apr_context in ("GEO", "DYN")

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        sel = [n for n in tree.nodes if n.select and hasattr(n, "CONTEXTS") and len(n.outputs)]
        if len(sel) < 2:
            self.report({"INFO"}, "Select 2 or more nodes to merge")
            return {"CANCELLED"}
        sel.sort(key=lambda n: n.location.x)
        mtype = "APR_DYN_merge" if tree.apr_context == "DYN" else "APR_GEO_merge"
        m = tree.nodes.new(mtype)
        m.location = (sum(n.location.x for n in sel) / len(sel), min(n.location.y for n in sel) - SPACING_Y)
        for n in sel:
            if n.outputs[0].bl_idname == m.inputs[0].bl_idname:
                tree.links.new(n.outputs[0], m.inputs[0])
        for o in tree.nodes:
            o.select = False
        m.select = True
        tree.nodes.active = m
        if tree.apr_context == "GEO":
            m.flag_display = m.flag_render = True
        cook.schedule(tree)
        return {"FINISHED"}


class APR_OT_quick_null(bpy.types.Operator):
    """Drop an OUT Null below the active node (Shift+N)"""
    bl_idname = "aether_procedural.quick_null"
    bl_label = "Quick OUT Null"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        sp = util.apr_editor(context)
        return sp is not None and sp.edit_tree.apr_context == "GEO"

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        prev = tree.nodes.active
        n = tree.nodes.new("APR_GEO_null")
        base = "OUT"
        if base not in {o.name for o in tree.nodes if o != n}:
            n.name = base
        else:
            from ..trees import unique_name
            n.name = unique_name(tree, "OUT_")
        n.use_custom_color = True
        n.color = (0.14, 0.16, 0.18)
        n["apr_color"] = tuple(n.color)
        if prev is not None and prev.select and len(prev.outputs) and prev.outputs[0].bl_idname == n.inputs[0].bl_idname:
            tree.links.new(prev.outputs[0], n.inputs[0])
            n.location = (prev.location.x, prev.location.y - SPACING_Y)
        else:
            n.location = util.apr_editor(context).cursor_location
        for o in tree.nodes:
            o.select = False
        n.select = True
        tree.nodes.active = n
        n.flag_display = n.flag_render = True
        cook.schedule(tree)
        return {"FINISHED"}


class APR_OT_swap_inputs(bpy.types.Operator):
    """Swap Input 1 and Input 2 on the active node (Shift+R)"""
    bl_idname = "aether_procedural.swap_inputs"
    bl_label = "Swap Inputs"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        sp = util.apr_editor(context)
        n = sp.edit_tree.nodes.active if sp else None
        return n is not None and len(n.inputs) >= 2

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        n = tree.nodes.active
        s0, s1 = n.inputs[0], n.inputs[1]
        if s0.bl_idname != s1.bl_idname:
            return {"CANCELLED"}
        f0 = [l.from_socket for l in s0.links if cook.link_ok(l)]
        f1 = [l.from_socket for l in s1.links if cook.link_ok(l)]
        for l in list(s0.links) + list(s1.links):
            tree.links.remove(l)
        for fs in f1:
            tree.links.new(fs, s0)
        for fs in f0:
            tree.links.new(fs, s1)
        cook.schedule(tree)
        return {"FINISHED"}


class APR_OT_network_box(bpy.types.Operator):
    """Wrap selected nodes in a Network Box (Shift+O)"""
    bl_idname = "aether_procedural.network_box"
    bl_label = "Network Box"
    bl_options = {"UNDO"}
    box_label: StringProperty(name="Label", default="Network Box", description="Title shown on the Network Box header")
    box_color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, default=(0.18, 0.24, 0.34),
                                   min=0.0, max=1.0, description="Tint color applied to the Network Box background")

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        sel = [n for n in tree.nodes if n.select and n.bl_idname != "NodeFrame"]
        if not sel:
            return {"CANCELLED"}
        frame = tree.nodes.new("NodeFrame")
        frame.label = self.box_label or "Network Box"
        frame.label_size = 18
        frame.use_custom_color = True
        frame.color = tuple(self.box_color)
        for n in sel:
            n.parent = frame
        return {"FINISHED"}


class APR_OT_set_node_color(bpy.types.Operator):
    """Apply a color swatch to the selected nodes"""
    bl_idname = "aether_procedural.set_node_color"
    bl_label = "Set Node Color"
    bl_options = {"UNDO", "INTERNAL"}
    reset: BoolProperty(default=False)
    color: FloatVectorProperty(size=3, default=(0.3, 0.3, 0.3))

    def execute(self, context):
        sp = util.apr_editor(context)
        if sp is None:
            return {"CANCELLED"}
        tree = sp.edit_tree
        sel = [n for n in tree.nodes if n.select] or ([tree.nodes.active] if tree.nodes.active else [])
        for n in sel:
            if self.reset:
                if "apr_color" in n:
                    del n["apr_color"]
                if not getattr(n, "flag_bypass", False):
                    n.use_custom_color = False
            else:
                n["apr_color"] = tuple(self.color)
                if not getattr(n, "flag_bypass", False):
                    n.use_custom_color = True
                    n.color = self.color
        return {"FINISHED"}


class APR_OT_node_color(bpy.types.Operator):
    """Color palette for selected nodes (C)"""
    bl_idname = "aether_procedural.node_color"
    bl_label = "Node Color"

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=160)

    def execute(self, context):
        return {"FINISHED"}

    def draw(self, context):
        col = self.layout.column(align=True)
        col.label(text="Node Color", icon="COLOR")
        for label, rgb in SWATCHES:
            op = col.operator("aether_procedural.set_node_color", text=label)
            if rgb is None:
                op.reset = True
            else:
                op.reset = False
                op.color = rgb


class APR_OT_toggle_autocook(bpy.types.Operator):
    """Toggle Auto-Cook vs Manual mode (pause live recooking while editing heavy networks)"""
    bl_idname = "aether_procedural.toggle_autocook"
    bl_label = "Auto-Cook"

    def execute(self, context):
        cook.STATE["auto_cook"] = not cook.STATE["auto_cook"]
        if cook.STATE["auto_cook"] and cook.STATE["dirty"]:
            cook.cook_all()
        else:
            cook._redraw()
        return {"FINISHED"}


class APR_OT_jump_path(bpy.types.Operator):
    """Jump to a breadcrumb level in the network path"""
    bl_idname = "aether_procedural.jump_path"
    bl_label = "Jump to Network Level"
    depth: IntProperty(default=1, min=1)

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        sp = util.apr_editor(context)
        while len(sp.path) > self.depth:
            sp.path.pop()
        return {"FINISHED"}


# --------------------------------------------------------------------- Shake-to-Disconnect, Quickmarks, Find Node, Sticky Notes
QUICKMARKS = {}


def disconnect_and_stitch(tree, targets):
    """Detach target node(s) from their chain and re-stitch upstream -> downstream links."""
    detached = 0
    for n in targets:
        if not hasattr(n, "CONTEXTS"):
            continue
        in_socks = [l.from_socket for l in n.inputs[0].links if cook.link_ok(l)] if len(n.inputs) else []
        out_socks = [l.to_socket for l in n.outputs[0].links if cook.link_ok(l)] if len(n.outputs) else []
        had = False
        for s in list(n.inputs) + list(n.outputs):
            for l in list(s.links):
                tree.links.remove(l)
                had = True
        if had:
            detached += 1
        if in_socks and out_socks:
            src = in_socks[0]
            for dst in out_socks:
                if src.bl_idname == dst.bl_idname and not _would_cycle(src.node, dst.node):
                    tree.links.new(src, dst)
    if detached:
        cook.schedule(tree)
    return detached


def detect_shake(xs, times, min_reversals=3, min_amp=22.0, window=0.55):
    """Detect rapid horizontal shake gesture from (x, timestamp) drag samples."""
    if len(xs) < 4:
        return False
    t_now = times[-1]
    pts = [(x, t) for x, t in zip(xs, times) if t_now - t <= window]
    if len(pts) < 4:
        return False
    last_dir = 0
    anchor = pts[0][0]
    reversals = 0
    for x, _t in pts[1:]:
        dx = x - anchor
        if abs(dx) >= min_amp:
            d = 1 if dx > 0 else -1
            if last_dir != 0 and d != last_dir:
                reversals += 1
            last_dir = d
            anchor = x
    return reversals >= min_reversals


class APR_OT_disconnect_node(bpy.types.Operator):
    """Disconnect selected node(s) from their wire chain and stitch neighbors (Shift+U / Shake)"""
    bl_idname = "aether_procedural.disconnect_node"
    bl_label = "Disconnect & Stitch"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        tree = util.apr_editor(context).edit_tree
        sel = [n for n in tree.nodes if n.select] or ([tree.nodes.active] if tree.nodes.active else [])
        k = disconnect_and_stitch(tree, sel)
        if not k:
            return {"CANCELLED"}
        self.report({"INFO"}, f"Detached {k} node(s)")
        return {"FINISHED"}


def splice_node_into_link(tree, node, link):
    """Auto-connect `node` in between `link.from_socket` and `link.to_socket` (drop-on-wire splice)."""
    if tree is None or node is None or link is None:
        return False
    entry = node.entry_node() if hasattr(node, "entry_node") else node
    if not len(entry.inputs) or not len(node.outputs):
        return False
    fs, ts = link.from_socket, link.to_socket
    if fs is None or ts is None:
        return False
    if fs.node in (node, entry) or ts.node in (node, entry):
        return False
    if fs.bl_idname != entry.inputs[0].bl_idname or ts.bl_idname != node.outputs[0].bl_idname:
        return False
    if _would_cycle(fs.node, entry) or _would_cycle(node, ts.node):
        return False
    # If node was already wired into some other chain, detach its old primary connections cleanly first
    if not getattr(entry.inputs[0], "is_multi_input", False):
        for old_l in list(entry.inputs[0].links):
            tree.links.remove(old_l)
    tree.links.remove(link)
    tree.links.new(fs, entry.inputs[0])
    tree.links.new(node.outputs[0], ts)
    cook.schedule(tree)
    return True


class APR_OT_shake_move(bpy.types.Operator):
    """Move selected nodes; drop a node onto a wire to auto-connect it, or shake horizontally to detach & stitch"""
    bl_idname = "aether_procedural.shake_move"
    bl_label = "Move / Splice / Shake"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        if event.alt or event.ctrl or context.region is None or context.region.type != "WINDOW":
            return {"PASS_THROUGH"}
        if util.port_at(context, event.mouse_region_x, event.mouse_region_y)[0] is not None:
            return {"PASS_THROUGH"}
        hit, flag = util.node_at(context, event, flags=True)
        if hit is None or flag is not None or hit.bl_idname == "NodeFrame":
            return {"PASS_THROUGH"}
        tree = util.apr_editor(context).edit_tree
        if not hit.select:
            for n in tree.nodes:
                n.select = False
            hit.select = True
        tree.nodes.active = hit
        self._nodes = [n for n in tree.nodes if n.select and n.bl_idname != "NodeFrame"]
        self._start_view = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        self._orig = {n.name: (float(n.location.x), float(n.location.y)) for n in self._nodes}
        self._xs = [float(event.mouse_region_x)]
        import time
        self._ts = [time.perf_counter()]
        self._shaken = False
        self._drop_link = None
        overlay.DRAG_STATE["drop_link"] = None
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        import time
        tree = util.apr_editor(context).edit_tree
        if event.type == "MOUSEMOVE":
            vx, vy = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
            s = util.scale()
            dx = (vx - self._start_view[0]) / s
            dy = (vy - self._start_view[1]) / s
            for n in self._nodes:
                ox, oy = self._orig.get(n.name, (n.location.x, n.location.y))
                n.location = (ox + dx, oy + dy)
            self._xs.append(float(event.mouse_region_x))
            self._ts.append(time.perf_counter())
            if not self._shaken and detect_shake(self._xs, self._ts):
                k = disconnect_and_stitch(tree, self._nodes)
                if k:
                    self._shaken = True
                    self.report({"INFO"}, f"Shake-detached {k} node(s)")
            # Detect drop-on-wire auto-splice candidate when dragging a single node
            cand = None
            if len(self._nodes) == 1:
                n = self._nodes[0]
                l = util.wire_at_node(context, n, max_dist=26.0)
                if l is not None:
                    entry = n.entry_node() if hasattr(n, "entry_node") else n
                    if not _would_cycle(l.from_node, entry) and not _would_cycle(n, l.to_node):
                        cand = l
            self._drop_link = cand
            overlay.DRAG_STATE["drop_link"] = cand.as_pointer() if cand is not None else None
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            overlay.DRAG_STATE["drop_link"] = None
            if self._drop_link is not None and len(self._nodes) == 1:
                n = self._nodes[0]
                if splice_node_into_link(tree, n, self._drop_link):
                    self.report({"INFO"}, f"Inserted {n.name} into wire")
            self._drop_link = None
            context.area.tag_redraw()
            return {"FINISHED"}
        if event.type in ("RIGHTMOUSE", "ESC"):
            overlay.DRAG_STATE["drop_link"] = None
            self._drop_link = None
            for n in self._nodes:
                ox, oy = self._orig.get(n.name, (n.location.x, n.location.y))
                n.location = (ox, oy)
            context.area.tag_redraw()
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}


class APR_OT_quickmark_save(bpy.types.Operator):
    """Save current network path and view into Quickmark slot 1-5 (Ctrl+1..5)"""
    bl_idname = "aether_procedural.quickmark_save"
    bl_label = "Save Quickmark"
    slot: IntProperty(default=1, min=1, max=5)

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        sp = util.apr_editor(context)
        path_names = [it.node_tree.name for it in sp.path if it.node_tree is not None]
        node_names = [it.node.name if it.node is not None else "" for it in sp.path]
        r = context.region
        rect = None
        if r is not None:
            x0, y0 = r.view2d.region_to_view(0, 0)
            x1, y1 = r.view2d.region_to_view(r.width, r.height)
            rect = (x0, y0, x1, y1)
        QUICKMARKS[self.slot] = {"trees": path_names, "nodes": node_names, "rect": rect}
        self.report({"INFO"}, f"Saved Quickmark {self.slot}: {sp.edit_tree.apr_path}")
        return {"FINISHED"}


class APR_OT_quickmark_jump(bpy.types.Operator):
    """Jump to Quickmark slot 1-5 (1..5)"""
    bl_idname = "aether_procedural.quickmark_jump"
    bl_label = "Jump to Quickmark"
    slot: IntProperty(default=1, min=1, max=5)

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        bm = QUICKMARKS.get(self.slot)
        if not bm:
            self.report({"INFO"}, f"Quickmark {self.slot} is empty (press Ctrl+{self.slot} to save)")
            return {"CANCELLED"}
        sp = util.apr_editor(context)
        trees = [bpy.data.node_groups.get(nm) for nm in bm["trees"]]
        if not trees or trees[0] is None:
            return {"CANCELLED"}
        sp.path.start(trees[0])
        for t, nn in zip(trees[1:], bm["nodes"][1:]):
            if t is None:
                break
            parent_t = sp.edit_tree
            node = parent_t.nodes.get(nn) if (parent_t and nn) else None
            sp.path.append(t, node=node)
        if context.area:
            context.area.tag_redraw()
        return {"FINISHED"}


def _all_nodes_enum(self, context):
    items = []
    sp = util.apr_editor(context)
    cur = sp.edit_tree if sp else None
    seen = set()
    # Active tree first, then all other Aether trees
    trees = ([cur] if cur is not None else []) + [
        t for t in bpy.data.node_groups if t.bl_idname == "APR_NetworkTree" and t != cur
    ]
    for t in trees:
        prefix = "" if t == cur else f"{t.apr_path}/"
        for n in t.nodes:
            if not hasattr(n, "CONTEXTS"):
                continue
            key = f"{t.name}||{n.name}"
            if key not in seen:
                seen.add(key)
                items.append((key, f"{prefix}{n.name}  ({n.bl_label})", ""))
    return items or [("NONE", "No nodes found", "")]


def _navigate_to_tree(sp, target_tree):
    """Walk up parent_node chain from target_tree to /scene and set sp.path cleanly."""
    chain = []
    cur = target_tree
    for _ in range(12):
        p = cook.parent_node(cur)
        chain.append((cur, p))
        if p is None:
            break
        cur = p.id_data
    chain.reverse()
    sp.path.start(chain[0][0])
    for t, pnode in chain[1:]:
        sp.path.append(t, node=pnode)


class APR_OT_find_node(bpy.types.Operator):
    """Find and frame any node across your Aether Procedural networks (Ctrl+F)"""
    bl_idname = "aether_procedural.find_node"
    bl_label = "Find Node"
    bl_property = "target"
    target: bpy.props.EnumProperty(name="Node", items=_all_nodes_enum)

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if "||" not in self.target:
            return {"CANCELLED"}
        tname, nname = self.target.split("||", 1)
        t = bpy.data.node_groups.get(tname)
        n = t.nodes.get(nname) if t else None
        if n is None:
            return {"CANCELLED"}
        sp = util.apr_editor(context)
        if sp.edit_tree != t:
            _navigate_to_tree(sp, t)
        for o in t.nodes:
            o.select = False
        n.select = True
        t.nodes.active = n
        try:
            bpy.ops.node.view_selected()
        except Exception:
            pass
        return {"FINISHED"}


class APR_OT_sticky_note(bpy.types.Operator):
    """Drop a Sticky Note on the network canvas (Shift+S)"""
    bl_idname = "aether_procedural.sticky_note"
    bl_label = "Sticky Note"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def execute(self, context):
        sp = util.apr_editor(context)
        tree = sp.edit_tree
        n = tree.nodes.new("APR_UI_note")
        n.location = tuple(sp.cursor_location) if sp else (0.0, 0.0)
        for o in tree.nodes:
            o.select = False
        n.select = True
        tree.nodes.active = n
        return {"FINISHED"}


CLASSES = (
    APR_MT_tab, APR_OT_add_node, APR_OT_add_object, APR_OT_tab_menu,
    APR_OT_port_hover, APR_OT_node_help, APR_OT_wire_drag, APR_OT_wire_cut,
    APR_OT_flag, APR_OT_flag_click, APR_OT_node_info,
    APR_OT_layout, APR_OT_duplicate_drag, APR_OT_parameter_pane, APR_OT_home,
    APR_OT_delete_reconnect, APR_OT_quick_merge, APR_OT_quick_null,
    APR_OT_swap_inputs, APR_OT_network_box, APR_OT_set_node_color, APR_OT_node_color,
    APR_OT_toggle_autocook, APR_OT_jump_path,
    APR_OT_disconnect_node, APR_OT_shake_move, APR_OT_quickmark_save, APR_OT_quickmark_jump,
    APR_OT_find_node, APR_OT_sticky_note,
)
