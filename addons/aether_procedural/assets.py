"""Aether Assets (Subnetwork asset save/load + parameter promotion) and Node Presets."""

import json
import os
import re

import bpy

from . import cook as C
from . import legacy
from . import params as PR
from .trees import ensure_vertical

BASE_DIR = os.path.join(os.path.expanduser("~"), ".config", "aether_procedural")
ASSET_DIR = os.path.join(BASE_DIR, "assets")
PRESET_DIR = os.path.join(BASE_DIR, "presets")

_SKIP_PROPS = {"name", "label", "location", "width", "height", "color", "use_custom_color", "mute", "hide",
               "select", "parent", "show_options", "show_preview", "show_texture", "child", "exprs", "spares",
               "ramps", "spare_index", "out_object", "out_render", "out_volume", "flag_display", "flag_render", "flag_bypass",
               "flag_template"}


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "").strip()).strip("_")
    return s or "asset"


# --------------------------------------------------------------------- serialization helpers
def _serialize_props(node):
    out = {}
    for pname in node.parm_names():
        if pname in _SKIP_PROPS or pname not in node.bl_rna.properties:
            continue
        prop = node.bl_rna.properties[pname]
        if prop.is_readonly:
            continue
        val = getattr(node, pname)
        if prop.type in ("FLOAT", "INT", "BOOLEAN", "ENUM", "STRING"):
            if getattr(prop, "array_length", 0) > 0:
                out[pname] = list(val)
            else:
                out[pname] = val
        elif prop.type == "POINTER":
            if val is not None and hasattr(val, "name"):
                out[pname] = {"__ptr__": val.name, "__type__": prop.fixed_type.identifier}
    return out


def _apply_props(node, data):
    for pname, val in (data or {}).items():
        if pname not in node.bl_rna.properties:
            continue
        prop = node.bl_rna.properties[pname]
        if prop.is_readonly:
            continue
        try:
            if isinstance(val, dict) and "__ptr__" in val:
                nm, tp = val["__ptr__"], val.get("__type__", "")
                col = {"Object": bpy.data.objects, "Material": bpy.data.materials, "Text": bpy.data.texts,
                       "Collection": bpy.data.collections, "NodeTree": bpy.data.node_groups}.get(tp)
                if col is not None and nm in col:
                    setattr(node, pname, col[nm])
            elif getattr(prop, "array_length", 0) > 0:
                setattr(node, pname, tuple(val))
            else:
                setattr(node, pname, val)
        except Exception:
            pass


def _serialize_spares(node):
    return [{"name": s.name, "kind": s.kind, "f": float(s.f), "i": int(s.i),
             "v": [float(x) for x in s.v], "c": [float(x) for x in s.c], "s": str(s.s)}
            for s in getattr(node, "spares", ())]


def _apply_spares(node, items):
    node.spares.clear()
    for it in items or ():
        s = node.spares.add()
        s.name = it.get("name", "parm1")
        s.kind = it.get("kind", "FLOAT")
        s.f = float(it.get("f", 0.0))
        s.i = int(it.get("i", 0))
        if "v" in it:
            s.v = tuple(it["v"])
        if "c" in it:
            s.c = tuple(it["c"])
        s.s = str(it.get("s", ""))


def _serialize_ramps(node):
    return [{"name": r.name, "kind": r.kind,
             "stops": [{"pos": float(st.pos), "val": float(st.val),
                        "col": [float(c) for c in st.col], "interp": st.interp}
                       for st in r.stops]}
            for r in getattr(node, "ramps", ())]


def _apply_ramps(node, items):
    node.ramps.clear()
    for it in items or ():
        r = node.ramps.add()
        r.name = it.get("name", "ramp")
        r.kind = it.get("kind", "FLOAT")
        for st in it.get("stops", ()):
            s = r.stops.add()
            s.pos = float(st.get("pos", 0.0))
            s.val = float(st.get("val", 0.0))
            if "col" in st:
                s.col = tuple(st["col"])
            s.interp = st.get("interp", "LINEAR")


def _serialize_exprs(node):
    return [{"param": e.param, "text": e.text, "enabled": bool(e.enabled)}
            for e in getattr(node, "exprs", ())]


def _apply_exprs(node, items):
    node.exprs.clear()
    for it in items or ():
        e = node.exprs.add()
        e.param = it.get("param", "")
        e.text = it.get("text", "")
        e.enabled = bool(it.get("enabled", True))


def _serialize_tree(tree):
    if tree is None:
        return None
    nodes_data = []
    for n in tree.nodes:
        if n.bl_idname == "NodeFrame":
            nodes_data.append({
                "idname": n.bl_idname, "name": n.name, "label": n.label,
                "location": [float(n.location.x), float(n.location.y)],
                "width": float(n.width), "height": float(n.height),
                "color": [float(c) for c in n.color], "use_custom_color": bool(n.use_custom_color),
            })
            continue
        nd = {
            "idname": n.bl_idname, "name": n.name, "label": n.label,
            "location": [float(n.location.x), float(n.location.y)],
            "color": [float(c) for c in n.color], "use_custom_color": bool(n.use_custom_color),
        }
        if hasattr(n, "CONTEXTS"):
            nd.update({
                "props": _serialize_props(n),
                "exprs": _serialize_exprs(n),
                "spares": _serialize_spares(n),
                "ramps": _serialize_ramps(n),
                "flags": {
                    "display": bool(n.flag_display), "render": bool(n.flag_render),
                    "bypass": bool(n.flag_bypass), "template": bool(n.flag_template),
                },
                "asset_name": getattr(n, "asset_name", ""),
                "child": _serialize_tree(n.child) if n.child else None,
            })
        nodes_data.append(nd)
    links_data = []
    for l in tree.links:
        if not C.link_ok(l):
            continue
        fi = next((i for i, s in enumerate(l.from_node.outputs) if s == l.from_socket), 0)
        ti = next((i for i, s in enumerate(l.to_node.inputs) if s == l.to_socket), 0)
        links_data.append([l.from_node.name, fi, l.to_node.name, ti])
    return {"context": tree.apr_context, "nodes": nodes_data, "links": links_data}


def _populate_tree(tree, data):
    if not data:
        return
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    created = {}
    for nd in data.get("nodes", ()):
        idn = legacy.upgrade_idname(nd["idname"])
        try:
            n = tree.nodes.new(idn)
        except Exception:
            continue
        # Remove auto-created child nodes if we're going to repopulate them
        n.name = nd["name"]
        if nd.get("label"):
            n.label = nd["label"]
        loc = nd.get("location", (0.0, 0.0))
        n.location = (loc[0], loc[1])
        if nd.get("use_custom_color"):
            n.use_custom_color = True
            n.color = tuple(nd.get("color", (0.3, 0.3, 0.3)))
        if hasattr(n, "CONTEXTS"):
            _apply_props(n, nd.get("props"))
            _apply_exprs(n, nd.get("exprs"))
            _apply_spares(n, nd.get("spares"))
            _apply_ramps(n, nd.get("ramps"))
            if nd.get("asset_name") and hasattr(n, "asset_name"):
                n.asset_name = nd["asset_name"]
            if nd.get("child") and n.child is not None:
                _populate_tree(n.child, nd["child"])
            fl = nd.get("flags", {})
            n.flag_display = bool(fl.get("display", False))
            n.flag_render = bool(fl.get("render", False))
            n.flag_template = bool(fl.get("template", False))
            n.flag_bypass = bool(fl.get("bypass", False))
        created[nd["name"]] = n
    # Fix any paired For-Each Begin auto-created during init that wasn't in serialized list
    expected = {nd["name"] for nd in data.get("nodes", ())}
    for n in list(tree.nodes):
        if n.name not in expected:
            tree.nodes.remove(n)
    for fn, fi, tn, ti in data.get("links", ()):
        a, b = created.get(fn), created.get(tn)
        if a is not None and b is not None and fi < len(a.outputs) and ti < len(b.inputs):
            tree.links.new(a.outputs[fi], b.inputs[ti])
    ensure_vertical(tree)


# --------------------------------------------------------------------- Aether Assets
def save_asset(subnet, name=None, category="Aether Assets", directory=None):
    """Save a Subnetwork node as a reusable Aether Asset (.json)."""
    folder = directory or ASSET_DIR
    os.makedirs(folder, exist_ok=True)
    asset_name = (name or getattr(subnet, "asset_name", "") or subnet.name).strip()
    safe = _safe(asset_name)
    path = os.path.join(folder, f"{safe}.json")
    payload = {
        "format": "aether_asset_v1",
        "name": asset_name,
        "category": category,
        "spares": _serialize_spares(subnet),
        "ramps": _serialize_ramps(subnet),
        "tree": _serialize_tree(subnet.child),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if hasattr(subnet, "asset_name"):
        subnet.asset_name = asset_name
    return path


def list_assets(directory=None):
    """Return list of (name, filepath) for every saved Aether Asset."""
    folder = directory or ASSET_DIR
    if not os.path.isdir(folder):
        return []
    out = []
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(folder, fn)
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("format") == "aether_asset_v1":
                out.append((data.get("name", os.path.splitext(fn)[0]), p))
        except Exception:
            continue
    return out


def load_asset(tree, filepath, location=(0.0, 0.0)):
    """Instantiate a saved Aether Asset as a Subnetwork node in `tree`."""
    from .trees import base_name, unique_name
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    n = tree.nodes.new("APR_GEO_subnet")
    asset_name = data.get("name", os.path.splitext(os.path.basename(filepath))[0])
    n.name = unique_name(tree, base_name(asset_name) or "asset")
    if hasattr(n, "asset_name"):
        n.asset_name = asset_name
    n.label = asset_name
    n.location = location
    _apply_spares(n, data.get("spares"))
    _apply_ramps(n, data.get("ramps"))
    if n.child is not None:
        from .trees import child_path
        n.child.name = n.child.apr_path = child_path(tree, n.name)
        _populate_tree(n.child, data.get("tree"))
    ensure_vertical(tree)
    C.schedule(tree)
    return n


def promote_param(subnet, child_node, prop_name, spare_name=None):
    """Promote child_node.<prop_name> onto subnet.spares and bind child expression to ch('../<spare_name>')."""
    if prop_name not in child_node.bl_rna.properties:
        raise ValueError(f"{child_node.name} has no parameter '{prop_name}'")
    prop = child_node.bl_rna.properties[prop_name]
    cur = getattr(child_node, prop_name)
    sname = _safe(spare_name or f"{child_node.name}_{prop_name}")
    # Ensure unique spare name on subnet
    existing = {s.name for s in subnet.spares}
    if sname in existing:
        k = 2
        while f"{sname}_{k}" in existing:
            k += 1
        sname = f"{sname}_{k}"
    sp = subnet.spares.add()
    sp.name = sname
    arr_len = getattr(prop, "array_length", 0)
    if prop.type == "FLOAT" and arr_len == 3 and prop.subtype == "COLOR":
        sp.kind = "COLOR"
        sp.c = tuple(cur)
    elif prop.type == "FLOAT" and arr_len == 3:
        sp.kind = "VECTOR"
        sp.v = tuple(cur)
    elif prop.type == "INT" and arr_len == 0:
        sp.kind = "INT"
        sp.i = int(cur)
    elif prop.type == "STRING":
        sp.kind = "STRING"
        sp.s = str(cur)
    else:
        sp.kind = "FLOAT"
        sp.f = float(cur[0] if arr_len > 0 else cur)
    # Bind expression on child_node
    ex = next((e for e in child_node.exprs if e.param == prop_name), None)
    if ex is None:
        ex = child_node.exprs.add()
        ex.param = prop_name
    ex.text = f'ch("../{sname}")'
    ex.enabled = True
    C.schedule(subnet.id_data)
    return sp


# --------------------------------------------------------------------- Node Presets
def save_preset(node, preset_name, directory=None):
    folder = os.path.join(directory or PRESET_DIR, _safe(node.bl_idname))
    os.makedirs(folder, exist_ok=True)
    safe = _safe(preset_name)
    path = os.path.join(folder, f"{safe}.json")
    payload = {
        "format": "aether_preset_v1",
        "name": preset_name.strip() or safe,
        "idname": node.bl_idname,
        "props": _serialize_props(node),
        "exprs": _serialize_exprs(node),
        "spares": _serialize_spares(node),
        "ramps": _serialize_ramps(node),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def list_presets(bl_idname, directory=None):
    old = legacy.old_idname(bl_idname)
    folders = [os.path.join(directory or PRESET_DIR, _safe(i)) for i in (bl_idname, old) if i]
    out = []
    for p in sorted(os.path.join(d, fn) for d in folders if os.path.isdir(d) for fn in os.listdir(d)):
        if not p.endswith(".json"):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("format") == "aether_preset_v1":
                out.append((data.get("name", os.path.splitext(os.path.basename(p))[0]), p))
        except Exception:
            continue
    return out


def load_preset(node, filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    _apply_props(node, data.get("props"))
    _apply_exprs(node, data.get("exprs"))
    if data.get("spares"):
        _apply_spares(node, data.get("spares"))
    if data.get("ramps"):
        _apply_ramps(node, data.get("ramps"))
    C.schedule(node.id_data)
