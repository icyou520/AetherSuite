"""Upgrade files saved by Aether Procedural 1.0: old node IDs, the old root network path and old cache layout.

Old node types are registered as hidden clones of their current classes so their saved values stay readable;
on load each one is replaced by a current node with the same values, links and child network.
"""

import json
import os
import re

import bpy
from bpy.app.handlers import persistent

from .trees import TREE, ensure_vertical

ROOT = "/scene"
_OLD_ROOT = "/obj"
_PREFIXES = (("APR_GEO_", "APR_SOP_"), ("APR_DYN_", "APR_DOP_"), ("APR_SCN_", "APR_OBJ_"))
_RENAMED = {
    "APR_GEO_attribscript": "APR_SOP_attribwrangle", "APR_GEO_volumescript": "APR_SOP_volumewrangle",
    "APR_DYN_particlescript": "APR_DOP_popwrangle", "APR_DYN_liveparticles": "APR_DOP_popsolver",
    "APR_GEO_removegroup": "APR_SOP_blast", "APR_GEO_noisedisplace": "APR_SOP_mountain",
    "APR_GEO_inflate": "APR_SOP_peak", "APR_GEO_bevel": "APR_SOP_polybevel", "APR_GEO_bridge": "APR_SOP_polybridge",
    "APR_GEO_expand2d": "APR_SOP_polyexpand2d", "APR_GEO_extrude": "APR_SOP_polyextrude",
    "APR_GEO_fillholes": "APR_SOP_polyfill", "APR_GEO_reduce": "APR_SOP_polyreduce", "APR_GEO_wire": "APR_SOP_polywire",
    "APR_GEO_dynnet": "APR_SOP_dopnet", "APR_GEO_dynimport": "APR_SOP_dopimport",
    "APR_GEO_geosolver": "APR_SOP_sopsolver", "APR_GEO_materialfracture": "APR_SOP_rbdmaterialfracture",
    "APR_GEO_objectimport": "APR_SOP_objectmerge", "APR_GEO_terrain": "APR_SOP_heightfield",
    "APR_GEO_terrain_noise": "APR_SOP_hf_noise", "APR_GEO_terrain_erode": "APR_SOP_hf_erode",
    "APR_GEO_terrain_mask": "APR_SOP_hf_mask_feature", "APR_GEO_terrain_scatter": "APR_SOP_hf_scatter",
    "APR_GEO_terrain_convert": "APR_SOP_hf_convert",
}
_PROPS = {"geopath": "soppath", "dynpath": "doppath"}
_ENUMS = {("source", "GEO"): "SOP"}
_PATH_RE = re.compile(r"(?<![\w.~])/obj(?=/|\b)")

OLD_TO_NEW = {}
_aliases = []


def old_idname(new):
    if new in _RENAMED:
        return _RENAMED[new]
    for cur, old in _PREFIXES:
        if new.startswith(cur):
            return old + new[len(cur):]
    return None


def upgrade_idname(idname):
    return OLD_TO_NEW.get(idname, idname)


def upgrade_path(s):
    return _PATH_RE.sub(ROOT, s) if s else s


def _rename_keys(seq):
    out = []
    for p in seq:
        if isinstance(p, tuple):
            out.append((p[0], tuple(_PROPS.get(x, x) for x in p[1])))
        else:
            out.append(_PROPS.get(p, p))
    return tuple(out)


def _clone(cls, idname):
    ns = {k: v for k, v in cls.__dict__.items() if k not in ("__dict__", "__weakref__", "bl_rna")}
    ann = dict(cls.__dict__.get("__annotations__", {}))
    for new, old in _PROPS.items():
        for base in cls.__mro__:
            prop = base.__dict__.get("__annotations__", {}).get(new)
            if prop is not None:
                ann[old] = prop
                break
    ns["__annotations__"] = ann
    ns["bl_idname"] = idname
    ns["PARAMS"] = _rename_keys(getattr(cls, "PARAMS", ()))
    return type(idname, cls.__bases__, ns)


def aliases(classes):
    """Hidden node types for every 1.0 idname, cloned from the current classes."""
    if not _aliases:
        for c in classes:
            if not issubclass(c, bpy.types.Node):
                continue
            old = old_idname(getattr(c, "bl_idname", ""))
            if old:
                OLD_TO_NEW[old] = c.bl_idname
                _aliases.append(_clone(c, old))
    return list(_aliases)


# --------------------------------------------------------------------- property copy
_NODE_BASE = None


def _node_base():
    global _NODE_BASE
    if _NODE_BASE is None:
        _NODE_BASE = {p.identifier for p in bpy.types.Node.bl_rna.properties}
    return _NODE_BASE


def _copy_rna(src, dst, skip):
    for p in src.bl_rna.properties:
        k = p.identifier
        if k in skip or k not in dst.bl_rna.properties:
            continue
        try:
            if p.type == "COLLECTION":
                dcol = getattr(dst, k)
                if not hasattr(dcol, "add"):
                    continue
                dcol.clear()
                for item in getattr(src, k):
                    _copy_rna(item, dcol.add(), {"rna_type"})
            elif p.type == "POINTER":
                v = getattr(src, k)
                if v is None or isinstance(v, bpy.types.ID):
                    if not p.is_readonly:
                        setattr(dst, k, v)
                else:
                    _copy_rna(v, getattr(dst, k), {"rna_type"})
            elif not p.is_readonly:
                v = getattr(src, k)
                setattr(dst, k, tuple(v) if getattr(p, "array_length", 0) else v)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass


def _replace(tree, old):
    ins = [[l.from_socket for l in s.links] for s in old.inputs]
    outs = [[l.to_socket for l in s.links] for s in old.outputs]
    name = old.name
    old.name = name + "_legacy"
    new = tree.nodes.new(OLD_TO_NEW[old.bl_idname])
    auto_child = new.child if hasattr(new, "child") else None
    _copy_rna(old, new, _node_base() | {"flag_display", "flag_render", "flag_bypass", "flag_template"})
    for newp, oldp in _PROPS.items():
        if newp in new.bl_rna.properties and oldp in old.bl_rna.properties:
            setattr(new, newp, getattr(old, oldp))
    if auto_child is not None and auto_child != new.child and auto_child.users == 0:
        bpy.data.node_groups.remove(auto_child)
    for k in ("location", "width", "label", "hide", "mute", "parent", "use_custom_color", "color"):
        try:
            setattr(new, k, getattr(old, k))
        except (AttributeError, TypeError, ValueError):
            pass
    for k in ("flag_bypass", "flag_template", "flag_render", "flag_display"):
        if hasattr(new, k):
            setattr(new, k, getattr(old, k))
    tree.nodes.remove(old)
    new.name = name
    for i, socks in enumerate(ins):
        for fs in socks:
            if i < len(new.inputs):
                tree.links.new(fs, new.inputs[i])
    for i, socks in enumerate(outs):
        for ts in socks:
            if i < len(new.outputs):
                tree.links.new(new.outputs[i], ts)


def _fix_strings(node):
    for e in getattr(node, "exprs", ()):
        e.text = upgrade_path(e.text)
    for pname in getattr(node, "parm_names", lambda: ())():
        p = node.bl_rna.properties.get(pname)
        if p is not None and p.type == "STRING" and not p.is_readonly:
            v = getattr(node, pname)
            nv = upgrade_path(v)
            if nv != v:
                setattr(node, pname, nv)


# --------------------------------------------------------------------- dynamics caches
def _legacy_tree_signature(ng):
    """tree_signature() as 1.0 computed it for a network still made of legacy nodes."""
    import hashlib
    from .nodes.geo_bridge import _val
    base = _node_base() | {"location", "width", "select"}
    renamed = set(_PROPS.values())
    h = hashlib.md5()
    for n in ng.nodes:
        parts = [n.name, n.bl_idname, bool(n.mute)]
        for p in n.bl_rna.properties:
            k = p.identifier
            if k in base or p.type == "COLLECTION" or k in renamed:
                continue
            try:
                v = _val(getattr(n, _PROPS[k] if k in _PROPS else k))
                parts.append((_PROPS.get(k, k), _ENUMS.get((k, v), v)))
            except Exception:
                pass
        for s in n.inputs:
            if not s.is_linked and hasattr(s, "default_value"):
                try:
                    parts.append((s.identifier, _val(s.default_value)))
                except Exception:
                    pass
        h.update(repr(parts).encode())
    for l in ng.links:
        h.update(repr((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier,
                       l.is_muted)).encode())
    return h.hexdigest()


def _legacy_signature(net):
    import hashlib
    from . import cook as C
    t = net.child
    parts = [_legacy_tree_signature(t) if t is not None else "",
             tuple((k, C._key_value(v)) for k, v in sorted(net.eval_params(C.Ctx()).items()) if k != "cache_dir")]
    return hashlib.md5(repr(parts).encode()).hexdigest()


def _cache_record(net):
    from .nodes.dyn import _safe
    if net.cache_dir.strip():
        folder = net.folder()
    else:
        hip = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.app.tempdir
        folder = os.path.join(hip, "apr_cache", "dop", _safe(f"{net.id_data.apr_path}/{net.name}"))
    fresh = False
    try:
        with open(os.path.join(folder, "meta.json")) as fh:
            fresh = json.load(fh).get("signature") == _legacy_signature(net)
    except (OSError, ValueError):
        return None
    except Exception:
        pass
    return net.id_data, net.name, folder, fresh


def _move_cache(rec):
    from .nodes.dyn import dyn_signature
    tree, name, old_folder, fresh = rec
    net = tree.nodes.get(name)
    if net is None or not hasattr(net, "folder"):
        return
    folder = net.folder()
    if old_folder != folder:
        if os.path.exists(folder):
            return
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        os.rename(old_folder, folder)
        try:
            os.rmdir(os.path.dirname(old_folder))
        except OSError:
            pass
    for fn in os.listdir(folder):
        if fn.startswith("dop.") and fn.endswith(".aprgeo"):
            os.replace(os.path.join(folder, fn), os.path.join(folder, "dyn." + fn[4:]))
    if fresh:
        mp = os.path.join(folder, "meta.json")
        with open(mp) as fh:
            meta = json.load(fh)
        meta["signature"] = dyn_signature(net)
        with open(mp, "w") as fh:
            json.dump(meta, fh, indent=1)


# --------------------------------------------------------------------- entry points
def migrate():
    """Upgrade every Aether network in the open file. Returns the number of nodes converted."""
    trees = [t for t in bpy.data.node_groups if t.bl_idname == TREE]
    stale = [t for t in trees if t.apr_path.startswith(_OLD_ROOT) or t.name.startswith(_OLD_ROOT)
             or any(n.bl_idname in OLD_TO_NEW for n in t.nodes)]
    if not stale:
        return 0
    old_net = _RENAMED["APR_GEO_dynnet"]
    caches = [r for r in (_cache_record(n) for t in trees for n in t.nodes if n.bl_idname == old_net) if r]
    for t in trees:
        t.apr_path = upgrade_path(t.apr_path)
        if _PATH_RE.match(t.name):
            t.name = upgrade_path(t.name)
        if t.name == ROOT:
            t.use_fake_user = True
    count = 0
    for t in trees:
        for n in [n for n in t.nodes if n.bl_idname in OLD_TO_NEW]:
            _replace(t, n)
            count += 1
    for t in trees:
        for n in t.nodes:
            _fix_strings(n)
        ensure_vertical(t)
    for rec in caches:
        try:
            _move_cache(rec)
        except OSError as e:
            print(f"[Aether Procedural] could not move cache {rec[2]}: {e}")
    from . import cook
    for t in trees:
        cook.schedule(t)
    print(f"[Aether Procedural] upgraded {count} node(s) from an older version")
    return count


@persistent
def _on_load(_dummy):
    migrate()


def _deferred():
    migrate()
    return None


def register():
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    bpy.app.timers.register(_deferred, first_interval=0.1)


def unregister():
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
