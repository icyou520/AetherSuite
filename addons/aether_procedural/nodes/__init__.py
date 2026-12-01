"""Node registry: every node class, grouped by context and Tab-menu category."""

import importlib

MODULES = ("obj", "sop_generate", "sop_core", "sop_modify", "sop_attrib", "sop_extra", "sop_modeling",
           "sop_fx", "sop_heightfield", "sop_vdb", "sop_flow", "sop_code", "sop_bridge",
           "sop_fields", "sop_aether", "dop", "dop_solvers")
_loaded = []


def modules():
    if not _loaded:
        for name in MODULES:
            try:
                _loaded.append(importlib.import_module(f".{name}", __package__))
            except ImportError as e:
                print(f"[Aether Procedural] node module {name} unavailable: {e}")
    return _loaded


def classes():
    out = []
    for m in modules():
        out.extend(getattr(m, "CLASSES", ()))
    return out


def register():
    for m in modules():
        if hasattr(m, "register"):
            m.register()


def unregister():
    for m in modules():
        if hasattr(m, "unregister"):
            m.unregister()


def by_context(ctx):
    cats = {}
    for c in classes():
        avail = getattr(c, "available", None)
        if ctx in getattr(c, "CONTEXTS", ()) and getattr(c, "TAB", True) and (avail is None or avail()):
            cats.setdefault(c.CATEGORY, []).append(c)
    for v in cats.values():
        v.sort(key=lambda c: c.bl_label)
    return cats
