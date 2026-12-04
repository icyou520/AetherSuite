"""Aether Procedural UI: network operators, Tab menu, hotkeys, overlays, parameter pane, workspace."""

import importlib

MODULES = ("util", "ops", "network", "panels", "spreadsheet", "presets_browser", "overlay", "gizmos", "workspace", "ladder", "keymap")
_mods = []


def _modules():
    if not _mods:
        for n in MODULES:
            _mods.append(importlib.import_module(f".{n}", __package__))
    return _mods


def classes():
    out = []
    for m in _modules():
        out.extend(getattr(m, "CLASSES", ()))
    return out


def register():
    for m in _modules():
        if hasattr(m, "register"):
            m.register()


def unregister():
    for m in reversed(_modules()):
        if hasattr(m, "unregister"):
            m.unregister()
