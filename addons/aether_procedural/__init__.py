bl_info = {
    "name": "Aether Procedural",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "Aether Procedural workspace / Node Editor > Aether Procedural",
    "description": "Node-based procedural networks: OBJ/SOP/DOP nodes, auto-cook, flags, parameter pane, "
                   "Attribute Wrangle, Blender modifier/Geometry Nodes bridges and Aether simulation solvers",
    "category": "Node",
}

import bpy

from . import cook, params, trees
from . import nodes, ui


def _classes():
    return list(params.CLASSES) + list(trees.CLASSES) + nodes.classes() + ui.classes()


def register():
    for c in _classes():
        bpy.utils.register_class(c)
    cook.register()
    nodes.register()
    ui.register()


def unregister():
    ui.unregister()
    nodes.unregister()
    cook.unregister()
    for c in reversed(_classes()):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
