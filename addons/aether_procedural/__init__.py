bl_info = {
    "name": "Aether Procedural",
    "author": "Aether",
    "version": (1, 3, 0),
    "blender": (5, 0, 0),
    "location": "Aether Procedural workspace / Node Editor > Aether Procedural",
    "description": "Node-based procedural networks: scene, geometry and dynamics nodes, auto-cook, flags, "
                   "parameter pane, Attribute Script, Blender modifier/Geometry Nodes bridges and Aether "
                   "simulation solvers",
    "category": "Node",
}

import bpy

from . import cook, legacy, params, trees
from . import nodes, ui


def _classes():
    node_classes = nodes.classes()
    return (list(params.CLASSES) + list(trees.CLASSES) + node_classes + ui.classes()
            + legacy.aliases(node_classes))


def register():
    for c in _classes():
        bpy.utils.register_class(c)
    cook.register()
    nodes.register()
    ui.register()
    legacy.register()


def unregister():
    legacy.unregister()
    ui.unregister()
    nodes.unregister()
    cook.unregister()
    for c in reversed(_classes()):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
