"""Run Geo through real Blender data (modifiers, Geometry Nodes, curves, text) on hidden carrier objects."""

import bpy

from . import cook, meshio
from .geo import Geo


def _link(ob):
    col = cook.internal_collection()
    if ob.name not in col.objects:
        col.objects.link(ob)
    ob["apr_carrier"] = True
    ob.hide_render = True
    return ob


def temp_mesh_object(geo, name="APR_tmp"):
    me = bpy.data.meshes.new(name)
    if geo is not None:
        meshio.to_mesh(geo, me)
    return _link(bpy.data.objects.new(name, me))


def remove(ob):
    if ob is None:
        return
    data = ob.data
    bpy.data.objects.remove(ob)
    if data is not None and data.users == 0:
        coll = {bpy.types.Mesh: bpy.data.meshes, bpy.types.Curve: bpy.data.curves,
                bpy.types.TextCurve: bpy.data.curves}.get(type(data))
        if coll is not None:
            coll.remove(data)


def evaluate(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    return meshio.from_object(ob, dg, world=False)


def with_modifiers(geo, setup):
    """Apply modifiers configured by setup(ob) to geo and return the evaluated result."""
    ob = temp_mesh_object(geo)
    try:
        setup(ob)
        return evaluate(ob)
    finally:
        remove(ob)


def persistent(owner_key, geo, kind="MESH"):
    """A carrier kept alive across cooks (its modifier stack is the node's parameters)."""
    name = f"APR_carrier_{owner_key}"
    ob = bpy.data.objects.get(name)
    if ob is None or not ob.get("apr_carrier"):
        me = bpy.data.meshes.new(name)
        ob = bpy.data.objects.new(name, me)
    _link(ob)
    if geo is not None:
        meshio.to_mesh(geo, ob.data)
    return ob


def text_geo(body, size=1.0, extrude=0.0, font=None, align="CENTER", resolution=4):
    cu = bpy.data.curves.new("APR_font", "FONT")
    cu.body = body or " "
    cu.size = size
    cu.extrude = extrude
    cu.align_x = align
    cu.resolution_u = resolution
    if font is not None:
        cu.font = font
    ob = _link(bpy.data.objects.new("APR_font", cu))
    try:
        return evaluate(ob)
    finally:
        remove(ob)
    return Geo()
