"""Minimal Geometry Nodes builder: sockets by name/index, constants or links."""

import bpy


class G:
    def __init__(self, name):
        old = bpy.data.node_groups.get(name)
        if old is not None and old.bl_idname == "GeometryNodeTree":
            # rebuild in place so existing modifiers keep pointing at the group
            old.interface.clear()
            old.nodes.clear()
            self.t = old
        else:
            self.t = bpy.data.node_groups.new(name, "GeometryNodeTree")
        if hasattr(self.t, "is_modifier"):
            self.t.is_modifier = True
        self.t.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        self.t.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.gi = self.t.nodes.new("NodeGroupInput")
        self.go = self.t.nodes.new("NodeGroupOutput")
        self.gi.location = (-400, 0)
        self._x = 0
        self._y = 0

    # ------------------------------------------------------------ interface
    def inp(self, name, stype, default=None, mn=None, mx=None, subtype=None, desc=""):
        s = self.t.interface.new_socket(name=name, in_out="INPUT", socket_type=f"NodeSocket{stype}")
        if subtype is not None and hasattr(s, "subtype"):
            try:
                s.subtype = subtype
            except TypeError:
                pass
        if default is not None:
            s.default_value = default
        if mn is not None:
            s.min_value = mn
        if mx is not None:
            s.max_value = mx
        if desc:
            s.description = desc
        return [o for o in self.gi.outputs if o.name == name][-1]

    @property
    def geo_in(self):
        return self.gi.outputs[0]

    def output(self, geo):
        self.t.links.new(geo, self.go.inputs[0])
        self.go.location = (self._x + 200, 0)

    # ------------------------------------------------------------ nodes
    def n(self, idname, ins=None, **props):
        node = self.t.nodes.new(idname)
        for k, v in props.items():
            setattr(node, k, v)
        node.location = (self._x, self._y)
        self._y -= 180
        if self._y < -1400:
            self._y = 0
            self._x += 220
        for k, v in (ins or {}).items():
            self.set(node, k, v)
        return node

    @staticmethod
    def sock(node, key, out=False):
        coll = node.outputs if out else node.inputs
        if isinstance(key, int):
            return coll[key]
        socks = [s for s in coll if s.enabled]
        if isinstance(key, tuple):
            name, k = key
            return [s for s in socks if s.name == name][k]
        return next((s for s in socks if s.name == key), None) or next(s for s in coll if s.name == key)

    def set(self, node, key, v):
        s = self.sock(node, key)
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, s)
        else:
            s.default_value = v

    def o(self, node, key=0):
        return self.sock(node, key, out=True)

    # ------------------------------------------------------------ math helpers
    def m(self, op, a, b=None, c=None, clamp=False):
        node = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.set(node, i, v)
        return node.outputs[0]

    def vm(self, op, a, b=None, scale=None):
        node = self.n("ShaderNodeVectorMath", operation=op)
        if a is not None:
            self.set(node, 0, a)
        if b is not None:
            self.set(node, 1, b)
        if scale is not None:
            self.set(node, 3, scale)
        return node

    def vec(self, op, a, b=None, scale=None):
        return self.vm(op, a, b, scale).outputs[0]

    def val(self, op, a, b=None):
        return self.vm(op, a, b).outputs[1]

    def xyz(self, x=0.0, y=0.0, z=0.0):
        return self.o(self.n("ShaderNodeCombineXYZ", ins={"X": x, "Y": y, "Z": z}))

    def sep(self, v):
        return self.n("ShaderNodeSeparateXYZ", ins={"Vector": v})

    def switch(self, kind, cond, false, true):
        return self.o(self.n("GeometryNodeSwitch", input_type=kind,
                             ins={"Switch": cond, "False": false, "True": true}))

    def smooth(self, v, a, b, lo=0.0, hi=1.0):
        return self.o(self.n("ShaderNodeMapRange", data_type="FLOAT", interpolation_type="SMOOTHSTEP",
                             clamp=True, ins={"Value": v, "From Min": a, "From Max": b,
                                              "To Min": lo, "To Max": hi}))

    def rand(self, kind, lo, hi, seed, ident=None):
        ins = {"Min": lo, "Max": hi, "Seed": seed}
        if ident is not None:
            ins["ID"] = ident
        return self.o(self.n("FunctionNodeRandomValue", data_type=kind, ins=ins))

    def attr(self, name, kind):
        return self.o(self.n("GeometryNodeInputNamedAttribute", data_type=kind, ins={"Name": name}))

    def store(self, geo, name, kind, domain, value, sel=None):
        ins = {"Geometry": geo, "Name": name, "Value": value}
        if sel is not None:
            ins["Selection"] = sel
        return self.o(self.n("GeometryNodeStoreNamedAttribute", data_type=kind, domain=domain, ins=ins))

    def compare(self, kind, op, a, b):
        return self.o(self.n("FunctionNodeCompare", data_type=kind, operation=op, ins={"A": a, "B": b}))

    def time(self):
        return self.n("GeometryNodeInputSceneTime")
