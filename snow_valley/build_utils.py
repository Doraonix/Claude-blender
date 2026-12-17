"""Small helpers shared by the scene modules."""
import numpy as np
import bpy


def new_mesh_object(name, verts, faces, collection=None, smooth=True):
    """Fast mesh creation from numpy arrays (faces: (n,k) int array of k-gons)."""
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    nv, nf, k = len(verts), len(faces), faces.shape[1]
    me.vertices.add(nv)
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(nf * k)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * k, k, dtype=np.int32))
    me.update(calc_edges=True)
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


class NodeBuilder:
    """Tiny helper to write shader node trees compactly."""

    def __init__(self, tree):
        self.t = tree
        self.n = tree.nodes
        self.l = tree.links

    def node(self, kind, **props):
        nd = self.n.new(kind)
        for k, v in props.items():
            if k.startswith("in_"):
                key = k[3:]
                key = int(key) if key.isdigit() else key.replace("__", " ")
                nd.inputs[key].default_value = v
            else:
                setattr(nd, k, v)
        return nd

    def link(self, a, b):
        self.l.new(a, b)
        return b

    def math(self, op, a, b=None, clamp=False):
        nd = self.n.new("ShaderNodeMath")
        nd.operation = op
        nd.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                nd.inputs[i].default_value = v
            else:
                self.l.new(v, nd.inputs[i])
        return nd.outputs[0]

    def mix_rgb(self, fac, a, b, blend="MIX"):
        nd = self.n.new("ShaderNodeMix")
        nd.data_type = "RGBA"
        nd.blend_type = blend
        for sock, v in ((nd.inputs[0], fac), (nd.inputs[6], a), (nd.inputs[7], b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = v
            else:
                self.l.new(v, sock)
        return nd.outputs[2]

    def map_range(self, v, fmin, fmax, tmin=0.0, tmax=1.0, interp="SMOOTHSTEP", clamp=True):
        nd = self.n.new("ShaderNodeMapRange")
        nd.interpolation_type = interp
        nd.clamp = clamp
        self.l.new(v, nd.inputs[0])
        nd.inputs[1].default_value = fmin
        nd.inputs[2].default_value = fmax
        nd.inputs[3].default_value = tmin
        nd.inputs[4].default_value = tmax
        return nd.outputs[0]


def new_material(name):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    return m, NodeBuilder(nt)


def principled(nb, base=None, rough=0.5, **kw):
    p = nb.node("ShaderNodeBsdfPrincipled")
    if base is not None:
        if isinstance(base, tuple):
            p.inputs["Base Color"].default_value = base if len(base) == 4 else (*base, 1.0)
        else:
            nb.link(base, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    for k, v in kw.items():
        key = k.replace("_", " ")
        if isinstance(v, (int, float, tuple)):
            p.inputs[key].default_value = v
        else:
            nb.link(v, p.inputs[key])
    return p


