#!/usr/bin/env python
"""[demo-geom] Build scene.blend from the demo deliverables (Blender 3.6 as Python module, no GUI, no GPU).
usage: PYTHONPATH=<bpy36> python demo_blend.py <demo_dir> <out.blend>
<demo_dir> (= Exports/demo): room_mesh.ply, room_pointcloud_down.ply (metric, z up, floor z = 0), optional objects.json and
distances.csv (metric). Collections in the file:
  Room       room_mesh (walls, floor, equipment; vertex colours), floor_reference_plane (idealised z = 0 plane, not measured), room_ceiling (everything above the cut height, hidden so that
             the room can be viewed from above), room_pointcloud (downsampled RGB points, hidden; shown as points by geometry nodes)
  Objects    one wire box + label per object of objects.json (robot and operating table highlighted)
  Distances  one line + label per row of distances.csv that has two end points
  View       cameras (top, oblique) and a 1 m scale bar at the origin
Unit system: metric, 1 Blender unit = 1 m."""
import csv, json, os, sys
import numpy as np, trimesh, bpy

demo, out = sys.argv[1:3]
CEIL_CUT = 2.25                                         # m; faces above belong to room_ceiling
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 1.0; sc.unit_settings.length_unit = "METERS"


def coll(name):
    c = bpy.data.collections.new(name); sc.collection.children.link(c); return c


def vcol_material(name, emission=0.9):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]; vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"]); nt.links.new(vc.outputs["Color"], bsdf.inputs["Emission"])
    bsdf.inputs["Emission Strength"].default_value = emission; bsdf.inputs["Roughness"].default_value = 1.0; bsdf.inputs["Specular"].default_value = 0.0
    return m


def flat_material(name, rgba):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgba; b.inputs["Emission"].default_value = rgba; b.inputs["Emission Strength"].default_value = 1.0
    m.diffuse_color = rgba; return m


def make_mesh(name, V, F, C, collection, material):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    if F is not None and len(F):
        me.loops.add(3 * len(F)); me.polygons.add(len(F))
        me.loops.foreach_set("vertex_index", np.asarray(F, np.int32).ravel())
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(F), 3, dtype=np.int32)); me.polygons.foreach_set("loop_total", np.full(len(F), 3, np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.update(calc_edges=True); me.validate()
    if C is not None:
        ca = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        rgba = np.concatenate([np.asarray(C, np.float32)[:, :3] / 255.0, np.ones((len(C), 1), np.float32)], 1)
        rgba[:, :3] = rgba[:, :3] ** 2.2                                   # sRGB -> linear (Blender colour attributes are linear)
        ca.data.foreach_set("color", rgba.ravel()); me.color_attributes.active_color = ca; me.color_attributes.render_color_index = 0
    ob = bpy.data.objects.new(name, me); collection.objects.link(ob)
    if material is not None: me.materials.append(material)
    return ob


room = coll("Room"); mat = vcol_material("room_vertex_colour")
tm = trimesh.load(demo + "/room_mesh.ply", process=False)
V = np.asarray(tm.vertices); F = np.asarray(tm.faces); C = np.asarray(tm.visual.vertex_colors)
up = V[F][:, :, 2].mean(1) > CEIL_CUT


def sub(mask):
    f = F[mask]; idx = np.unique(f); remap = np.full(len(V), -1, np.int64); remap[idx] = np.arange(len(idx)); return V[idx], remap[f], C[idx]


ob_room = make_mesh("room_mesh", *sub(~up), room, mat)
ob_ceil = make_mesh("room_ceiling", *sub(up), room, mat); ob_ceil.hide_viewport = True; ob_ceil.hide_render = True; ob_ceil.hide_set(True) if bpy.context.view_layer.objects.get(ob_ceil.name) else None
print("room_mesh: %d faces, room_ceiling: %d faces (cut at %.2f m)" % ((~up).sum(), up.sum(), CEIL_CUT))

# idealised floor at z = 0 (NOT measured geometry): closes the holes where the glossy floor could not be reconstructed
fl_lo, fl_hi = V.min(0), V.max(0)
make_mesh("floor_reference_plane", [(fl_lo[0], fl_lo[1], 0), (fl_hi[0], fl_lo[1], 0), (fl_hi[0], fl_hi[1], 0), (fl_lo[0], fl_hi[1], 0)],
          np.array([[0, 1, 2], [0, 2, 3]]), None, room, flat_material("floor_reference", (0.35, 0.35, 0.37, 1)))

pcp = demo + "/room_pointcloud_down.ply"
if os.path.exists(pcp):
    pc = trimesh.load(pcp, process=False); PV = np.asarray(pc.vertices); PC = np.asarray(pc.colors) if hasattr(pc, "colors") else np.asarray(pc.visual.vertex_colors)
    ob_pc = make_mesh("room_pointcloud", PV, None, PC, room, mat)
    ng = bpy.data.node_groups.new("points_display", "GeometryNodeTree")
    ng.inputs.new("NodeSocketGeometry", "Geometry"); ng.outputs.new("NodeSocketGeometry", "Geometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    m2p = ng.nodes.new("GeometryNodeMeshToPoints"); m2p.inputs["Radius"].default_value = 0.015
    sm = ng.nodes.new("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = mat
    ng.links.new(gi.outputs[0], m2p.inputs["Mesh"]); ng.links.new(m2p.outputs["Points"], sm.inputs["Geometry"]); ng.links.new(sm.outputs["Geometry"], go.inputs[0])
    ob_pc.modifiers.new("points_display", "NODES").node_group = ng
    ob_pc.hide_viewport = True; ob_pc.hide_render = True
    print("room_pointcloud: %d points (hidden; enable it in the outliner)" % len(PV))


def label(text, pos, size, collection, material):
    cu = bpy.data.curves.new("txt_" + text[:40], "FONT"); cu.body = text; cu.size = size; cu.align_x = "CENTER"
    ob = bpy.data.objects.new("label_" + text[:40], cu); ob.location = pos; collection.objects.link(ob); cu.materials.append(material); return ob


def num3(v):
    try:
        a = np.asarray(v, float).ravel(); return a if a.size == 3 and np.isfinite(a).all() else None
    except Exception: return None


def first(d, keys):
    for k in keys:
        if k in d and d[k] is not None: return d[k]
    return None


def polyline_object(name, segments, radius, collection, material):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 1
    for p0, p1 in segments:
        sp = cu.splines.new("POLY"); sp.points.add(1); sp.points[0].co = (*p0, 1.0); sp.points[1].co = (*p1, 1.0)
    cu.materials.append(material); ob = bpy.data.objects.new(name, cu); collection.objects.link(ob); return ob


def box_segments(o):
    """12 edges of the upright (yaw-rotated) box if present, else of the axis-aligned box."""
    ub = o.get("upright_box_m")
    if ub and num3(ub.get("centre")) is not None and num3(ub.get("size")) is not None:
        c, sz, yaw = num3(ub["centre"]), num3(ub["size"]), np.radians(float(ub.get("yaw_deg", 0.0)))
        d = np.array([np.cos(yaw), np.sin(yaw), 0.0]); n = np.array([-np.sin(yaw), np.cos(yaw), 0.0]); z = np.array([0, 0, 1.0])
        P8 = [c + sx * d * sz[0] / 2 + sy * n * sz[1] / 2 + sz_ * z * sz[2] / 2 for sz_ in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    else:
        mn, mx = num3(o.get("aabb_min_m")), num3(o.get("aabb_max_m"))
        if mn is None or mx is None: return None, None
        P8 = [np.array([x, y, zz]) for zz in (mn[2], mx[2]) for x, y in ((mn[0], mn[1]), (mx[0], mn[1]), (mx[0], mx[1]), (mn[0], mx[1]))]
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    P8 = np.array(P8); return [(tuple(P8[i]), tuple(P8[j])) for i, j in E], P8


# ---- objects.json: boxes + labels (schema of the segmentation session: name, cls, centroid_m, aabb_*_m, upright_box_m) -----
n_obj = 0
op = demo + "/objects.json"
if os.path.exists(op):
    J = json.load(open(op)); objs = J.get("objects", []) if isinstance(J, dict) else J
    oc = coll("Objects"); rest = coll("Segments_unlabelled")
    mats = {"robot": flat_material("box_robot", (1.0, 0.08, 0.05, 1)), "operating_table": flat_material("box_table", (0.1, 0.45, 1.0, 1)),
            "nearby_equipment": flat_material("box_equipment", (1.0, 0.55, 0.05, 1)), "other_segment": flat_material("box_other", (0.5, 0.5, 0.5, 1))}
    for o in objs:
        cls = o.get("cls", "other_segment"); name = str(o.get("name", "segment_%s" % o.get("id", n_obj)))
        segs, P8 = box_segments(o)
        if segs is None: continue
        main = cls != "other_segment"
        polyline_object("box_" + name, segs, 0.012 if cls in ("robot", "operating_table") else 0.007 if main else 0.004, oc if main else rest, mats.get(cls, mats["other_segment"]))
        if main:
            top = P8[:, 2].max(); c = P8.mean(0)
            label(name.replace("_", " "), (c[0], c[1], top + 0.05), 0.16 if cls in ("robot", "operating_table") else 0.10, oc, mats[cls])
            cen_ = num3(o.get("centroid_m"))
            if cen_ is not None:
                e = bpy.data.objects.new("centroid_" + name, None); e.empty_display_type = "SPHERE"; e.empty_display_size = 0.05; e.location = tuple(cen_); oc.objects.link(e)
        n_obj += 1
    lc = bpy.context.view_layer.layer_collection.children.get("Segments_unlabelled")
    if lc is not None: lc.exclude = True                       # unlabelled segments are in the file but switched off
    txt_status = J.get("status", "") if isinstance(J, dict) else ""
    print("objects.json: %d boxes (%d labelled)" % (n_obj, sum(1 for o in objs if o.get("cls") != "other_segment")))

# ---- distances.csv: lines + labels (closest_point_*_xyz_m = "x y z") -------------------------------------------------
n_dist = 0
dp = demo + "/distances.csv"
if os.path.exists(dp):
    dc = coll("Distances"); dw = coll("Distances_to_walls")
    dm = flat_material("distance_line", (0.1, 1.0, 0.3, 1)); dmw = flat_material("distance_line_wall", (0.9, 0.9, 0.2, 1)); dmk = flat_material("distance_key", (1.0, 0.2, 0.9, 1))
    for r in csv.DictReader(open(dp)):
        try:
            a = np.array([float(x) for x in r["closest_point_a_xyz_m"].replace(",", " ").split()]); b = np.array([float(x) for x in r["closest_point_b_xyz_m"].replace(",", " ").split()])
            d = float(r["min_distance_m"])
        except Exception: continue
        if a.size != 3 or b.size != 3: continue
        A, B = r.get("object_a", "a"), r.get("object_b", "b"); wall = B.startswith("wall") or A.startswith("wall")
        key = {A, B} == {"robot", "operating_table"}
        m = dmk if key else dmw if wall else dm; c = dw if wall else dc
        polyline_object("dist_%s__%s" % (A, B), [(tuple(a), tuple(b))], 0.012 if key else 0.006, c, m).show_in_front = True
        prov = " (prov.)" if "PROVISIONAL" in r.get("status", "").upper() else ""
        label(("%s - %s: " % (A, B) if key else "") + "%.2f m%s" % (d, prov), tuple((a + b) / 2 + (np.array([0.0, -0.45, 0.9]) if key else np.array([0, 0, 0.05]))), 0.15 if key else 0.085, c, m).show_in_front = True
        n_dist += 1
    print("distances.csv: %d lines" % n_dist)

# ---- view helpers ----------------------------------------------------------------------------------------------------
vw = coll("View")
lo, hi = V.min(0), V.max(0); cen = (lo + hi) / 2
cam = bpy.data.cameras.new("cam_top"); cam.type = "ORTHO"; cam.ortho_scale = float(max(hi[0] - lo[0], hi[1] - lo[1]) * 1.05)
oc_ = bpy.data.objects.new("cam_top", cam); oc_.location = (cen[0], cen[1], 12.0); vw.objects.link(oc_); sc.camera = oc_
cam2 = bpy.data.cameras.new("cam_oblique"); cam2.lens = 42
o2 = bpy.data.objects.new("cam_oblique", cam2); o2.location = (cen[0] + 7.0, cen[1] - 8.0, 8.5); vw.objects.link(o2)
tgt = bpy.data.objects.new("view_target", None); tgt.location = (cen[0], cen[1], 0.9); tgt.empty_display_size = 0.2; vw.objects.link(tgt)
tc = o2.constraints.new("TRACK_TO"); tc.target = tgt; tc.track_axis = "TRACK_NEGATIVE_Z"; tc.up_axis = "UP_Y"
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lo[0] + 0.5, lo[1] - 0.25, 0.02)); bar = bpy.context.active_object
bar.name = "scale_bar_1m"; bar.scale = (1.0, 0.04, 0.04); bar.data.materials.append(flat_material("scale_bar", (1, 1, 1, 1)))
for cc in list(bar.users_collection): cc.objects.unlink(bar)
vw.objects.link(bar); label("1 m", (lo[0] + 0.5, lo[1] - 0.45, 0.02), 0.15, vw, bar.data.materials[0])
world = bpy.data.worlds.new("World"); sc.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.05, 0.06, 1)
sc.render.resolution_x, sc.render.resolution_y = 1920, 1920
info = "Operating room demo scene. Units: metres (scale from table length 2.525 m, PROVISIONAL). Z up, floor z=0. "\
       "floor_reference_plane is an idealised z=0 plane (not measured geometry). room_ceiling and room_pointcloud are hidden: enable them in the outliner. Vertex colours: use Material Preview or Solid > Attribute."
txt = bpy.data.texts.new("README"); txt.write(info + "\n")
if os.path.exists(demo + "/geometry_info.json"): txt.write(open(demo + "/geometry_info.json").read())
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
print("saved %s (%.1f MB): %d objects, %d object boxes, %d distance lines" % (out, os.path.getsize(out) / 2 ** 20, len(bpy.data.objects), n_obj, n_dist))
