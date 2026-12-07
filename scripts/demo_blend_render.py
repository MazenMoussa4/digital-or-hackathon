#!/usr/bin/env python
"""[demo-geom] Verify scene.blend by rendering its two cameras with Cycles on the CPU. usage: demo_blend_render.py <scene.blend> <out_dir> [samples=12]"""
import sys, os, bpy, addon_utils
blend, out = sys.argv[1:3]; spp = int(sys.argv[3]) if len(sys.argv) > 3 else 12
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend)); addon_utils.enable("cycles")
sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = spp; sc.cycles.max_bounces = 0
sc.cycles.use_denoising = False; sc.render.threads_mode = "FIXED"; sc.render.threads = int(os.environ.get("THREADS", 12))
sc.view_settings.view_transform = "Standard"; sc.render.image_settings.file_format = "PNG"
for cam, (w, h) in (("cam_top", (1500, 1700)), ("cam_oblique", (1800, 1200))):
    sc.camera = bpy.data.objects[cam]; sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.filepath = os.path.join(os.path.abspath(out), "scene_blend_%s.png" % cam[4:]); bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath, flush=True)
