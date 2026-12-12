"""Blender depth maps for camera-angle control (Z-Image ControlNet Union 2.1, depth mode).

A neutral metaball mannequin (adult female proportions, ~1.65 m, standing, arms relaxed) on a floor plane.
No person, likeness or texture: geometry only. One render per camera:
near = white, far / background = black (MiDaS convention).

blender -b -P make_depth.py -- OUT_DIR
"""
import bpy, sys, math
from mathutils import Vector

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "/tmp/depth"
W, H = 896, 1344

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

# ---------------------------------------------------------------- mannequin (metaballs, Z up, front = -Y)
mb = bpy.data.metaballs.new("body"); mb.resolution = 0.008; mb.render_resolution = 0.006; mb.threshold = 0.35
body = bpy.data.objects.new("body", mb); sc.collection.objects.link(body)

def ball(p, r, kind="BALL", size=None):
    e = mb.elements.new(); e.type = kind; e.co = Vector(p); e.radius = r
    if size: e.size_x, e.size_y, e.size_z = size
    return e

def limb(a, b, ra, rb, n=12):
    for i in range(n + 1):
        t = i / n
        ball([a[k] + (b[k] - a[k]) * t for k in range(3)], ra + (rb - ra) * t)

ball((0, 0.005, 1.555), 0.15, "ELLIPSOID", (0.85, 0.95, 1.1))  # head
ball((0, 0.02, 1.57), 0.16, "ELLIPSOID", (0.75, 0.75, 0.75))     # hair volume (bob)
limb((0, 0, 1.40), (0, 0, 1.47), 0.075, 0.07)                   # neck
# torso: smooth chain hips -> waist -> chest (z, half-width x, half-depth y)
TORSO = [(0.86, 0.15, 0.11), (0.94, 0.16, 0.115), (1.02, 0.13, 0.10), (1.08, 0.115, 0.095), (1.15, 0.125, 0.10),
         (1.22, 0.14, 0.11), (1.29, 0.145, 0.105), (1.35, 0.14, 0.09)]
for i in range(len(TORSO) - 1):
    (z0, x0, y0), (z1, x1, y1) = TORSO[i], TORSO[i + 1]
    for t in (0, 0.33, 0.66):
        z, xw, yd = z0 + (z1 - z0) * t, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        ball((0, 0, z), yd * 1.6, "ELLIPSOID", (xw / yd, 1.0, 0.6))
for s in (1, -1):
    x = 0.1 * s
    ball((0.15 * s, 0, 1.37), 0.09)                              # shoulder
    limb((0.19 * s, 0, 1.36), (0.22 * s, 0.0, 1.08), 0.065, 0.055)    # upper arm
    limb((0.22 * s, 0.0, 1.08), (0.235 * s, -0.03, 0.84), 0.05, 0.042)  # forearm
    ball((0.24 * s, -0.035, 0.77), 0.055)                          # hand
    limb((x * 0.95, 0, 0.88), (x, 0, 0.48), 0.11, 0.075)           # thigh
    limb((x, 0, 0.48), (x, 0.01, 0.09), 0.072, 0.05)               # calf
    limb((x, 0.0, 0.05), (x, -0.15, 0.035), 0.055, 0.045, 8)      # foot / shoe

# ---------------------------------------------------------------- floor
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
world = bpy.data.worlds.new("w"); world.color = (0.85, 0.85, 0.86); sc.world = world

# ---------------------------------------------------------------- cameras: name -> (azimuth deg from front, height m, look-at z, distance m, lens mm)
CAMS = {
    "q_low_R":  (45, 0.25, 0.80, 2.05, 32),
    "q_low_L":  (-45, 0.25, 0.80, 2.05, 32),
    "q_high_R": (45, 2.70, 0.75, 1.85, 48),
    "q_high_L": (-45, 2.70, 0.75, 1.85, 48),
}

# ---------------------------------------------------------------- render: Cycles Z pass -> map range -> PNG
sc.render.engine = "CYCLES"; sc.cycles.samples = 8; sc.cycles.device = "CPU"
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "Raw"; sc.render.image_settings.color_mode = "BW"
bpy.context.view_layer.use_pass_z = True
sc.use_nodes = True; nt = sc.node_tree; nt.nodes.clear()
rl = nt.nodes.new("CompositorNodeRLayers"); mr = nt.nodes.new("CompositorNodeMapRange"); out = nt.nodes.new("CompositorNodeComposite")
mr.use_clamp = True; mr.inputs["To Min"].default_value = 1.0; mr.inputs["To Max"].default_value = 0.0
nt.links.new(rl.outputs["Depth"], mr.inputs["Value"]); nt.links.new(mr.outputs["Value"], out.inputs["Image"])

cam_data = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
for name, (az, hgt, look_z, dist, lens) in CAMS.items():
    a = math.radians(az)
    cam.location = Vector((dist * math.sin(a), -dist * math.cos(a), hgt))
    d = Vector((0, 0, look_z)) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = lens; cam_data.sensor_width = 36
    near = (cam.location - Vector((0, 0, 0.85))).length - 0.7
    mr.inputs["From Min"].default_value = near; mr.inputs["From Max"].default_value = near + 2.2
    sc.render.filepath = f"{OUT}/{name}.png"
    sc.render.engine = "CYCLES"; sc.use_nodes = True; sc.view_settings.view_transform = "Raw"; sc.render.image_settings.color_mode = "BW"
    bpy.ops.render.render(write_still=True)
    # shaded grey mannequin in a white studio (layout guide for img2img, same camera)
    sc.render.engine = "BLENDER_WORKBENCH"; sc.use_nodes = False; sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.color_mode = "RGB"; sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"; sc.display.shading.single_color = (0.62, 0.62, 0.64)
    sc.display.shading.show_shadows = True; sc.display.shading.show_cavity = True
    sc.render.filepath = f"{OUT}/{name}_shade.png"
    bpy.ops.render.render(write_still=True)
    print("DEPTH", name, round(near, 2))
print("DEPTH DONE")
