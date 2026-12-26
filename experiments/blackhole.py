"""Black Hole Gravitational Lensing (v1.0.0)
Interactive 3D relativistic-style light-bending simulation with a glowing accretion
disk, photon sphere (1.5 Rs), event horizon, animated photon pulses, and a full
side control panel powered by Panda3D DirectGUI sliders.
"""
import math
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    TextNode,
)
from direct.gui.DirectGui import DirectButton, DirectFrame, DirectLabel, DirectSlider

# Default experiment parameters (used when not overridden by a cached .vpl)
DEFAULT_PARAMS = {
    "mass": 1.0,
    "gravity_strength": 1.0,
    "num_beams": 22,
    "beam_spread": 3.4,
    "launch_angle_deg": 0.0,
    "trace_steps": 220,
    "show_disk": True,
    "show_photon_sphere": True,
}


def build_ring_mesh(
    cx: float,
    cy: float,
    cz: float,
    inner_r: float,
    outer_r: float,
    inner_rgba: tuple[float, float, float, float],
    outer_rgba: tuple[float, float, float, float],
    segments: int = 64,
    name: str = "ring_mesh",
) -> GeomNode:
    """Builds a flat horizontal annular ring (for accretion disk or event horizon)."""
    vformat = GeomVertexFormat.get_v3c4()
    vdata = GeomVertexData(name, vformat, Geom.UHStatic)
    v = GeomVertexWriter(vdata, "vertex")
    c = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    for i in range(segments + 1):
        ang = (2.0 * math.pi * i) / segments
        ca, sa = math.cos(ang), math.sin(ang)
        v.add_data3f(cx + ca * inner_r, cy + sa * inner_r, cz)
        c.add_data4f(*inner_rgba)
        v.add_data3f(cx + ca * outer_r, cy + sa * outer_r, cz)
        c.add_data4f(*outer_rgba)

    for i in range(segments):
        i0 = i * 2
        tris.add_vertices(i0, i0 + 1, i0 + 2)
        tris.add_vertices(i0 + 2, i0 + 1, i0 + 3)

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return node


def build_circle_line(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    rgba: tuple[float, float, float, float],
    segments: int = 72,
    thickness: float = 2.0,
    dashed: bool = False,
    name: str = "circle_line",
) -> GeomNode:
    """Builds a circular line loop (solid or dashed) in the XY plane."""
    ls = LineSegs(name)
    ls.set_thickness(thickness)
    ls.set_color(*rgba)
    for i in range(segments):
        if dashed and (i % 2 == 1):
            continue
        a0 = (2.0 * math.pi * i) / segments
        a1 = (2.0 * math.pi * (i + 1)) / segments
        ls.move_to(cx + math.cos(a0) * radius, cy + math.sin(a0) * radius, cz)
        ls.draw_to(cx + math.cos(a1) * radius, cy + math.sin(a1) * radius, cz)
    return ls.create()


def trace_lensing_rays(
    bh_x: float,
    bh_y: float,
    z_plane: float,
    mass: float,
    gravity_strength: float,
    num_beams: int,
    beam_spread: float,
    launch_angle_deg: float,
    trace_steps: int,
    source_x: float = -7.5,
) -> tuple[GeomNode, list[list[tuple[float, float]]], int, int]:
    """Traces parallel photon rays past the black hole and returns geometry + paths."""
    rs = 0.72 * mass
    strength = 4.6 * mass * gravity_strength
    dt = 0.085
    ang_rad = math.radians(launch_angle_deg)
    vx0 = math.cos(ang_rad)
    vy0 = math.sin(ang_rad)

    ls = LineSegs("lensing_rays")
    ls.set_thickness(2.0)

    paths: list[list[tuple[float, float]]] = []
    captured = 0
    escaped = 0

    for i in range(num_beams):
        if num_beams <= 1:
            y0 = bh_y
        else:
            frac = (i / (num_beams - 1)) * 2.0 - 1.0
            y0 = bh_y + frac * beam_spread

        x, y = source_x, y0
        vx, vy = vx0, vy0
        pts: list[tuple[float, float]] = [(x, y)]
        was_captured = False

        for _ in range(trace_steps):
            dx = bh_x - x
            dy = bh_y - y
            r2 = dx * dx + dy * dy
            r = math.sqrt(r2) if r2 > 1e-6 else 1e-6

            if r <= rs:
                was_captured = True
                pts.append((x, y))
                break

            accel = strength / (r2 + 0.14)
            vx += accel * (dx / r) * dt
            vy += accel * (dy / r) * dt

            vlen = math.hypot(vx, vy)
            if vlen > 1e-6:
                vx /= vlen
                vy /= vlen

            x += vx * dt
            y += vy * dt
            pts.append((x, y))

            if x < -10.5 or x > 11.5 or abs(y - bh_y) > 9.5:
                break

        if was_captured:
            captured += 1
            ls.set_color(1.0, 0.34, 0.34, 0.95)
        else:
            escaped += 1
            ls.set_color(0.22, 0.78, 1.0, 0.95)

        for j in range(len(pts) - 1):
            ls.move_to(pts[j][0], pts[j][1], z_plane)
            ls.draw_to(pts[j + 1][0], pts[j + 1][1], z_plane)
        paths.append(pts)

    return ls.create(), paths, escaped, captured


def setup(engine, params: dict) -> None:
    """Entry point invoked dynamically by VPL Universal Engine."""
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    state = {
        "mass": float(cfg["mass"]),
        "gravity": float(cfg["gravity_strength"]),
        "beams": int(cfg["num_beams"]),
        "spread": float(cfg["beam_spread"]),
        "angle": float(cfg["launch_angle_deg"]),
        "steps": int(cfg["trace_steps"]),
        "show_disk": bool(cfg["show_disk"]),
        "show_photon": bool(cfg["show_photon_sphere"]),
        "pulse_t": 0.0,
        "paths": [],
        "scene_nps": [],
        "pulse_np": None,
        "ui_panel": None,
        "stats_lbl": None,
        "val_lbls": {},
        "sliders": {},
        "updating_ui": False,
    }

    # Optimal default viewing angle (elevated 3D overview of the lensing plane)
    engine.cam_pos = [-1.0, -14.5, 8.2]
    engine.yaw = 0.0
    engine.pitch = -30.0

    # Lab reference grid
    engine.add_grid(half_size=10, step=1, color=(0.14, 0.20, 0.28, 1.0))

    bh_x = 0.8
    bh_y = 0.0
    z_plane = 1.6
    source_x = -7.5

    # Optical emitter bar stand
    engine.add_box(0.28, 0.28, z_plane, pos=(source_x, 0.0, z_plane * 0.5), color=(0.16, 0.20, 0.28))

    def clear_scene_nps() -> None:
        for np in state["scene_nps"]:
            np.remove_node()
        state["scene_nps"].clear()

    def rebuild_scene() -> None:
        clear_scene_nps()
        rs = 0.72 * state["mass"]
        photon_r = 1.5 * rs

        # 1. Event horizon core (solid black disk + subtle rim)
        eh_np = engine.render.attach_new_node(
            build_ring_mesh(
                bh_x, bh_y, z_plane, 0.0, rs,
                (0.0, 0.0, 0.0, 1.0), (0.02, 0.02, 0.03, 1.0), name="event_horizon"
            )
        )
        eh_np.set_two_sided(True)
        state["scene_nps"].append(eh_np)

        rim_np = engine.render.attach_new_node(
            build_circle_line(bh_x, bh_y, z_plane + 0.02, rs, (0.90, 0.94, 1.0, 1.0), thickness=2.2)
        )
        state["scene_nps"].append(rim_np)

        # 2. Accretion disk glow
        if state["show_disk"]:
            disk_np = engine.render.attach_new_node(
                build_ring_mesh(
                    bh_x, bh_y, z_plane - 0.03, rs * 1.05, rs * 2.55,
                    (1.0, 0.65, 0.14, 0.92), (0.18, 0.10, 0.35, 0.12), name="accretion_disk"
                )
            )
            disk_np.set_two_sided(True)
            disk_np.set_transparency(True)
            state["scene_nps"].append(disk_np)

        # 3. Photon sphere (1.5 Rs dashed ring)
        if state["show_photon"]:
            ps_np = engine.render.attach_new_node(
                build_circle_line(
                    bh_x, bh_y, z_plane + 0.03, photon_r,
                    (1.0, 0.80, 0.25, 0.95), thickness=2.0, dashed=True, name="photon_sphere"
                )
            )
            state["scene_nps"].append(ps_np)

        # 4. Ray traces
        ray_node, paths, escaped, captured = trace_lensing_rays(
            bh_x, bh_y, z_plane,
            state["mass"], state["gravity"], state["beams"],
            state["spread"], state["angle"], state["steps"], source_x=source_x,
        )
        ray_np = engine.render.attach_new_node(ray_node)
        state["scene_nps"].append(ray_np)
        state["paths"] = paths

        # 5. Update telemetry text
        if state["stats_lbl"] is not None:
            state["stats_lbl"]["text"] = (
                f"Rs: {rs:.2f} u   Photon: {photon_r:.2f} u\n"
                f"Escaped: {escaped}   Captured: {captured}"
            )

    def sync_ui_labels() -> None:
        vl = state["val_lbls"]
        if not vl:
            return
        vl["mass"]["text"] = f"{state['mass']:.2f} M"
        vl["gravity"]["text"] = f"{state['gravity']:.2f}x"
        vl["beams"]["text"] = f"{state['beams']}"
        vl["spread"]["text"] = f"{state['spread']:.2f}"
        vl["angle"]["text"] = f"{state['angle']:+.1f} deg"
        vl["steps"]["text"] = f"{state['steps']}"

    def apply_preset(mass, gravity, beams, spread, angle, steps) -> None:
        state["updating_ui"] = True
        state["mass"] = mass
        state["gravity"] = gravity
        state["beams"] = beams
        state["spread"] = spread
        state["angle"] = angle
        state["steps"] = steps
        state["sliders"]["mass"]["value"] = mass
        state["sliders"]["gravity"]["value"] = gravity
        state["sliders"]["beams"]["value"] = beams
        state["sliders"]["spread"]["value"] = spread
        state["sliders"]["angle"]["value"] = angle
        state["sliders"]["steps"]["value"] = steps
        state["updating_ui"] = False
        sync_ui_labels()
        rebuild_scene()

    # --- Side Control Panel (Panda3D DirectGUI overlay) ---
    panel = DirectFrame(
        frameColor=(0.05, 0.08, 0.14, 0.88),
        frameSize=(-0.34, 0.34, -0.92, 0.92),
        pos=(0.94, 0, 0),
    )
    state["ui_panel"] = panel

    DirectLabel(
        parent=panel,
        text="BLACK HOLE LENSING",
        text_fg=(0.88, 0.93, 1.0, 1.0),
        text_scale=0.044,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.30, 0, 0.83),
    )
    DirectLabel(
        parent=panel,
        text="Drag sliders or use Arrow keys",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.032,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.30, 0, 0.77),
    )

    def add_slider(key, label, lo, hi, z_pos, is_int=False):
        DirectLabel(
            parent=panel,
            text=label,
            text_fg=(0.85, 0.90, 0.97, 1.0),
            text_scale=0.033,
            text_align=TextNode.ALeft,
            frameColor=(0, 0, 0, 0),
            pos=(-0.30, 0, z_pos + 0.055),
        )
        v_lbl = DirectLabel(
            parent=panel,
            text="",
            text_fg=(0.22, 0.76, 1.0, 1.0),
            text_scale=0.033,
            text_align=TextNode.ARight,
            frameColor=(0, 0, 0, 0),
            pos=(0.30, 0, z_pos + 0.055),
        )
        state["val_lbls"][key] = v_lbl

        def on_slide():
            if state["updating_ui"]:
                return
            val = slider["value"]
            state[key] = int(round(val)) if is_int else float(val)
            sync_ui_labels()
            rebuild_scene()

        slider = DirectSlider(
            parent=panel,
            range=(lo, hi),
            value=state[key],
            pageSize=(hi - lo) / 20.0,
            command=on_slide,
            scale=0.28,
            pos=(0.0, 0, z_pos),
            frameColor=(0.14, 0.20, 0.32, 1.0),
            thumb_frameColor=(0.22, 0.76, 1.0, 1.0),
        )
        state["sliders"][key] = slider

    add_slider("mass", "Mass (M)", 0.30, 2.40, 0.61)
    add_slider("gravity", "Gravity Bending", 0.30, 2.50, 0.43)
    add_slider("beams", "Photon Beams", 4, 44, 0.25, is_int=True)
    add_slider("spread", "Beam Spread", 0.80, 5.20, 0.07)
    add_slider("angle", "Launch Angle", -28.0, 28.0, -0.11)
    add_slider("steps", "Ray Trace Length", 80, 360, -0.29, is_int=True)

    # Toggle buttons
    def toggle_disk():
        state["show_disk"] = not state["show_disk"]
        rebuild_scene()

    def toggle_photon():
        state["show_photon"] = not state["show_photon"]
        rebuild_scene()

    DirectButton(
        parent=panel,
        text="Disk [A]",
        text_scale=0.036,
        frameSize=(-0.13, 0.13, -0.035, 0.035),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
        pos=(-0.15, 0, -0.44),
        command=toggle_disk,
    )
    DirectButton(
        parent=panel,
        text="Photon [P]",
        text_scale=0.036,
        frameSize=(-0.13, 0.13, -0.035, 0.035),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
        pos=(0.15, 0, -0.44),
        command=toggle_photon,
    )

    # Quick presets
    DirectButton(
        parent=panel,
        text="Default [R]",
        text_scale=0.034,
        frameSize=(-0.13, 0.13, -0.032, 0.032),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
        pos=(-0.15, 0, -0.54),
        command=lambda: apply_preset(1.0, 1.0, 22, 3.4, 0.0, 220),
    )
    DirectButton(
        parent=panel,
        text="Supermassive",
        text_scale=0.034,
        frameSize=(-0.13, 0.13, -0.032, 0.032),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
        pos=(0.15, 0, -0.54),
        command=lambda: apply_preset(1.9, 1.35, 32, 4.6, 0.0, 280),
    )

    # Live stats label
    state["stats_lbl"] = DirectLabel(
        parent=panel,
        text="",
        text_fg=(0.22, 0.78, 1.0, 1.0),
        text_scale=0.033,
        text_align=TextNode.ALeft,
        frameColor=(0.03, 0.05, 0.10, 0.9),
        frameSize=(-0.30, 0.30, -0.08, 0.08),
        pos=(0.0, 0, -0.71),
    )

    DirectLabel(
        parent=panel,
        text="Keys: ↑/↓ Angle  ←/→ Mass  A Disk  P Photon  R Reset",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.025,
        text_align=TextNode.ACenter,
        frameColor=(0, 0, 0, 0),
        pos=(0.0, 0, -0.85),
    )

    sync_ui_labels()
    rebuild_scene()

    # --- Keyboard shortcuts ---
    def nudge_mass(delta: float) -> None:
        val = max(0.30, min(2.40, state["mass"] + delta))
        apply_preset(val, state["gravity"], state["beams"], state["spread"], state["angle"], state["steps"])

    def nudge_angle(delta: float) -> None:
        val = max(-28.0, min(28.0, state["angle"] + delta))
        apply_preset(state["mass"], state["gravity"], state["beams"], state["spread"], val, state["steps"])

    engine.accept("arrow_right", nudge_mass, [0.10])
    engine.accept("arrow_left", nudge_mass, [-0.10])
    engine.accept("arrow_up", nudge_angle, [2.0])
    engine.accept("arrow_down", nudge_angle, [-2.0])
    engine.accept("a", toggle_disk)
    engine.accept("p", toggle_photon)
    engine.accept("r", lambda: apply_preset(1.0, 1.0, 22, 3.4, 0.0, 220))

    # --- Live animated photon pulses along every ray ---
    def update(dt: float) -> None:
        state["pulse_t"] = (state["pulse_t"] + 0.55 * dt) % 1.0
        if state["pulse_np"] is not None:
            state["pulse_np"].remove_node()

        ls = LineSegs("photon_pulses")
        ls.set_thickness(4.5)
        ls.set_color(1.0, 0.98, 0.85, 1.0)
        for pts in state["paths"]:
            if len(pts) < 4:
                continue
            idx = int(state["pulse_t"] * (len(pts) - 2))
            x0, y0 = pts[idx]
            x1, y1 = pts[idx + 1]
            ls.move_to(x0, y0, z_plane + 0.04)
            ls.draw_to(x1, y1, z_plane + 0.04)
        state["pulse_np"] = engine.render.attach_new_node(ls.create())

    engine.set_update(update)
