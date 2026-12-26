"""Orbital Gravity & Slingshot Simulator — Full Control Edition (v2.0.0)
Interactive Newtonian orbital mechanics sandbox with 8 live DirectGUI sliders,
trajectory prediction, velocity/gravity vectors, orbital energy readout,
non-Newtonian power-law exploration, presets, and keyboard shortcuts.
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

DEFAULT_PARAMS = {
    "star_mass": 12.0,
    "launch_r": 4.2,
    "launch_speed": 1.69,
    "launch_angle_deg": 0.0,
    "drag": 0.0,
    "gravity_exp": 2.0,
    "trail_len": 260,
    "sim_speed": 1.0,
    "show_trail": True,
    "show_prediction": True,
    "show_vectors": True,
}


def build_filled_circle(cx, cy, cz, radius, rgba, segments=48, name="star_disk"):
    vformat = GeomVertexFormat.get_v3c4()
    vdata = GeomVertexData(name, vformat, Geom.UHStatic)
    v = GeomVertexWriter(vdata, "vertex")
    c = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)
    v.add_data3f(cx, cy, cz)
    c.add_data4f(*rgba)
    for i in range(segments + 1):
        a = (2.0 * math.pi * i) / segments
        v.add_data3f(cx + math.cos(a) * radius, cy + math.sin(a) * radius, cz)
        c.add_data4f(rgba[0] * 0.85, rgba[1] * 0.65, rgba[2] * 0.35, rgba[3])
    for i in range(1, segments + 1):
        tris.add_vertices(0, i, i + 1)
    g = Geom(vdata)
    g.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(g)
    return node


def setup(engine, params: dict) -> None:
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    state = {
        "mu": float(cfg["star_mass"]),
        "r0": float(cfg["launch_r"]),
        "v0": float(cfg["launch_speed"]),
        "ang_deg": float(cfg["launch_angle_deg"]),
        "drag": float(cfg["drag"]),
        "g_exp": float(cfg["gravity_exp"]),
        "trail_len": int(cfg["trail_len"]),
        "speed": float(cfg["sim_speed"]),
        "show_trail": bool(cfg["show_trail"]),
        "show_pred": bool(cfg["show_prediction"]),
        "show_vectors": bool(cfg["show_vectors"]),
        "paused": False,
        "x": float(cfg["launch_r"]),
        "y": 0.0,
        "vx": 0.0,
        "vy": float(cfg["launch_speed"]),
        "trail": [],
        "dyn_np": None,
        "trail_np": None,
        "pred_np": None,
        "sliders": {},
        "val_lbls": {},
        "stats_lbl": None,
        "updating_ui": False,
    }

    z_plane = 0.8
    star_r = 0.58

    engine.cam_pos = [-0.5, -15.5, 9.6]
    engine.yaw = 0.0
    engine.pitch = -32.0
    engine.add_grid(half_size=10, step=1, color=(0.14, 0.20, 0.28, 1.0))

    star_np = engine.render.attach_new_node(
        build_filled_circle(0.0, 0.0, z_plane, star_r, (1.0, 0.82, 0.25, 1.0))
    )
    star_np.set_two_sided(True)

    # Subtle corona ring around star
    corona_np = engine.render.attach_new_node(
        build_filled_circle(0.0, 0.0, z_plane - 0.02, star_r * 1.45, (1.0, 0.62, 0.14, 0.28), name="corona")
    )
    corona_np.set_two_sided(True)
    corona_np.set_transparency(True)

    def reset_probe():
        ang = math.radians(state["ang_deg"])
        state["x"] = state["r0"]
        state["y"] = 0.0
        state["vx"] = state["v0"] * math.sin(ang)
        state["vy"] = state["v0"] * math.cos(ang)
        state["trail"].clear()
        rebuild_prediction()

    def clear_trail():
        state["trail"].clear()

    def accel_at(x, y, vx, vy):
        r2 = x * x + y * y
        r = math.sqrt(r2) if r2 > 1e-4 else 1e-4
        mag = state["mu"] / (r ** state["g_exp"])
        ax = -mag * (x / r) - state["drag"] * vx
        ay = -mag * (y / r) - state["drag"] * vy
        return ax, ay, r

    def rebuild_prediction():
        if state["pred_np"] is not None:
            state["pred_np"].remove_node()
            state["pred_np"] = None
        if not state["show_pred"]:
            return
        px, py = state["x"], state["y"]
        pvx, pvy = state["vx"], state["vy"]
        ls = LineSegs("orbit_pred")
        ls.set_thickness(1.4)
        ls.set_color(0.45, 0.60, 0.82, 0.60)
        dt = 0.04
        for _ in range(460):
            ax, ay, r = accel_at(px, py, pvx, pvy)
            if r < star_r * 0.9 or r > 13.0:
                break
            pvx += ax * dt
            pvy += ay * dt
            nx = px + pvx * dt
            ny = py + pvy * dt
            ls.move_to(px, py, z_plane - 0.03)
            ls.draw_to(nx, ny, z_plane - 0.03)
            px, py = nx, ny
        state["pred_np"] = engine.render.attach_new_node(ls.create())

    def sync_labels():
        vl = state["val_lbls"]
        if not vl:
            return
        vl["mu"]["text"] = f"{state['mu']:.1f}"
        vl["r0"]["text"] = f"{state['r0']:.2f} u"
        vl["v0"]["text"] = f"{state['v0']:.2f} u/s"
        vl["ang_deg"]["text"] = f"{state['ang_deg']:+.0f} deg"
        vl["drag"]["text"] = f"{state['drag']:.3f}"
        vl["g_exp"]["text"] = f"{state['g_exp']:.2f}"
        vl["trail_len"]["text"] = f"{state['trail_len']} pts"
        vl["speed"]["text"] = f"{state['speed']:.2f}x"

    def apply_preset(mu, r0, v0, ang_deg, drag, g_exp, speed):
        state["updating_ui"] = True
        state["mu"] = mu
        state["r0"] = r0
        state["v0"] = v0
        state["ang_deg"] = ang_deg
        state["drag"] = drag
        state["g_exp"] = g_exp
        state["speed"] = speed
        for k, v in [
            ("mu", mu), ("r0", r0), ("v0", v0), ("ang_deg", ang_deg),
            ("drag", drag), ("g_exp", g_exp), ("speed", speed),
        ]:
            state["sliders"][k]["value"] = v
        state["updating_ui"] = False
        sync_labels()
        reset_probe()

    # --- Side Control Panel (Full Control Edition) ---
    panel = DirectFrame(
        frameColor=(0.05, 0.08, 0.14, 0.90),
        frameSize=(-0.36, 0.36, -0.94, 0.94),
        pos=(0.94, 0, 0),
    )

    DirectLabel(
        parent=panel,
        text="ORBITAL GRAVITY LAB",
        text_fg=(0.88, 0.93, 1.0, 1.0),
        text_scale=0.041,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.87),
    )
    DirectLabel(
        parent=panel,
        text="Orbits • Slingshot • Power-Law Gravity",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.82),
    )

    def add_slider(key, label, lo, hi, z_pos, is_int=False, resets=True):
        DirectLabel(
            parent=panel,
            text=label,
            text_fg=(0.85, 0.90, 0.97, 1.0),
            text_scale=0.029,
            text_align=TextNode.ALeft,
            frameColor=(0, 0, 0, 0),
            pos=(-0.32, 0, z_pos + 0.043),
        )
        v_lbl = DirectLabel(
            parent=panel,
            text="",
            text_fg=(0.22, 0.76, 1.0, 1.0),
            text_scale=0.029,
            text_align=TextNode.ARight,
            frameColor=(0, 0, 0, 0),
            pos=(0.32, 0, z_pos + 0.043),
        )
        state["val_lbls"][key] = v_lbl

        def on_slide():
            if state["updating_ui"]:
                return
            val = slider["value"]
            state[key] = int(round(val)) if is_int else float(val)
            sync_labels()
            if resets:
                reset_probe()

        slider = DirectSlider(
            parent=panel,
            range=(lo, hi),
            value=state[key],
            pageSize=(hi - lo) / 20.0,
            command=on_slide,
            scale=0.30,
            pos=(0.0, 0, z_pos),
            frameColor=(0.14, 0.20, 0.32, 1.0),
            thumb_frameColor=(0.22, 0.76, 1.0, 1.0),
        )
        state["sliders"][key] = slider

    add_slider("mu", "Star Mass (GM)", 4.0, 28.0, 0.71)
    add_slider("r0", "Launch Radius", 1.8, 7.5, 0.57)
    add_slider("v0", "Launch Speed", 0.5, 4.0, 0.43)
    add_slider("ang_deg", "Launch Angle", -55.0, 55.0, 0.29)
    add_slider("drag", "Orbital Drag", 0.0, 0.08, 0.15)
    add_slider("g_exp", "Gravity Law (1/r^n)", 1.4, 2.6, 0.01)
    add_slider("trail_len", "Trail Length", 40, 480, -0.13, is_int=True, resets=False)
    add_slider("speed", "Sim Speed", 0.2, 2.5, -0.27, resets=False)

    def toggle_pred():
        state["show_pred"] = not state["show_pred"]
        rebuild_prediction()

    def toggle_vectors():
        state["show_vectors"] = not state["show_vectors"]

    def toggle_trail():
        state["show_trail"] = not state["show_trail"]
        if not state["show_trail"]:
            clear_trail()

    def toggle_pause():
        state["paused"] = not state["paused"]

    btn_kw = dict(
        parent=panel,
        text_scale=0.030,
        frameSize=(-0.14, 0.14, -0.028, 0.028),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
    )
    DirectButton(text="Predict [P]", pos=(-0.16, 0, -0.40), command=toggle_pred, **btn_kw)
    DirectButton(text="Vectors [V]", pos=(0.16, 0, -0.40), command=toggle_vectors, **btn_kw)
    DirectButton(text="Trail [T]", pos=(-0.16, 0, -0.47), command=toggle_trail, **btn_kw)
    DirectButton(text="Pause [Space]", pos=(0.16, 0, -0.47), command=toggle_pause, **btn_kw)

    p_kw = dict(
        parent=panel,
        text_scale=0.029,
        frameSize=(-0.14, 0.14, -0.026, 0.026),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
    )
    DirectButton(
        text="Circular [R]", pos=(-0.16, 0, -0.56),
        command=lambda: apply_preset(12.0, 4.2, math.sqrt(12.0 / 4.2), 0.0, 0.0, 2.0, 1.0),
        **p_kw,
    )
    DirectButton(
        text="Elliptical", pos=(0.16, 0, -0.56),
        command=lambda: apply_preset(14.0, 5.8, 1.25, 0.0, 0.0, 2.0, 1.0),
        **p_kw,
    )
    DirectButton(
        text="Slingshot", pos=(-0.16, 0, -0.63),
        command=lambda: apply_preset(16.0, 5.6, 2.35, -35.0, 0.0, 2.0, 1.1),
        **p_kw,
    )
    DirectButton(
        text="Escape", pos=(0.16, 0, -0.63),
        command=lambda: apply_preset(12.0, 3.8, 2.65, 10.0, 0.0, 2.0, 1.0),
        **p_kw,
    )

    state["stats_lbl"] = DirectLabel(
        parent=panel,
        text="",
        text_fg=(0.22, 0.78, 1.0, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0.03, 0.05, 0.10, 0.92),
        frameSize=(-0.32, 0.32, -0.082, 0.082),
        pos=(0.0, 0, -0.77),
    )
    DirectLabel(
        parent=panel,
        text="Keys: Space Pause  P Pred  V Vec  T Trail  C Clear  R Launch",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.022,
        text_align=TextNode.ACenter,
        frameColor=(0, 0, 0, 0),
        pos=(0.0, 0, -0.89),
    )

    def nudge_speed(delta):
        val = max(0.2, min(2.5, state["speed"] + delta))
        state["updating_ui"] = True
        state["speed"] = val
        state["sliders"]["speed"]["value"] = val
        state["updating_ui"] = False
        sync_labels()

    engine.accept("space", toggle_pause)
    engine.accept("p", toggle_pred)
    engine.accept("v", toggle_vectors)
    engine.accept("t", toggle_trail)
    engine.accept("c", clear_trail)
    engine.accept("r", reset_probe)
    engine.accept("arrow_up", nudge_speed, [0.15])
    engine.accept("arrow_down", nudge_speed, [-0.15])

    sync_labels()
    reset_probe()

    def update(dt: float) -> None:
        if not state["paused"]:
            sub = 4
            h = (min(dt, 0.04) * state["speed"]) / sub
            for _ in range(sub):
                ax, ay, r = accel_at(state["x"], state["y"], state["vx"], state["vy"])
                if r <= star_r * 0.92 or r > 14.0:
                    reset_probe()
                    break
                state["vx"] += ax * h
                state["vy"] += ay * h
                state["x"] += state["vx"] * h
                state["y"] += state["vy"] * h
            if state["show_trail"]:
                state["trail"].append((state["x"], state["y"]))
                while len(state["trail"]) > state["trail_len"]:
                    state["trail"].pop(0)

        # Probe + optional velocity/gravity vectors
        if state["dyn_np"] is not None:
            state["dyn_np"].remove_node()
        ls = LineSegs("probe_dyn")
        ls.set_thickness(3.8)
        ls.set_color(0.22, 0.85, 1.0, 1.0)
        segs = 14
        rad = 0.22
        for i in range(segs):
            a0 = (2.0 * math.pi * i) / segs
            a1 = (2.0 * math.pi * (i + 1)) / segs
            ls.move_to(state["x"] + math.cos(a0) * rad, state["y"] + math.sin(a0) * rad, z_plane + 0.03)
            ls.draw_to(state["x"] + math.cos(a1) * rad, state["y"] + math.sin(a1) * rad, z_plane + 0.03)

        if state["show_vectors"]:
            ax, ay, _ = accel_at(state["x"], state["y"], state["vx"], state["vy"])
            # Velocity vector (green)
            ls.set_thickness(2.5)
            ls.set_color(0.25, 1.0, 0.65, 0.95)
            ls.move_to(state["x"], state["y"], z_plane + 0.04)
            ls.draw_to(state["x"] + state["vx"] * 0.65, state["y"] + state["vy"] * 0.65, z_plane + 0.04)
            # Gravity vector (amber)
            ls.set_color(1.0, 0.65, 0.20, 0.95)
            ls.move_to(state["x"], state["y"], z_plane + 0.04)
            ls.draw_to(state["x"] + ax * 0.95, state["y"] + ay * 0.95, z_plane + 0.04)

        state["dyn_np"] = engine.render.attach_new_node(ls.create())

        # Trail
        if state["trail_np"] is not None:
            state["trail_np"].remove_node()
            state["trail_np"] = None
        if state["show_trail"] and len(state["trail"]) > 2:
            tl = LineSegs("orbit_trail")
            tl.set_thickness(2.0)
            n = len(state["trail"])
            for i in range(n - 1):
                f = i / n
                tl.set_color(0.22, 0.78, 1.0, 0.15 + 0.80 * f)
                tl.move_to(state["trail"][i][0], state["trail"][i][1], z_plane)
                tl.draw_to(state["trail"][i + 1][0], state["trail"][i + 1][1], z_plane)
            state["trail_np"] = engine.render.attach_new_node(tl.create())

        r_now = math.hypot(state["x"], state["y"])
        v_now = math.hypot(state["vx"], state["vy"])
        v_esc = math.sqrt(2.0 * state["mu"] / max(r_now, 0.1))
        eps = 0.5 * v_now * v_now - state["mu"] / max(r_now, 0.1)
        status = "BOUND" if eps < 0 else "ESCAPE"
        state["stats_lbl"]["text"] = (
            f"r: {r_now:4.2f} u   v: {v_now:4.2f} u/s   {status}\n"
            f"v_esc: {v_esc:4.2f}   E: {eps:+5.2f} J/kg"
        )

    engine.set_update(update)