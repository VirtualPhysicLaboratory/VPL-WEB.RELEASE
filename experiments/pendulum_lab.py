"""Simple & Double Pendulum Chaos Lab — Full Control Edition (v2.0.0)
Real-time RK4 double-pendulum simulation with 10 live DirectGUI sliders,
a 0.1-degree Ghost Twin chaos-divergence mode, velocity vectors, energy
telemetry, presets, and keyboard shortcuts.
"""
import math
from panda3d.core import LineSegs, TextNode
from direct.gui.DirectGui import DirectButton, DirectFrame, DirectLabel, DirectSlider

DEFAULT_PARAMS = {
    "l1": 2.3,
    "l2": 2.0,
    "m1": 1.2,
    "m2": 1.0,
    "gravity": 9.81,
    "theta1_deg": 120.0,
    "theta2_deg": 140.0,
    "damping": 0.002,
    "trail_len": 260,
    "sim_speed": 1.0,
    "show_trail": True,
    "show_vectors": False,
    "show_ghost": False,
}


def rk4_step(th1, th2, w1, w2, l1, l2, m1, m2, g, damping, dt):
    """4th-order Runge-Kutta integrator for coupled double-pendulum equations."""
    def derivs(a1, a2, v1, v2):
        delta = a1 - a2
        den = 2.0 * m1 + m2 - m2 * math.cos(2.0 * delta)
        if abs(den) < 1e-6:
            den = 1e-6

        num1 = (
            -g * (2.0 * m1 + m2) * math.sin(a1)
            - m2 * g * math.sin(a1 - 2.0 * a2)
            - 2.0 * math.sin(delta) * m2 * (v2 * v2 * l2 + v1 * v1 * l1 * math.cos(delta))
        )
        dw1 = num1 / (l1 * den) - damping * v1

        num2 = (
            2.0
            * math.sin(delta)
            * (
                v1 * v1 * l1 * (m1 + m2)
                + g * (m1 + m2) * math.cos(a1)
                + v2 * v2 * l2 * m2 * math.cos(delta)
            )
        )
        dw2 = num2 / (l2 * den) - damping * v2
        return v1, v2, dw1, dw2

    k1 = derivs(th1, th2, w1, w2)
    k2 = derivs(
        th1 + 0.5 * dt * k1[0],
        th2 + 0.5 * dt * k1[1],
        w1 + 0.5 * dt * k1[2],
        w2 + 0.5 * dt * k1[3],
    )
    k3 = derivs(
        th1 + 0.5 * dt * k2[0],
        th2 + 0.5 * dt * k2[1],
        w1 + 0.5 * dt * k2[2],
        w2 + 0.5 * dt * k2[3],
    )
    k4 = derivs(
        th1 + dt * k3[0],
        th2 + dt * k3[1],
        w1 + dt * k3[2],
        w2 + dt * k3[3],
    )

    nth1 = th1 + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
    nth2 = th2 + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
    nw1 = w1 + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    nw2 = w2 + (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
    return nth1, nth2, nw1, nw2


def compute_energy(th1, th2, w1, w2, l1, l2, m1, m2, g):
    """Returns (kinetic, potential, total) mechanical energy in Joules."""
    y1 = -l1 * math.cos(th1)
    y2 = y1 - l2 * math.cos(th2)
    v1x = l1 * w1 * math.cos(th1)
    v1y = l1 * w1 * math.sin(th1)
    v2x = v1x + l2 * w2 * math.cos(th2)
    v2y = v1y + l2 * w2 * math.sin(th2)
    ke = 0.5 * m1 * (v1x * v1x + v1y * v1y) + 0.5 * m2 * (v2x * v2x + v2y * v2y)
    # Shift PE reference to lowest possible point so PE >= 0
    y_ref = -(l1 + l2)
    pe = m1 * g * (y1 - y_ref) + m2 * g * (y2 - y_ref)
    return ke, pe, ke + pe


def draw_circle_xz(ls, cx, cz, rad, segments=14):
    for i in range(segments):
        a0 = (2.0 * math.pi * i) / segments
        a1 = (2.0 * math.pi * (i + 1)) / segments
        ls.move_to(cx + math.cos(a0) * rad, 0.0, cz + math.sin(a0) * rad)
        ls.draw_to(cx + math.cos(a1) * rad, 0.0, cz + math.sin(a1) * rad)


def setup(engine, params: dict) -> None:
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    state = {
        "l1": float(cfg["l1"]),
        "l2": float(cfg["l2"]),
        "m1": float(cfg["m1"]),
        "m2": float(cfg["m2"]),
        "gravity": float(cfg["gravity"]),
        "th1_init": float(cfg["theta1_deg"]),
        "th2_init": float(cfg["theta2_deg"]),
        "damping": float(cfg["damping"]),
        "trail_len": int(cfg["trail_len"]),
        "speed": float(cfg["sim_speed"]),
        "show_trail": bool(cfg["show_trail"]),
        "show_vectors": bool(cfg["show_vectors"]),
        "show_ghost": bool(cfg["show_ghost"]),
        "paused": False,
        # Primary pendulum state
        "th1": math.radians(float(cfg["theta1_deg"])),
        "th2": math.radians(float(cfg["theta2_deg"])),
        "w1": 0.0,
        "w2": 0.0,
        "trail": [],
        # Ghost twin state (0.1 deg offset for chaos divergence)
        "g_th1": math.radians(float(cfg["theta1_deg"]) + 0.1),
        "g_th2": math.radians(float(cfg["theta2_deg"])),
        "g_w1": 0.0,
        "g_w2": 0.0,
        "g_trail": [],
        # Panda3D nodes & UI refs
        "dyn_np": None,
        "trail_np": None,
        "sliders": {},
        "val_lbls": {},
        "stats_lbl": None,
        "updating_ui": False,
    }

    pivot_x = -0.8
    pivot_z = 5.2

    engine.cam_pos = [-0.2, -14.2, 3.6]
    engine.yaw = 0.0
    engine.pitch = -8.0

    engine.add_grid(half_size=9, step=1, color=(0.14, 0.20, 0.28, 1.0))
    # Overhead support gantry
    engine.add_box(2.4, 0.28, 0.26, pos=(pivot_x, 0.0, pivot_z + 0.16), color=(0.24, 0.30, 0.40))
    engine.add_box(0.24, 0.24, 0.34, pos=(pivot_x, 0.0, pivot_z), color=(0.90, 0.94, 1.0))

    def reset_motion():
        state["th1"] = math.radians(state["th1_init"])
        state["th2"] = math.radians(state["th2_init"])
        state["w1"] = 0.0
        state["w2"] = 0.0
        state["trail"].clear()
        state["g_th1"] = math.radians(state["th1_init"] + 0.1)
        state["g_th2"] = math.radians(state["th2_init"])
        state["g_w1"] = 0.0
        state["g_w2"] = 0.0
        state["g_trail"].clear()

    def clear_trails():
        state["trail"].clear()
        state["g_trail"].clear()

    def sync_labels():
        vl = state["val_lbls"]
        if not vl:
            return
        vl["l1"]["text"] = f"{state['l1']:.2f} m"
        vl["l2"]["text"] = f"{state['l2']:.2f} m"
        vl["m1"]["text"] = f"{state['m1']:.1f} kg"
        vl["m2"]["text"] = f"{state['m2']:.1f} kg"
        vl["gravity"]["text"] = f"{state['gravity']:.2f} m/s^2"
        vl["th1_init"]["text"] = f"{state['th1_init']:+.0f} deg"
        vl["th2_init"]["text"] = f"{state['th2_init']:+.0f} deg"
        vl["damping"]["text"] = f"{state['damping']:.3f}"
        vl["trail_len"]["text"] = f"{state['trail_len']} pts"
        vl["speed"]["text"] = f"{state['speed']:.2f}x"

    def apply_preset(l1, l2, m1, m2, g, th1_deg, th2_deg, damping, speed, ghost=None):
        state["updating_ui"] = True
        state["l1"] = l1
        state["l2"] = l2
        state["m1"] = m1
        state["m2"] = m2
        state["gravity"] = g
        state["th1_init"] = th1_deg
        state["th2_init"] = th2_deg
        state["damping"] = damping
        state["speed"] = speed
        if ghost is not None:
            state["show_ghost"] = ghost
        for k, v in [
            ("l1", l1), ("l2", l2), ("m1", m1), ("m2", m2),
            ("gravity", g), ("th1_init", th1_deg), ("th2_init", th2_deg),
            ("damping", damping), ("speed", speed),
        ]:
            state["sliders"][k]["value"] = v
        state["updating_ui"] = False
        sync_labels()
        reset_motion()

    # --- Side Control Panel (Full Control Edition) ---
    panel = DirectFrame(
        frameColor=(0.05, 0.08, 0.14, 0.90),
        frameSize=(-0.36, 0.36, -0.94, 0.94),
        pos=(0.94, 0, 0),
    )

    DirectLabel(
        parent=panel,
        text="DOUBLE PENDULUM LAB",
        text_fg=(0.88, 0.93, 1.0, 1.0),
        text_scale=0.041,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.87),
    )
    DirectLabel(
        parent=panel,
        text="RK4 Chaos • Ghost Twin • Energy Readout",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.82),
    )

    def add_slider(key, label, lo, hi, z_pos, is_int=False, resets=False):
        DirectLabel(
            parent=panel,
            text=label,
            text_fg=(0.85, 0.90, 0.97, 1.0),
            text_scale=0.028,
            text_align=TextNode.ALeft,
            frameColor=(0, 0, 0, 0),
            pos=(-0.32, 0, z_pos + 0.040),
        )
        v_lbl = DirectLabel(
            parent=panel,
            text="",
            text_fg=(0.22, 0.76, 1.0, 1.0),
            text_scale=0.028,
            text_align=TextNode.ARight,
            frameColor=(0, 0, 0, 0),
            pos=(0.32, 0, z_pos + 0.040),
        )
        state["val_lbls"][key] = v_lbl

        def on_slide():
            if state["updating_ui"]:
                return
            val = slider["value"]
            state[key] = int(round(val)) if is_int else float(val)
            sync_labels()
            if resets:
                reset_motion()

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

    add_slider("l1", "Rod 1 Length (L1)", 1.0, 3.4, 0.72)
    add_slider("l2", "Rod 2 Length (L2)", 0.8, 3.2, 0.60)
    add_slider("m1", "Bob 1 Mass (m1)", 0.3, 4.0, 0.48)
    add_slider("m2", "Bob 2 Mass (m2)", 0.3, 4.0, 0.36)
    add_slider("gravity", "Gravity (g)", 1.6, 20.0, 0.24)
    add_slider("th1_init", "Init Angle 1", -175.0, 175.0, 0.12, resets=True)
    add_slider("th2_init", "Init Angle 2", -175.0, 175.0, 0.00, resets=True)
    add_slider("damping", "Air Damping", 0.0, 0.08, -0.12)
    add_slider("trail_len", "Trail Length", 40, 500, -0.24, is_int=True)
    add_slider("speed", "Sim Speed", 0.2, 2.2, -0.36)

    def toggle_trail():
        state["show_trail"] = not state["show_trail"]
        if not state["show_trail"]:
            clear_trails()

    def toggle_vectors():
        state["show_vectors"] = not state["show_vectors"]

    def toggle_ghost():
        state["show_ghost"] = not state["show_ghost"]
        if state["show_ghost"]:
            reset_motion()
        else:
            state["g_trail"].clear()

    def toggle_pause():
        state["paused"] = not state["paused"]

    # Toggle buttons row 1
    btn_kw = dict(
        parent=panel,
        text_scale=0.030,
        frameSize=(-0.14, 0.14, -0.028, 0.028),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
    )
    DirectButton(text="Trail [T]", pos=(-0.16, 0, -0.46), command=toggle_trail, **btn_kw)
    DirectButton(text="Vectors [V]", pos=(0.16, 0, -0.46), command=toggle_vectors, **btn_kw)
    DirectButton(text="Ghost 0.1° [G]", pos=(-0.16, 0, -0.53), command=toggle_ghost, **btn_kw)
    DirectButton(text="Pause [Space]", pos=(0.16, 0, -0.53), command=toggle_pause, **btn_kw)

    # Preset buttons
    p_kw = dict(
        parent=panel,
        text_scale=0.029,
        frameSize=(-0.14, 0.14, -0.026, 0.026),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
    )
    DirectButton(
        text="Chaos [R]", pos=(-0.16, 0, -0.61),
        command=lambda: apply_preset(2.3, 2.0, 1.2, 1.0, 9.81, 120.0, 140.0, 0.002, 1.0, False),
        **p_kw,
    )
    DirectButton(
        text="Harmonic", pos=(0.16, 0, -0.61),
        command=lambda: apply_preset(2.5, 1.8, 2.2, 0.8, 9.81, 20.0, 26.0, 0.005, 1.0, False),
        **p_kw,
    )
    DirectButton(
        text="Twin Test", pos=(-0.16, 0, -0.68),
        command=lambda: apply_preset(2.2, 2.0, 1.0, 1.0, 9.81, 135.0, 135.0, 0.0, 1.0, True),
        **p_kw,
    )
    DirectButton(
        text="Moon (1.62)", pos=(0.16, 0, -0.68),
        command=lambda: apply_preset(2.3, 2.0, 1.2, 1.0, 1.62, 125.0, 110.0, 0.0, 1.2, False),
        **p_kw,
    )

    state["stats_lbl"] = DirectLabel(
        parent=panel,
        text="",
        text_fg=(0.22, 0.78, 1.0, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0.03, 0.05, 0.10, 0.92),
        frameSize=(-0.32, 0.32, -0.072, 0.072),
        pos=(0.0, 0, -0.80),
    )

    DirectLabel(
        parent=panel,
        text="Keys: Space Pause  T Trail  V Vec  G Ghost  C Clear  R Reset  ↑/↓ Speed",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.021,
        text_align=TextNode.ACenter,
        frameColor=(0, 0, 0, 0),
        pos=(0.0, 0, -0.90),
    )

    # Keyboard shortcuts
    def nudge_speed(delta):
        val = max(0.2, min(2.2, state["speed"] + delta))
        state["updating_ui"] = True
        state["speed"] = val
        state["sliders"]["speed"]["value"] = val
        state["updating_ui"] = False
        sync_labels()

    engine.accept("space", toggle_pause)
    engine.accept("t", toggle_trail)
    engine.accept("v", toggle_vectors)
    engine.accept("g", toggle_ghost)
    engine.accept("c", clear_trails)
    engine.accept("r", reset_motion)
    engine.accept("arrow_up", nudge_speed, [0.15])
    engine.accept("arrow_down", nudge_speed, [-0.15])

    sync_labels()

    def update(dt: float) -> None:
        dt_clamped = min(dt, 0.04) * state["speed"]
        if not state["paused"]:
            sub = 4
            h = dt_clamped / sub
            for _ in range(sub):
                state["th1"], state["th2"], state["w1"], state["w2"] = rk4_step(
                    state["th1"], state["th2"], state["w1"], state["w2"],
                    state["l1"], state["l2"], state["m1"], state["m2"],
                    state["gravity"], state["damping"], h,
                )
                if state["show_ghost"]:
                    state["g_th1"], state["g_th2"], state["g_w1"], state["g_w2"] = rk4_step(
                        state["g_th1"], state["g_th2"], state["g_w1"], state["g_w2"],
                        state["l1"], state["l2"], state["m1"], state["m2"],
                        state["gravity"], state["damping"], h,
                    )

        # Primary positions
        x1 = pivot_x + state["l1"] * math.sin(state["th1"])
        z1 = pivot_z - state["l1"] * math.cos(state["th1"])
        x2 = x1 + state["l2"] * math.sin(state["th2"])
        z2 = z1 - state["l2"] * math.cos(state["th2"])

        if state["show_trail"] and not state["paused"]:
            state["trail"].append((x2, z2))
            while len(state["trail"]) > state["trail_len"]:
                state["trail"].pop(0)

        # Ghost positions
        if state["show_ghost"]:
            gx1 = pivot_x + state["l1"] * math.sin(state["g_th1"])
            gz1 = pivot_z - state["l1"] * math.cos(state["g_th1"])
            gx2 = gx1 + state["l2"] * math.sin(state["g_th2"])
            gz2 = gz1 - state["l2"] * math.cos(state["g_th2"])
            if state["show_trail"] and not state["paused"]:
                state["g_trail"].append((gx2, gz2))
                while len(state["g_trail"]) > state["trail_len"]:
                    state["g_trail"].pop(0)

        # Rebuild dynamic rods, bobs, ghost & velocity vectors
        if state["dyn_np"] is not None:
            state["dyn_np"].remove_node()
        ls = LineSegs("pendulum_dyn")

        # Ghost twin drawn behind primary
        if state["show_ghost"]:
            ls.set_thickness(2.2)
            ls.set_color(1.0, 0.35, 0.45, 0.65)
            ls.move_to(pivot_x, 0.0, pivot_z)
            ls.draw_to(gx1, 0.0, gz1)
            ls.move_to(gx1, 0.0, gz1)
            ls.draw_to(gx2, 0.0, gz2)
            draw_circle_xz(ls, gx2, gz2, 0.14 + 0.03 * state["m2"])

        # Primary rods
        ls.set_thickness(3.6)
        ls.set_color(0.88, 0.93, 1.0, 1.0)
        ls.move_to(pivot_x, 0.0, pivot_z)
        ls.draw_to(x1, 0.0, z1)
        ls.set_color(0.22, 0.78, 1.0, 1.0)
        ls.move_to(x1, 0.0, z1)
        ls.draw_to(x2, 0.0, z2)

        # Primary bobs
        ls.set_thickness(4.0)
        ls.set_color(1.0, 0.72, 0.20, 1.0)
        draw_circle_xz(ls, x1, z1, 0.15 + 0.04 * state["m1"])
        ls.set_color(0.22, 0.88, 0.65, 1.0)
        draw_circle_xz(ls, x2, z2, 0.15 + 0.04 * state["m2"])

        # Velocity vectors (tangential)
        if state["show_vectors"]:
            v1x = state["l1"] * state["w1"] * math.cos(state["th1"])
            v1z = state["l1"] * state["w1"] * math.sin(state["th1"])
            v2x = v1x + state["l2"] * state["w2"] * math.cos(state["th2"])
            v2z = v1z + state["l2"] * state["w2"] * math.sin(state["th2"])
            v_scale = 0.22
            ls.set_thickness(2.4)
            ls.set_color(1.0, 0.85, 0.25, 0.95)
            ls.move_to(x1, 0.0, z1)
            ls.draw_to(x1 + v1x * v_scale, 0.0, z1 + v1z * v_scale)
            ls.set_color(0.30, 1.0, 0.75, 0.95)
            ls.move_to(x2, 0.0, z2)
            ls.draw_to(x2 + v2x * v_scale, 0.0, z2 + v2z * v_scale)

        state["dyn_np"] = engine.render.attach_new_node(ls.create())

        # Trails
        if state["trail_np"] is not None:
            state["trail_np"].remove_node()
            state["trail_np"] = None
        if state["show_trail"] and (len(state["trail"]) > 2 or len(state["g_trail"]) > 2):
            tl = LineSegs("pendulum_trails")
            tl.set_thickness(1.8)
            if len(state["g_trail"]) > 2:
                ng = len(state["g_trail"])
                for i in range(ng - 1):
                    f = i / ng
                    tl.set_color(1.0, 0.30, 0.42, 0.12 + 0.65 * f)
                    tl.move_to(state["g_trail"][i][0], 0.0, state["g_trail"][i][1])
                    tl.draw_to(state["g_trail"][i + 1][0], 0.0, state["g_trail"][i + 1][1])
            if len(state["trail"]) > 2:
                n = len(state["trail"])
                for i in range(n - 1):
                    f = i / n
                    tl.set_color(0.22, 0.85 * f + 0.1, 1.0, 0.18 + 0.78 * f)
                    tl.move_to(state["trail"][i][0], 0.0, state["trail"][i][1])
                    tl.draw_to(state["trail"][i + 1][0], 0.0, state["trail"][i + 1][1])
            state["trail_np"] = engine.render.attach_new_node(tl.create())

        # Energy & kinematics telemetry
        ke, pe, etot = compute_energy(
            state["th1"], state["th2"], state["w1"], state["w2"],
            state["l1"], state["l2"], state["m1"], state["m2"], state["gravity"],
        )
        state["stats_lbl"]["text"] = (
            f"th1: {math.degrees(state['th1']) % 360:5.1f} deg   "
            f"th2: {math.degrees(state['th2']) % 360:5.1f} deg\n"
            f"KE: {ke:6.1f} J   PE: {pe:6.1f} J   Total: {etot:6.1f} J"
        )

    engine.set_update(update)