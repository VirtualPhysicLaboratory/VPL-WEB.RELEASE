"""Young's Double-Slit Interference — Flagship Edition (v2.0.0)
Physically accurate 3D simulation with coherent plane-wave illumination,
Huygens dual-slit wavefronts, real interference-diffraction irradiance,
a live 3D intensity curve, full DirectGUI sliders, and game-style mouse
orbit/zoom camera controls.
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
    "wavelength_nm": 550.0,
    "slit_separation_mm": 0.25,
    "slit_width_mm": 0.06,
    "screen_distance_m": 1.5,
    "wave_speed": 1.45,
    "wave_spacing": 0.65,
    "intensity_gamma": 0.72,
    "cam_zoom": 13.5,
    "show_wavefronts": True,
    "show_profile": True,
    "show_envelope": False,
}


def wavelength_to_rgb(wavelength_nm: float) -> tuple[float, float, float]:
    """Maps visible wavelength (380-750 nm) to approximate linear RGB."""
    wl = float(wavelength_nm)
    if wl < 440:
        return (0.45, 0.20, 1.0)
    if wl < 490:
        return (0.12, 0.55, 1.0)
    if wl < 510:
        return (0.10, 0.90, 0.72)
    if wl < 570:
        return (0.15, 0.98, 0.30)
    if wl < 600:
        return (0.98, 0.85, 0.15)
    if wl < 645:
        return (1.0, 0.42, 0.12)
    return (1.0, 0.18, 0.15)


def sinc(x: float) -> float:
    if abs(x) < 1e-8:
        return 1.0
    return math.sin(x) / x


def build_interference_screen(
    screen_x: float,
    wavelength_nm: float,
    slit_sep_mm: float,
    slit_width_mm: float,
    screen_dist_m: float,
    gamma: float,
    rgb: tuple[float, float, float],
) -> GeomNode:
    """Computes combined Young's interference * single-slit diffraction irradiance."""
    lam = max(wavelength_nm, 380.0) * 1e-9
    d = max(slit_sep_mm, 0.01) * 1e-3
    a = max(slit_width_mm, 0.005) * 1e-3
    L = max(screen_dist_m, 0.1)
    br, bg, bb = rgb

    vformat = GeomVertexFormat.get_v3c4()
    vdata = GeomVertexData("interference_screen", vformat, Geom.UHStatic)
    v = GeomVertexWriter(vdata, "vertex")
    c = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    strips = 240
    y_half_world = 3.1
    y_half_phys = 0.020  # ±20 mm physical screen span
    z_base = 0.25
    screen_h = 3.2

    for i in range(strips + 1):
        u = (i / strips) * 2.0 - 1.0
        y_phys = u * y_half_phys
        sin_theta = y_phys / math.sqrt(L * L + y_phys * y_phys)

        beta = (math.pi * d * sin_theta) / lam
        alpha = (math.pi * a * sin_theta) / lam
        intensity = (math.cos(beta) ** 2) * (sinc(alpha) ** 2)

        y = u * y_half_world
        glow = 0.04 + 0.96 * (intensity ** max(0.25, gamma))
        r, g, b = br * glow, bg * glow, bb * glow

        v.add_data3f(screen_x - 0.07, y, z_base)
        c.add_data4f(r, g, b, 1.0)
        v.add_data3f(screen_x - 0.07, y, z_base + screen_h)
        c.add_data4f(r, g, b, 1.0)

    for i in range(strips):
        v0 = i * 2
        tris.add_vertices(v0, v0 + 2, v0 + 1)
        tris.add_vertices(v0 + 1, v0 + 2, v0 + 3)

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode("interference_screen_node")
    node.add_geom(geom)
    return node


def build_intensity_profile(
    screen_x: float,
    wavelength_nm: float,
    slit_sep_mm: float,
    slit_width_mm: float,
    screen_dist_m: float,
    rgb: tuple[float, float, float],
    show_envelope: bool,
) -> GeomNode:
    """Draws a live 3D intensity curve I(y) and optional single-slit envelope."""
    lam = max(wavelength_nm, 380.0) * 1e-9
    d = max(slit_sep_mm, 0.01) * 1e-3
    a = max(slit_width_mm, 0.005) * 1e-3
    L = max(screen_dist_m, 0.1)

    ls = LineSegs("intensity_profile")
    steps = 180
    y_half_world = 3.1
    y_half_phys = 0.020
    z_base = 0.45
    graph_h = 2.6
    gx = screen_x - 0.14

    ls.set_thickness(2.6)
    ls.set_color(rgb[0], rgb[1], rgb[2], 1.0)
    for i in range(steps + 1):
        u = (i / steps) * 2.0 - 1.0
        y_phys = u * y_half_phys
        sin_theta = y_phys / math.sqrt(L * L + y_phys * y_phys)
        beta = (math.pi * d * sin_theta) / lam
        alpha = (math.pi * a * sin_theta) / lam
        intensity = (math.cos(beta) ** 2) * (sinc(alpha) ** 2)
        y = u * y_half_world
        z = z_base + intensity * graph_h
        if i == 0:
            ls.move_to(gx, y, z)
        else:
            ls.draw_to(gx, y, z)

    if show_envelope:
        ls.set_thickness(1.8)
        ls.set_color(1.0, 0.85, 0.25, 0.90)
        for i in range(steps + 1):
            u = (i / steps) * 2.0 - 1.0
            y_phys = u * y_half_phys
            sin_theta = y_phys / math.sqrt(L * L + y_phys * y_phys)
            alpha = (math.pi * a * sin_theta) / lam
            env = sinc(alpha) ** 2
            y = u * y_half_world
            z = z_base + env * graph_h
            if i == 0:
                ls.move_to(gx - 0.02, y, z)
            else:
                ls.draw_to(gx - 0.02, y, z)

    return ls.create()


def build_huygens_wavefronts(
    slit_x: float,
    screen_x: float,
    slit_offset: float,
    phase: float,
    rgb: tuple[float, float, float],
    wave_spacing: float,
) -> GeomNode:
    """Draws synchronized expanding wavefront arcs emanating from both open slits."""
    lines = LineSegs("huygens_wavefronts")
    lines.set_thickness(2.1)
    br, bg, bb = rgb
    z_mid = 1.85
    max_r = screen_x - slit_x - 0.12

    offset = phase % max(0.25, wave_spacing)
    r_curr = offset
    while r_curr < max_r:
        if r_curr > 0.12:
            fade = max(0.26, 1.0 - (r_curr / max_r) * 0.68)
            lines.set_color(br * fade, bg * fade, bb * fade, 0.95)
            arc_steps = 30
            for sy in (-slit_offset, slit_offset):
                started = False
                for s in range(arc_steps + 1):
                    ang = -0.92 + (1.84 * s / arc_steps)
                    x = slit_x + math.cos(ang) * r_curr
                    y = sy + math.sin(ang) * r_curr
                    if x > screen_x - 0.10:
                        continue
                    if not started:
                        lines.move_to(x, y, z_mid)
                        started = True
                    else:
                        lines.draw_to(x, y, z_mid)
        r_curr += max(0.25, wave_spacing)
    return lines.create()


def setup(engine, params: dict) -> None:
    """Entry point invoked dynamically by VPL Universal Engine."""
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    state = {
        "wl": float(cfg["wavelength_nm"]),
        "sep": float(cfg["slit_separation_mm"]),
        "width": float(cfg["slit_width_mm"]),
        "dist": float(cfg["screen_distance_m"]),
        "wave_speed": float(cfg["wave_speed"]),
        "wave_spacing": float(cfg["wave_spacing"]),
        "gamma": float(cfg["intensity_gamma"]),
        "zoom": float(cfg["cam_zoom"]),
        "show_waves": bool(cfg["show_wavefronts"]),
        "show_profile": bool(cfg["show_profile"]),
        "show_envelope": bool(cfg["show_envelope"]),
        "paused": False,
        "phase": 0.0,
        # Game-style mouse orbit camera state
        "orbit_yaw": 0.0,
        "orbit_pitch": -20.0,
        "dragging": False,
        "last_mx": 0.0,
        "last_my": 0.0,
        # Scene node references
        "wave_np": None,
        "screen_np": None,
        "profile_np": None,
        "beam_nps": [],
        "sliders": {},
        "val_lbls": {},
        "stats_lbl": None,
        "updating_ui": False,
    }

    target_x, target_y, target_z = 0.0, 0.0, 1.8

    def apply_camera() -> None:
        dist = max(6.5, min(24.0, state["zoom"]))
        yaw_r = math.radians(state["orbit_yaw"])
        pitch_r = math.radians(state["orbit_pitch"])
        cp = math.cos(pitch_r)
        engine.cam_pos = [
            target_x - math.sin(yaw_r) * cp * dist,
            target_y - math.cos(yaw_r) * cp * dist,
            target_z - math.sin(pitch_r) * dist,
        ]
        engine.yaw = state["orbit_yaw"]
        engine.pitch = state["orbit_pitch"]

    apply_camera()

    # Optical bench & lab grid
    engine.add_grid(half_size=9, step=1, color=(0.15, 0.21, 0.29, 1.0))
    laser_x = -6.0
    expander_x = -3.4
    slit_x = -1.2
    screen_x = 5.4
    slit_offset = 0.65
    z_mid = 1.85

    # Optical bench rail
    engine.add_box(12.2, 2.6, 0.14, pos=(-0.3, 0.0, 0.07), color=(0.12, 0.16, 0.23))
    # 1. Coherent laser source + stand
    engine.add_box(1.1, 0.72, 0.72, pos=(laser_x, 0.0, z_mid), color=(0.22, 0.26, 0.34))
    engine.add_box(0.24, 0.24, 1.6, pos=(laser_x, 0.0, 0.8), color=(0.15, 0.19, 0.25))
    # 2. Beam expander lens housing
    engine.add_box(0.18, 2.2, 2.2, pos=(expander_x, 0.0, z_mid), color=(0.18, 0.36, 0.48))
    engine.add_box(0.20, 0.20, 0.85, pos=(expander_x, 0.0, 0.42), color=(0.15, 0.19, 0.25))
    # 3. Physical double-slit barrier
    b_col = (0.30, 0.34, 0.42)
    engine.add_box(0.16, 2.0, 3.4, pos=(slit_x, -1.85, 1.75), color=b_col)
    engine.add_box(0.16, 2.0, 3.4, pos=(slit_x, 1.85, 1.75), color=b_col)
    engine.add_box(0.16, 0.92, 3.4, pos=(slit_x, 0.0, 1.75), color=b_col)
    # 4. Observation screen housing
    engine.add_box(0.14, 6.4, 3.5, pos=(screen_x, 0.0, 1.85), color=(0.14, 0.17, 0.22))

    def rebuild_optics() -> None:
        rgb = wavelength_to_rgb(state["wl"])
        for np in state["beam_nps"]:
            np.remove_node()
        state["beam_nps"].clear()

        # Incident laser beam -> expander
        state["beam_nps"].append(
            engine.add_line(
                (laser_x + 0.55, 0.0, z_mid),
                (expander_x - 0.09, 0.0, z_mid),
                (*rgb, 1.0),
                thickness=4.0,
            )
        )
        # Collimated beam illuminating both slits evenly
        for y_ray in (-0.95, -0.78, -0.65, -0.52, -0.32, 0.0, 0.32, 0.52, 0.65, 0.78, 0.95):
            state["beam_nps"].append(
                engine.add_line(
                    (expander_x + 0.09, y_ray, z_mid),
                    (slit_x, y_ray, z_mid),
                    (*rgb, 0.78),
                    thickness=2.2,
                )
            )

        if state["screen_np"] is not None:
            state["screen_np"].remove_node()
        state["screen_np"] = engine.render.attach_new_node(
            build_interference_screen(
                screen_x, state["wl"], state["sep"], state["width"], state["dist"], state["gamma"], rgb
            )
        )
        state["screen_np"].set_two_sided(True)

        if state["profile_np"] is not None:
            state["profile_np"].remove_node()
            state["profile_np"] = None
        if state["show_profile"]:
            state["profile_np"] = engine.render.attach_new_node(
                build_intensity_profile(
                    screen_x, state["wl"], state["sep"], state["width"], state["dist"], rgb, state["show_envelope"]
                )
            )

        # Telemetry: fringe spacing delta_y = lambda * L / d (in mm)
        dy_mm = ((state["wl"] * 1e-9) * state["dist"] / max(state["sep"] * 1e-3, 1e-6)) * 1000.0
        if state["stats_lbl"] is not None:
            state["stats_lbl"]["text"] = (
                f"Fringe Spacing: {dy_mm:4.2f} mm   Zoom: {state['zoom']:4.1f}\n"
                f"Drag Mouse to Orbit • Scroll to Zoom"
            )

    def sync_labels() -> None:
        vl = state["val_lbls"]
        if not vl:
            return
        vl["wl"]["text"] = f"{int(round(state['wl']))} nm"
        vl["sep"]["text"] = f"{state['sep']:.2f} mm"
        vl["width"]["text"] = f"{state['width']:.2f} mm"
        vl["dist"]["text"] = f"{state['dist']:.2f} m"
        vl["wave_speed"]["text"] = f"{state['wave_speed']:.2f}x"
        vl["wave_spacing"]["text"] = f"{state['wave_spacing']:.2f}"
        vl["gamma"]["text"] = f"{state['gamma']:.2f}"
        vl["zoom"]["text"] = f"{state['zoom']:.1f}"

    def apply_preset(wl, sep, width, dist):
        state["updating_ui"] = True
        state["wl"] = wl
        state["sep"] = sep
        state["width"] = width
        state["dist"] = dist
        for k, v in [("wl", wl), ("sep", sep), ("width", width), ("dist", dist)]:
            state["sliders"][k]["value"] = v
        state["updating_ui"] = False
        sync_labels()
        rebuild_optics()

    # --- Side Control Panel (Full Control Edition) ---
    panel = DirectFrame(
        frameColor=(0.05, 0.08, 0.14, 0.90),
        frameSize=(-0.36, 0.36, -0.94, 0.94),
        pos=(0.94, 0, 0),
    )

    DirectLabel(
        parent=panel,
        text="DOUBLE-SLIT LAB",
        text_fg=(0.88, 0.93, 1.0, 1.0),
        text_scale=0.042,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.87),
    )
    DirectLabel(
        parent=panel,
        text="Huygens Waves • 3D Mouse Orbit",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.82),
    )

    def add_slider(key, label, lo, hi, z_pos, rebuild=True, is_cam=False):
        DirectLabel(
            parent=panel,
            text=label,
            text_fg=(0.85, 0.90, 0.97, 1.0),
            text_scale=0.029,
            text_align=TextNode.ALeft,
            frameColor=(0, 0, 0, 0),
            pos=(-0.32, 0, z_pos + 0.042),
        )
        v_lbl = DirectLabel(
            parent=panel,
            text="",
            text_fg=(0.22, 0.76, 1.0, 1.0),
            text_scale=0.029,
            text_align=TextNode.ARight,
            frameColor=(0, 0, 0, 0),
            pos=(0.32, 0, z_pos + 0.042),
        )
        state["val_lbls"][key] = v_lbl

        def on_slide():
            if state["updating_ui"]:
                return
            state[key] = float(slider["value"])
            sync_labels()
            if is_cam:
                apply_camera()
            if rebuild:
                rebuild_optics()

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

    add_slider("wl", "Wavelength (nm)", 380.0, 700.0, 0.71)
    add_slider("sep", "Slit Separation (d)", 0.06, 0.80, 0.57)
    add_slider("width", "Slit Width (a)", 0.01, 0.25, 0.43)
    add_slider("dist", "Screen Distance (L)", 0.40, 3.50, 0.29)
    add_slider("wave_speed", "Wave Speed", 0.2, 3.0, 0.15, rebuild=False)
    add_slider("wave_spacing", "Wave Spacing", 0.35, 1.25, 0.01, rebuild=False)
    add_slider("gamma", "Fringe Contrast", 0.35, 1.50, -0.13)
    add_slider("zoom", "Camera Zoom", 6.5, 24.0, -0.27, rebuild=True, is_cam=True)

    def toggle_waves():
        state["show_waves"] = not state["show_waves"]
        if not state["show_waves"] and state["wave_np"] is not None:
            state["wave_np"].remove_node()
            state["wave_np"] = None

    def toggle_profile():
        state["show_profile"] = not state["show_profile"]
        rebuild_optics()

    def toggle_envelope():
        state["show_envelope"] = not state["show_envelope"]
        rebuild_optics()

    def toggle_pause():
        state["paused"] = not state["paused"]

    btn_kw = dict(
        parent=panel,
        text_scale=0.030,
        frameSize=(-0.14, 0.14, -0.028, 0.028),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
    )
    DirectButton(text="Waves [W]", pos=(-0.16, 0, -0.40), command=toggle_waves, **btn_kw)
    DirectButton(text="Profile [I]", pos=(0.16, 0, -0.40), command=toggle_profile, **btn_kw)
    DirectButton(text="Envelope [E]", pos=(-0.16, 0, -0.47), command=toggle_envelope, **btn_kw)
    DirectButton(text="Pause [Space]", pos=(0.16, 0, -0.47), command=toggle_pause, **btn_kw)

    p_kw = dict(
        parent=panel,
        text_scale=0.029,
        frameSize=(-0.14, 0.14, -0.026, 0.026),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
    )
    DirectButton(text="Green 532", pos=(-0.16, 0, -0.56), command=lambda: apply_preset(532.0, 0.25, 0.06, 1.5), **p_kw)
    DirectButton(text="Red 650", pos=(0.16, 0, -0.56), command=lambda: apply_preset(650.0, 0.25, 0.06, 1.5), **p_kw)
    DirectButton(text="Violet 410", pos=(-0.16, 0, -0.63), command=lambda: apply_preset(410.0, 0.20, 0.05, 1.8), **p_kw)
    DirectButton(
        text="Reset [R]",
        pos=(0.16, 0, -0.63),
        command=lambda: (
            state.update(orbit_yaw=0.0, orbit_pitch=-20.0, zoom=13.5),
            apply_camera(),
            apply_preset(550.0, 0.25, 0.06, 1.5),
        ),
        **p_kw,
    )

    state["stats_lbl"] = DirectLabel(
        parent=panel,
        text="",
        text_fg=(0.22, 0.78, 1.0, 1.0),
        text_scale=0.027,
        text_align=TextNode.ALeft,
        frameColor=(0.03, 0.05, 0.10, 0.92),
        frameSize=(-0.32, 0.32, -0.075, 0.075),
        pos=(0.0, 0, -0.77),
    )
    DirectLabel(
        parent=panel,
        text="Keys: ↑/↓ λ  ←/→ d  W Waves  I Graph  E Env  Space Pause",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.021,
        text_align=TextNode.ACenter,
        frameColor=(0, 0, 0, 0),
        pos=(0.0, 0, -0.89),
    )

    # --- Game-style mouse orbit & scroll zoom ---
    def start_drag():
        if hasattr(engine, "mouseWatcherNode") and engine.mouseWatcherNode.has_mouse():
            mx = engine.mouseWatcherNode.get_mouse_x()
            # Ignore clicks on the right-side DirectGUI control panel
            if mx > 0.56:
                return
            state["dragging"] = True
            state["last_mx"] = mx
            state["last_my"] = engine.mouseWatcherNode.get_mouse_y()

    def stop_drag():
        state["dragging"] = False

    def zoom_step(delta: float):
        val = max(6.5, min(24.0, state["zoom"] + delta))
        state["updating_ui"] = True
        state["zoom"] = val
        state["sliders"]["zoom"]["value"] = val
        state["updating_ui"] = False
        sync_labels()
        apply_camera()
        rebuild_optics()

    engine.accept("mouse1", start_drag)
    engine.accept("mouse1-up", stop_drag)
    engine.accept("wheel_up", zoom_step, [-0.9])
    engine.accept("wheel_down", zoom_step, [0.9])

    # Keyboard shortcuts
    engine.accept("arrow_up", lambda: apply_preset(min(700.0, state["wl"] + 20.0), state["sep"], state["width"], state["dist"]))
    engine.accept("arrow_down", lambda: apply_preset(max(380.0, state["wl"] - 20.0), state["sep"], state["width"], state["dist"]))
    engine.accept("arrow_right", lambda: apply_preset(state["wl"], min(0.80, state["sep"] + 0.04), state["width"], state["dist"]))
    engine.accept("arrow_left", lambda: apply_preset(state["wl"], max(0.06, state["sep"] - 0.04), state["width"], state["dist"]))
    engine.accept("w", toggle_waves)
    engine.accept("i", toggle_profile)
    engine.accept("e", toggle_envelope)
    engine.accept("space", toggle_pause)
    engine.accept("r", lambda: (
        state.update(orbit_yaw=0.0, orbit_pitch=-20.0, zoom=13.5),
        apply_camera(),
        apply_preset(550.0, 0.25, 0.06, 1.5),
    ))

    sync_labels()
    rebuild_optics()

    def update(dt: float) -> None:
        # Handle smooth mouse-drag orbit
        if state["dragging"] and hasattr(engine, "mouseWatcherNode") and engine.mouseWatcherNode.has_mouse():
            mx = engine.mouseWatcherNode.get_mouse_x()
            my = engine.mouseWatcherNode.get_mouse_y()
            dx = mx - state["last_mx"]
            dy = my - state["last_my"]
            state["last_mx"] = mx
            state["last_my"] = my
            state["orbit_yaw"] = (state["orbit_yaw"] + dx * 120.0) % 360.0
            state["orbit_pitch"] = max(-75.0, min(15.0, state["orbit_pitch"] + dy * 90.0))
            apply_camera()

        if not state["paused"]:
            state["phase"] += state["wave_speed"] * min(dt, 0.04)

        if state["show_waves"]:
            rgb = wavelength_to_rgb(state["wl"])
            if state["wave_np"] is not None:
                state["wave_np"].remove_node()
            state["wave_np"] = engine.render.attach_new_node(
                build_huygens_wavefronts(slit_x, screen_x, slit_offset, state["phase"], rgb, state["wave_spacing"])
            )

    engine.set_update(update)