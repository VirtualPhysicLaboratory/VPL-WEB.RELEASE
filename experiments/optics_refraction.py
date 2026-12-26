"""Optics Refraction, Dispersion & TIR — 3D Virtual Bench Edition (v2.0.0)
Interactive 3D Snell's Law optical bench featuring volumetric translucent media
blocks, animated photon pulses, Fresnel reflectance, Cauchy white-light
dispersion, angle arcs, and full DirectGUI mouse-slider controls.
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
    "incident_deg": 40.0,
    "n1": 1.00,
    "n2": 1.52,
    "wavelength_nm": 532.0,
    "beam_count": 1,
    "dispersion": 0.04,
    "slab_depth": 2.4,
    "ray_length": 5.2,
    "show_normal": True,
    "show_arcs": True,
    "show_dispersion": False,
}

SPECTRUM_WLS = (410.0, 455.0, 495.0, 532.0, 580.0, 615.0, 670.0)


def wavelength_to_rgb(wl: float) -> tuple[float, float, float]:
    if wl < 440:
        return (0.50, 0.25, 1.0)
    if wl < 490:
        return (0.14, 0.58, 1.0)
    if wl < 515:
        return (0.10, 0.92, 0.72)
    if wl < 570:
        return (0.20, 0.98, 0.34)
    if wl < 600:
        return (0.98, 0.85, 0.16)
    if wl < 645:
        return (1.0, 0.44, 0.12)
    return (1.0, 0.18, 0.16)


def effective_n(n_base: float, wl_nm: float, dispersion: float) -> float:
    """Simple Cauchy-like wavelength dispersion centered at 550 nm."""
    if n_base <= 1.01 or dispersion <= 0.0:
        return n_base
    wl_um = max(wl_nm, 380.0) / 1000.0
    ref_um = 0.55
    delta = dispersion * ((1.0 / (wl_um * wl_um)) - (1.0 / (ref_um * ref_um))) * 0.22
    return max(1.0, n_base + delta)


def fresnel_reflectance(n1: float, n2: float, th1: float, th2: float) -> float:
    """Unpolarized Fresnel reflectance R in [0, 1]."""
    c1, c2 = math.cos(th1), math.cos(th2)
    rs_num = n1 * c1 - n2 * c2
    rs_den = n1 * c1 + n2 * c2
    rp_num = n1 * c2 - n2 * c1
    rp_den = n1 * c2 + n2 * c1
    rs = (rs_num / rs_den) ** 2 if abs(rs_den) > 1e-6 else 1.0
    rp = (rp_num / rp_den) ** 2 if abs(rp_den) > 1e-6 else 1.0
    return 0.5 * (rs + rp)


def build_translucent_box(x0, x1, y0, y1, z0, z1, rgba, name="vol_box") -> GeomNode:
    """Builds a 3D translucent rectangular volume (6 faces, 12 triangles)."""
    vformat = GeomVertexFormat.get_v3c4()
    vdata = GeomVertexData(name, vformat, Geom.UHStatic)
    v = GeomVertexWriter(vdata, "vertex")
    c = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    corners = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        (0, 1, 2, 3),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # front
        (2, 3, 7, 6),  # back
        (0, 3, 7, 4),  # left
        (1, 2, 6, 5),  # right
    ]
    idx = 0
    for f in faces:
        for ci in f:
            v.add_data3f(*corners[ci])
            c.add_data4f(*rgba)
        tris.add_vertices(idx, idx + 1, idx + 2)
        tris.add_vertices(idx, idx + 2, idx + 3)
        idx += 4

    g = Geom(vdata)
    g.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(g)
    return node


def add_box_wireframe(ls: LineSegs, x0, x1, y0, y1, z0, z1, rgba, thickness=1.4):
    ls.set_thickness(thickness)
    ls.set_color(*rgba)
    edges = [
        ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y1, z0), (x0, y1, z0)), ((x0, y1, z0), (x0, y0, z0)),
        ((x0, y0, z1), (x1, y0, z1)), ((x1, y0, z1), (x1, y1, z1)),
        ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y0, z1)),
        ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)),
        ((x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x0, y1, z1)),
    ]
    for p0, p1 in edges:
        ls.move_to(*p0)
        ls.draw_to(*p1)


def setup(engine, params: dict) -> None:
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    state = {
        "inc_deg": float(cfg["incident_deg"]),
        "n1": float(cfg["n1"]),
        "n2": float(cfg["n2"]),
        "wl": float(cfg["wavelength_nm"]),
        "beams": int(cfg["beam_count"]),
        "disp": float(cfg["dispersion"]),
        "depth": float(cfg["slab_depth"]),
        "ray_len": float(cfg["ray_length"]),
        "show_normal": bool(cfg["show_normal"]),
        "show_arcs": bool(cfg["show_arcs"]),
        "show_disp": bool(cfg["show_dispersion"]),
        "paused": False,
        "pulse_t": 0.0,
        "pulse_segments": [],
        "scene_nps": [],
        "pulse_np": None,
        "sliders": {},
        "val_lbls": {},
        "stats_lbl": None,
        "updating_ui": False,
    }

    z_mid = 3.2
    engine.cam_pos = [-1.0, -14.2, 5.2]
    engine.yaw = 0.0
    engine.pitch = -12.0
    engine.add_grid(half_size=9, step=1, color=(0.14, 0.20, 0.28, 1.0))

    # Optical bench base rail
    engine.add_box(11.6, 3.2, 0.16, pos=(0.0, 0.0, 0.08), color=(0.14, 0.18, 0.26))

    def clear_nps():
        for np in state["scene_nps"]:
            np.remove_node()
        state["scene_nps"].clear()

    def rebuild_scene():
        clear_nps()
        state["pulse_segments"].clear()

        n1_base, n2_base = state["n1"], state["n2"]
        th1 = math.radians(state["inc_deg"])
        hy = state["depth"] * 0.5
        rl = state["ray_len"]

        # 3D volumetric medium blocks
        a1 = min(0.32, 0.04 + 0.12 * max(0.0, n1_base - 1.0))
        a2 = min(0.42, 0.08 + 0.16 * max(0.0, n2_base - 1.0))

        m1_np = engine.render.attach_new_node(
            build_translucent_box(-5.2, 5.2, -hy, hy, z_mid, z_mid + 3.0, (0.20, 0.48, 0.80, a1), "med1")
        )
        m1_np.set_two_sided(True)
        m1_np.set_transparency(True)
        state["scene_nps"].append(m1_np)

        m2_np = engine.render.attach_new_node(
            build_translucent_box(-5.2, 5.2, -hy, hy, z_mid - 2.9, z_mid, (0.10, 0.72, 0.88, a2), "med2")
        )
        m2_np.set_two_sided(True)
        m2_np.set_transparency(True)
        state["scene_nps"].append(m2_np)

        # Wireframe outlines for 3D depth clarity
        wf = LineSegs("media_wire")
        add_box_wireframe(wf, -5.2, 5.2, -hy, hy, z_mid, z_mid + 3.0, (0.38, 0.60, 0.88, 0.45), 1.3)
        add_box_wireframe(wf, -5.2, 5.2, -hy, hy, z_mid - 2.9, z_mid, (0.22, 0.85, 0.95, 0.65), 1.6)
        state["scene_nps"].append(engine.render.attach_new_node(wf.create()))

        ls = LineSegs("optics_rays")

        # Normal line
        if state["show_normal"]:
            ls.set_thickness(1.6)
            ls.set_color(0.75, 0.84, 0.95, 0.8)
            z = z_mid - 2.9
            while z < z_mid + 3.0:
                ls.move_to(0.0, 0.0, z)
                ls.draw_to(0.0, 0.0, min(z + 0.22, z_mid + 3.0))
                z += 0.40

        # Emitter stand & body positioned along primary incident ray
        em_x = -math.sin(th1) * (rl * 0.92)
        em_z = z_mid + math.cos(th1) * (rl * 0.92)
        state["scene_nps"].append(
            engine.add_box(0.55, 0.55, 0.55, pos=(em_x, 0.0, em_z), color=(0.24, 0.30, 0.40))
        )

        # Decide wavelength list (single vs. white-light dispersion)
        wl_list = SPECTRUM_WLS if state["show_disp"] else (state["wl"],)
        y_offsets = (
            [0.0]
            if state["beams"] <= 1
            else [((i / (state["beams"] - 1)) * 2.0 - 1.0) * (hy * 0.62) for i in range(state["beams"])]
        )

        primary_th2_text = ""
        primary_r_pct = 0.0

        for wl in wl_list:
            rgb = wavelength_to_rgb(wl)
            n1 = effective_n(n1_base, wl, state["disp"])
            n2 = effective_n(n2_base, wl, state["disp"])
            sin_th2 = (n1 / max(n2, 1.0)) * math.sin(th1)
            is_tir = abs(sin_th2) > 1.0

            for y_off in y_offsets:
                sx = -math.sin(th1) * rl
                sz = z_mid + math.cos(th1) * rl
                rx = math.sin(th1) * rl
                rz = z_mid + math.cos(th1) * rl

                # Incident ray
                ls.set_thickness(3.2 if not state["show_disp"] else 2.2)
                ls.set_color(rgb[0], rgb[1], rgb[2], 1.0)
                ls.move_to(sx, y_off, sz)
                ls.draw_to(0.0, y_off, z_mid)
                state["pulse_segments"].append(((sx, y_off, sz), (0.0, y_off, z_mid), rgb, 1.0 / max(n1, 1.0)))

                if is_tir:
                    ls.set_thickness(3.2 if not state["show_disp"] else 2.2)
                    ls.set_color(rgb[0], rgb[1], rgb[2], 1.0)
                    ls.move_to(0.0, y_off, z_mid)
                    ls.draw_to(rx, y_off, rz)
                    state["pulse_segments"].append(((0.0, y_off, z_mid), (rx, y_off, rz), rgb, 1.0 / max(n1, 1.0)))
                    if wl == wl_list[len(wl_list) // 2] and y_off == y_offsets[0]:
                        primary_th2_text = "TOTAL INTERNAL REFLECTION"
                        primary_r_pct = 100.0
                else:
                    th2 = math.asin(sin_th2)
                    r_fresnel = fresnel_reflectance(n1, n2, th1, th2)
                    # Partial reflection
                    ls.set_thickness(1.6)
                    ls.set_color(rgb[0], rgb[1], rgb[2], max(0.20, min(0.85, r_fresnel + 0.18)))
                    ls.move_to(0.0, y_off, z_mid)
                    ls.draw_to(rx, y_off, rz)
                    # Refracted ray
                    tx = math.sin(th2) * rl
                    tz = z_mid - math.cos(th2) * rl
                    ls.set_thickness(3.2 if not state["show_disp"] else 2.2)
                    ls.set_color(rgb[0], rgb[1], rgb[2], 1.0)
                    ls.move_to(0.0, y_off, z_mid)
                    ls.draw_to(tx, y_off, tz)
                    state["pulse_segments"].append(((0.0, y_off, z_mid), (tx, y_off, tz), rgb, 1.0 / max(n2, 1.0)))

                    if wl == wl_list[len(wl_list) // 2] and y_off == y_offsets[0]:
                        primary_th2_text = f"theta2: {math.degrees(th2):4.1f} deg"
                        primary_r_pct = r_fresnel * 100.0

        # Angle arcs for incident & refracted angles
        if state["show_arcs"]:
            ls.set_thickness(2.0)
            ls.set_color(1.0, 0.85, 0.25, 0.90)
            arc_r = 1.25
            steps = 16
            for i in range(steps):
                a0 = (th1 * i) / steps
                a1 = (th1 * (i + 1)) / steps
                ls.move_to(-math.sin(a0) * arc_r, 0.0, z_mid + math.cos(a0) * arc_r)
                ls.draw_to(-math.sin(a1) * arc_r, 0.0, z_mid + math.cos(a1) * arc_r)

            sin_c = (n1_base / max(n2_base, 1.0)) * math.sin(th1)
            if abs(sin_c) <= 1.0:
                th2_c = math.asin(sin_c)
                ls.set_color(0.25, 0.95, 0.72, 0.90)
                for i in range(steps):
                    a0 = (th2_c * i) / steps
                    a1 = (th2_c * (i + 1)) / steps
                    ls.move_to(math.sin(a0) * arc_r, 0.0, z_mid - math.cos(a0) * arc_r)
                    ls.draw_to(math.sin(a1) * arc_r, 0.0, z_mid - math.cos(a1) * arc_r)

        state["scene_nps"].append(engine.render.attach_new_node(ls.create()))

        if n1_base > n2_base:
            crit = math.degrees(math.asin(n2_base / n1_base))
            crit_text = f"Crit: {crit:4.1f} deg   R: {primary_r_pct:4.1f}%"
        else:
            crit_text = f"v2/c: {1.0 / max(n2_base, 1.0):4.2f}   R: {primary_r_pct:4.1f}%"

        if state["stats_lbl"] is not None:
            state["stats_lbl"]["text"] = f"{primary_th2_text}\n{crit_text}"

    def sync_labels():
        vl = state["val_lbls"]
        if not vl:
            return
        vl["inc_deg"]["text"] = f"{state['inc_deg']:4.1f} deg"
        vl["n1"]["text"] = f"{state['n1']:.2f}"
        vl["n2"]["text"] = f"{state['n2']:.2f}"
        vl["wl"]["text"] = f"{int(round(state['wl']))} nm"
        vl["beams"]["text"] = f"{state['beams']}"
        vl["disp"]["text"] = f"{state['disp']:.2f}"
        vl["depth"]["text"] = f"{state['depth']:.1f} u"
        vl["ray_len"]["text"] = f"{state['ray_len']:.1f} u"

    def apply_preset(inc_deg, n1, n2, wl, disp=None, disp_on=None):
        state["updating_ui"] = True
        state["inc_deg"] = inc_deg
        state["n1"] = n1
        state["n2"] = n2
        state["wl"] = wl
        if disp is not None:
            state["disp"] = disp
            state["sliders"]["disp"]["value"] = disp
        if disp_on is not None:
            state["show_disp"] = disp_on
        for k, v in [("inc_deg", inc_deg), ("n1", n1), ("n2", n2), ("wl", wl)]:
            state["sliders"][k]["value"] = v
        state["updating_ui"] = False
        sync_labels()
        rebuild_scene()

    # --- Side Control Panel (Full Control Edition) ---
    panel = DirectFrame(
        frameColor=(0.05, 0.08, 0.14, 0.90),
        frameSize=(-0.36, 0.36, -0.94, 0.94),
        pos=(0.94, 0, 0),
    )

    DirectLabel(
        parent=panel,
        text="OPTICS 3D BENCH",
        text_fg=(0.88, 0.93, 1.0, 1.0),
        text_scale=0.042,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.87),
    )
    DirectLabel(
        parent=panel,
        text="Snell's Law • Dispersion • TIR",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.82),
    )

    def add_slider(key, label, lo, hi, z_pos, is_int=False):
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
            val = slider["value"]
            state[key] = int(round(val)) if is_int else float(val)
            sync_labels()
            rebuild_scene()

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

    add_slider("inc_deg", "Incident Angle", 0.0, 88.0, 0.71)
    add_slider("n1", "Medium 1 Index (n1)", 1.00, 2.42, 0.57)
    add_slider("n2", "Medium 2 Index (n2)", 1.00, 2.42, 0.43)
    add_slider("wl", "Wavelength (nm)", 400.0, 700.0, 0.29)
    add_slider("beams", "Parallel Beams", 1, 7, 0.15, is_int=True)
    add_slider("disp", "Dispersion", 0.0, 0.18, 0.01)
    add_slider("depth", "3D Slab Depth", 0.8, 3.6, -0.13)
    add_slider("ray_len", "Ray Length", 3.0, 7.0, -0.27)

    def toggle_normal():
        state["show_normal"] = not state["show_normal"]
        rebuild_scene()

    def toggle_arcs():
        state["show_arcs"] = not state["show_arcs"]
        rebuild_scene()

    def toggle_disp():
        state["show_disp"] = not state["show_disp"]
        rebuild_scene()

    def toggle_pause():
        state["paused"] = not state["paused"]

    btn_kw = dict(
        parent=panel,
        text_scale=0.030,
        frameSize=(-0.14, 0.14, -0.028, 0.028),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
    )
    DirectButton(text="Normal [N]", pos=(-0.16, 0, -0.40), command=toggle_normal, **btn_kw)
    DirectButton(text="Arcs [A]", pos=(0.16, 0, -0.40), command=toggle_arcs, **btn_kw)
    DirectButton(text="Spectrum [D]", pos=(-0.16, 0, -0.47), command=toggle_disp, **btn_kw)
    DirectButton(text="Pause [Space]", pos=(0.16, 0, -0.47), command=toggle_pause, **btn_kw)

    p_kw = dict(
        parent=panel,
        text_scale=0.029,
        frameSize=(-0.14, 0.14, -0.026, 0.026),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
    )
    DirectButton(
        text="Air -> Glass", pos=(-0.16, 0, -0.56),
        command=lambda: apply_preset(40.0, 1.00, 1.52, 532.0, 0.04, False),
        **p_kw,
    )
    DirectButton(
        text="Glass -> Air TIR", pos=(0.16, 0, -0.56),
        command=lambda: apply_preset(52.0, 1.52, 1.00, 635.0, 0.04, False),
        **p_kw,
    )
    DirectButton(
        text="White Prism", pos=(-0.16, 0, -0.63),
        command=lambda: apply_preset(58.0, 1.00, 1.65, 550.0, 0.14, True),
        **p_kw,
    )
    DirectButton(
        text="Diamond [R]", pos=(0.16, 0, -0.63),
        command=lambda: apply_preset(42.0, 2.42, 1.00, 465.0, 0.06, False),
        **p_kw,
    )

    state["stats_lbl"] = DirectLabel(
        parent=panel,
        text="",
        text_fg=(0.22, 0.78, 1.0, 1.0),
        text_scale=0.028,
        text_align=TextNode.ALeft,
        frameColor=(0.03, 0.05, 0.10, 0.92),
        frameSize=(-0.32, 0.32, -0.078, 0.078),
        pos=(0.0, 0, -0.77),
    )
    DirectLabel(
        parent=panel,
        text="Keys: ←/→ Angle  N Normal  A Arcs  D Disp  Space Pause  R Reset",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.021,
        text_align=TextNode.ACenter,
        frameColor=(0, 0, 0, 0),
        pos=(0.0, 0, -0.89),
    )

    engine.accept("arrow_right", lambda: apply_preset(min(88.0, state["inc_deg"] + 2.0), state["n1"], state["n2"], state["wl"]))
    engine.accept("arrow_left", lambda: apply_preset(max(0.0, state["inc_deg"] - 2.0), state["n1"], state["n2"], state["wl"]))
    engine.accept("n", toggle_normal)
    engine.accept("a", toggle_arcs)
    engine.accept("d", toggle_disp)
    engine.accept("space", toggle_pause)
    engine.accept("r", lambda: apply_preset(40.0, 1.00, 1.52, 532.0, 0.04, False))

    sync_labels()
    rebuild_scene()

    # Live photon pulse animation showing relative speed v = c / n
    def update(dt: float) -> None:
        if not state["paused"]:
            state["pulse_t"] = (state["pulse_t"] + 0.55 * min(dt, 0.04)) % 1.0
        if state["pulse_np"] is not None:
            state["pulse_np"].remove_node()
            state["pulse_np"] = None
        if not state["pulse_segments"]:
            return

        pls = LineSegs("photon_pulses")
        pls.set_thickness(5.2)
        for p0, p1, rgb, rel_v in state["pulse_segments"]:
            t = (state["pulse_t"] * rel_v * 1.4) % 1.0
            t2 = min(1.0, t + 0.09)
            x0 = p0[0] + (p1[0] - p0[0]) * t
            y0 = p0[1] + (p1[1] - p0[1]) * t
            z0 = p0[2] + (p1[2] - p0[2]) * t
            x1 = p0[0] + (p1[0] - p0[0]) * t2
            y1 = p0[1] + (p1[1] - p0[1]) * t2
            z1 = p0[2] + (p1[2] - p0[2]) * t2
            pls.set_color(min(1.0, rgb[0] + 0.45), min(1.0, rgb[1] + 0.45), min(1.0, rgb[2] + 0.45), 1.0)
            pls.move_to(x0, y0, z0)
            pls.draw_to(x1, y1, z1)
        state["pulse_np"] = engine.render.attach_new_node(pls.create())

    engine.set_update(update)