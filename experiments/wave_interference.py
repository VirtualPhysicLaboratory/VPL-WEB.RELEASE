"""2D Ripple Tank Interference — Full Control Edition (v2.0.0)
Real-time multi-source 3D wave superposition surface (1 to 4 coherent emitters)
with 8 live DirectGUI sliders, color palettes, source markers, presets, and
live wave-kinematics telemetry.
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
    "num_sources": 2,
    "frequency": 2.0,
    "wavelength": 1.6,
    "separation": 3.2,
    "amplitude": 0.45,
    "phase_shift_deg": 0.0,
    "damping": 0.06,
    "resolution": 26,
    "show_sources": True,
    "color_mode": 0,  # 0=Ocean, 1=Thermal, 2=Neon
}

COLOR_MODE_NAMES = ("Ocean", "Thermal", "Neon")


def get_source_positions(num_sources: int, sep: float) -> list[tuple[float, float]]:
    if num_sources <= 1:
        return [(0.0, 0.0)]
    if num_sources == 2:
        return [(-sep * 0.5, 0.0), (sep * 0.5, 0.0)]
    if num_sources == 3:
        r = sep * 0.58
        return [
            (r * math.cos(math.radians(90 + 120 * i)), r * math.sin(math.radians(90 + 120 * i)))
            for i in range(3)
        ]
    h = sep * 0.5
    return [(-h, -h), (h, -h), (h, h), (-h, h)]


def wave_color(norm: float, mode: int) -> tuple[float, float, float, float]:
    """Maps normalized wave height [-1, 1] to RGBA for the active palette."""
    u = 0.5 + 0.5 * norm
    if mode == 1:  # Thermal
        return (
            0.12 + 0.88 * u,
            0.08 + 0.72 * (1.0 - abs(u - 0.5) * 1.6),
            0.35 + 0.55 * (1.0 - u),
            1.0,
        )
    if mode == 2:  # Neon
        return (
            0.08 + 0.88 * max(0.0, norm),
            0.18 + 0.82 * u,
            0.45 + 0.55 * max(0.0, -norm),
            1.0,
        )
    # Ocean (default)
    return (
        max(0.05, 0.10 + 0.55 * max(0.0, norm)),
        max(0.12, 0.34 + 0.56 * u),
        max(0.28, 0.54 + 0.46 * u),
        1.0,
    )


def build_wave_mesh(
    n_grid: int,
    half_size: float,
    sources: list[tuple[float, float]],
    k: float,
    omega: float,
    amp: float,
    phase_rad: float,
    damping: float,
    t: float,
    color_mode: int,
) -> GeomNode:
    vformat = GeomVertexFormat.get_v3c4()
    vdata = GeomVertexData("ripple_tank", vformat, Geom.UHDynamic)
    v = GeomVertexWriter(vdata, "vertex")
    c = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    n_src = len(sources)
    inv_n = 1.0 / max(n_src, 1)
    step = (half_size * 2.0) / n_grid

    for iy in range(n_grid + 1):
        y = -half_size + iy * step
        for ix in range(n_grid + 1):
            x = -half_size + ix * step
            total = 0.0
            for idx, (sx, sy) in enumerate(sources):
                r = math.hypot(x - sx, y - sy) + 0.14
                phi = phase_rad * idx
                total += math.sin(k * r - omega * t + phi) / (1.0 + damping * r)
            norm = max(-1.0, min(1.0, total * inv_n))
            z = 1.5 + amp * norm
            v.add_data3f(x, y, z)
            c.add_data4f(*wave_color(norm, color_mode))

    stride = n_grid + 1
    for iy in range(n_grid):
        for ix in range(n_grid):
            i0 = iy * stride + ix
            tris.add_vertices(i0, i0 + 1, i0 + stride)
            tris.add_vertices(i0 + 1, i0 + stride + 1, i0 + stride)

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode("ripple_tank_node")
    node.add_geom(geom)
    return node


def setup(engine, params: dict) -> None:
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    state = {
        "num_sources": int(cfg["num_sources"]),
        "freq": float(cfg["frequency"]),
        "wl": float(cfg["wavelength"]),
        "sep": float(cfg["separation"]),
        "amp": float(cfg["amplitude"]),
        "phase_deg": float(cfg["phase_shift_deg"]),
        "damping": float(cfg["damping"]),
        "res": int(cfg["resolution"]),
        "show_sources": bool(cfg["show_sources"]),
        "color_mode": int(cfg["color_mode"]) % len(COLOR_MODE_NAMES),
        "paused": False,
        "t": 0.0,
        "wave_np": None,
        "src_np": None,
        "sliders": {},
        "val_lbls": {},
        "stats_lbl": None,
        "mode_btn": None,
        "updating_ui": False,
    }

    engine.cam_pos = [-0.5, -13.8, 7.8]
    engine.yaw = 0.0
    engine.pitch = -30.0
    engine.add_grid(half_size=8, step=1, color=(0.14, 0.20, 0.28, 1.0))

    def sync_labels():
        vl = state["val_lbls"]
        if not vl:
            return
        vl["num_sources"]["text"] = f"{state['num_sources']}"
        vl["freq"]["text"] = f"{state['freq']:.2f} Hz"
        vl["wl"]["text"] = f"{state['wl']:.2f} u"
        vl["sep"]["text"] = f"{state['sep']:.2f} u"
        vl["amp"]["text"] = f"{state['amp']:.2f}"
        vl["phase_deg"]["text"] = f"{state['phase_deg']:.0f} deg"
        vl["damping"]["text"] = f"{state['damping']:.2f}"
        vl["res"]["text"] = f"{state['res']}x{state['res']}"
        if state["mode_btn"] is not None:
            state["mode_btn"]["text"] = f"{COLOR_MODE_NAMES[state['color_mode']]} [M]"

    def apply_preset(n_src, freq, wl, sep, amp, phase_deg, damping):
        state["updating_ui"] = True
        state["num_sources"] = n_src
        state["freq"] = freq
        state["wl"] = wl
        state["sep"] = sep
        state["amp"] = amp
        state["phase_deg"] = phase_deg
        state["damping"] = damping
        for k, v in [
            ("num_sources", n_src),
            ("freq", freq),
            ("wl", wl),
            ("sep", sep),
            ("amp", amp),
            ("phase_deg", phase_deg),
            ("damping", damping),
        ]:
            state["sliders"][k]["value"] = v
        state["updating_ui"] = False
        sync_labels()

    # --- Side Control Panel (Full Control Edition) ---
    panel = DirectFrame(
        frameColor=(0.05, 0.08, 0.14, 0.90),
        frameSize=(-0.36, 0.36, -0.94, 0.94),
        pos=(0.94, 0, 0),
    )

    DirectLabel(
        parent=panel,
        text="RIPPLE TANK 3D",
        text_fg=(0.88, 0.93, 1.0, 1.0),
        text_scale=0.042,
        text_align=TextNode.ALeft,
        frameColor=(0, 0, 0, 0),
        pos=(-0.32, 0, 0.87),
    )
    DirectLabel(
        parent=panel,
        text="1–4 Coherent Sources • Live Mesh",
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

    add_slider("num_sources", "Source Count", 1, 4, 0.71, is_int=True)
    add_slider("freq", "Frequency", 0.5, 4.5, 0.57)
    add_slider("wl", "Wavelength", 0.7, 3.2, 0.43)
    add_slider("sep", "Source Separation", 0.6, 6.2, 0.29)
    add_slider("amp", "Amplitude", 0.1, 0.95, 0.15)
    add_slider("phase_deg", "Phase Shift", 0.0, 360.0, 0.01)
    add_slider("damping", "Spatial Damping", 0.0, 0.25, -0.13)
    add_slider("res", "Mesh Resolution", 16, 40, -0.27, is_int=True)

    def toggle_pause():
        state["paused"] = not state["paused"]

    def toggle_sources():
        state["show_sources"] = not state["show_sources"]

    def cycle_mode():
        state["color_mode"] = (state["color_mode"] + 1) % len(COLOR_MODE_NAMES)
        sync_labels()

    btn_kw = dict(
        parent=panel,
        text_scale=0.030,
        frameSize=(-0.14, 0.14, -0.028, 0.028),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
    )
    DirectButton(text="Sources [S]", pos=(-0.16, 0, -0.40), command=toggle_sources, **btn_kw)
    state["mode_btn"] = DirectButton(text="Ocean [M]", pos=(0.16, 0, -0.40), command=cycle_mode, **btn_kw)
    DirectButton(
        text="Pause [Space]",
        pos=(0.0, 0, -0.47),
        command=toggle_pause,
        parent=panel,
        text_scale=0.030,
        frameSize=(-0.30, 0.30, -0.027, 0.027),
        frameColor=(0.12, 0.18, 0.30, 1.0),
        text_fg=(0.90, 0.94, 1.0, 1.0),
    )

    p_kw = dict(
        parent=panel,
        text_scale=0.029,
        frameSize=(-0.14, 0.14, -0.026, 0.026),
        frameColor=(0.10, 0.24, 0.38, 1.0),
        text_fg=(0.90, 0.96, 1.0, 1.0),
    )
    DirectButton(
        text="In-Phase [R]", pos=(-0.16, 0, -0.56),
        command=lambda: apply_preset(2, 2.0, 1.6, 3.2, 0.45, 0.0, 0.06),
        **p_kw,
    )
    DirectButton(
        text="Anti-Phase", pos=(0.16, 0, -0.56),
        command=lambda: apply_preset(2, 2.0, 1.6, 3.2, 0.48, 180.0, 0.05),
        **p_kw,
    )
    DirectButton(
        text="Quad Array", pos=(-0.16, 0, -0.63),
        command=lambda: apply_preset(4, 2.4, 1.35, 3.6, 0.55, 0.0, 0.04),
        **p_kw,
    )
    DirectButton(
        text="Standing", pos=(0.16, 0, -0.63),
        command=lambda: apply_preset(2, 1.8, 1.2, 4.8, 0.52, 0.0, 0.0),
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
        text="Keys: Space Pause  S Src  M Palette  ↑/↓ Freq  R Reset",
        text_fg=(0.56, 0.65, 0.78, 1.0),
        text_scale=0.022,
        text_align=TextNode.ACenter,
        frameColor=(0, 0, 0, 0),
        pos=(0.0, 0, -0.89),
    )

    def nudge_freq(delta):
        val = max(0.5, min(4.5, state["freq"] + delta))
        state["updating_ui"] = True
        state["freq"] = val
        state["sliders"]["freq"]["value"] = val
        state["updating_ui"] = False
        sync_labels()

    engine.accept("space", toggle_pause)
    engine.accept("s", toggle_sources)
    engine.accept("m", cycle_mode)
    engine.accept("r", lambda: apply_preset(2, 2.0, 1.6, 3.2, 0.45, 0.0, 0.06))
    engine.accept("arrow_up", nudge_freq, [0.2])
    engine.accept("arrow_down", nudge_freq, [-0.2])

    sync_labels()

    def update(dt: float) -> None:
        if not state["paused"]:
            state["t"] += min(dt, 0.04)

        sources = get_source_positions(state["num_sources"], state["sep"])
        k = (2.0 * math.pi) / max(state["wl"], 0.2)
        omega = 2.0 * math.pi * state["freq"]
        phase_rad = math.radians(state["phase_deg"])

        if state["wave_np"] is not None:
            state["wave_np"].remove_node()
        np = engine.render.attach_new_node(
            build_wave_mesh(
                state["res"], 6.0, sources, k, omega,
                state["amp"], phase_rad, state["damping"],
                state["t"], state["color_mode"],
            )
        )
        np.set_two_sided(True)
        state["wave_np"] = np

        # Source emitter vertical pins
        if state["src_np"] is not None:
            state["src_np"].remove_node()
            state["src_np"] = None
        if state["show_sources"]:
            ls = LineSegs("wave_sources")
            ls.set_thickness(4.0)
            ls.set_color(1.0, 0.85, 0.25, 1.0)
            for sx, sy in sources:
                ls.move_to(sx, sy, 0.2)
                ls.draw_to(sx, sy, 2.45)
            state["src_np"] = engine.render.attach_new_node(ls.create())

        speed = state["freq"] * state["wl"]
        state["stats_lbl"]["text"] = (
            f"Wave Speed: {speed:4.2f} u/s   Sources: {state['num_sources']}\n"
            f"k = {k:4.2f}   d/lambda = {state['sep'] / state['wl']:4.2f}"
        )

    engine.set_update(update)