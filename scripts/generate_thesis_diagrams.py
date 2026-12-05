"""Generate publication-quality UML, architecture, and mockup diagrams for the COMSATS FYP report.

Outputs 13 crisp (180 DPI) JPEG diagrams into ``fyp30%/tex/figures/`` covering
Chapters 2 (SRS) and 3 (SDD) of the Tactical-AI DDA (30%) thesis documentation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "fyp30%" / "tex" / "figures"

# Consistent high-contrast palette suitable for print and digital PDF
NAVY = "#1B365D"
SLATE = "#334155"
BLUE = "#2563EB"
LIGHT_BLUE = "#EFF6FF"
TEAL = "#0F766E"
LIGHT_TEAL = "#F0FDFA"
AMBER = "#B45309"
LIGHT_AMBER = "#FFFBEB"
PURPLE = "#6D28D9"
LIGHT_PURPLE = "#F5F3FF"
GRAY_BG = "#F8FAFC"
BORDER = "#64748B"
DARK = "#0F172A"
GREEN = "#15803D"
RED = "#B91C1C"


def _new_canvas(
    width: float = 12.0,
    height: float = 7.2,
    xlim: tuple[float, float] = (0.0, 100.0),
    ylim: tuple[float, float] = (0.0, 100.0),
    bg: str = "white",
) -> tuple[plt.Figure, plt.Axes]:
    """Create a clean axis-free Matplotlib figure with normalized 0-100 coordinates."""
    fig, ax = plt.subplots(figsize=(width, height), dpi=180)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def _save(fig: plt.Figure, name: str) -> Path:
    """Save figure tightly as fast-embedding JPEG for Overleaf pdfLaTeX and close."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = (FIG_DIR / name).with_suffix(".jpg")
    fig.savefig(
        out,
        dpi=180,
        format="jpeg",
        pil_kwargs={"quality": 92, "optimize": True},
        bbox_inches="tight",
        pad_inches=0.12,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    return out


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "",
    body: str = "",
    fc: str = LIGHT_BLUE,
    ec: str = NAVY,
    lw: float = 1.4,
    rounded: bool = True,
    title_size: float = 9.5,
    body_size: float = 7.8,
    header_h: float | None = None,
    header_fc: str | None = None,
    title_color: str = DARK,
) -> FancyBboxPatch:
    """Draw a clean rounded/square diagram box with optional header band."""
    boxstyle = "round,pad=0.3,rounding_size=1.2" if rounded else "square,pad=0.0"
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=boxstyle, facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(patch)

    if header_h is not None and header_fc is not None:
        hdr = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.0,rounding_size=0.4" if rounded else "square,pad=0.0",
            facecolor=header_fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0,
            y + h - header_h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="white" if header_fc in (NAVY, TEAL, PURPLE, SLATE, BLUE) else title_color,
        )
        if body:
            ax.text(
                x + w / 2.0,
                y + (h - header_h) / 2.0,
                body,
                ha="center",
                va="center",
                fontsize=body_size,
                color=DARK,
                linespacing=1.35,
            )
    else:
        if title and body:
            ax.text(
                x + w / 2.0,
                y + h * 0.68,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
            )
            ax.text(
                x + w / 2.0,
                y + h * 0.30,
                body,
                ha="center",
                va="center",
                fontsize=body_size,
                color=SLATE,
                linespacing=1.3,
            )
        elif title:
            ax.text(
                x + w / 2.0,
                y + h / 2.0,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                linespacing=1.25,
            )
    return patch


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    dashed: bool = False,
    color: str = SLATE,
    lw: float = 1.2,
    style: str = "-|>",
    label_pos: float = 0.5,
    label_offset: tuple[float, float] = (0.0, 1.8),
    fontsize: float = 7.5,
    rad: float = 0.0,
) -> None:
    """Draw a straight or curved arrow with an optional centered text label."""
    ls = "--" if dashed else "-"
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=11,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if label:
        mx = p1[0] + (p2[0] - p1[0]) * label_pos + label_offset[0]
        my = p1[1] + (p2[1] - p1[1]) * label_pos + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=color,
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )


def _actor(ax: plt.Axes, cx: float, cy: float, label: str, color: str = NAVY) -> None:
    """Draw a standard UML stick-figure actor centered at (cx, cy)."""
    head = Circle((cx, cy + 3.8), 1.4, facecolor="white", edgecolor=color, linewidth=1.5)
    ax.add_patch(head)
    ax.plot([cx, cx], [cy + 2.4, cy - 1.2], color=color, lw=1.5)
    ax.plot([cx - 2.0, cx + 2.0], [cy + 1.4, cy + 1.4], color=color, lw=1.5)
    ax.plot([cx, cx - 1.6], [cy - 1.2, cy - 4.0], color=color, lw=1.5)
    ax.plot([cx, cx + 1.6], [cy - 1.2, cy - 4.0], color=color, lw=1.5)
    ax.text(cx, cy - 5.6, label, ha="center", va="top", fontsize=8.2, fontweight="bold", color=DARK)


def generate_usecase_diagram() -> Path:
    """1. UML Use Case Diagram (Chapter 2)."""
    fig, ax = _new_canvas(12.2, 7.6)
    ax.text(
        50,
        96.5,
        "Tactical-AI — System Use Case Diagram",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
    )

    # System boundary
    boundary = FancyBboxPatch(
        (21, 5), 58, 87, boxstyle="square,pad=0", facecolor="#F8FAFC", edgecolor=NAVY, lw=1.8
    )
    ax.add_patch(boundary)
    ax.text(
        50,
        89.5,
        "<<system>>  Tactical-AI Platform",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=NAVY,
    )

    # Actors (left: primary, right: secondary)
    _actor(ax, 9, 68, "Tactical Analyst\n/ Head Coach")
    _actor(ax, 9, 36, "Assistant Coach\n/ Match Scout")
    _actor(ax, 9, 13, "ML Engineer\n/ Admin")
    _actor(ax, 91, 63, "Open Tracking\n& Event Feeds\n(Metrica/SkillCorner)", color=TEAL)
    _actor(ax, 91, 27, "Broadcast\nVideo Stream\n(MP4 / Scoreboard)", color=TEAL)

    # Use cases
    ucs = {
        "auth": (35, 81, 20, 6.2, "Authenticate (JWT Login)", LIGHT_AMBER),
        "load": (36, 70, 22, 6.5, "Inspect Match & 10 Hz\nVoronoi Pitch Timeline", LIGHT_BLUE),
        "ghost": (38, 57, 24, 7.0, "Simulate Counterfactual\nPlayer Ghosting (ΔxT)", LIGHT_BLUE),
        "opt": (38, 44, 24, 7.0, "Generate Top-3\nTactical Recommendations", LIGHT_BLUE),
        "mtv": (38, 31, 24, 7.0, "Audit Post-Match MTV\nTactical Errors", LIGHT_BLUE),
        "sync": (63, 44, 22, 6.5, "Synchronize Broadcast\nVideo via OCR Clock", LIGHT_TEAL),
        "export": (63, 21, 22, 6.2, "Export Match Audit\n& ΔxT Report", LIGHT_TEAL),
        "train": (
            36,
            12,
            23,
            6.8,
            "Ingest DataOps & Train /\nValidate ST-GNN Engine",
            LIGHT_PURPLE,
        ),
    }
    for cx, cy, w, h, lbl, fc in ucs.values():
        ell = Ellipse((cx, cy), w, h, facecolor=fc, edgecolor=NAVY, lw=1.3)
        ax.add_patch(ell)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=DARK)

    # Primary associations
    for key in ("auth", "load", "ghost", "opt", "mtv"):
        cx, cy, w, _, _, _ = ucs[key]
        _arrow(ax, (12, 68), (cx - w / 2, cy), style="-", color=SLATE, lw=1.1)
    for key in ("auth", "load", "mtv", "export"):
        cx, cy, w, _, _, _ = ucs[key]
        _arrow(ax, (12, 36), (cx - w / 2, cy), style="-", color=SLATE, lw=1.1)
    for key in ("auth", "train"):
        cx, cy, w, _, _, _ = ucs[key]
        _arrow(ax, (12, 13), (cx - w / 2, cy), style="-", color=SLATE, lw=1.1)

    # Secondary associations
    _arrow(ax, (88, 63), (36 + 11.5, 12), style="-", color=TEAL, lw=1.1)
    _arrow(ax, (88, 63), (36 + 11, 70), style="-", color=TEAL, lw=1.1)
    _arrow(ax, (88, 27), (63 + 11, 44), style="-", color=TEAL, lw=1.1)

    # <<include>> / <<extend>>
    _arrow(
        ax,
        (38, 60.5),
        (36, 66.8),
        label="<<include>>",
        dashed=True,
        color=BLUE,
        fontsize=7.0,
        label_offset=(6, 0),
    )
    _arrow(
        ax,
        (50, 57),
        (50, 44 + 3.5),
        label="<<extend>>",
        dashed=True,
        color=PURPLE,
        fontsize=7.0,
        label_offset=(6.5, 1),
    )
    _arrow(
        ax,
        (63, 47.2),
        (36 + 9.5, 67.5),
        label="<<extend>>",
        dashed=True,
        color=PURPLE,
        fontsize=7.0,
        label_offset=(4.5, 2.5),
    )
    _arrow(
        ax,
        (50, 31 - 3.5),
        (63 - 9, 21 + 2),
        label="<<include>>",
        dashed=True,
        color=BLUE,
        fontsize=7.0,
        label_offset=(0, 2.5),
    )

    return _save(fig, "fig_usecase.png")


def _draw_mini_pitch(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    """Helper to draw a clean schematic football pitch inside a UI mockup."""
    pitch = FancyBboxPatch(
        (x, y), w, h, boxstyle="square,pad=0", facecolor="#14532D", edgecolor="white", lw=1.2
    )
    ax.add_patch(pitch)
    ax.plot([x + w / 2, x + w / 2], [y, y + h], color="white", lw=0.9, alpha=0.8)
    ax.add_patch(
        Circle((x + w / 2, y + h / 2), h * 0.14, fill=False, edgecolor="white", lw=0.9, alpha=0.8)
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h * 0.22),
            w * 0.14,
            h * 0.56,
            boxstyle="square,pad=0",
            fill=False,
            edgecolor="white",
            lw=0.9,
            alpha=0.8,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x + w * 0.86, y + h * 0.22),
            w * 0.14,
            h * 0.56,
            boxstyle="square,pad=0",
            fill=False,
            edgecolor="white",
            lw=0.9,
            alpha=0.8,
        )
    )
    # Voronoi hint polygon
    vor = Polygon(
        [
            (x + w * 0.52, y + h * 0.2),
            (x + w * 0.78, y + h * 0.18),
            (x + w * 0.82, y + h * 0.62),
            (x + w * 0.58, y + h * 0.65),
        ],
        closed=True,
        facecolor="#38BDF8",
        alpha=0.22,
        edgecolor="#7DD3FC",
        lw=0.8,
    )
    ax.add_patch(vor)
    # Sample players
    att = [(0.35, 0.5), (0.55, 0.72), (0.64, 0.42), (0.72, 0.25), (0.76, 0.58)]
    dfn = [(0.52, 0.52), (0.68, 0.60), (0.78, 0.44), (0.83, 0.30), (0.93, 0.50)]
    for px, py in att:
        ax.add_patch(
            Circle((x + px * w, y + py * h), 0.75, facecolor="#3B82F6", edgecolor="white", lw=0.8)
        )
    for px, py in dfn:
        ax.add_patch(
            Circle((x + px * w, y + py * h), 0.75, facecolor="#EF4444", edgecolor="white", lw=0.8)
        )
    # Ghosted drag player
    ax.add_patch(
        Circle(
            (x + 0.66 * w, y + 0.76 * h),
            0.75,
            facecolor="none",
            edgecolor="#FACC15",
            lw=1.2,
            ls="--",
        )
    )
    _arrow(ax, (x + 0.78 * w, y + 0.44 * h), (x + 0.66 * w, y + 0.74 * h), color="#FACC15", lw=1.1)
    # Ball
    ax.add_patch(
        Circle((x + 0.64 * w, y + 0.42 * h), 0.45, facecolor="white", edgecolor="black", lw=0.7)
    )


def generate_mockups_m1_m2() -> Path:
    """2. UI Wireframes M1 (Login & Match Library) & M2 (Interactive 2D Pitch + Ghosting)."""
    fig, ax = _new_canvas(12.4, 6.8)
    ax.text(
        50,
        96.5,
        "UI Mockups — M1 (Login & Match Library) and M2 (Interactive Ghosting Pitch)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )

    # M1 Frame
    _box(
        ax,
        2,
        10,
        44,
        80,
        title="M1: Authentication & Match Selector",
        fc="#F8FAFC",
        ec=NAVY,
        lw=1.6,
        rounded=False,
        header_h=6.5,
        header_fc=NAVY,
        title_size=9,
    )
    _box(
        ax,
        5,
        62,
        38,
        19,
        title="JWT Role-Based Sign-In",
        body="[E1] Email / Username Input\n[Password Input]   Role: Analyst / Coach\n[Sign In Button -> POST /auth/login]",
        fc="white",
        ec=BORDER,
        title_size=8.5,
        body_size=7.5,
    )
    _box(
        ax,
        5,
        14,
        38,
        44,
        title="Standardized Match Library (GET /api/v1/matches)",
        body="[E2] Filter: All | Metrica (3) | SkillCorner (20)\n\n• Sample_Game_1 (Metrica, 10 Hz, 105x68m)  [Open]\n• Match 2017461 (SkillCorner, 10 Hz)      [Open]\n• Match 2015213 (SkillCorner, 10 Hz)      [Open]\n\n[E3] Upload / Attach Broadcast MP4",
        fc="white",
        ec=BORDER,
        title_size=8.3,
        body_size=7.3,
    )

    # M2 Frame
    _box(
        ax,
        49,
        10,
        49,
        80,
        title="M2: 60 FPS Pitch Canvas & Counterfactual Ghosting",
        fc="#0F172A",
        ec=NAVY,
        lw=1.6,
        rounded=False,
        header_h=6.5,
        header_fc=TEAL,
        title_size=9,
    )
    _draw_mini_pitch(ax, 51, 35, 31, 45)
    ax.text(
        66.5,
        32.5,
        "[E4] Drag Player (x,y) -> POST /counterfactual/simulate",
        ha="center",
        fontsize=7.2,
        color="#FACC15",
        fontweight="bold",
    )
    # Tactical HUD right panel
    _box(
        ax,
        83.5,
        35,
        13,
        45,
        title="Live HUD",
        body="xT Base: 0.184\nGhost: 0.119\n\n[E5] ΔxT:\n-0.065\n\nVoronoi Δ:\n+142 m²\n\n18.4 ms",
        fc="#1E293B",
        ec="#475569",
        title_size=8,
        body_size=6.8,
        title_color="white",
    )
    # Fix text color inside dark HUD
    for txt in ax.texts[-1:]:
        txt.set_color("#E2E8F0")
    # Bottom playback controls
    _box(
        ax,
        51,
        13,
        45.5,
        16,
        title="[E6] 10 Hz Timeline Scrubber & Controls",
        body="Frame: 18,420 / 58,002  |  Clock: 30:42.0 (P1)\n[Play/Pause]   [Reset Ghost]   [Toggle Voronoi]",
        fc="#1E293B",
        ec="#475569",
        title_size=8,
        body_size=6.9,
        title_color="white",
    )
    for txt in ax.texts[-1:]:
        txt.set_color("#CBD5E1")

    return _save(fig, "fig_mockups_m1_m2.png")


def generate_mockups_m3_m4() -> Path:
    """3. UI Wireframes M3 (Top-3 Recommender & MTV Audit) & M4 (Broadcast Sync)."""
    fig, ax = _new_canvas(12.4, 6.8)
    ax.text(
        50,
        96.5,
        "UI Mockups — M3 (Recommender & MTV Audit) and M4 (Broadcast Sync)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )

    # M3 Frame
    _box(
        ax,
        2,
        10,
        46,
        80,
        title="M3: Automated Recommender & MTV Error Audit",
        fc="#F8FAFC",
        ec=NAVY,
        lw=1.6,
        rounded=False,
        header_h=6.5,
        header_fc=PURPLE,
        title_size=9,
    )
    _box(
        ax,
        4.5,
        50,
        41,
        31,
        title="[E7] Top-3 Tactical Recommender (POST /tactics/optimize)",
        body="#1 Shift RCB +3.5m toward half-space   ΔxT = -0.082\n#2 Trigger RW press on FB (zone 14)      ΔxT = -0.059\n#3 Sub CM #8 -> Pressing Mid #14       ΔxT = -0.041\n[Apply Intervention Preview on Pitch]",
        fc=LIGHT_PURPLE,
        ec=PURPLE,
        title_size=8.2,
        body_size=7.3,
    )
    _box(
        ax,
        4.5,
        13,
        41,
        33,
        title="[E8] Clickable Post-Match MTV Error Audit Log",
        body="Min 34:12 | Player #4 (LCB) | MTV = -0.114 | [Jump]\nMin 58:40 | Player #6 (CDM) | MTV = -0.089 | [Jump]\nMin 77:05 | Player #2 (RB)  | MTV = -0.071 | [Jump]\n[E9] [Download Match Audit CSV/JSON Report]",
        fc="white",
        ec=BORDER,
        title_size=8.2,
        body_size=7.3,
    )

    # M4 Frame
    _box(
        ax,
        51,
        10,
        47,
        80,
        title="M4: Dual-Pane Broadcast Video + 2D Pitch Sync",
        fc="#0F172A",
        ec=NAVY,
        lw=1.6,
        rounded=False,
        header_h=6.5,
        header_fc=NAVY,
        title_size=9,
    )
    _box(
        ax,
        53,
        46,
        21.5,
        34,
        title="[E10] Broadcast Video",
        body="MP4 Player Pane\n\n[Scoreboard ROI]\nOCR Clock: 64:18\nConfidence: 0.96\n(±0.2 s offset)",
        fc="#1E293B",
        ec="#38BDF8",
        title_size=8.2,
        body_size=7.3,
        title_color="white",
    )
    for txt in ax.texts[-1:]:
        txt.set_color("#BAE6FD")
    _draw_mini_pitch(ax, 76, 46, 20, 34)
    _box(
        ax,
        53,
        13,
        43,
        29,
        title="[E11] OCR Sync Control & [E12] Timeline Parity",
        body="POST /api/v1/video/sync-frame  ->  tracking_frame_idx = 38,580\nStatus: LOCKED (±0.2 s)   |   Fallback: 30 FPS Monotonic Extrapolation\n[Lock Dual-Pane Play]   [Manual ±0.5s Nudge]   [Inspect Frame in M2]",
        fc="#1E293B",
        ec="#475569",
        title_size=8.2,
        body_size=7.2,
        title_color="white",
    )
    for txt in ax.texts[-1:]:
        txt.set_color("#E2E8F0")

    return _save(fig, "fig_mockups_m3_m4.png")


def _draw_lifelines(
    ax: plt.Axes,
    names: list[str],
    xs: list[float],
    top_y: float = 87,
    bot_y: float = 8,
    color: str = NAVY,
) -> None:
    """Draw UML sequence lifelines."""
    for name, x in zip(names, xs, strict=True):
        _box(
            ax,
            x - 9,
            top_y,
            18,
            6.2,
            title=name,
            fc=LIGHT_BLUE,
            ec=color,
            title_size=8.0,
            rounded=False,
        )
        ax.plot([x, x], [top_y, bot_y], color=BORDER, ls="--", lw=1.1)


def _seq_msg(
    ax: plt.Axes, x1: float, x2: float, y: float, label: str, reply: bool = False, color: str = DARK
) -> None:
    """Draw a horizontal sequence diagram message."""
    _arrow(
        ax,
        (x1, y),
        (x2, y),
        label=label,
        dashed=reply,
        color=color,
        lw=1.15,
        label_offset=(0, 2.0),
        fontsize=7.6,
    )


def generate_ssd_ghosting() -> Path:
    """4. Analysis-Level System Sequence Diagram: UC-01 Counterfactual Ghosting."""
    fig, ax = _new_canvas(11.4, 6.4)
    ax.text(
        50,
        96.5,
        "Analysis SSD — UC-01: Counterfactual Player Ghosting Simulation",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )
    xs = [22.0, 68.0]
    _draw_lifelines(ax, [":Tactical Analyst", ":TacticalAI"], xs, top_y=85, bot_y=8)
    _box(ax, 66.8, 12, 2.4, 71, fc="#E2E8F0", ec=NAVY, lw=1.0, rounded=False)

    _seq_msg(ax, 22, 66.8, 77, "1: selectMatch(match_id, jwt_token)")
    _seq_msg(
        ax, 66.8, 22, 69, "1.1: matchMetadata + 10HzFrames(x, y, voronoi)", reply=True, color=TEAL
    )
    _seq_msg(ax, 22, 66.8, 59, "2: seekFrame(frame_idx)")
    _seq_msg(ax, 66.8, 22, 51, "2.1: baselinePitchState + baseline_xT", reply=True, color=TEAL)
    _seq_msg(ax, 22, 66.8, 41, "3: simulateGhosting(match_id, frame_idx, player_id, new_x, new_y)")
    _seq_msg(
        ax,
        66.8,
        22,
        31,
        "3.1: {baseline_xT, counterfactual_xT, delta_xT, voronoi_delta_m2, latency_ms}",
        reply=True,
        color=BLUE,
    )
    _seq_msg(ax, 22, 66.8, 21, "4: resetPerturbation()")
    _seq_msg(ax, 66.8, 22, 14, "4.1: restoredFactualFrame()", reply=True, color=TEAL)
    return _save(fig, "fig_ssd_ghosting.png")


def generate_ssd_optimize_sync() -> Path:
    """5. Analysis-Level SSD: UC-02 Tactical Optimization & UC-03 Broadcast Sync."""
    fig, ax = _new_canvas(11.6, 6.6)
    ax.text(
        50,
        96.5,
        "Analysis SSD — UC-02 (Top-3 Optimization) & UC-03 (Broadcast Sync)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )
    xs = [18.0, 52.0, 84.0]
    _draw_lifelines(
        ax, [":Tactical Analyst", ":TacticalAI", ":BroadcastVideo"], xs, top_y=85, bot_y=8
    )
    _box(ax, 50.8, 11, 2.4, 72, fc="#E2E8F0", ec=NAVY, lw=1.0, rounded=False)

    # Fragment 1: UC-03 Sync
    _box(ax, 8, 51, 84, 30, fc="none", ec=TEAL, lw=1.1, rounded=False)
    ax.text(
        10,
        78.8,
        "ref  UC-03: Broadcast Video Synchronization",
        fontsize=7.8,
        fontweight="bold",
        color=TEAL,
    )
    _seq_msg(ax, 18, 50.8, 72, "1: syncBroadcastFrame(match_id, video_frame_or_timestamp)")
    _seq_msg(ax, 53.2, 84, 65, "1.1: readScoreboardROI()")
    _seq_msg(ax, 84, 53.2, 59, "1.2: rawFrame / OCR Clock MM:SS", reply=True, color=TEAL)
    _seq_msg(
        ax,
        50.8,
        18,
        54,
        "1.3: {tracking_frame_idx, timestamp_s, sync_confidence}",
        reply=True,
        color=BLUE,
    )

    # Fragment 2: UC-02 Optimize & MTV
    _box(ax, 8, 13, 84, 34, fc="none", ec=PURPLE, lw=1.1, rounded=False)
    ax.text(
        10,
        44.8,
        "ref  UC-02: Top-3 Optimization & MTV Audit",
        fontsize=7.8,
        fontweight="bold",
        color=PURPLE,
    )
    _seq_msg(ax, 18, 50.8, 39, "2: optimizeTactics(match_id, frame_idx, team_side, constraints)")
    _seq_msg(
        ax,
        50.8,
        18,
        31,
        "2.1: top3Recommendations[{rank, action, delta_xT, coords}]",
        reply=True,
        color=BLUE,
    )
    _seq_msg(ax, 18, 50.8, 22, "3: fetchPlayerMTVAudit(match_id, min_mtv)")
    _seq_msg(
        ax,
        50.8,
        18,
        15,
        "3.1: mtvAuditLog[{frame_idx, player_id, mtv_score}]",
        reply=True,
        color=TEAL,
    )
    return _save(fig, "fig_ssd_optimize_sync.png")


def generate_system_arch() -> Path:
    """6. Conceptual 4-Tier System Architecture Diagram (Chapter 3)."""
    fig, ax = _new_canvas(12.4, 7.0)
    ax.text(
        50,
        96.5,
        "Tactical-AI — Four-Tier Conceptual System Architecture",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
    )

    # Tier 1
    _box(
        ax,
        3,
        14,
        21,
        74,
        title="1. DataOps Tier\n(ml/data_ops/)",
        fc="#F1F5F9",
        ec=SLATE,
        header_h=10,
        header_fc=SLATE,
        title_size=9,
    )
    _box(
        ax,
        5,
        62,
        17,
        13,
        title="Open Telemetry",
        body="Metrica 25 Hz · SkillCorner\nStatsBomb 360 Events",
        fc="white",
        ec=BORDER,
        title_size=8.2,
        body_size=7.0,
    )
    _box(
        ax,
        5,
        43,
        17,
        15,
        title="Kloppy Normalizer",
        body="105m x 68m Center (0,0)\n10 Hz Exact Grid · 180° Rot",
        fc="white",
        ec=BORDER,
        title_size=8.2,
        body_size=7.0,
    )
    _box(
        ax,
        5,
        21,
        17,
        17,
        title="Kinematics & Voronoi",
        body="Savitzky-Golay v/a\nBounded 7,140 m² Control",
        fc="white",
        ec=BORDER,
        title_size=8.2,
        body_size=7.0,
    )
    _arrow(ax, (13.5, 62), (13.5, 58), color=SLATE)
    _arrow(ax, (13.5, 43), (13.5, 38), color=SLATE)

    # Tier 2
    _box(
        ax,
        27,
        14,
        24,
        74,
        title="2. Deep Learning & Causal\n(ml/graphs, models, cf)",
        fc=LIGHT_BLUE,
        ec=NAVY,
        header_h=10,
        header_fc=NAVY,
        title_size=9,
    )
    _box(
        ax,
        29,
        62,
        20,
        13,
        title="Dynamic Pitch Graph",
        body="G_t=(V_t,E_t) | 22D Node\n11D Edge · Delaunay+Ball",
        fc="white",
        ec=NAVY,
        title_size=8.2,
        body_size=7.0,
    )
    _box(
        ax,
        29,
        43,
        20,
        15,
        title="PyG ST-GNN Core",
        body="GATv2Conv + GRU (T=10)\nContinuous xT ∈ [0,1]",
        fc="white",
        ec=NAVY,
        title_size=8.2,
        body_size=7.0,
    )
    _box(
        ax,
        29,
        21,
        20,
        17,
        title="Ghosting, MTV & Beam",
        body="do(p_k <- p'_k) -> ΔxT\nDoWhy/EconML + Top-3",
        fc="white",
        ec=NAVY,
        title_size=8.2,
        body_size=7.0,
    )
    _arrow(ax, (39, 62), (39, 58), color=NAVY)
    _arrow(ax, (39, 43), (39, 38), color=NAVY)

    # Tier 3
    _box(
        ax,
        54,
        14,
        21,
        74,
        title="3. Async Backend Tier\n(backend/app/, ml/sync/)",
        fc=LIGHT_TEAL,
        ec=TEAL,
        header_h=10,
        header_fc=TEAL,
        title_size=9,
    )
    _box(
        ax,
        56,
        56,
        17,
        19,
        title="FastAPI + Uvicorn",
        body="Pydantic v2 Validation\nJWT Role Auth\nRAM Lifespan (<200 ms)",
        fc="white",
        ec=TEAL,
        title_size=8.2,
        body_size=7.0,
    )
    _box(
        ax,
        56,
        25,
        17,
        21,
        title="Broadcast OCR Sync",
        body="OpenCV Scoreboard ROI\nTesseract MM:SS + Smooth\n30 FPS Fallback (±0.5 s)",
        fc="white",
        ec=TEAL,
        title_size=8.2,
        body_size=7.0,
    )

    # Tier 4
    _box(
        ax,
        78,
        14,
        19,
        74,
        title="4. Client UI Tier\n(frontend/)",
        fc=LIGHT_PURPLE,
        ec=PURPLE,
        header_h=10,
        header_fc=PURPLE,
        title_size=9,
    )
    _box(
        ax,
        80,
        56,
        15,
        19,
        title="Next.js 14 + Tailwind",
        body="App Router · Match Hub\nRecommender & Audit UI",
        fc="white",
        ec=PURPLE,
        title_size=8.0,
        body_size=7.0,
    )
    _box(
        ax,
        80,
        25,
        15,
        21,
        title="React-Konva Canvas",
        body="60 FPS 2D Pitch\nDrag-Drop Ghosting\nVoronoi + Video Sync",
        fc="white",
        ec=PURPLE,
        title_size=8.0,
        body_size=7.0,
    )

    # Cross-tier arrows
    _arrow(ax, (22, 29), (29, 68), label="Parquet v1", color=SLATE, label_offset=(0, 3))
    _arrow(ax, (49, 50), (56, 65), label=".pt Weights", color=NAVY, label_offset=(0, 3))
    _arrow(ax, (49, 29), (56, 61), label="ΔxT/MTV", color=NAVY, label_offset=(0, -3))
    _arrow(ax, (64.5, 46), (64.5, 56), label="Frame Idx", color=TEAL, label_offset=(6, 0))
    _arrow(ax, (73, 65), (80, 65), label="HTTPS / JWT\nJSON", color=DARK, label_offset=(0, 5))
    _arrow(ax, (73, 36), (80, 36), label="<200 ms", color=DARK, label_offset=(0, 3))

    return _save(fig, "fig_system_arch.png")


def generate_layered_arch() -> Path:
    """7. Internal Layered Architecture Style Diagram (Chapter 3)."""
    fig, ax = _new_canvas(11.6, 6.8)
    ax.text(
        50,
        96.5,
        "Internal Layered Client–Server & ML Pipeline Architecture",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )

    layers = [
        (
            72,
            18,
            "Layer 1: Presentation Layer (Client Browser)",
            LIGHT_PURPLE,
            PURPLE,
            [
                ("Next.js 14 App Router", "Auth, Match Hub, MTV Log"),
                ("React-Konva 60 FPS Canvas", "Drag-Drop Pitch & Voronoi"),
                ("Broadcast Video Pane", "Synced MP4 Playback"),
            ],
        ),
        (
            50,
            18,
            "Layer 2: Application & API Gateway Layer (FastAPI)",
            LIGHT_TEAL,
            TEAL,
            [
                ("Auth & Security Middleware", "JWT Verification & RBAC"),
                ("Pydantic v2 Routers", "/matches, /simulate, /optimize"),
                ("Lifespan Memory Cache", "Preloaded Frames & Weights"),
            ],
        ),
        (
            28,
            18,
            "Layer 3: Domain, ML Inference & Causal Layer (ml/)",
            LIGHT_BLUE,
            NAVY,
            [
                ("PitchGraphBuilder & Voronoi", "22D Node / 11D Edge G_t"),
                ("ST-GNN Core (PyG)", "SpatialGNN + GRU xT Engine"),
                ("Counterfactual & Sync", "Ghosting ΔxT, Beam, OCR"),
            ],
        ),
        (
            6,
            18,
            "Layer 4: Data & Persistence Layer (data/ & configs/)",
            "#F1F5F9",
            SLATE,
            [
                ("Parquet v1 Match Store", "105x68m @ 10 Hz + SHA-256"),
                ("Model Registry (.pt / .pt2)", "Trained Checkpoints & HGB"),
                ("Deterministic Splits & Logs", "split_v1.json & Audit CSV"),
            ],
        ),
    ]
    for y, h, title, fc, ec, boxes in layers:
        _box(
            ax,
            6,
            y,
            88,
            h,
            title=title,
            fc=fc,
            ec=ec,
            header_h=5.2,
            header_fc=ec,
            title_size=8.8,
            rounded=True,
        )
        bw = 26
        for idx, (bt, bb) in enumerate(boxes):
            bx = 9 + idx * 28.5
            _box(
                ax,
                bx,
                y + 2.0,
                bw,
                h - 8.5,
                title=bt,
                body=bb,
                fc="white",
                ec=ec,
                lw=1.0,
                title_size=8.0,
                body_size=7.0,
            )

    for y_top, y_bot, lbl in [
        (72, 68, "HTTPS / JSON"),
        (50, 46, "In-Process Python Calls"),
        (28, 24, "PyArrow / torch.load"),
    ]:
        _arrow(
            ax,
            (50, y_top),
            (50, y_bot),
            label=lbl,
            color=DARK,
            lw=1.3,
            label_offset=(12, 0),
            fontsize=7.5,
        )
    return _save(fig, "fig_layered_arch.png")


def generate_package_diagram() -> Path:
    """8. UML Package Diagram (Chapter 3)."""
    fig, ax = _new_canvas(12.0, 7.0)
    ax.text(
        50,
        96.5,
        "Tactical-AI — UML Package Dependency Diagram",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
    )

    def _pkg(
        x: float, y: float, w: float, h: float, name: str, body: str, fc: str, ec: str
    ) -> tuple[float, float, float, float]:
        # UML package folder tab
        tab = FancyBboxPatch(
            (x, y + h), w * 0.48, 3.2, boxstyle="square,pad=0", facecolor=fc, edgecolor=ec, lw=1.3
        )
        ax.add_patch(tab)
        ax.text(
            x + w * 0.24,
            y + h + 1.6,
            name,
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color=ec,
        )
        _box(
            ax, x, y, w, h, title="", body=body, fc=fc, ec=ec, lw=1.3, rounded=False, body_size=7.0
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            body,
            ha="center",
            va="center",
            fontsize=7.0,
            color=DARK,
            linespacing=1.3,
        )
        return (x, y, w, h)

    _pkg(
        7,
        73,
        24,
        14,
        "frontend",
        "Next.js 14 · TailwindCSS\nReact-Konva Pitch\nVideo Sync + Audit UI",
        LIGHT_PURPLE,
        PURPLE,
    )
    _pkg(
        39,
        73,
        24,
        14,
        "backend.app",
        "main.py · schemas.py\nauth.py · routers/\nLifespan Cache",
        LIGHT_TEAL,
        TEAL,
    )
    _pkg(
        71,
        73,
        22,
        14,
        "ml.sync",
        "ocr_adapter.py\nScoreboard ROI\nClock Smoother",
        LIGHT_TEAL,
        TEAL,
    )

    _pkg(
        7,
        42,
        26,
        16,
        "ml.counterfactual",
        "ghosting.py (ΔxT)\nmtv_audit.py (DoWhy)\nrecommender.py",
        LIGHT_BLUE,
        NAVY,
    )
    _pkg(
        39,
        42,
        24,
        16,
        "ml.models",
        "stgnn.py · train.py\ndataset_cache.py\nbaseline_xt.py",
        LIGHT_BLUE,
        NAVY,
    )
    _pkg(
        69,
        42,
        24,
        16,
        "ml.evaluation",
        "splits.py (match-level)\nmetrics.py (ECE/BSS)\nSanity Checks",
        LIGHT_AMBER,
        AMBER,
    )

    _pkg(
        7,
        11,
        26,
        17,
        "ml.graphs",
        "builder.py (G_t)\ntargets.py (y_shot_10s)\nMarkovTransitionXT",
        LIGHT_BLUE,
        NAVY,
    )
    _pkg(
        39,
        11,
        26,
        17,
        "ml.data_ops",
        "ingest.py · transforms.py\nkinematics.py · voronoi.py\nexport.py (Parquet v1)",
        "#F1F5F9",
        SLATE,
    )
    _pkg(
        71,
        11,
        22,
        17,
        "ml.common",
        "device.py · runtime.py\nintegrity.py (SHA-256)",
        "#F1F5F9",
        SLATE,
    )

    deps = [
        ((31, 80), (39, 80), "<<HTTP/JSON>>"),
        ((63, 80), (71, 80), "<<import>>"),
        ((46, 73), (24, 58 + 3.2), "<<import>>"),
        ((51, 73), (51, 58 + 3.2), "<<import>>"),
        ((33, 50), (39, 50), "<<import>>"),
        ((20, 42), (20, 28 + 3.2), "<<import>>"),
        ((51, 42), (28, 28 + 3.2), "<<import>>"),
        ((63, 50), (69, 50), "<<import>>"),
        ((33, 19), (39, 19), "<<import>>"),
        ((65, 19), (71, 19), "<<import>>"),
        ((55, 42), (79, 28 + 3.2), "<<import>>"),
    ]
    for p1, p2, lbl in deps:
        _arrow(
            ax,
            p1,
            p2,
            label=lbl,
            dashed=True,
            color=SLATE,
            lw=1.05,
            fontsize=6.6,
            label_offset=(0, 1.5),
        )
    return _save(fig, "fig_package_diagram.png")


def generate_class_diagram() -> Path:
    """9. UML Class Diagram for Core ML & Simulation Domain (Chapter 3)."""
    fig, ax = _new_canvas(12.6, 7.6)
    ax.text(
        50,
        96.5,
        "Tactical-AI — Core ML & Counterfactual UML Class Diagram",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
    )

    def _uml_class(
        x: float,
        y: float,
        w: float,
        h: float,
        name: str,
        attrs: list[str],
        methods: list[str],
        fc: str = LIGHT_BLUE,
        ec: str = NAVY,
    ) -> None:
        hdr_h = 4.6
        mid_h = (h - hdr_h) * 0.46
        bot_h = h - hdr_h - mid_h
        # Outer
        _box(ax, x, y, w, h, fc="white", ec=ec, lw=1.2, rounded=False)
        # Header
        _box(
            ax,
            x,
            y + h - hdr_h,
            w,
            hdr_h,
            title=name,
            fc=fc,
            ec=ec,
            lw=1.2,
            rounded=False,
            title_size=8.0,
        )
        # Divider
        ax.plot([x, x + w], [y + bot_h, y + bot_h], color=ec, lw=1.0)
        ax.text(
            x + 0.8,
            y + bot_h + mid_h / 2,
            "\n".join(attrs),
            ha="left",
            va="center",
            fontsize=6.5,
            color=DARK,
            family="monospace",
        )
        ax.text(
            x + 0.8,
            y + bot_h / 2,
            "\n".join(methods),
            ha="left",
            va="center",
            fontsize=6.5,
            color=SLATE,
            family="monospace",
        )

    _uml_class(
        3,
        61,
        29,
        28,
        "MatchFrameStore",
        ["+ match_id: str", "+ period: int16[]", "+ xy: float32[F,P,2]", "+ voronoi: float32[F,P]"],
        ["+ from_parquet(dir, id)", "+ slice_frame(idx): dict", "+ valid_windows(T, gap)"],
        fc="#E2E8F0",
        ec=SLATE,
    )
    _uml_class(
        37,
        61,
        29,
        28,
        "PitchGraphBuilder",
        ["+ config: GraphBuilderConfig", "+ node_dim: int = 22", "+ edge_dim: int = 11"],
        ["+ build_frame_graph(df)", "+ build_from_arrays(...)", "+ rotate_180(xy, v, a)"],
        fc=LIGHT_BLUE,
        ec=NAVY,
    )
    _uml_class(
        70,
        61,
        27,
        28,
        "SpatioTemporalGNN",
        ["+ encoder: SpatialFrameEncoder", "+ gru: nn.GRU", "+ conv_type: gatv2|gine"],
        ["+ forward(data, lengths)", "+ predict_xt(batch): Tensor", "+ load_checkpoint(path)"],
        fc=LIGHT_BLUE,
        ec=NAVY,
    )

    _uml_class(
        3,
        14,
        30,
        31,
        "CounterfactualSimulator",
        ["+ model: SpatioTemporalGNN", "+ builder: PitchGraphBuilder", "+ recompute_voronoi: bool"],
        [
            "+ perturb_players(f, edits)",
            "+ compute_delta_xt(): float",
            "+ voronoi_delta_m2(): float",
        ],
        fc=LIGHT_TEAL,
        ec=TEAL,
    )
    _uml_class(
        37,
        14,
        29,
        31,
        "MTVAuditor",
        ["+ simulator: CounterfactualSim", "+ theta_err: float", "+ confounders: list[str]"],
        ["+ find_optimal_pos(k, t)", "+ compute_mtv(k, t): float", "+ adjust_dowhy(df): DataFrame"],
        fc=LIGHT_TEAL,
        ec=TEAL,
    )
    _uml_class(
        70,
        14,
        27,
        31,
        "TacticalRecommender",
        ["+ simulator: CounterfactualSim", "+ beam_width: int = 5", "+ top_k: int = 3"],
        ["+ optimize(frame, side)", "+ evaluate_shifts(): list", "+ rank_interventions()"],
        fc=LIGHT_PURPLE,
        ec=PURPLE,
    )

    # Relationships
    _arrow(ax, (32, 75), (37, 75), label="1 -> 1", color=SLATE, fontsize=7.0, label_offset=(0, 2.2))
    _arrow(ax, (66, 75), (70, 75), label="G_t", color=NAVY, fontsize=7.0, label_offset=(0, 2.2))
    _arrow(
        ax,
        (18, 45),
        (48, 61),
        label="uses",
        dashed=True,
        color=TEAL,
        fontsize=7.0,
        label_offset=(-4, 2),
    )
    _arrow(
        ax,
        (26, 45),
        (80, 61),
        label="evaluates",
        dashed=True,
        color=NAVY,
        fontsize=7.0,
        label_offset=(2, 3),
    )
    _arrow(ax, (33, 29), (37, 29), label="1  *", color=TEAL, fontsize=7.0, label_offset=(0, 2.2))
    _arrow(
        ax,
        (83.5, 14),
        (18, 14),
        label="queries",
        dashed=True,
        color=PURPLE,
        fontsize=7.0,
        rad=-0.18,
        label_offset=(0, -5.5),
    )
    return _save(fig, "fig_class_diagram.png")


def generate_data_model() -> Path:
    """10. Data Model / Schema Diagram in Crow's-Foot Notation (Chapter 3)."""
    fig, ax = _new_canvas(12.4, 7.2)
    ax.text(
        50,
        96.5,
        "Tactical-AI — Standardized Data Model (Parquet v1 & Audit Entities)",
        ha="center",
        fontsize=11.8,
        fontweight="bold",
        color=NAVY,
    )

    def _entity(
        x: float, y: float, w: float, h: float, title: str, rows: list[str], header_fc: str = NAVY
    ) -> None:
        hdr_h = 4.8
        _box(ax, x, y, w, h, fc="white", ec=header_fc, lw=1.3, rounded=False)
        _box(
            ax,
            x,
            y + h - hdr_h,
            w,
            hdr_h,
            title=title,
            fc=header_fc,
            ec=header_fc,
            lw=1.3,
            rounded=False,
            title_size=8.3,
        )
        ax.text(
            x + 0.9,
            y + (h - hdr_h) / 2,
            "\n".join(rows),
            ha="left",
            va="center",
            fontsize=6.7,
            color=DARK,
            family="monospace",
            linespacing=1.28,
        )

    _entity(
        4,
        56,
        28,
        32,
        "MATCHES (manifest.json)",
        [
            "PK match_id        : string",
            "   provider        : metrica|skillcorner",
            "   home_team       : string",
            "   away_team       : string",
            "   fps_standardized: float (10.0)",
            "   frame_count     : int64",
            "   split           : train|val|test",
            "   config_hash     : string(16)",
        ],
        NAVY,
    )

    _entity(
        39,
        52,
        31,
        38,
        "TRACKING_FRAMES (Parquet)",
        [
            "PK,FK match_id     : string",
            "PK    frame_idx    : int32",
            "PK    entity_id    : string",
            "      period       : int8 (1..4)",
            "      timestamp_s  : float64",
            "      x_m, y_m     : float32 [-52.5..52.5]",
            "      vx_mps,vy_mps: float32",
            "      ax_mps2,ay   : float32",
            "      voronoi_m2   : float32 (sum=7140)",
            "      alive,is_ball: bool",
        ],
        TEAL,
    )

    _entity(
        74,
        56,
        23,
        32,
        "EVENTS (Parquet)",
        [
            "PK,FK match_id   : string",
            "PK    event_id   : string",
            "FK    frame_idx  : int32",
            "      period     : int8",
            "      event_type : string",
            "      team_side  : home|away",
            "      player_id  : string",
            "      x_m, y_m   : float32",
        ],
        SLATE,
    )

    _entity(
        8,
        12,
        26,
        28,
        "USERS (Auth / RBAC)",
        [
            "PK user_id       : uuid",
            "   username      : string",
            "   password_hash : string",
            "   role          : analyst|coach|admin",
            "   created_at    : datetime",
        ],
        PURPLE,
    )

    _entity(
        45,
        10,
        44,
        32,
        "MTV_AUDIT_LOGS (JSON / CSV)",
        [
            "PK audit_id      : uuid",
            "FK match_id      : string",
            "FK frame_idx     : int32",
            "FK user_id       : uuid",
            "   player_id     : string",
            "   baseline_xt   : float32",
            "   optimal_xt    : float32",
            "   mtv_score     : float32  (DoWhy adjusted)",
            "   recommended_xy: float32[2]",
        ],
        AMBER,
    )

    # Relationships with 1:N labels
    _arrow(ax, (32, 72), (39, 72), label="1 : N", color=NAVY, fontsize=7.2, label_offset=(0, 2.3))
    _arrow(
        ax,
        (32, 62),
        (74, 68),
        label="1 : N",
        color=SLATE,
        fontsize=7.2,
        rad=-0.15,
        label_offset=(0, -3.0),
    )
    _arrow(
        ax, (70, 72), (74, 72), label="1 : 0..N", color=TEAL, fontsize=7.0, label_offset=(0, 2.3)
    )
    _arrow(ax, (18, 56), (48, 42), label="1 : N", color=AMBER, fontsize=7.2, label_offset=(-4, 0))
    _arrow(ax, (34, 25), (45, 25), label="1 : N", color=PURPLE, fontsize=7.2, label_offset=(0, 2.3))
    return _save(fig, "fig_data_model.png")


def generate_activity_workflows() -> Path:
    """11. UML Activity Diagrams for DataOps/Inference & Ghosting/Optimization (Chapter 3)."""
    fig, ax = _new_canvas(12.2, 7.2)
    ax.text(
        50,
        96.5,
        "UML Activity Diagrams — (a) Pipeline Inference & (b) Counterfactual Search",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )

    # Panel separators
    ax.plot([50, 50], [6, 91], color=BORDER, ls=":", lw=1.2)
    ax.text(
        25,
        92,
        "(a) DataOps Standardization & ST-GNN xT",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        75,
        92,
        "(b) Ghosting & Top-3 Optimization",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=TEAL,
    )

    # Left flow (a)
    ax.add_patch(Circle((25, 86), 1.4, facecolor=DARK, edgecolor=DARK))
    _arrow(ax, (25, 84.6), (25, 80.5), color=DARK)
    _box(
        ax,
        9,
        73,
        32,
        7.5,
        title="Ingest Raw Feeds via kloppy",
        body="Metrica 25 Hz / SkillCorner 10 Hz",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=7.8,
        body_size=6.8,
    )
    _arrow(ax, (25, 73), (25, 68.5), color=DARK)
    _box(
        ax,
        9,
        60,
        32,
        8.5,
        title="Standardize 105x68m @ 10 Hz",
        body="180° P2 Rotation + Savitzky-Golay + Voronoi",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=7.8,
        body_size=6.8,
    )
    _arrow(ax, (25, 60), (25, 55.5), color=DARK)
    # Diamond
    d1 = Polygon(
        [(25, 55.5), (34, 50), (25, 44.5), (16, 50)],
        closed=True,
        facecolor=LIGHT_AMBER,
        edgecolor=AMBER,
        lw=1.2,
    )
    ax.add_patch(d1)
    ax.text(
        25,
        50,
        "alive & in\npitch?",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=DARK,
    )
    _arrow(ax, (16, 50), (8, 50), label="No (skip)", color=RED, fontsize=6.8, label_offset=(0, 2.2))
    _arrow(ax, (25, 44.5), (25, 40), label="Yes", color=GREEN, fontsize=7.0, label_offset=(3.5, 0))
    _box(
        ax,
        9,
        31.5,
        32,
        8.5,
        title="Build Possession-Relative Graph G_t",
        body="Rotate +x · 22D Nodes · 11D Delaunay/Ball Edges",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=7.8,
        body_size=6.8,
    )
    _arrow(ax, (25, 31.5), (25, 27), color=DARK)
    _box(
        ax,
        9,
        18.5,
        32,
        8.5,
        title="Evaluate ST-GNN (T=10, GRU)",
        body="Compute Continuous xT = P(shot_10s)",
        fc=LIGHT_TEAL,
        ec=TEAL,
        title_size=7.8,
        body_size=6.8,
    )
    _arrow(ax, (25, 18.5), (25, 12.8), color=DARK)
    ax.add_patch(Circle((25, 10.5), 2.0, facecolor="white", edgecolor=DARK, lw=1.3))
    ax.add_patch(Circle((25, 10.5), 1.2, facecolor=DARK, edgecolor=DARK))

    # Right flow (b)
    ax.add_patch(Circle((75, 86), 1.4, facecolor=DARK, edgecolor=DARK))
    _arrow(ax, (75, 84.6), (75, 80.5), color=DARK)
    _box(
        ax,
        59,
        73,
        32,
        7.5,
        title="Select Match & Frame Index t",
        body="Fetch Factual State from RAM Cache",
        fc=LIGHT_TEAL,
        ec=TEAL,
        title_size=7.8,
        body_size=6.8,
    )
    _arrow(ax, (75, 73), (75, 68.5), color=DARK)
    d2 = Polygon(
        [(75, 68.5), (86, 62.5), (75, 56.5), (64, 62.5)],
        closed=True,
        facecolor=LIGHT_AMBER,
        edgecolor=AMBER,
        lw=1.2,
    )
    ax.add_patch(d2)
    ax.text(
        75,
        62.5,
        "Manual Ghost\nor Auto Opt?",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=DARK,
    )
    _arrow(ax, (64, 62.5), (58, 53), label="Manual", color=NAVY, fontsize=6.8, label_offset=(-4, 1))
    _arrow(
        ax, (86, 62.5), (90, 53), label="Auto", color=PURPLE, fontsize=6.8, label_offset=(3.5, 1)
    )
    _box(
        ax,
        52,
        43,
        21,
        10,
        title="Apply do(p_k <- p'_k)",
        body="Drag Player Coordinates",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=7.5,
        body_size=6.7,
    )
    _box(
        ax,
        76,
        43,
        21,
        10,
        title="Beam Search Permutations",
        body="Line Shifts / Pressing / Subs",
        fc=LIGHT_PURPLE,
        ec=PURPLE,
        title_size=7.5,
        body_size=6.7,
    )
    _arrow(ax, (62.5, 43), (70, 37.5), color=DARK)
    _arrow(ax, (86.5, 43), (80, 37.5), color=DARK)
    # Join bar
    ax.plot([61, 89], [37.5, 37.5], color=DARK, lw=3.0)
    _arrow(ax, (75, 37.5), (75, 32.5), color=DARK)
    _box(
        ax,
        57,
        23.5,
        36,
        9,
        title="Recompute Voronoi & G'_t -> ST-GNN",
        body="Compute ΔxT = xT(G'_t) - xT(G_t) & Δm²",
        fc=LIGHT_TEAL,
        ec=TEAL,
        title_size=7.8,
        body_size=6.8,
    )
    _arrow(ax, (75, 23.5), (75, 19.5), color=DARK)
    _box(
        ax,
        59,
        13.5,
        32,
        6,
        title="Return HUD ΔxT / Top-3 Fixes",
        fc="white",
        ec=NAVY,
        title_size=7.8,
    )
    _arrow(ax, (75, 13.5), (75, 10.5), color=DARK)
    ax.add_patch(Circle((75, 8.5), 1.8, facecolor="white", edgecolor=DARK, lw=1.3))
    ax.add_patch(Circle((75, 8.5), 1.1, facecolor=DARK, edgecolor=DARK))
    return _save(fig, "fig_activity_workflows.png")


def generate_design_seq_ghosting() -> Path:
    """12. Design-Level Sequence Diagram for POST /api/v1/counterfactual/simulate (Chapter 3)."""
    fig, ax = _new_canvas(12.8, 7.0)
    ax.text(
        50,
        96.5,
        "Design Sequence Diagram — POST /api/v1/counterfactual/simulate (< 200 ms)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )
    names = [
        ":PitchCanvasUI",
        ":FastAPIRouter",
        ":AuthJWT",
        ":GhostingService",
        ":VoronoiEngine",
        ":GraphBuilder",
        ":STGNNModel",
    ]
    xs = [9.5, 23.5, 37.0, 51.0, 65.0, 78.5, 91.5]
    for name, x in zip(names, xs, strict=True):
        _box(
            ax,
            x - 6.3,
            86,
            12.6,
            5.8,
            title=name,
            fc=LIGHT_BLUE,
            ec=NAVY,
            title_size=6.9,
            rounded=False,
        )
        ax.plot([x, x], [86, 10], color=BORDER, ls="--", lw=1.0)

    _seq_msg(ax, xs[0], xs[1], 80, "POST /simulate (JWT, edits)")
    _seq_msg(ax, xs[1], xs[2], 73, "verify_token(JWT)")
    _seq_msg(ax, xs[2], xs[1], 67, "claims (analyst)", reply=True, color=TEAL)
    _seq_msg(ax, xs[1], xs[3], 60, "simulate(match_id, frame_idx, edits)")
    _seq_msg(ax, xs[3], xs[4], 53, "recompute_areas(xy_pert)")
    _seq_msg(ax, xs[4], xs[3], 47, "voronoi_m2, delta_m2 (1.5 ms)", reply=True, color=TEAL)
    _seq_msg(ax, xs[3], xs[5], 40, "build_from_arrays(xy_pert, vor)")
    _seq_msg(ax, xs[5], xs[3], 34, "G'_t PyG Data (1.3 ms)", reply=True, color=TEAL)
    _seq_msg(ax, xs[3], xs[6], 27, "predict_xt(window_with_G'_t)")
    _seq_msg(ax, xs[6], xs[3], 21, "counterfactual_xT (26.2 ms)", reply=True, color=BLUE)
    _seq_msg(ax, xs[3], xs[1], 15, "SimulationResult(ΔxT, latency_ms)", reply=True, color=BLUE)
    _seq_msg(ax, xs[1], xs[0], 10, "200 OK JSON (< 40 ms total)", reply=True, color=GREEN)
    return _save(fig, "fig_design_seq_ghosting.png")


def generate_state_machine() -> Path:
    """13. UML State Machine Diagram for Match Analysis & Counterfactual Session (Chapter 3)."""
    fig, ax = _new_canvas(12.2, 6.8)
    ax.text(
        50,
        96.5,
        "UML State Machine — Match Analysis & Counterfactual Session Lifecycle",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )

    ax.add_patch(Circle((7, 78), 1.6, facecolor=DARK, edgecolor=DARK))
    _arrow(ax, (8.6, 78), (15, 78), color=DARK)

    _box(
        ax,
        15,
        71,
        18,
        13,
        title="Authenticating",
        body="entry / validate creds\ndo / issue JWT",
        fc=LIGHT_AMBER,
        ec=AMBER,
        title_size=8.2,
        body_size=6.8,
    )
    _arrow(
        ax,
        (33, 78),
        (43, 78),
        label="[valid JWT]",
        color=GREEN,
        fontsize=7.2,
        label_offset=(0, 2.5),
    )
    _box(
        ax,
        43,
        71,
        20,
        13,
        title="LoadingMatch",
        body="entry / fetch RAM shard\ndo / load baseline xT",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=8.2,
        body_size=6.8,
    )
    _arrow(
        ax, (63, 78), (74, 78), label="framesReady", color=NAVY, fontsize=7.2, label_offset=(0, 2.5)
    )
    _box(
        ax,
        74,
        71,
        21,
        13,
        title="PlayingTimeline",
        body="do / render 60 FPS pitch\n& Voronoi overlay",
        fc=LIGHT_TEAL,
        ec=TEAL,
        title_size=8.2,
        body_size=6.8,
    )

    # Lower states
    _box(
        ax,
        74,
        41,
        21,
        13,
        title="SyncingBroadcast",
        body="do / OpenCV + OCR\nMM:SS -> frame_idx",
        fc=LIGHT_TEAL,
        ec=TEAL,
        title_size=8.2,
        body_size=6.8,
    )
    _box(
        ax,
        43,
        41,
        22,
        13,
        title="GhostingPerturbed",
        body="entry / drag player k\ndo / preview ghost dot",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=8.2,
        body_size=6.8,
    )
    _box(
        ax,
        12,
        41,
        22,
        13,
        title="SimulatingDeltaXT",
        body="do / rebuild G'_t +\nVoronoi + ST-GNN (<200ms)",
        fc=LIGHT_BLUE,
        ec=NAVY,
        title_size=8.2,
        body_size=6.8,
    )
    _box(
        ax,
        27,
        12,
        34,
        14,
        title="ReviewingTop3AndMTV",
        body="do / display Top-3 fixes & DoWhy MTV audit\nexit / export CSV/JSON report",
        fc=LIGHT_PURPLE,
        ec=PURPLE,
        title_size=8.2,
        body_size=6.9,
    )

    _arrow(
        ax,
        (84.5, 71),
        (84.5, 54),
        label="attachVideo",
        color=TEAL,
        fontsize=7.0,
        label_offset=(6.5, 0),
    )
    _arrow(
        ax,
        (74, 47.5),
        (65, 47.5),
        label="syncLocked",
        color=TEAL,
        fontsize=7.0,
        label_offset=(0, 2.5),
    )
    _arrow(
        ax, (74, 73), (62, 54), label="dragPlayer", color=NAVY, fontsize=7.0, label_offset=(-4, 2)
    )
    _arrow(
        ax,
        (43, 47.5),
        (34, 47.5),
        label="dropNode",
        color=NAVY,
        fontsize=7.0,
        label_offset=(0, 2.5),
    )
    _arrow(
        ax,
        (23, 54),
        (47, 71),
        label="resetGhost",
        dashed=True,
        color=SLATE,
        fontsize=7.0,
        rad=-0.22,
        label_offset=(-4, 2),
    )
    _arrow(
        ax,
        (23, 41),
        (36, 26),
        label="requestOptimize / audit",
        color=PURPLE,
        fontsize=7.0,
        label_offset=(-7, -1),
    )
    _arrow(
        ax,
        (61, 19),
        (86, 41),
        label="jumpToFrame",
        color=PURPLE,
        fontsize=7.0,
        rad=0.18,
        label_offset=(6, -2),
    )

    ax.add_patch(Circle((88, 19), 2.1, facecolor="white", edgecolor=DARK, lw=1.4))
    ax.add_patch(Circle((88, 19), 1.3, facecolor=DARK, edgecolor=DARK))
    _arrow(
        ax,
        (61, 17),
        (85.9, 19),
        label="logout / close",
        color=DARK,
        fontsize=7.0,
        label_offset=(0, -2.5),
    )

    return _save(fig, "fig_state_machine.png")


def main() -> int:
    """Generate all 13 thesis figures and print their paths."""
    generators: Iterable[tuple[str, Callable[[], Path]]] = [
        ("fig_usecase.png", generate_usecase_diagram),
        ("fig_mockups_m1_m2.png", generate_mockups_m1_m2),
        ("fig_mockups_m3_m4.png", generate_mockups_m3_m4),
        ("fig_ssd_ghosting.png", generate_ssd_ghosting),
        ("fig_ssd_optimize_sync.png", generate_ssd_optimize_sync),
        ("fig_system_arch.png", generate_system_arch),
        ("fig_layered_arch.png", generate_layered_arch),
        ("fig_package_diagram.png", generate_package_diagram),
        ("fig_class_diagram.png", generate_class_diagram),
        ("fig_data_model.png", generate_data_model),
        ("fig_activity_workflows.png", generate_activity_workflows),
        ("fig_design_seq_ghosting.png", generate_design_seq_ghosting),
        ("fig_state_machine.png", generate_state_machine),
    ]
    for _, fn in generators:
        out = fn()
        print(f"Generated {out.name} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
