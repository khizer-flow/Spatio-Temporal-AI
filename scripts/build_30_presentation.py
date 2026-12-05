"""Build the COMSATS 30% FYP Defense presentation from the official template.

Generates ``fyp30%/tex/figures/fig_model_progress.jpg`` (Phase 2 baseline leaderboard
and Phase 3 ST-GNN latency/training status) and populates all 29 slides of
``fyp30%/FYP_30_Presentation_Template.pptx`` into
``fyp30%/Tactical-AI_30_Presentation.pptx``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
FYP_DIR = REPO_ROOT / "fyp30%"
FIG_DIR = FYP_DIR / "tex" / "figures"
TEMPLATE_PPTX = FYP_DIR / "FYP_30_Presentation_Template.pptx"
OUTPUT_PPTX = FYP_DIR / "Tactical-AI_30_Presentation.pptx"

NAVY = "#1B365D"
BLUE = "#2563EB"
TEAL = "#0F766E"
AMBER = "#D97706"
SLATE = "#475569"
GREEN = "#15803D"


def generate_model_progress_figure() -> Path:
    """Render Phase 2 baseline metrics and Phase 3 ST-GNN latency/training status."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: Val ROC-AUC Progression (split_v1 val: 131,119 frames)
    models = [
        "Markov 12x8\n(Platt)",
        "Tabular\nMLP",
        "Tabular\nHGB",
        "SpatialGNN\n(T=1, CUDA)",
        "ST-GNN\n(T=10, CUDA)",
    ]
    aucs = [0.806, 0.839, 0.844, 0.862, 0.856]
    colors = ["#38BDF8", "#3B82F6", SLATE, TEAL, NAVY]
    bars = ax1.bar(models, aucs, color=colors, width=0.52, edgecolor="#0F172A", linewidth=0.8)
    ax1.set_ylim(0.75, 0.90)
    ax1.set_ylabel("Validation ROC-AUC (131,119 Frames)", fontsize=9.2, fontweight="bold")
    ax1.set_title(
        "Model Progression vs. Phase 2 Baselines (split_v1 Val)",
        fontsize=10.2,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val in zip(bars, aucs, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.003,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.text(
        0.02,
        0.97,
        "SpatialGNN (best ep 4): loss=0.1299, BSS=+0.111, PR-AUC=0.228\n"
        "ST-GNN T=10 (best ep 4): loss=0.1312, BSS=+0.097, PR-AUC=0.209\n"
        "Both beat HGB val (loss=0.1333, AUC=0.844); test stays locked",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EFF6FF", "edgecolor": NAVY, "lw": 0.9},
    )

    # Right panel: Phase 3 ST-GNN Latency Budget & Active Cloud GPU Training
    stages = [
        "Graph + Voronoi\nBuilder (1 frame)",
        "SpatialGNN\n(T=1, 59k params)",
        "ST-GNN Total\n(T=10 GRU, 91k)",
        "NFR-01 API\nBudget Limit",
    ]
    latencies = [2.82, 2.86, 31.15, 200.0]
    lat_colors = [TEAL, BLUE, NAVY, "#CBD5E1"]
    y_pos = range(len(stages))
    hbars = ax2.barh(y_pos, latencies, color=lat_colors, height=0.52, edgecolor="#0F172A", lw=0.8)
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(stages, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(4.15, -0.50)
    ax2.set_xlim(0, 265)
    ax2.set_xlabel("CPU Latency (milliseconds)", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "Phase 3 ST-GNN CPU Latency vs. 200 ms NFR Budget",
        fontsize=10.5,
        fontweight="bold",
        color=TEAL,
        pad=10,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(hbars, latencies, strict=True):
        ax2.text(
            val + 4.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f} ms" if val < 200 else "200.0 ms max",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax2.text(
        0.5,
        0.02,
        "Trained on Kaggle GPU T4 x2 (weights_only=True CPU verified)\n"
        "84.4% CPU latency headroom (~31 ms total) -> ready for Phase 4 Ghosting",
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDFA", "edgecolor": TEAL, "lw": 0.9},
    )

    plt.tight_layout(pad=1.4)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_model_progress.jpg"
    fig.savefig(
        out,
        dpi=180,
        format="jpeg",
        pil_kwargs={"quality": 92, "optimize": True},
        bbox_inches="tight",
        pad_inches=0.1,
        facecolor="white",
    )
    plt.close(fig)
    return out


def _set_lines(
    shape: object,
    lines: list[tuple[str, bool, int | None]],
    color: RGBColor | None = None,
) -> None:
    """Replace paragraphs in a text frame while preserving template alignment."""
    tf = shape.text_frame
    tf.word_wrap = True
    while len(tf.paragraphs) > 1:
        p = tf.paragraphs[-1]._p
        p.getparent().remove(p)
    for idx, (text, bold, size_pt) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = ""
        run = p.add_run()
        run.text = text
        run.font.bold = bold
        if size_pt is not None:
            run.font.size = Pt(size_pt)
        if color is not None:
            run.font.color.rgb = color


def _set_simple_text(shape: object, text: str, size_pt: int | None = None) -> None:
    """Update the first paragraph's text while keeping existing run styling."""
    tf = shape.text_frame
    if tf.paragraphs and tf.paragraphs[0].runs:
        tf.paragraphs[0].runs[0].text = text
        for extra_run in tf.paragraphs[0].runs[1:]:
            extra_run.text = ""
        if size_pt is not None:
            tf.paragraphs[0].runs[0].font.size = Pt(size_pt)
    else:
        tf.text = text


def _remove_shape(slide: object, shape: object) -> None:
    """Delete a shape from a slide safely."""
    el = shape._element
    el.getparent().remove(el)


def _strip_guidelines_and_number(slide: object, page_num: int) -> None:
    """Delete template Guideline/Insert/dashed frame boxes and set sequential slide number."""
    to_remove = []
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        is_dashed_diagram_box = (
            txt == ""
            and sh.width.inches > 11.5
            and sh.height.inches > 4.0
            and abs(sh.left.inches - 0.50) < 0.2
        )
        if txt.startswith("Guideline:") or txt.startswith("Insert your ") or is_dashed_diagram_box:
            to_remove.append(sh)
        elif sh.left.inches > 11.8 and sh.top.inches > 6.6 and txt.isdigit():
            _set_simple_text(sh, str(page_num))
    for sh in to_remove:
        _remove_shape(slide, sh)


def _place_centered_image(
    slide: object,
    img_path: Path,
    left_in: float = 0.55,
    top_in: float = 1.42,
    max_w_in: float = 12.23,
    max_h_in: float = 5.35,
) -> None:
    """Insert an image centered inside the bounding box preserving aspect ratio."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / float(h_px)
    box_aspect = max_w_in / max_h_in
    if aspect >= box_aspect:
        w = max_w_in
        h = w / aspect
    else:
        h = max_h_in
        w = h * aspect
    x = left_in + (max_w_in - w) / 2.0
    y = top_in + (max_h_in - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _style_table_cell(
    cell: object,
    text: str,
    font_pt: int = 11,
    bold: bool = False,
    fill_hex: str | None = None,
    text_rgb: RGBColor | None = None,
) -> None:
    """Populate and style a PowerPoint table cell cleanly."""
    cell.text = ""
    p = cell.text_frame.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_pt)
    run.font.bold = bold
    run.font.color.rgb = text_rgb if text_rgb is not None else RGBColor(15, 23, 42)
    if fill_hex is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor.from_string(fill_hex)


def build_presentation() -> Path:
    """Populate all 29 slides from COMSATS template and save final PPTX."""
    model_fig = generate_model_progress_figure()
    prs = Presentation(str(TEMPLATE_PPTX))

    # --- Slide 1: Title ---
    s1 = prs.slides[0]
    _set_simple_text(
        s1.shapes[0],
        "Tactical-AI: Spatio-Temporal GNN for Counterfactual Match Simulation & Auditing",
        size_pt=28,
    )
    _set_simple_text(s1.shapes[1], "30% FYP DEFENSE PRESENTATION")
    _set_lines(
        s1.shapes[2],
        [
            ("Khizer Jahangir Khan (CIIT/FA23-BCS-040/ATD)", True, 16),
            ("Danial Talat (CIIT/FA23-BCS-014/ATD)", False, 16),
            ("Taha Amir Hashmi (CIIT/FA23-BCS-056/ATD)", False, 16),
            ("Supervisor: Prof. Dr. Fiaz Gul Khan  |  Group FA23-G082  |  FYP-26F-0143", True, 14),
        ],
    )

    # --- Slide 2: Agenda ---
    s2 = prs.slides[1]
    _set_lines(
        s2.shapes[17],
        [
            ("Core Structural & Model Progress", True, 15),
            ("Class  •  Data Model  •  ML Baseline & ST-GNN  •  Package", False, 12),
        ],
    )
    _set_lines(
        s2.shapes[21],
        [
            ("Mock-Ups & Analysis SSD", True, 15),
            ("M1–M2 Canvas  •  M3–M4 Sync & Audit  •  SSD", False, 12),
        ],
    )

    # --- Slide 4: Introduction ---
    s4 = prs.slides[3]
    _set_lines(
        s4.shapes[3],
        [
            ("• Event-based xG/xT ignores 21 off-ball players and velocities.", False, 14),
            ("• Commercial tools are closed black boxes with no what-if simulation.", False, 14),
            ("• Metrica (25 Hz), SkillCorner (10 Hz) & broadcast clocks are unaligned.", False, 14),
        ],
    )
    _set_lines(
        s4.shapes[6],
        [
            ("• Standardize open feeds to 105x68m @ 10 Hz + bounded Voronoi.", False, 14),
            ("• GATv2+GRU ST-GNN predicts continuous Expected Threat (xT).", False, 14),
            ("• FastAPI + React-Konva 60 FPS pitch for drag-and-drop ghosting.", False, 14),
        ],
    )
    _set_lines(
        s4.shapes[9],
        [
            ("• Sub-200 ms counterfactual ΔxT and Voronoi pitch-control simulation.", False, 14),
            ("• Confounder-adjusted MTV error audit & Top-3 beam recommendations.", False, 14),
            ("• OpenCV + Tesseract OCR broadcast clock sync within ±0.5 s.", False, 14),
        ],
    )

    # --- Slide 5: Scope ---
    s5 = prs.slides[4]
    _set_lines(
        s5.shapes[3],
        [
            (
                "• DataOps: Metrica (3), SkillCorner (20), StatsBomb 360 (5) -> 10 Hz Parquet.",
                False,
                13,
            ),
            ("• Graph & ML: 22D/11D pitch graphs, Phase 2 baselines, Phase 3 ST-GNN.", False, 13),
            ("• Causal & Optimizer: Player ghosting ΔxT, DoWhy MTV, Top-3 beam search.", False, 13),
            (
                "• Full Stack & Sync: FastAPI + JWT, Next.js/Konva 60 FPS, OCR video sync.",
                False,
                13,
            ),
        ],
    )
    _set_lines(
        s5.shapes[6],
        [
            ("• Excludes proprietary or competition-restricted club datasets.", False, 13),
            ("• Excludes live in-stadium optical camera or broadcast ingestion.", False, 13),
            ("• Excludes raw uncalibrated video pose estimation (uses tracking feeds).", False, 13),
            ("• Heavy multi-epoch CUDA training runs on Kaggle; serving runs on CPU.", False, 13),
        ],
    )

    # --- Slide 7: Functional Requirements ---
    s7 = prs.slides[6]
    _set_simple_text(s7.shapes[4], "All Core Modules (FR-01 to FR-06)")
    fr_rows = [
        (
            "FR-01 / 02",
            "Standardize Metrica/SkillCorner to 105x68m @ 10 Hz, build G_t, and predict continuous xT.",
            "DataOps / ST-GNN",
            "180° rotation invariant; zero match_id split overlap.",
        ),
        (
            "FR-03",
            "Allow dragging players on 60 FPS canvas and return updated xT, ΔxT, and Voronoi Δm².",
            "M2 / UC-01",
            "Clamp coords within [-52.5, 52.5] x [-34, 34] m.",
        ),
        (
            "FR-04",
            "Run beam search for Top-3 tactical fixes and compute DoWhy-adjusted MTV error logs.",
            "M3 / UC-02",
            "Log frames with |MTV| >= threshold & confounders.",
        ),
        (
            "FR-05 / 06",
            "Sync broadcast MP4 clocks via OpenCV+OCR and protect REST endpoints with JWT RBAC.",
            "M1, M4 / UC-03",
            "Monotonic smoothing + 30 FPS fallback within ±0.5 s.",
        ),
    ]
    tbl_fr = s7.shapes[1].table
    for r_idx, row_vals in enumerate(fr_rows, start=1):
        for c_idx, val in enumerate(row_vals):
            _style_table_cell(tbl_fr.cell(r_idx, c_idx), val, font_pt=11, bold=(c_idx == 0))

    # --- Slide 8: Non-Functional Requirements ---
    s8 = prs.slides[7]
    _set_simple_text(s8.shapes[4], "Performance, Security, Usability & Reliability")
    nfr_rows = [
        (
            "NFR-01",
            "Performance",
            "Simulation API p95 <= 200 ms (ST-GNN+graph = 28.98 ms CPU); 2D canvas >= 60 FPS.",
        ),
        (
            "NFR-02",
            "Security",
            "Stateless JWT Bearer auth with RBAC and strict Pydantic v2 schema validation.",
        ),
        (
            "NFR-03",
            "Usability",
            "Zero-code drag-and-drop ghosting with instant ΔxT, Voronoi, and Top-3 plain-English tips.",
        ),
        (
            "NFR-04",
            "Reliability",
            ">= 85% DataOps pytest coverage (91.8% achieved), SHA-256 manifests, and <= 0.5 s OCR sync.",
        ),
    ]
    tbl_nfr = s8.shapes[1].table
    for r_idx, row_vals in enumerate(nfr_rows, start=1):
        for c_idx, val in enumerate(row_vals):
            _style_table_cell(tbl_nfr.cell(r_idx, c_idx), val, font_pt=12, bold=(c_idx < 2))

    # --- Slides 10–13: Behavioral Diagrams ---
    behavioral_imgs = [
        (9, FIG_DIR / "fig_usecase.jpg", None, None),
        (
            10,
            FIG_DIR / "fig_design_seq_ghosting.jpg",
            "Design Sequence Diagram (UC-01)",
            "Behavioural model (< 200 ms)",
        ),
        (11, FIG_DIR / "fig_activity_workflows.jpg", None, None),
        (12, FIG_DIR / "fig_state_machine.jpg", None, None),
    ]
    for s_idx, img_p, new_title, new_sub in behavioral_imgs:
        sl = prs.slides[s_idx]
        if new_title:
            _set_simple_text(sl.shapes[0], new_title)
        if new_sub:
            _set_simple_text(sl.shapes[1], new_sub)
        _place_centered_image(sl, img_p)

    # --- Slide 14: Section 04 Divider ---
    s14 = prs.slides[13]
    _set_simple_text(s14.shapes[0], "Core Structural & Model Progress")
    _set_lines(
        s14.shapes[3],
        [
            ("Class Diagram", False, 18),
            ("Data Model Diagram (Parquet v1 & Audit)", False, 18),
            ("ML Model Progress (Baseline xT & ST-GNN)", False, 18),
            ("Package & Component Diagram", False, 18),
        ],
    )

    # --- Slides 15–18: Structural & Model Progress ---
    structural_imgs = [
        (14, FIG_DIR / "fig_class_diagram.jpg", None, None),
        (
            15,
            FIG_DIR / "fig_data_model.jpg",
            "Data Model Diagram (Parquet v1 & Audit)",
            "Entity-Relationship model",
        ),
        (16, model_fig, "ML Model Progress: Baseline xT & ST-GNN", "30% Verified Benchmarks"),
        (
            17,
            FIG_DIR / "fig_package_diagram.jpg",
            "Package & Component Diagram",
            "Architecture dependencies",
        ),
    ]
    for s_idx, img_p, new_title, new_sub in structural_imgs:
        sl = prs.slides[s_idx]
        if new_title:
            _set_simple_text(sl.shapes[0], new_title)
        if new_sub:
            _set_simple_text(sl.shapes[1], new_sub)
        _place_centered_image(sl, img_p)

    # --- Slide 19: Section 05 Divider ---
    s19 = prs.slides[18]
    _set_lines(
        s19.shapes[3],
        [
            ("Mock-Up 1 & 2: Login & 60 FPS Ghosting Pitch", False, 18),
            ("Mock-Up 3 & 4: Top-3 Recommender & Video Sync", False, 18),
            ("Analysis SSD: Counterfactual Simulation", False, 18),
        ],
    )

    # --- Slides 20–22: Mockups & SSD ---
    mockup_imgs = [
        (
            19,
            FIG_DIR / "fig_mockups_m1_m2.jpg",
            "Mock-Up M1 & M2: Match Hub & 60 FPS Pitch",
            "Mock-ups M1 & M2",
        ),
        (
            20,
            FIG_DIR / "fig_mockups_m3_m4.jpg",
            "Mock-Up M3 & M4: Recommender & Video Sync",
            "Mock-ups M3 & M4",
        ),
        (
            21,
            FIG_DIR / "fig_ssd_ghosting.jpg",
            "Analysis SSD: Counterfactual Ghosting",
            "Black-box UC-01 flow",
        ),
    ]
    for s_idx, img_p, new_title, new_sub in mockup_imgs:
        sl = prs.slides[s_idx]
        _set_simple_text(sl.shapes[0], new_title)
        _set_simple_text(sl.shapes[1], new_sub)
        _place_centered_image(sl, img_p)

    # --- Slide 24–25: 60% FYP Defense Roadmap ---
    s24 = prs.slides[23]
    _set_simple_text(s24.shapes[2], "Phase 3–4: ST-GNN Convergence & Ghosting")
    _set_lines(
        s24.shapes[3],
        [
            ("• Complete Kaggle GPU training & benchmark vs. HGB (FR-02).", False, 14),
            ("• Implement ml/counterfactual/ghosting.py for ΔxT & Δm² (FR-03).", False, 14),
            ("• Pass directional plausibility tests on defender lane blocking.", False, 14),
        ],
    )
    _set_simple_text(s24.shapes[5], "Phase 5: FastAPI, OCR Sync & React-Konva UI")
    _set_lines(
        s24.shapes[6],
        [
            ("• Build FastAPI lifespan loader, JWT auth, & /simulate (FR-01, FR-03).", False, 14),
            ("• Implement OpenCV + Tesseract OCR video clock sync (FR-05).", False, 14),
            ("• Render 60 FPS Next.js + React-Konva pitch & drag controls (FR-03).", False, 14),
        ],
    )

    s25 = prs.slides[24]
    _set_lines(
        s25.shapes[3],
        [
            ("• Wire Next.js 14 frontend to FastAPI REST JSON endpoints (HTTPS/JWT).", False, 14),
            ("• Preload Parquet v1 match shards & ST-GNN weights in RAM (NFR-01).", False, 14),
            ("• Integrate OCR video frame sync pane with 2D pitch scrubber (NFR-05).", False, 14),
        ],
    )
    _set_lines(
        s25.shapes[6],
        [
            ("• Converged ST-GNN weights beating Phase 2 HGB (ROC-AUC > 0.84).", False, 14),
            ("• Live drag-and-drop counterfactual ΔxT demo under 200 ms latency.", False, 14),
            ("• Working OCR broadcast video sync + updated SRS/SDD/Test docs.", False, 14),
        ],
    )

    # --- Slide 27: Gantt Chart ---
    s27 = prs.slides[26]
    tbl_g = s27.shapes[1].table
    gantt_rows = [
        ("Phase 0–1: DataOps & 10 Hz Parquet (WP-01/02)", [1, 1, 0, 0, 0, 0, 0, 0], "Done"),
        ("Phase 2: Pitch Graph & HGB Baseline (WP-03)", [0, 1, 1, 0, 0, 0, 0, 0], "Done"),
        ("Phase 3: ST-GNN GPU & 30% Defense (WP-04)", [0, 0, 1, 1, 0, 0, 0, 0], "Active"),
        ("Phase 4: Ghosting, MTV & Beam (WP-08)", [0, 0, 0, 1, 1, 1, 0, 0], "Plan"),
        ("Phase 5: FastAPI, OCR & Konva 60% (WP-05..07)", [0, 0, 0, 0, 1, 1, 1, 0], "Plan"),
        ("Phase 6: Load Test, CI & 100% Thesis (WP-09/10)", [0, 0, 0, 0, 0, 0, 1, 1], "Plan"),
    ]
    milestones = {2: "30%", 5: "60%", 7: "100%"}
    for r_idx, (task_name, active_months, status) in enumerate(gantt_rows, start=1):
        _style_table_cell(tbl_g.cell(r_idx, 0), task_name, font_pt=10, bold=True)
        for m_idx, flag in enumerate(active_months):
            cell = tbl_g.cell(r_idx, m_idx + 1)
            if flag:
                if status == "Done":
                    fill = "15803D"
                elif status == "Active":
                    fill = "D97706"
                else:
                    fill = "2563EB"
                lbl = milestones.get(m_idx, "■")
                _style_table_cell(
                    cell,
                    lbl,
                    font_pt=10,
                    bold=True,
                    fill_hex=fill,
                    text_rgb=RGBColor(255, 255, 255),
                )
            else:
                _style_table_cell(cell, "", font_pt=10)

    # --- Slide 28: System Architecture Diagram ---
    s28 = prs.slides[27]
    _place_centered_image(s28, FIG_DIR / "fig_system_arch.jpg")

    # Strip stale COMSATS template PowerPoint sections (p14:sectionLst) so no empty sections appear
    for sec in prs.element.findall(
        ".//{http://schemas.microsoft.com/office/powerpoint/2010/main}sectionLst"
    ):
        sec.getparent().remove(sec)

    # Clean guideline placeholders and assign accurate slide numbers 1..29
    for idx, slide in enumerate(prs.slides, start=1):
        _strip_guidelines_and_number(slide, idx)

    prs.save(str(OUTPUT_PPTX))
    return OUTPUT_PPTX


def main() -> int:
    """Generate presentation and verify zero template placeholders remain."""
    out = build_presentation()
    prs = Presentation(str(out))
    leftovers = []
    pic_count = 0
    for idx, slide in enumerate(prs.slides, start=1):
        for sh in slide.shapes:
            if sh.shape_type == 13:  # Picture
                pic_count += 1
            if sh.has_text_frame:
                txt = sh.text_frame.text
                for token in ("Guideline:", "Insert your", "Student Name", "Module / feature"):
                    if token in txt:
                        leftovers.append((idx, token))
    print(f"Saved {out} ({out.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Slides: {len(prs.slides)} | Pictures: {pic_count} | Leftover placeholders: {leftovers}")
    if leftovers:
        raise RuntimeError(f"Leftover placeholders found: {leftovers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
