"""Derive every number the manuscript quotes from paper/data/benchmark_results.json.

Single source of truth for the paper: it writes
  paper/data/derived_metrics.json      derived quantities (ratios, reductions, shares)
  paper/latex/tables_generated.tex     booktabs tables with the caveats the paper needs
  paper/facts.md                       fact sheet (prose-free) for /academic-paper
and prints a cheat sheet. Nothing here is typed by hand except the static METHOD facts, each
tagged with the source file it was read from.

Run:  python paper/scripts/build_paper_assets.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import os
# C2M_RESULTS lets the same script be run against an archived results file (regression test) without touching the live one
RES = json.loads(Path(os.environ.get("C2M_RESULTS", ROOT / "paper" / "data" / "benchmark_results.json")).read_text(encoding="utf-8"))
ANG = ["0", "5", "10", "15"]
ALL_SCENES = list(RES["scenes"].keys())
SCENES = [s for s in ("meadow", "storm") if s in ALL_SCENES]  # primary scenes, shown row by row in the tables
CONDS = ["raw", "frustum_nodilate", "frustum_only", "full"]
COND_LABEL = {
    "raw": "Raw extrusion",
    "frustum_nodilate": "Frustum, no dilation",
    "frustum_only": "Frustum + dilation",
    "full": "Full (+ Telea)",
}


def pct_reduction(before: float, after: float) -> float:
    return 100.0 * (before - after) / before if before else float("nan")


D: dict = {"scenes": {}, "props": {}, "envelope": {}, "determinism": {}}

# ------------------------------------------------------------------ scenes
for s in ALL_SCENES:
    S = RES["scenes"][s]
    C = S["conditions"]
    g = {c: C[c]["gaps_symmetric"] for c in CONDS}
    d: dict = {"size": S["image_size"]}
    d["tris"] = {c: C[c]["total_tris"] for c in CONDS}
    d["fill_total_0"] = {c: g[c]["total_pct"]["0"] for c in CONDS}
    d["total_15"] = {c: g[c]["total_pct"]["15"] for c in CONDS}
    d["border_15"] = {c: g[c]["border_pct"]["15"] for c in CONDS}
    d["interior_15"] = {c: g[c]["interior_pct"]["15"] for c in CONDS}
    d["interior_by_angle"] = {c: g[c]["interior_pct"] for c in CONDS}
    d["total_by_angle"] = {c: g[c]["total_pct"] for c in CONDS}
    d["border_by_angle"] = {c: g[c]["border_pct"] for c in CONDS}
    f = "full"
    d["edge_share_15_pct"] = 100.0 * g[f]["border_pct"]["15"] / g[f]["total_pct"]["15"]
    d["border_slope_pp_per_deg"] = (g[f]["border_pct"]["15"] - g[f]["border_pct"]["0"]) / 15.0
    d["dilation_interior_reduction_pct"] = {
        a: pct_reduction(g["frustum_nodilate"]["interior_pct"][a], g["frustum_only"]["interior_pct"][a]) for a in ANG
    }
    d["inpaint_changes_gap"] = (
        C["frustum_only"]["total_tris"] != C["full"]["total_tris"]
        or g["frustum_only"]["total_pct"] != g["full"]["total_pct"]
    )
    T = C["full"]["timings_s"]
    d["timings"] = T
    d["peak_rss_mb"] = C["full"]["peak_rss_mb"]
    d["warm_stage_sum_median"] = sum(T[k]["median"] for k in ("depth_warm", "segment", "inpaint", "vectorize", "blender_build"))
    d["gt_inpaint"] = S["ground_truth_inpainting"]
    gm = d["gt_inpaint"]["methods"]
    d["telea_minus_ns_dE"] = gm["telea"]["delta_e76"] - gm["navier_stokes"]["delta_e76"]
    d["telea_minus_ns_psnr"] = gm["telea"]["psnr_db"] - gm["navier_stokes"]["psnr_db"]
    d["telea_dE_reduction_vs_none_pct"] = pct_reduction(gm["no_inpaint"]["delta_e76"], gm["telea"]["delta_e76"])
    d["proxy"] = S["tuck_zone_proxy"]
    d["diorama_tris"] = S.get("diorama_comparison", {}).get("total_tris")  # absent in schema 3.0
    D["scenes"][s] = d

# ------------------------------------------------------------------ aggregates over ALL scenes
def _agg(vals):
    vals = [v for v in vals if v is not None]
    return {"n": len(vals), "median": statistics.median(vals), "min": min(vals), "max": max(vals)} if vals else None


D["aggregate"] = {"n_scenes": len(ALL_SCENES), "scenes": ALL_SCENES, "conditions": {}, "dense_baseline": None}
for c in CONDS:
    D["aggregate"]["conditions"][c] = {
        "tris": _agg([D["scenes"][s]["tris"][c] for s in ALL_SCENES]),
        "gap0": _agg([D["scenes"][s]["fill_total_0"][c] for s in ALL_SCENES]),
        "gap15": _agg([D["scenes"][s]["total_15"][c] for s in ALL_SCENES]),
        "edge15": _agg([D["scenes"][s]["border_15"][c] for s in ALL_SCENES]),
        "interior15": _agg([D["scenes"][s]["interior_15"][c] for s in ALL_SCENES]),
    }
D["aggregate"]["edge_share15_pct"] = _agg([D["scenes"][s]["edge_share_15_pct"] for s in ALL_SCENES])
D["aggregate"]["dilation_interior_reduction_pct"] = {
    a: _agg([D["scenes"][s]["dilation_interior_reduction_pct"][a] for s in ALL_SCENES]) for a in ANG
}
D["aggregate"]["frustum_nodilate_gap0_by_scene"] = {s: D["scenes"][s]["fill_total_0"]["frustum_nodilate"] for s in ALL_SCENES}
D["aggregate"]["ours_gap0_by_scene"] = {s: D["scenes"][s]["fill_total_0"]["full"] for s in ALL_SCENES}
D["aggregate"]["ours_interior_by_angle_median"] = {
    a: _agg([D["scenes"][s]["interior_by_angle"]["full"][a] for s in ALL_SCENES]) for a in ANG
}
D["aggregate"]["ours_edge_slope_pp_per_deg"] = _agg([D["scenes"][s]["border_slope_pp_per_deg"] for s in ALL_SCENES])
D["aggregate"]["full_glb_kb"] = _agg([RES["scenes"][s]["conditions"]["full"]["glb_size_kb"] for s in ALL_SCENES])
# Blender-stage memory exists for every scene; the isolated Python-stage probes ran on the two primary scenes only
D["rss_aggregate"] = {
    k: _agg([D["scenes"][s]["peak_rss_mb"][k] for s in ALL_SCENES if k in D["scenes"][s]["peak_rss_mb"]])
    for k in ("python_depth", "python_cv_stages", "blender_build", "blender_render")
}
_base = [x for x in (RES["scenes"][s].get("dense_depth_baseline") for s in ALL_SCENES) if x]
if _base:
    D["aggregate"]["dense_baseline"] = {
        "tris": _agg([x["total_tris"] for x in _base]),
        "gap0": _agg([x["gaps_symmetric"]["total_pct"]["0"] for x in _base]),
        "gap15": _agg([x["gaps_symmetric"]["total_pct"]["15"] for x in _base]),
        "edge15": _agg([x["gaps_symmetric"]["border_pct"]["15"] for x in _base]),
        "interior15": _agg([x["gaps_symmetric"]["interior_pct"]["15"] for x in _base]),
    }

# ------------------------------------------------------------------ determinism
det = RES["determinism"]
areas = det["seed_sensitivity"]["layer_areas_by_seed"]
D["determinism"] = {
    "repeats": det["repeats"],
    "scope": det.get("scope"),
    "depth_identical": det.get("depth_all_identical"),  # schema 3.0 re-runs the depth model in every repeat
    "manifest_identical": det["manifest_all_identical"],
    "masks_identical": det["masks_all_identical"],
    "glb_identical": det["glb_all_identical"],
    "pinned_seed": det["pinned_seed"],
    "n_seeds": len(areas),
    "distinct_partitions_over_seeds": len({tuple(v) for v in areas.values()}),
    "per_layer_rel_range_pct": det["seed_sensitivity"]["per_layer_rel_range_pct"],
    "max_rel_range_pct": det["seed_sensitivity"]["max_rel_range_pct"],
}

# ------------------------------------------------------------------ props
for p, P in RES["props"].items():
    a = P["mesh_audit"]
    D["props"][p] = {
        "tris": a["tris"], "verts": a["verts"], "boundary": a["boundary_edges"], "nonmanifold": a["non_manifold_edges"],
        "watertight": a["is_watertight"], "volume": a["volume_m3"], "dims": a["dimensions_m"],
        "pivot": a["pivot_offset_m"], "timings": P["timings_s"], "rss": P["peak_rss_mb"],
        "glb_kb": P["glb_size_kb"], "collider_tris": P["collider_tris"], "cropped": P["cropped_size"],
        "target_height": P["target_height_m"], "target_thickness": P["target_thickness_m"],
    }
for k, E in RES["gt_prop_envelope"].items():
    D["envelope"][k] = {"dims": E["gt_dimensions_m"], "per_angle": E["per_angle"]}

D["environment"] = RES["environment"]


# ------------------------------------------------------------------ LaTeX tables
def f1(x: float) -> str:
    return f"{x:.1f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


tex: list[str] = ["% Generated by paper/scripts/build_paper_assets.py from paper/data/benchmark_results.json. Do not edit."]

# Table: ablation, median over all scenes. "Frustum + dilation" and "Full" have identical geometry and coverage
# (inpainting changes texture colour only), so they share one row; the check below fails loudly if that ever stops holding.
for _s in ALL_SCENES:
    _t = D["scenes"][_s]
    assert _t["tris"]["frustum_only"] == _t["tris"]["full"] and _t["total_15"]["frustum_only"] == _t["total_15"]["full"], _s
_ABL = [("raw", "Raw extrusion"), ("frustum_nodilate", "Frustum scaling"), ("full", "Frustum + dilation (ours)")]
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small",
    r"  \begin{tabular}{@{}lrrrrr@{}}", r"    \toprule",
    r"    & & \multicolumn{1}{c}{$0^\circ$} & \multicolumn{3}{c}{$\pm 15^\circ$} \\",
    r"    \cmidrule(lr){3-3} \cmidrule(l){4-6}",
    r"    Condition & Tris & Total & Total & Edge & Interior \\", r"    \midrule",
]
for _c, _nm in _ABL:
    _a = D["aggregate"]["conditions"][_c]
    tex.append(f"    {_nm} & {_a['tris']['median']:,.0f} & {f1(_a['gap0']['median'])} & {f1(_a['gap15']['median'])} & {f1(_a['edge15']['median'])} & {f2(_a['interior15']['median'])} \\\\")
if D["aggregate"]["dense_baseline"]:
    _a = D["aggregate"]["dense_baseline"]
    tex.append(r"    \midrule")
    tex.append(f"    Dense depth mesh & {_a['tris']['median']:,.0f} & {f1(_a['gap0']['median'])} & {f1(_a['gap15']['median'])} & {f1(_a['edge15']['median'])} & {f2(_a['interior15']['median'])} \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Median over " + str(D["aggregate"]["n_scenes"]) + r" scenes. Percentages are the share of rendered viewport pixels with $\alpha<0.5$ (uncovered) "
    r"under a camera orbit; $\pm15^\circ$ values average the two directions. \emph{Edge} counts uncovered pixels connected to "
    r"the viewport border (the view leaves the layer canvases); \emph{Interior} counts uncovered components that do not touch "
    r"the border (cracks between layers). Edge plus interior equals total in each scene, but the medians in a row need not add up. Inpainting changes texture colour only, so the last "
    r"pipeline row also stands for the pipeline without inpainting. The dense row is a displaced pixel-grid mesh with torn depth "
    r"discontinuities, built from the same depth map.}",
    r"  \label{tab:ablation}", r"\end{table}", "",
]

# Table: ground-truth inpainting
mlabel = {"no_inpaint": "No inpainting", "navier_stokes": "Navier--Stokes", "telea": "Telea"}
# ---- 300-trial ground-truth inpainting study (paper/data/inpaint_ci_study.json): 30 random occluders in each of 10 scenes.
# Trials are nested in scenes, so intervals are computed over the 10 scene means (t, 9 d.f.), not over the 300 pooled trials.
_CI = json.loads((ROOT / "paper" / "data" / "inpaint_ci_study.json").read_text(encoding="utf-8"))
_T9 = 2.2622


def _scene_ci(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    m, sd = float(a.mean()), float(a.std(ddof=1))
    h = _T9 * sd / np.sqrt(len(a))
    return {"n": len(a), "mean": m, "lo": m - h, "hi": m + h}


import numpy as np  # noqa: E402  (used by _scene_ci above at call time)

D["inpaint_ci"] = {"n_scenes": _CI["n_scenes"], "n_placements": _CI["n_placements_per_scene"], "radius_px": _CI["inpaint_radius_px"]}
for _dk, _blk in _CI["by_dilation"].items():
    _ps = _blk["per_scene"]
    _res = {"occluded_pct_mean": _blk["occluded_pct_mean"], "methods": {}, "paired": {}, "pooled_paired": _blk["pooled_300_trials"]["paired_telea_minus_ns"]}
    for _m in mlabel:
        _res["methods"][_m] = {q: _scene_ci([_ps[s]["methods"][_m][q]["mean"] for s in _ps]) for q in ("delta_e76", "psnr_db", "ssim")}
    for _q in ("delta_e76", "psnr_db", "ssim"):
        _res["paired"][_q] = _scene_ci([_ps[s]["methods"]["telea"][_q]["mean"] - _ps[s]["methods"]["navier_stokes"][_q]["mean"] for s in _ps])
    D["inpaint_ci"][_dk] = _res
_GT = RES["aggregates"]["ground_truth_inpainting"] if "aggregates" in RES else None
D["sweeps"] = {k: {lvl: v["aggregate"] for lvl, v in RES["parameter_sweeps"][k].items()} for k in ("epsilon_sweep", "layers_sweep", "ground_layers_sweep")}
D["gt_inpaint_aggregate"] = {m: {k: _GT[m][k] for k in ("delta_e76", "psnr_db", "ssim")} for m in mlabel} if _GT else None
D["gt_inpaint_per_scene_wins"] = {
    "telea_better_dE": sum(1 for s in ALL_SCENES if D["scenes"][s]["gt_inpaint"]["methods"]["telea"]["delta_e76"] < D["scenes"][s]["gt_inpaint"]["methods"]["navier_stokes"]["delta_e76"]),
    "n": len(ALL_SCENES),
}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small",
    r"  \begin{tabular}{@{}lrrr@{}}", r"    \toprule",
    r"    Method & $\Delta E_{76}$ & PSNR (dB) & SSIM \\", r"    \midrule",
]
_c7 = D["inpaint_ci"]["7px"]


def _ci(v: dict, nd: int) -> str:
    return f"{v['mean']:.{nd}f} [{v['lo']:.{nd}f}, {v['hi']:.{nd}f}]".replace("-", "$-$")


for m in ("no_inpaint", "navier_stokes", "telea"):
    g3 = _c7["methods"][m]
    tex.append(f"    {mlabel[m]} & {_ci(g3['delta_e76'], 1)} & {_ci(g3['psnr_db'], 1)} & {_ci(g3['ssim'], 2)} \\\\")
_pd = _c7["paired"]
tex += [
    r"    \midrule",
    f"    Telea $-$ Navier--Stokes & {_ci(_pd['delta_e76'], 2)} & {_ci(_pd['psnr_db'], 2)} & {_ci(_pd['ssim'], 3)} \\\\",
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Recovery of known hidden pixels, mean [95\% interval] over the " + str(D["inpaint_ci"]["n_scenes"]) + r" scenes. "
    r"Each scene contributes " + str(D["inpaint_ci"]["n_placements"]) + r" random dark occluders (a branch-like ellipse plus a blob, "
    + f"{_c7['occluded_pct_mean']:.2f}" + r"\% of the image on average), removed by inpainting after growing the mask by 7\,px, as the pipeline does, with radius 7\,px. "
    r"Scores are computed on the true pixels under the occluders and the intervals use the ten scene means (Student $t$, 9 degrees of freedom). "
    r"Lower $\Delta E_{76}$ and higher PSNR and SSIM are better; the last row is the paired difference.}",
    r"  \label{tab:gt_inpaint}", r"\end{table}", "",
]

# Table: timings
_stage_rows = [("depth_warm", "Depth estimation"), ("segment", "Segmentation"), ("inpaint", "Inpainting"),
               ("vectorize", "Vectorisation"), ("blender_build", "Blender build")]
# one number per scene (that scene's median of five repeats), then median [min, max] over scenes
D["timing_aggregate"] = {key: _agg([D["scenes"][s]["timings"][key]["median"] for s in ALL_SCENES]) for key, _ in _stage_rows}
D["timing_aggregate"]["warm_total"] = _agg([D["scenes"][s]["warm_stage_sum_median"] for s in ALL_SCENES])
# only the first scene processed in the run pays the model load (the others reuse the cached pipeline), so report it alone
D["cold_start_s"] = {"scene": ALL_SCENES[0], "depth_first_call_s": D["scenes"][ALL_SCENES[0]]["timings"]["depth_first_cold"],
                     "depth_first_call_other_scenes_s": [D["scenes"][s]["timings"]["depth_first_cold"] for s in ALL_SCENES[1:]]}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small",
    r"  \begin{tabular}{@{}lr@{}}", r"    \toprule",
    r"    Stage & Seconds \\", r"    \midrule",
]
for key, label in _stage_rows:
    v = D["timing_aggregate"][key]
    tex.append(f"    {label} & {v['median']:.2f} [{v['min']:.2f}, {v['max']:.2f}] \\\\")
_w = D["timing_aggregate"]["warm_total"]
tex += [
    r"    \midrule",
    f"    Total (sum of stage medians) & {_w['median']:.1f} [{_w['min']:.1f}, {_w['max']:.1f}] \\\\",
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{CPU wall-clock time of the full scene pipeline: median [minimum, maximum] over " + str(len(ALL_SCENES)) + r" scenes of each scene's median of five repeats, "
    r"after one discarded warm-up run. The first depth call in a fresh process additionally loads the model; see the text.}",
    r"  \label{tab:timing}", r"\end{table}", "",
]

# Table: props
# Table: parameter sweeps (four scenes; each group varies one parameter from the defaults)
_SW = D["sweeps"]
_n_sw = len(RES["parameter_sweeps"]["scenes_tested"])
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small",
    r"  \begin{tabular}{@{}llrrrr@{}}", r"    \toprule",
    r"    & & & & \multicolumn{2}{c}{Interior} \\", r"    \cmidrule(l){5-6}",
    r"    Parameter & Value & Tris & IoU & $\pm10^\circ$ & $\pm15^\circ$ \\", r"    \midrule",
]
for _e, _v in _SW["epsilon_sweep"].items():
    tex.append(f"    Tolerance $\\varepsilon$ & {float(_e):g} & {_v['total_tris']['median']:,.0f} & {_v['silhouette_iou']['median']:.3f} & -- & -- \\\\")
tex.append(r"    \midrule")
for _l, _v in _SW["layers_sweep"].items():
    tex.append(f"    Layers & {_l} & {_v['total_tris']['median']:,.0f} & -- & {_v['interior_crack_10_pct']['median']:.2f} & {_v['interior_crack_15_pct']['median']:.2f} \\\\")
tex.append(r"    \midrule")
for _g, _v in _SW["ground_layers_sweep"].items():
    tex.append(f"    Ground layers & {_g} & -- & -- & {_v['interior_crack_10_pct']['median']:.2f} & {_v['interior_crack_15_pct']['median']:.2f} \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{One-at-a-time parameter sweeps, median over " + str(_n_sw) + r" scenes (meadow, storm, cave arch, cyber alley); the defaults are $\varepsilon=0.002$, five layers and ground layers off. "
    r"\emph{IoU} is the mean over layers of the intersection over union between the traced polygon and the layer mask. \emph{Interior} is the percentage of the viewport covered by cracks between layers at the given orbit angle. "
    r"The $\varepsilon$ sweep was run without inpainting, which does not change triangle counts.}",
    r"  \label{tab:sweeps}", r"\end{table}", "",
]
D["props_summary"] = {
    "n": len(D["props"]),
    "all_watertight": all(v["watertight"] for v in D["props"].values()),
    "all_zero_boundary": all(v["boundary"] == 0 and v["nonmanifold"] == 0 for v in D["props"].values()),
    "all_pivot_zero": all(all(abs(x) < 1e-6 for x in v["pivot"]) for v in D["props"].values()),
    "collider_tris": sorted({v["collider_tris"] for v in D["props"].values()}),
    "tris_min": min(v["tris"] for v in D["props"].values()),
    "tris_max": max(v["tris"] for v in D["props"].values()),
    "heightmap_warm_range": [min(v["timings"]["heightmap_warm"]["median"] for v in D["props"].values()),
                             max(v["timings"]["heightmap_warm"]["median"] for v in D["props"].values())],
    "build_warm_range": [min(v["timings"]["blender_sculpt_warm"]["median"] for v in D["props"].values()),
                         max(v["timings"]["blender_sculpt_warm"]["median"] for v in D["props"].values())],
    "rembg_range": [min(v["timings"]["rembg_cutout"] for v in D["props"].values() if v["timings"]["rembg_cutout"] > 0),
                    max(v["timings"]["rembg_cutout"] for v in D["props"].values())],
}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{4pt}",
    r"  \begin{tabular}{@{}lrrrrrr@{}}", r"    \toprule",
    r"    Prop & Tris & Collider & Cut-out & Heightfield & Build & GLB (KB) \\", r"    \midrule",
]
for _p, _v in D["props"].items():
    _tm = _v["timings"]
    _cut = "--" if _tm["rembg_cutout"] == 0 else f"{_tm['rembg_cutout']:.0f}"
    tex.append(f"    {_p.capitalize()} & {_v['tris']:,} & {_v['collider_tris']} & {_cut} & {_tm['heightmap_warm']['median']:.1f} & {_tm['blender_sculpt_warm']['median']:.1f} & {_v['glb_kb']:,.0f} \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Relief props at a 2,500-triangle budget. Times are in seconds. \emph{Cut-out} is background removal, a single run that includes "
    r"one-time model loading; the crystal is a procedural image with its own alpha channel and skips it. \emph{Heightfield} and \emph{Build} "
    r"(Blender) are medians of five warm repeats. \emph{Collider} is the triangle count of the convex collider.}",
    r"  \label{tab:props}", r"\end{table}", "",
]

# Table: envelope
angs = [str(int(a)) for a in RES["gt_envelope_angles_deg"]]
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{3.5pt}",
    r"  \begin{tabular}{@{}ll" + "r" * len(angs) + r"@{}}", r"    \toprule",
    "    Mesh & Metric & " + " & ".join(f"${a}^\\circ$" for a in angs) + r" \\",
]
_ENV_NAME = {"boulder": "Boulder", "suzanne": "Suzanne", "torus_arch": "Torus arch", "lantern_mesh": "Lantern", "column": "Column"}
for k in D["envelope"]:
    tex.append(r"    \midrule")
    pa = D["envelope"][k]["per_angle"]
    tex.append(f"    {_ENV_NAME.get(k, k)} & Silhouette IoU & " + " & ".join(f"{pa[a]['silhouette_iou']:.2f}" for a in angs) + r" \\")
    tex.append("     & Depth RMSE (m) & " + " & ".join(f"{pa[a]['depth_rmse_m']:.3f}" for a in angs) + r" \\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Relief props against known meshes. Each mesh is rendered orthographically from the front, reconstructed from that "
    r"single image with the thickness set to the mesh's true depth, then compared with ray-cast silhouettes and depths from a "
    r"perspective camera (50\,mm, 5\,m) orbiting at the listed azimuth. The source image is orthographic and the evaluation "
    r"camera is not, so the $0^\circ$ column is not a perfect score.}",
    r"  \label{tab:envelope}", r"\end{table}", "",
]
# Table: per scene, ours against the dense depth mesh (the evidence behind the medians in the ablation table)
D["perscene"] = {}
for _s in ALL_SCENES:
    _b = RES["scenes"][_s].get("dense_depth_baseline")
    D["perscene"][_s] = {
        "tris_ours": D["scenes"][_s]["tris"]["full"], "tris_dense": _b["total_tris"] if _b else None,
        "total15_ours": D["scenes"][_s]["total_15"]["full"], "total15_dense": _b["gaps_symmetric"]["total_pct"]["15"] if _b else None,
        "int15_ours": D["scenes"][_s]["interior_15"]["full"], "int15_dense": _b["gaps_symmetric"]["interior_pct"]["15"] if _b else None,
    }
D["perscene_summary"] = {
    "n": len(ALL_SCENES),
    "ours_fewer_interior": sum(1 for v in D["perscene"].values() if v["int15_dense"] is not None and v["int15_ours"] < v["int15_dense"]),
    "ours_fewer_total": sum(1 for v in D["perscene"].values() if v["total15_dense"] is not None and v["total15_ours"] < v["total15_dense"]),
    "tri_ratio": _agg([v["tris_dense"] / v["tris_ours"] for v in D["perscene"].values() if v["tris_dense"]]),
}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small",
    r"  \begin{tabular}{@{}lrrrrrr@{}}", r"    \toprule",
    r"    & \multicolumn{2}{c}{Triangles} & \multicolumn{2}{c}{Total $\pm15^\circ$} & \multicolumn{2}{c}{Interior $\pm15^\circ$} \\",
    r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(l){6-7}",
    r"    Scene & Ours & Dense & Ours & Dense & Ours & Dense \\", r"    \midrule",
]
for _s, _v in D["perscene"].items():
    _nm = _s.replace("_", " ").capitalize()
    tex.append(f"    {_nm} & {_v['tris_ours']:,} & {_v['tris_dense']:,} & {f1(_v['total15_ours'])} & {f1(_v['total15_dense'])} & {f2(_v['int15_ours'])} & {f2(_v['int15_dense'])} \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Every scene, our pipeline against the dense depth mesh. Total and Interior are percentages of the viewport that stay uncovered at $\pm15^\circ$ (averaged over both directions), as in Table~\ref{tab:ablation}.}",
    r"  \label{tab:perscene}", r"\end{table}", "",
]
# Table: dense-mesh baseline sweep (paper/data/baseline_sweep.json). Rendered at 4 samples per pixel, so the 256 / 4.5 %
# row differs slightly from the main ablation table (8 samples); the triangle counts are identical.
_BS = json.loads((ROOT / "paper" / "data" / "baseline_sweep.json").read_text(encoding="utf-8"))
_oc = D["aggregate"]["conditions"]["full"]
D["baseline_sweep"] = {}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{3.2pt}",
    r"  \begin{tabular}{@{}rrrrrrrr@{}}", r"    \toprule",
    r"    & & & & \multicolumn{1}{c}{$0^\circ$} & \multicolumn{2}{c}{$\pm15^\circ$} & \\",
    r"    \cmidrule(lr){5-5} \cmidrule(lr){6-7}",
    r"    Grid & Tear & Tris & $\times$ ours & Total & Total & Interior & Ours lower \\", r"    \midrule",
    f"    ours & -- & {_oc['tris']['median']:,.0f} & 1.0 & {f1(_oc['gap0']['median'])} & {f1(_oc['gap15']['median'])} & {f2(_oc['interior15']['median'])} & -- \\\\",
]
_prev_w = None
for _k, _c in _BS["combinations"].items():
    _a = _c["aggregate"]
    _w = _c["grid_w"]
    if _prev_w is not None and _w != _prev_w:
        tex.append(r"    \midrule")
    _prev_w = _w
    _wins = _a["ours_wins_interior_15_count"]
    D["baseline_sweep"][_k] = {"grid": _w, "tear_pct": _c["tear_threshold_pct"], "tris": _a["total_tris"]["median"],
                               "ratio": _a["tri_ratio_vs_ours"], "gap0": _a["total_gap_0"]["median"], "gap15": _a["total_gap_15"]["median"],
                               "int15": _a["interior_gap_15"]["median"], "wins": _wins}
    tex.append(f"    {_w}$\\times${round(_w * 9 / 16)} & {_c['tear_threshold_pct']:g}\\% & {_a['total_tris']['median']:,.0f} & {_a['tri_ratio_vs_ours']['median']:.1f} & "
               f"{f1(_a['total_gap_0']['median'])} & {f1(_a['total_gap_15']['median'])} & {f2(_a['interior_gap_15']['median'])} & {_wins}/10 \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{The dense depth mesh at three grid sizes and three tearing thresholds (share of the depth span), median over the ten scenes; percentages are the uncovered share of the viewport as in Table~\ref{tab:ablation}. "
    r"The ratio column is the dense mesh's triangle count divided by ours, and the last column counts the scenes in which ours leaves fewer interior cracks at $\pm15^\circ$. "
    r"These renders used 4 samples per pixel instead of 8, so the $256\times144$, 4.5\% row differs slightly from Table~\ref{tab:ablation}.}",
    r"  \label{tab:basesweep}", r"\end{table}", "",
]

# Table: three public-domain paintings, run separately from the ten scenes (paper/data/public_domain_eval.json)
_PD = json.loads((ROOT / "paper" / "data" / "public_domain_eval.json").read_text(encoding="utf-8"))
_pdn = {"sierra_nevada": "Sierra Nevada", "the_oxbow": "The Oxbow", "wanderer_fog": "Wanderer"}
D["public_domain"] = {}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{3.5pt}",
    r"  \begin{tabular}{@{}lrrrrrrr@{}}", r"    \toprule",
    r"    & & \multicolumn{2}{c}{Triangles} & \multicolumn{2}{c}{Total $\pm15^\circ$} & \multicolumn{2}{c}{Interior $\pm15^\circ$} \\",
    r"    \cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(l){7-8}",
    r"    Painting & Size & Ours & Dense & Ours & Dense & Ours & Dense \\", r"    \midrule",
]
for _k, _v in _PD["paintings"].items():
    _o, _d = _v["ours"], _v["dense_depth_baseline"]
    _go, _gd = _o["gaps_symmetric"]["15"], _d["gaps_symmetric"]["15"]
    _sz = _v["metadata"]["size"]
    D["public_domain"][_k] = {"size": _sz, "tris_ours": _o["total_tris"], "tris_dense": _d["total_tris"],
                              "total15_ours": _go["total_gap_pct"], "total15_dense": _gd["total_gap_pct"],
                              "int15_ours": _go["interior_gap_pct"], "int15_dense": _gd["interior_gap_pct"],
                              "int10_ours": _o["gaps_symmetric"]["10"]["interior_gap_pct"], "int10_dense": _d["gaps_symmetric"]["10"]["interior_gap_pct"],
                              "total0_ours": _o["gaps_symmetric"]["0"]["total_gap_pct"], "total0_dense": _d["gaps_symmetric"]["0"]["total_gap_pct"],
                              "post_depth_s": _o["timings_s"]["total_post_depth"]}
    tex.append(f"    {_pdn[_k]} & ${_sz[0]}\\times{_sz[1]}$ & {_o['total_tris']:,} & {_d['total_tris']:,} & {f1(_go['total_gap_pct'])} & {f1(_gd['total_gap_pct'])} & {f2(_go['interior_gap_pct'])} & {f2(_gd['interior_gap_pct'])} \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Three public-domain paintings, run separately from the ten generated scenes and not part of any median in this article. Uncovered shares are percentages of the viewport at $\pm15^\circ$, as in Table~\ref{tab:ablation}.}",
    r"  \label{tab:pd}", r"\end{table}", "",
]

# Table: height-field ablation on the five reference meshes (paper/data/heightfield_ablation.json)
_HA = json.loads((ROOT / "paper" / "data" / "heightfield_ablation.json").read_text(encoding="utf-8"))
_hv = [("distance_only", "Silhouette only, $h=p$"), ("hybrid_60_40", "Blend (default), $0.6\\,p+0.4\\,R\\sqrt{p}$"),
       ("depth_tapered", "Depth, tapered, $R\\sqrt{p}$"), ("depth_raw", "Depth, untapered, $R$")]
D["hf_ablation"] = {"aggregates": {k: {"mean90": _HA["aggregates"][k]["mean_over_5_meshes_0_to_90"], "median90": _HA["aggregates"][k]["median_over_5_meshes_0_to_90"]} for k, _ in _hv}}
D["hf_ablation"]["hybrid_better_than_distance"] = {
    "rmse": sum(1 for m in _HA["per_mesh"].values() if m["variants"]["hybrid_60_40"]["mean_0_to_90"]["depth_rmse_m"] < m["variants"]["distance_only"]["mean_0_to_90"]["depth_rmse_m"]),
    "iou": sum(1 for m in _HA["per_mesh"].values() if m["variants"]["hybrid_60_40"]["mean_0_to_90"]["silhouette_iou"] > m["variants"]["distance_only"]["mean_0_to_90"]["silhouette_iou"]),
}
tex += [
    r"\begin{table}[t]", r"  \centering", r"  \small",
    r"  \begin{tabular}{@{}lrrrr@{}}", r"    \toprule",
    r"    & \multicolumn{2}{c}{Mean over meshes} & \multicolumn{2}{c}{Median over meshes} \\",
    r"    \cmidrule(lr){2-3} \cmidrule(l){4-5}",
    r"    Height rule & IoU & Depth error (m) & IoU & Depth error (m) \\", r"    \midrule",
]
for _k, _nm in _hv:
    _m, _d = _HA["aggregates"][_k]["mean_over_5_meshes_0_to_90"], _HA["aggregates"][_k]["median_over_5_meshes_0_to_90"]
    tex.append(f"    {_nm} & {_m['silhouette_iou']:.3f} & {_m['depth_rmse_m']:.3f} & {_d['silhouette_iou']:.3f} & {_d['depth_rmse_m']:.3f} \\\\")
tex += [
    r"    \bottomrule", r"  \end{tabular}",
    r"  \caption{Four height rules on the five reference meshes, scored as in Figure~\ref{fig:envelope} and averaged over azimuths from $0^\circ$ to $90^\circ$. $p$ is the silhouette profile and $R$ the estimated depth relief. The relief is estimated from untextured grey renders of the meshes.}",
    r"  \label{tab:hfab}", r"\end{table}", "",
]

# written after the table code because several derived summaries (aggregates, per-scene comparison, props) are computed there
(ROOT / "paper" / "data" / "derived_metrics.json").write_text(json.dumps(D, indent=1), encoding="utf-8")
(ROOT / "paper" / "latex" / "tables_generated.tex").write_text("\n".join(tex), encoding="utf-8")
# one file per table so each sits next to the text that discusses it (JCGT exemplars distribute tables)
_blocks = [b + "\\end{table}\n" for b in "\n".join(tex).split("\\end{table}") if "\\begin{table}" in b]
for _name, _blk in zip(("ablation", "gt_inpaint", "timing", "sweeps", "props", "envelope", "perscene", "basesweep", "pd", "hfab"), _blocks):
    (ROOT / "paper" / "latex" / f"tab_{_name}.tex").write_text(_blk.split("\\begin{table}", 1)[1].join(["\\begin{table}", ""]), encoding="utf-8")

# ------------------------------------------------------------------ cheat sheet
print("=== derived (per scene) ===")
for s in SCENES:
    d = D["scenes"][s]
    print(f"[{s}] tris={d['tris']}  edge_share@15={d['edge_share_15_pct']:.1f}%  border_slope={d['border_slope_pp_per_deg']:.3f} pp/deg")
    print(f"   fill@0: raw={d['fill_total_0']['raw']:.2f} -> frustum_nodilate={d['fill_total_0']['frustum_nodilate']:.2f} -> +dil={d['fill_total_0']['frustum_only']:.2f}")
    print(f"   interior@15: nodil={d['interior_15']['frustum_nodilate']:.3f} dil={d['interior_15']['frustum_only']:.3f}; dilation reduction %: " + ", ".join(f"{a}:{v:.0f}" for a, v in d["dilation_interior_reduction_pct"].items()))
    print(f"   inpaint changes coverage? {d['inpaint_changes_gap']}; telea-ns dE={d['telea_minus_ns_dE']:.2f} psnr={d['telea_minus_ns_psnr']:.2f}; telea dE reduction vs none={d['telea_dE_reduction_vs_none_pct']:.0f}%")
    print(f"   warm sum of medians={d['warm_stage_sum_median']:.2f}  cold depth={d['timings']['depth_first_cold']}  rss={d['peak_rss_mb']}")
print("determinism:", D["determinism"])
print("props:", {k: (v['tris'], v['boundary'], v['nonmanifold'], v['dims'], v['pivot']) for k, v in D["props"].items()})
print("environment keys:", list(D["environment"].keys()))
print("packages:", {k: v for k, v in D["environment"].get("packages", {}).items()})
