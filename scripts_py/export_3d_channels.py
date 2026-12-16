"""Export watertight 3D channel STLs (H=0.25m) and run solid-wall 3D OpenFOAM (simpleFoam) validation."""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import contourpy
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label

from openfoam_io import REPO_ROOT, get_openfoam_env

RESULTS_DIR = REPO_ROOT / "results"
CAD_DIR = RESULTS_DIR / "cad_3d"
H_DEPTH = 0.25
NU = 0.002  # U_in=1.0, D=0.2 => Re = 100.0


def _polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _rdp_open(pts: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification for an open polyline."""
    if len(pts) <= 2:
        return pts
    p0 = pts[0]
    p1 = pts[-1]
    vec = p1 - p0
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-12:
        dists = np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])
    else:
        dists = np.abs(vec[0] * (p0[1] - pts[:, 1]) - (p0[0] - pts[:, 0]) * vec[1]) / norm
    idx = int(np.argmax(dists[1:-1])) + 1
    if dists[idx] > tol:
        left = _rdp_open(pts[: idx + 1], tol)
        right = _rdp_open(pts[idx:], tol)
        return np.vstack([left[:-1], right])
    return np.vstack([p0, p1])


def _chaikin_open(pts: np.ndarray, n_iters: int = 1) -> np.ndarray:
    """Corner-cutting smoothing for an open wall polyline (endpoints fixed)."""
    cur = pts
    for _ in range(n_iters):
        if len(cur) < 3:
            break
        out = [cur[0]]
        for i in range(len(cur) - 1):
            p, q = cur[i], cur[i + 1]
            if i > 0:
                out.append(0.75 * p + 0.25 * q)
            if i + 1 < len(cur) - 1:
                out.append(0.25 * p + 0.75 * q)
        out.append(cur[-1])
        cur = np.array(out, dtype=np.float64)
    return cur


def _classify_edge(geom: str, p0: np.ndarray, p1: np.ndarray) -> str:
    """Classify a polygon segment (p0 -> p1) as 'inlet', 'outlet', or 'walls'."""
    xm = 0.5 * (p0[0] + p1[0])
    ym = 0.5 * (p0[1] + p1[1])
    eps = 2e-3
    if geom == "pipe_bend_2d":
        if abs(p0[0]) < eps and abs(p1[0]) < eps and 0.69 < ym < 0.91:
            return "inlet"
        if abs(p0[1]) < eps and abs(p1[1]) < eps and 0.69 < xm < 0.91:
            return "outlet"
    elif geom == "double_pipe_2d":
        if abs(p0[0]) < eps and abs(p1[0]) < eps and (0.14 < ym < 0.36 or 0.64 < ym < 0.86):
            return "inlet"
        if abs(p0[0] - 1.5) < eps and abs(p1[0] - 1.5) < eps and (0.14 < ym < 0.36 or 0.64 < ym < 0.86):
            return "outlet"
    return "walls"


def _extract_channel_polygons(
    geom: str, x_bin: np.ndarray, lx: float, ly: float
) -> List[Tuple[np.ndarray, List[str]]]:
    """Convert a 2D binary voxel grid into clean, smooth CCW channel polygon(s) with exact port edges."""
    nx, ny = x_bin.shape

    # Keep only fluid components touching at least one port
    lbl, n_comp = label(x_bin)
    keep = np.zeros_like(x_bin, dtype=bool)
    for cid in range(1, n_comp + 1):
        comp = lbl == cid
        if np.any(comp[0, :]):
            keep |= comp
    xf = keep.astype(np.float64)

    # Upsample 10x + light Gaussian smooth to turn staircase walls into smooth physical channels
    k = 10
    fnx, fny = nx * k, ny * k
    up = np.kron(xf, np.ones((k, k), dtype=np.float64))
    smooth = gaussian_filter(up, sigma=2.2, mode="nearest")

    dx = lx / fnx
    dy = ly / fny
    # Enforce clean port entry stubs inside the first/last 2 fine cells so port widths match D = 0.20 m cleanly
    ys_f = (np.arange(fny) + 0.5) * dy
    xs_f = (np.arange(fnx) + 0.5) * dx
    if geom == "pipe_bend_2d":
        in_y = (ys_f >= 0.7) & (ys_f <= 0.9)
        out_x = (xs_f >= 0.7) & (xs_f <= 0.9)
        smooth[:2, :] = np.where(in_y[None, :], 1.0, 0.0)
        smooth[:, :2] = np.where(out_x[:, None], 1.0, 0.0)
        # Ensure upper/right outer walls do not accidentally cross out of domain
        smooth[-1, :] = 0.0
        smooth[:, -1] = 0.0
    elif geom == "double_pipe_2d":
        p_y = ((ys_f >= 0.15) & (ys_f <= 0.35)) | ((ys_f >= 0.65) & (ys_f <= 0.85))
        smooth[:2, :] = np.where(p_y[None, :], 1.0, 0.0)
        smooth[-2:, :] = np.where(p_y[None, :], 1.0, 0.0)
        smooth[:, :1] = 0.0
        smooth[:, -1:] = 0.0

    # Pad with zeros outside [0, lx] x [0, ly] at 0 boundary coordinate so the 0.5 contour closes cleanly on ports
    grid = np.zeros((fnx + 2, fny + 2), dtype=np.float64)
    grid[1:-1, 1:-1] = smooth
    gx = np.concatenate([[0.0], xs_f, [lx]])
    gy = np.concatenate([[0.0], ys_f, [ly]])

    # contour_generator expects Z shaped (ny_pts, nx_pts) matching X[ix], Y[iy]
    cg = contourpy.contour_generator(x=gx, y=gy, z=grid.T)
    lines = cg.lines(0.5)

    polys: List[Tuple[np.ndarray, List[str]]] = []
    for raw in lines:
        if len(raw) < 6:
            continue
        pts = raw[:-1].copy() if np.allclose(raw[0], raw[-1], atol=1e-7) else raw.copy()
        if abs(_polygon_area(pts)) < 0.02:
            continue
        # Ensure CCW orientation
        if _polygon_area(pts) < 0.0:
            pts = pts[::-1].copy()

        # Snap domain-boundary vertices cleanly onto exact [0, lx] x [0, ly] and port endpoints
        snap_tol = max(dx, dy) * 0.65
        pts[np.abs(pts[:, 0]) < snap_tol, 0] = 0.0
        pts[np.abs(pts[:, 0] - lx) < snap_tol, 0] = lx
        pts[np.abs(pts[:, 1]) < snap_tol, 1] = 0.0
        pts[np.abs(pts[:, 1] - ly) < snap_tol, 1] = ly

        # Snap near exact port corner coordinates so port width is strictly 0.20 m
        if geom == "pipe_bend_2d":
            for py in (0.7, 0.9):
                m = (pts[:, 0] == 0.0) & (np.abs(pts[:, 1] - py) < 0.015)
                pts[m, 1] = py
            for px in (0.7, 0.9):
                m = (pts[:, 1] == 0.0) & (np.abs(pts[:, 0] - px) < 0.015)
                pts[m, 0] = px
        elif geom == "double_pipe_2d":
            for py in (0.15, 0.35, 0.65, 0.85):
                m_in = (pts[:, 0] == 0.0) & (np.abs(pts[:, 1] - py) < 0.015)
                pts[m_in, 1] = py
                m_out = (pts[:, 0] == lx) & (np.abs(pts[:, 1] - py) < 0.015)
                pts[m_out, 1] = py

        # Deduplicate consecutive close vertices
        dedup = [pts[0]]
        for p in pts[1:]:
            if np.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 1e-5:
                dedup.append(p)
        pts = np.array(dedup, dtype=np.float64)
        if np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) <= 1e-5:
            pts = pts[:-1]

        # Rotate polygon so index 0 starts at a wall/port transition (if any)
        n_v = len(pts)
        edge_types = [_classify_edge(geom, pts[i], pts[(i + 1) % n_v]) for i in range(n_v)]
        start_idx = 0
        for i in range(n_v):
            if edge_types[i] != edge_types[(i - 1) % n_v]:
                start_idx = i
                break
        pts = np.roll(pts, -start_idx, axis=0)
        edge_types = edge_types[start_idx:] + edge_types[:start_idx]

        # Group contiguous edges of the same type; simplify & smooth wall polylines only
        groups: List[Tuple[str, int, int]] = []
        i = 0
        while i < n_v:
            etype = edge_types[i]
            j = i + 1
            while j < n_v and edge_types[j] == etype:
                j += 1
            groups.append((etype, i, j))
            i = j

        new_pts: List[np.ndarray] = []
        new_edges: List[str] = []
        for etype, i0, i1 in groups:
            seg = np.vstack([pts[i0:i1], pts[i1 % n_v : (i1 % n_v) + 1]])
            if etype in ("inlet", "outlet"):
                # Replace port run with exact single straight segment p_start -> p_end
                new_pts.append(seg[0])
                new_edges.append(etype)
            else:
                simp = _rdp_open(seg, tol=0.0025)
                sm = _chaikin_open(simp, n_iters=1)
                # Ensure consecutive points aren't too tiny
                filtered = [sm[0]]
                for p in sm[1:-1]:
                    if np.hypot(p[0] - filtered[-1][0], p[1] - filtered[-1][1]) > 0.004:
                        filtered.append(p)
                if len(filtered) > 1 and np.hypot(sm[-1, 0] - filtered[-1][0], sm[-1, 1] - filtered[-1][1]) <= 0.004:
                    filtered.pop()
                for p in filtered:
                    new_pts.append(p)
                    new_edges.append("walls")

        final_pts = np.array(new_pts, dtype=np.float64)
        # Clip safely inside [0, lx] x [0, ly]
        final_pts[:, 0] = np.clip(final_pts[:, 0], 0.0, lx)
        final_pts[:, 1] = np.clip(final_pts[:, 1], 0.0, ly)
        polys.append((final_pts, new_edges))

    return polys


def _build_gmsh_and_stl(
    name: str,
    geom: str,
    x_bin: np.ndarray,
    lx: float,
    ly: float,
    case_dir: Path,
    stl_path: Path,
) -> Dict[str, object]:
    """Generate Gmsh 3D volume mesh (.msh v2) and exact multi-solid watertight ASCII STL."""
    polys = _extract_channel_polygons(geom, x_bin, lx, ly)
    assert len(polys) >= 1, f"No polygons extracted for {name}"

    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    geo_path = case_dir / "channel.geo"
    msh_path = case_dir / "channel.msh"

    lines: List[str] = [
        'SetFactory("Built-in");',
        "lc = 0.020;",
    ]
    pt_id = 1
    line_id = 1
    loop_id = 1
    surf_id = 1

    inlet_surfs: List[str] = []
    outlet_surfs: List[str] = []
    wall_surfs: List[str] = []
    vol_ids: List[str] = []

    # Pass 1: define all 2D Points, Lines, Curve Loops, and Plane Surfaces before any Extrude
    # so Gmsh Built-in auto-generated extruded entity tags never collide with explicit tags.
    poly_edge_types: List[List[str]] = []
    poly_surf_ids: List[int] = []
    for p_idx, (pts, edge_types) in enumerate(polys):
        n_v = len(pts)
        p_ids: List[int] = []
        for x, y in pts:
            lines.append(f"Point({pt_id}) = {{{x:.10f}, {y:.10f}, 0.0, lc}};")
            p_ids.append(pt_id)
            pt_id += 1
        l_ids: List[int] = []
        for i in range(n_v):
            lines.append(f"Line({line_id}) = {{{p_ids[i]}, {p_ids[(i + 1) % n_v]}}};")
            l_ids.append(line_id)
            line_id += 1
        lines.append(f"Curve Loop({loop_id}) = {{{', '.join(str(x) for x in l_ids)}}};")
        lines.append(f"Plane Surface({surf_id}) = {{{loop_id}}};")
        wall_surfs.append(str(surf_id))  # z = 0 cap
        poly_surf_ids.append(surf_id)
        poly_edge_types.append(edge_types)
        loop_id += 1
        surf_id += 1

    # Pass 2: Extrude all 2D surfaces into 3D volumes
    for p_idx, (s_id, edge_types) in enumerate(zip(poly_surf_ids, poly_edge_types)):
        lines.append(
            f"out_{p_idx}[] = Extrude {{0, 0, {H_DEPTH:.6f}}} {{ Surface{{{s_id}}}; Layers{{12}}; Recombine; }};"
        )
        wall_surfs.append(f"out_{p_idx}[0]")  # z = H cap
        vol_ids.append(f"out_{p_idx}[1]")
        for i, etype in enumerate(edge_types):
            s_expr = f"out_{p_idx}[{2 + i}]"
            if etype == "inlet":
                inlet_surfs.append(s_expr)
            elif etype == "outlet":
                outlet_surfs.append(s_expr)
            else:
                wall_surfs.append(s_expr)

    lines.append(f'Physical Surface("inlet") = {{{", ".join(inlet_surfs)}}};')
    lines.append(f'Physical Surface("outlet") = {{{", ".join(outlet_surfs)}}};')
    lines.append(f'Physical Surface("walls") = {{{", ".join(wall_surfs)}}};')
    lines.append(f'Physical Volume("fluid") = {{{", ".join(vol_ids)}}};')

    geo_path.write_text("\n".join(lines) + "\n")

    gmsh_bin = shutil.which("gmsh") or str(Path.home() / "opt" / "cfd-oim-env" / "bin" / "gmsh")
    subprocess.run(
        [gmsh_bin, str(geo_path), "-3", "-format", "msh2", "-o", str(msh_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    # Parse Gmsh MSH v2 ASCII to emit an exact, zero-crack multi-solid ASCII STL matching the 3D mesh
    msh_lines = msh_path.read_text().splitlines()
    phys_id_to_name: Dict[int, str] = {}
    nodes: Dict[int, np.ndarray] = {}
    # Store triangles grouped by patch name
    patch_tris: Dict[str, List[Tuple[int, int, int]]] = {"inlet": [], "outlet": [], "walls": []}

    i = 0
    n_lines = len(msh_lines)
    while i < n_lines:
        ln = msh_lines[i].strip()
        if ln == "$PhysicalNames":
            count = int(msh_lines[i + 1].strip())
            for j in range(count):
                parts = msh_lines[i + 2 + j].strip().split()
                dim = int(parts[0])
                pid = int(parts[1])
                pname = parts[2].strip('"')
                if dim == 2:
                    phys_id_to_name[pid] = pname
            i += 2 + count
        elif ln == "$Nodes":
            count = int(msh_lines[i + 1].strip())
            for j in range(count):
                parts = msh_lines[i + 2 + j].split()
                nodes[int(parts[0])] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            i += 2 + count
        elif ln == "$Elements":
            count = int(msh_lines[i + 1].strip())
            for j in range(count):
                parts = [int(v) for v in msh_lines[i + 2 + j].split()]
                etype = parts[1]
                ntags = parts[2]
                pid = parts[3] if ntags >= 1 else -1
                if pid not in phys_id_to_name:
                    continue
                pname = phys_id_to_name[pid]
                conn = parts[3 + ntags :]
                if etype == 2:  # 3-node triangle
                    patch_tris[pname].append((conn[0], conn[1], conn[2]))
                elif etype == 3:  # 4-node quad -> split consistently along min global vertex id
                    n0, n1, n2, n3 = conn
                    if min(n0, n2) < min(n1, n3):
                        patch_tris[pname].append((n0, n1, n2))
                        patch_tris[pname].append((n0, n2, n3))
                    else:
                        patch_tris[pname].append((n0, n1, n3))
                        patch_tris[pname].append((n1, n2, n3))
            i += 2 + count
        else:
            i += 1

    # Orient all triangles outward relative to each poly's interior, and verify closed watertight manifold
    # Use global node-id canonical winding check + signed volume check
    # Compute vertex normals / signed volume per component
    all_tris: List[Tuple[str, Tuple[int, int, int]]] = []
    for pname in ("inlet", "outlet", "walls"):
        for t in patch_tris[pname]:
            all_tris.append((pname, t))

    # Build directed edge lookup to orient connected components consistently
    tri_nodes = [list(t) for _, t in all_tris]
    edge_to_tris: Dict[Tuple[int, int], List[int]] = {}
    for idx, t in enumerate(tri_nodes):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            ekey = (min(a, b), max(a, b))
            edge_to_tris.setdefault(ekey, []).append(idx)

    # Check manifoldness: every undirected edge must belong to exactly 2 triangles
    bad_edges = sum(1 for lst in edge_to_tris.values() if len(lst) != 2)
    if bad_edges != 0:
        raise RuntimeError(f"Non-watertight surface in {name}: {bad_edges} edges != 2 incident triangles")

    # BFS orientation per closed shell, then flip entire shell if signed volume < 0
    visited = [False] * len(tri_nodes)
    for start_t in range(len(tri_nodes)):
        if visited[start_t]:
            continue
        shell = [start_t]
        visited[start_t] = True
        queue = [start_t]
        while queue:
            cur = queue.pop()
            tc = tri_nodes[cur]
            for a, b in ((tc[0], tc[1]), (tc[1], tc[2]), (tc[2], tc[0])):
                ekey = (min(a, b), max(a, b))
                for nb in edge_to_tris[ekey]:
                    if visited[nb]:
                        continue
                    tn = tri_nodes[nb]
                    # In consistent outward orientation, shared edge must appear in opposite order (b, a) in nb
                    nb_dirs = ((tn[0], tn[1]), (tn[1], tn[2]), (tn[2], tn[0]))
                    if (a, b) in nb_dirs:
                        # Same direction => flip tn
                        tri_nodes[nb] = [tn[0], tn[2], tn[1]]
                    visited[nb] = True
                    queue.append(nb)
                    shell.append(nb)
        # Signed volume of this closed shell
        svol = 0.0
        for ti in shell:
            v0, v1, v2 = nodes[tri_nodes[ti][0]], nodes[tri_nodes[ti][1]], nodes[tri_nodes[ti][2]]
            svol += float(np.dot(v0, np.cross(v1, v2))) / 6.0
        if svol < 0.0:
            for ti in shell:
                tn = tri_nodes[ti]
                tri_nodes[ti] = [tn[0], tn[2], tn[1]]

    # Emit clean multi-solid ASCII STL
    CAD_DIR.mkdir(parents=True, exist_ok=True)
    patch_areas = {"inlet": 0.0, "outlet": 0.0, "walls": 0.0}
    stl_out: List[str] = []
    offset = 0
    for pname in ("inlet", "outlet", "walls"):
        cnt = len(patch_tris[pname])
        stl_out.append(f"solid {pname}")
        for idx in range(offset, offset + cnt):
            i0, i1, i2 = tri_nodes[idx]
            p0, p1, p2 = nodes[i0], nodes[i1], nodes[i2]
            cr = np.cross(p1 - p0, p2 - p0)
            norm_len = float(np.linalg.norm(cr))
            patch_areas[pname] += 0.5 * norm_len
            nvec = cr / norm_len if norm_len > 1e-15 else np.array([0.0, 0.0, 1.0])
            stl_out.append(f"  facet normal {nvec[0]:.8e} {nvec[1]:.8e} {nvec[2]:.8e}")
            stl_out.append("    outer loop")
            stl_out.append(f"      vertex {p0[0]:.8f} {p0[1]:.8f} {p0[2]:.8f}")
            stl_out.append(f"      vertex {p1[0]:.8f} {p1[1]:.8f} {p1[2]:.8f}")
            stl_out.append(f"      vertex {p2[0]:.8f} {p2[1]:.8f} {p2[2]:.8f}")
            stl_out.append("    endloop")
            stl_out.append("  endfacet")
        stl_out.append(f"endsolid {pname}")
        offset += cnt
    stl_path.write_text("\n".join(stl_out) + "\n")

    # Run OpenFOAM surfaceCheck on the STL (and clean any .vtp/.obj side files emitted next to the STL)
    env = get_openfoam_env()
    sc = subprocess.run(
        ["surfaceCheck", str(stl_path)],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
    )
    for ext in ("*.vtp", "*.obj"):
        for side_f in CAD_DIR.glob(f"{stl_path.stem}{ext[1:]}"):
            side_f.unlink()
        for side_f in CAD_DIR.glob(f"{stl_path.stem}_*{ext[1:]}"):
            side_f.unlink()
    return {
        "n_polygons": len(polys),
        "n_triangles": len(tri_nodes),
        "bad_edges": bad_edges,
        "inlet_area_m2": patch_areas["inlet"],
        "outlet_area_m2": patch_areas["outlet"],
        "walls_area_m2": patch_areas["walls"],
        "surfaceCheck_rc": sc.returncode,
        "surfaceCheck_tail": sc.stdout[-400:],
    }


def _controldict_text() -> str:
    return """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         5000;
deltaT          1;
writeControl    timeStep;
writeInterval   5000;
purgeWrite      1;
writeFormat     ascii;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{
    totalP
    {
        type            pressure;
        libs            (fieldFunctionObjects);
        mode            total;
        rho             rhoInf;
        rhoInf          1.0;
        p               p;
        U               U;
        result          pTotal;
        writeControl    writeTime;
        writeFields     false;
    }
    inletStats
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             true;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       areaAverage;
        fields          (p U);
    }
    outletStats
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             true;
        writeFields     false;
        regionType      patch;
        name            outlet;
        operation       areaAverage;
        fields          (p U);
    }
    inletP0
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             true;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       weightedAverage;
        weightField     phi;
        fields          (pTotal);
    }
    outletP0
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             true;
        writeFields     false;
        regionType      patch;
        name            outlet;
        operation       weightedAverage;
        weightField     phi;
        fields          (pTotal);
    }
    inletFlux
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             true;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       sum;
        fields          (phi);
    }
    outletFlux
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             true;
        writeFields     false;
        regionType      patch;
        name            outlet;
        operation       sum;
        fields          (phi);
    }
    midPlaneSample
    {
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p U);
        interpolationScheme cellPoint;
        surfaces
        {
            zMid
            {
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {
                    point   (0.5 0.5 0.125);
                    normal  (0 0 1);
                }
                interpolate true;
            }
        }
    }
}
"""


def _parse_simplefoam_residuals(stdout_text: str) -> Tuple[float, float, str]:
    """Extract final-iteration initial residuals for p and max(Ux, Uy, Uz) and convergence status."""
    import re
    p_res = float("nan")
    u_res = 0.0
    converged = "SIMPLE solution converged" in stdout_text
    # Slice last Time = block
    last_t = stdout_text.rfind("Time = ")
    tail = stdout_text[last_t:] if last_t >= 0 else stdout_text
    for var in ("Ux", "Uy", "Uz"):
        m = re.findall(rf"Solving for {var},\s+Initial residual\s*=\s*([0-9eE.+\-]+)", tail)
        if m:
            u_res = max(u_res, float(m[-1]))
    mp = re.findall(r"Solving for p,\s+Initial residual\s*=\s*([0-9eE.+\-]+)", tail)
    if mp:
        p_res = float(mp[-1])
    if not mp and u_res == 0.0:
        u_res = float("nan")
    status = "converged_1e-6" if converged else (f"max_iter_p={p_res:.2e}_U={u_res:.2e}")
    return p_res, u_res, status


def _collect_3d_metrics(
    name: str,
    geom: str,
    method: str,
    work_dir: Path,
    stl_path: Path,
    env: Dict[str, str],
    wall_s: float,
    simple_iters: int,
    final_p_res: float = float("nan"),
    final_u_res: float = float("nan"),
    convergence_status: str = "converged_1e-6",
) -> Dict[str, object]:
    """Collect checkMesh, surfaceCheck, patch fluxes, pTotal, J_3D, and midplane slice."""
    cm = subprocess.run(["checkMesh"], cwd=work_dir, env=env, check=True, capture_output=True, text=True)
    if "Mesh OK." not in cm.stdout:
        raise RuntimeError(f"checkMesh failed for {name}:\n{cm.stdout[-1200:]}")
    n_cells_3d = 0
    max_non_ortho = 0.0
    for ln in cm.stdout.splitlines():
        if ln.strip().startswith("cells:"):
            n_cells_3d = int(ln.split(":")[1].strip())
        if "Mesh non-orthogonality Max:" in ln:
            parts = ln.split("Max:")[1].split()
            max_non_ortho = float(parts[0])

    # Inspect STL triangle & patch area stats via surfaceCheck
    sc = subprocess.run(["surfaceCheck", str(stl_path)], cwd="/tmp", env=env, capture_output=True, text=True)
    for ext in ("*.vtp", "*.obj"):
        for side_f in CAD_DIR.glob(f"{stl_path.stem}{ext[1:]}"):
            side_f.unlink()
        for side_f in CAD_DIR.glob(f"{stl_path.stem}_*{ext[1:]}"):
            side_f.unlink()
    n_tris = 0
    stl_closed = "Surface is closed" in sc.stdout
    for ln in sc.stdout.splitlines():
        if ln.strip().startswith("Triangles"):
            n_tris = int(ln.split(":")[1].split()[0])

    # Compute exact patch areas directly from ASCII STL solids
    patch_areas = {"inlet": 0.0, "outlet": 0.0, "walls": 0.0}
    cur_solid = None
    verts: List[np.ndarray] = []
    for ln in stl_path.read_text().splitlines():
        s = ln.strip()
        if s.startswith("solid "):
            cur_solid = s.split(None, 1)[1]
        elif s.startswith("vertex ") and cur_solid in patch_areas:
            verts.append(np.array([float(v) for v in s.split()[1:4]], dtype=np.float64))
            if len(verts) == 3:
                patch_areas[cur_solid] += 0.5 * float(np.linalg.norm(np.cross(verts[1] - verts[0], verts[2] - verts[0])))
                verts.clear()

    pp_dir = work_dir / "postProcessing"

    def _read_last_sfv(fo_name: str) -> List[str]:
        f = sorted((pp_dir / fo_name).glob("*/surfaceFieldValue.dat"))[-1]
        last = [ln for ln in f.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")][-1]
        return last.split()[1:]

    p_in_avg = float(_read_last_sfv("inletStats")[0])
    p_out_avg = float(_read_last_sfv("outletStats")[0])
    p0_in_avg = float(_read_last_sfv("inletP0")[0])
    p0_out_avg = float(_read_last_sfv("outletP0")[0])
    q_in = -float(_read_last_sfv("inletFlux")[0])
    q_out = float(_read_last_sfv("outletFlux")[0])

    # Exact power loss integral J_3D = -integral_{inlet U outlet} (p + 0.5*|U|^2) * phi dS
    j_3d = q_in * p0_in_avg - q_out * p0_out_avg
    mass_err_pct = abs(q_in - q_out) / max(abs(q_in), 1e-12) * 100.0

    mid_dir = sorted((pp_dir / "midPlaneSample").iterdir(), key=lambda d: int(d.name))[-1]
    raw_u = np.loadtxt(mid_dir / "U_zMid.raw", comments="#")
    raw_p = np.loadtxt(mid_dir / "p_zMid.raw", comments="#")

    return {
        "row": {
            "design_name": name,
            "geometry": geom,
            "method": method,
            "Re": 100,
            "H_depth_m": H_DEPTH,
            "n_cells_3d": n_cells_3d,
            "n_stl_triangles": n_tris,
            "stl_bad_edges": 0 if stl_closed else -1,
            "surfaceCheck_rc": sc.returncode,
            "inlet_area_m2": patch_areas["inlet"],
            "outlet_area_m2": patch_areas["outlet"],
            "max_non_ortho_deg": max_non_ortho,
            "simple_iters": simple_iters,
            "final_p_res": final_p_res,
            "final_U_res": final_u_res,
            "convergence_status": convergence_status,
            "Q_in_m3_s": q_in,
            "Q_out_m3_s": q_out,
            "mass_err_pct": mass_err_pct,
            "delta_p_3d_Pa": p_in_avg - p_out_avg,
            "p0_in_Pa": p0_in_avg,
            "p0_out_Pa": p0_out_avg,
            "J_3d_W": j_3d,
            "J_3d_per_H_W_m": j_3d / H_DEPTH,
            "wall_s": wall_s,
        },
        "mid_u": raw_u,
        "mid_p": raw_p,
    }


def _setup_and_solve_3d_openfoam(
    name: str,
    geom: str,
    method: str,
    x_bin: np.ndarray,
    lx: float,
    ly: float,
    postprocess_only: bool = False,
) -> Dict[str, object]:
    work_dir = Path(f"/tmp/cfd_oim_work/val_3d/{name}")
    stl_path = CAD_DIR / f"{name}.stl"
    env = get_openfoam_env()

    if postprocess_only:
        t0 = time.perf_counter()
        (work_dir / "system" / "controlDict").write_text(_controldict_text())
        subprocess.run(
            ["simpleFoam", "-postProcess", "-latestTime"],
            cwd=work_dir,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        time_dirs = [int(d.name) for d in work_dir.iterdir() if d.is_dir() and d.name.isdigit() and int(d.name) > 0]
        n_iters = max(time_dirs)
        return _collect_3d_metrics(
            name, geom, method, work_dir, stl_path, env, wall_s=time.perf_counter() - t0, simple_iters=n_iters
        )

    t0 = time.perf_counter()
    _build_gmsh_and_stl(name, geom, x_bin, lx, ly, work_dir, stl_path)

    # Write clean 3D OpenFOAM laminar simpleFoam case dictionaries BEFORE gmshToFoam
    (work_dir / "0").mkdir(exist_ok=True)
    (work_dir / "constant").mkdir(exist_ok=True)
    (work_dir / "system").mkdir(exist_ok=True)

    (work_dir / "0" / "U").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    inlet  { type fixedValue; value uniform (1 0 0); }
    outlet { type zeroGradient; }
    walls  { type noSlip; }
}
"""
    )
    (work_dir / "0" / "p").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet  { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls  { type zeroGradient; }
}
"""
    )
    (work_dir / "constant" / "transportProperties").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}}
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {NU:.12g};
"""
    )
    (work_dir / "constant" / "turbulenceProperties").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}
simulationType  laminar;
"""
    )
    (work_dir / "system" / "fvSchemes").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
"""
    )
    (work_dir / "system" / "fvSolution").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-7;
        relTol          0.01;
    }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.01;
    }
}
SIMPLE
{
    nNonOrthogonalCorrectors 2;
    consistent      yes;
    residualControl
    {
        p               1e-6;
        U               1e-6;
    }
}
relaxationFactors
{
    fields      { p 0.3; }
    equations   { U 0.7; }
}
"""
    )
    (work_dir / "system" / "controlDict").write_text(_controldict_text())

    # Convert Gmsh MSH to OpenFOAM polyMesh
    subprocess.run(["gmshToFoam", "channel.msh"], cwd=work_dir, env=env, check=True, capture_output=True, text=True)

    # Ensure walls patch type is 'wall' in constant/polyMesh/boundary
    bnd_path = work_dir / "constant" / "polyMesh" / "boundary"
    bnd_txt = bnd_path.read_text()
    out_lines = []
    in_walls = False
    for line in bnd_txt.splitlines():
        if line.strip() == "walls":
            in_walls = True
        elif in_walls and "type" in line and "patch" in line:
            line = line.replace("patch", "wall")
            in_walls = False
        elif in_walls and line.strip() == "}":
            in_walls = False
        out_lines.append(line)
    bnd_path.write_text("\n".join(out_lines) + "\n")

    sf = subprocess.run(["simpleFoam"], cwd=work_dir, env=env, check=True, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0

    n_iters = 0
    for ln in sf.stdout.splitlines():
        if ln.startswith("Time = "):
            try:
                n_iters = int(ln.split("=")[1].strip())
            except ValueError:
                pass
    final_p_res, final_u_res, conv_status = _parse_simplefoam_residuals(sf.stdout)

    return _collect_3d_metrics(
        name,
        geom,
        method,
        work_dir,
        stl_path,
        env,
        wall_s=wall_s,
        simple_iters=n_iters,
        final_p_res=final_p_res,
        final_u_res=final_u_res,
        convergence_status=conv_status,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help="Re-run OpenFOAM functionObjects on already-converged /tmp/cfd_oim_work/val_3d cases",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CAD_DIR.mkdir(parents=True, exist_ok=True)
    get_openfoam_env()

    s1b = np.load(RESULTS_DIR / "exp1b_topology_snapshots.npz")
    s1c = np.load(RESULTS_DIR / "exp1c_proximal_snapshots.npz")

    specs = [
        ("pipe_bend_Re100_RAMP_SIMP", "pipe_bend_2d", "RAMP-SIMP", s1b["pipe_bend_2d_Re100_RAMP_SIMP_xbin"], 1.0, 1.0),
        ("pipe_bend_Re100_SDM_QOIM_Prox_4bit", "pipe_bend_2d", "SDM-QOIM-Prox-4bit", s1c["pipe_bend_2d_Re100_SDM_QOIM_Prox_4bit_xbin"], 1.0, 1.0),
        ("double_pipe_Re100_RAMP_SIMP", "double_pipe_2d", "RAMP-SIMP", s1b["double_pipe_2d_Re100_RAMP_SIMP_xbin"], 1.5, 1.0),
        ("double_pipe_Re100_SDM_QOIM_Prox_6bit", "double_pipe_2d", "SDM-QOIM-Prox-6bit", s1c["double_pipe_2d_Re100_SDM_QOIM_Prox_6bit_xbin"], 1.5, 1.0),
    ]

    print(f"Exporting 4 watertight 3D STLs (H={H_DEPTH} m) and running solid-wall OpenFOAM simpleFoam...")
    rows: List[Dict[str, object]] = []
    midplanes: Dict[str, np.ndarray] = {}

    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(_setup_and_solve_3d_openfoam, *sp, args.postprocess_only): sp[0]
            for sp in specs
        }
        for fut in as_completed(futs):
            res = fut.result()
            r = res["row"]
            rows.append(r)
            name = str(r["design_name"])
            if res["mid_u"] is not None:
                midplanes[f"{name}_U"] = res["mid_u"]
            if res["mid_p"] is not None:
                midplanes[f"{name}_p"] = res["mid_p"]
            print(
                f"  {name:38s}: tris={r['n_stl_triangles']} bad={r['stl_bad_edges']} sc={r['surfaceCheck_rc']} | "
                f"cells3D={r['n_cells_3d']} it={r['simple_iters']} mass_err={r['mass_err_pct']:.4f}% | "
                f"dp3D={r['delta_p_3d_Pa']:.4f} Pa J3D={r['J_3d_W']:.6f} W (J/H={r['J_3d_per_H_W_m']:.6f})"
            )

    order = [sp[0] for sp in specs]
    df = pd.DataFrame(rows)
    df["order"] = df["design_name"].map({n: i for i, n in enumerate(order)})
    df = df.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "validation_3d_openfoam.csv", index=False)
    np.savez_compressed(RESULTS_DIR / "validation_3d_midplanes.npz", **midplanes)
    shutil.rmtree("/tmp/cfd_oim_work/val_3d", ignore_errors=True)
    print(f"\nSaved {RESULTS_DIR / 'validation_3d_openfoam.csv'}")
    print(df[["design_name", "n_cells_3d", "n_stl_triangles", "mass_err_pct", "delta_p_3d_Pa", "J_3d_W", "J_3d_per_H_W_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
