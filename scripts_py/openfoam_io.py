"""Utilities for driving parameterized OpenFOAM v2506 brinkmanAdjointFoam cases."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OPENFOAM_WRAPPER = "/opt/homebrew/bin/openfoam"

_CACHED_OF_ENV: Optional[Dict[str, str]] = None


@dataclass(frozen=True)
class CaseSpec:
    name: str
    template_dir: Path
    lx: float
    ly: float
    d_port: float
    u_in: float
    vf_target: float


CASE_SPECS: Dict[str, CaseSpec] = {
    "pipe_bend_2d": CaseSpec(
        name="pipe_bend_2d",
        template_dir=REPO_ROOT / "cfd_openfoam" / "pipe_bend_2d",
        lx=1.0,
        ly=1.0,
        d_port=0.2,
        u_in=1.0,
        vf_target=0.30,
    ),
    "double_pipe_2d": CaseSpec(
        name="double_pipe_2d",
        template_dir=REPO_ROOT / "cfd_openfoam" / "double_pipe_2d",
        lx=1.5,
        ly=1.0,
        d_port=0.2,
        u_in=1.0,
        vf_target=0.33,
    ),
}


def get_openfoam_env() -> Dict[str, str]:
    """Capture OpenFOAM v2506 environment variables once per Python process."""
    global _CACHED_OF_ENV
    if _CACHED_OF_ENV is not None:
        return _CACHED_OF_ENV.copy()

    proc = subprocess.run(
        [
            OPENFOAM_WRAPPER,
            "-c",
            'printf "DYLD_LIBRARY_PATH=%s\\n" "${DYLD_LIBRARY_PATH:-}"; env',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    env: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if v or k not in env:
                env[k] = v
    _CACHED_OF_ENV = env
    return env.copy()


def _pipe_bend_blockmesh(nx: int, ny: int) -> str:
    if nx != ny or nx % 20 != 0:
        raise ValueError(f"pipe_bend_2d requires nx == ny and multiple of 20, got {nx}x{ny}")
    s = nx // 20
    n1, n2, n3 = 14 * s, 4 * s, 2 * s
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
scale   1;
vertices
(
    (0.0 0.0 0.0) (0.7 0.0 0.0) (0.9 0.0 0.0) (1.0 0.0 0.0)
    (0.0 0.7 0.0) (0.7 0.7 0.0) (0.9 0.7 0.0) (1.0 0.7 0.0)
    (0.0 0.9 0.0) (0.7 0.9 0.0) (0.9 0.9 0.0) (1.0 0.9 0.0)
    (0.0 1.0 0.0) (0.7 1.0 0.0) (0.9 1.0 0.0) (1.0 1.0 0.0)
    (0.0 0.0 0.1) (0.7 0.0 0.1) (0.9 0.0 0.1) (1.0 0.0 0.1)
    (0.0 0.7 0.1) (0.7 0.7 0.1) (0.9 0.7 0.1) (1.0 0.7 0.1)
    (0.0 0.9 0.1) (0.7 0.9 0.1) (0.9 0.9 0.1) (1.0 0.9 0.1)
    (0.0 1.0 0.1) (0.7 1.0 0.1) (0.9 1.0 0.1) (1.0 1.0 0.1)
);
blocks
(
    hex (0  1  5  4  16 17 21 20) ({n1} {n1} 1) simpleGrading (1 1 1)
    hex (1  2  6  5  17 18 22 21) ({n2} {n1} 1) simpleGrading (1 1 1)
    hex (2  3  7  6  18 19 23 22) ({n3} {n1} 1) simpleGrading (1 1 1)
    hex (4  5  9  8  20 21 25 24) ({n1} {n2} 1) simpleGrading (1 1 1)
    hex (5  6 10  9  21 22 26 25) ({n2} {n2} 1) simpleGrading (1 1 1)
    hex (6  7 11 10  22 23 27 26) ({n3} {n2} 1) simpleGrading (1 1 1)
    hex (8  9 13 12  24 25 29 28) ({n1} {n3} 1) simpleGrading (1 1 1)
    hex (9 10 14 13  25 26 30 29) ({n2} {n3} 1) simpleGrading (1 1 1)
    hex (10 11 15 14 26 27 31 30) ({n3} {n3} 1) simpleGrading (1 1 1)
);
edges ( );
boundary
(
    inlet {{ type patch; faces ((4 20 24 8)); }}
    outlet {{ type patch; faces ((1 2 18 17)); }}
    walls
    {{
        type wall;
        faces
        (
            (0 1 17 16) (2 3 19 18)
            (12 28 29 13) (13 29 30 14) (14 30 31 15)
            (0 16 20 4) (8 24 28 12)
            (3 7 23 19) (7 11 27 23) (11 15 31 27)
        );
    }}
    frontAndBack
    {{
        type empty;
        faces
        (
            (0 4 5 1) (1 5 6 2) (2 6 7 3)
            (4 8 9 5) (5 9 10 6) (6 10 11 7)
            (8 12 13 9) (9 13 14 10) (10 14 15 11)
            (16 17 21 20) (17 18 22 21) (18 19 23 22)
            (20 21 25 24) (21 22 26 25) (22 23 27 26)
            (24 25 29 28) (25 26 30 29) (26 27 31 30)
        );
    }}
);
mergePatchPairs ( );
"""


def _double_pipe_blockmesh(nx: int, ny: int) -> str:
    if nx % 30 != 0 or ny != (nx * 2) // 3:
        raise ValueError(f"double_pipe_2d requires nx multiple of 30 and ny=2*nx/3, got {nx}x{ny}")
    s = nx // 30
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
scale   1;
vertices
(
    (0.0 0.00 0.0) (1.5 0.00 0.0)
    (0.0 0.15 0.0) (1.5 0.15 0.0)
    (0.0 0.35 0.0) (1.5 0.35 0.0)
    (0.0 0.65 0.0) (1.5 0.65 0.0)
    (0.0 0.85 0.0) (1.5 0.85 0.0)
    (0.0 1.00 0.0) (1.5 1.00 0.0)
    (0.0 0.00 0.1) (1.5 0.00 0.1)
    (0.0 0.15 0.1) (1.5 0.15 0.1)
    (0.0 0.35 0.1) (1.5 0.35 0.1)
    (0.0 0.65 0.1) (1.5 0.65 0.1)
    (0.0 0.85 0.1) (1.5 0.85 0.1)
    (0.0 1.00 0.1) (1.5 1.00 0.1)
);
blocks
(
    hex (0 1  3  2 12 13 15 14) ({nx} {3 * s} 1) simpleGrading (1 1 1)
    hex (2 3  5  4 14 15 17 16) ({nx} {4 * s} 1) simpleGrading (1 1 1)
    hex (4 5  7  6 16 17 19 18) ({nx} {6 * s} 1) simpleGrading (1 1 1)
    hex (6 7  9  8 18 19 21 20) ({nx} {4 * s} 1) simpleGrading (1 1 1)
    hex (8 9 11 10 20 21 23 22) ({nx} {3 * s} 1) simpleGrading (1 1 1)
);
edges ( );
boundary
(
    inlet {{ type patch; faces ((2 14 16 4) (6 18 20 8)); }}
    outlet {{ type patch; faces ((3 5 17 15) (7 9 21 19)); }}
    walls
    {{
        type wall;
        faces
        (
            (0 1 13 12) (10 22 23 11)
            (0 12 14 2) (4 16 18 6) (8 20 22 10)
            (1 3 15 13) (5 7 19 17) (9 11 23 21)
        );
    }}
    frontAndBack
    {{
        type empty;
        faces
        (
            (0 2 3 1) (2 4 5 3) (4 6 7 5) (6 8 9 7) (8 10 11 9)
            (12 13 15 14) (14 15 17 16) (16 17 19 18) (18 19 21 20) (20 21 23 22)
        );
    }}
);
mergePatchPairs ( );
"""


def build_port_mask(case_name: str, nx: int, ny: int) -> np.ndarray:
    """Return int32 mask of shape (nx, ny): 1 = forced fluid port cell, -1 = free."""
    spec = CASE_SPECS[case_name]
    dx = spec.lx / nx
    dy = spec.ly / ny
    mask = np.full((nx, ny), -1, dtype=np.int32)
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dy

    if case_name == "pipe_bend_2d":
        in_y = (ys >= 0.7) & (ys <= 0.9)
        out_x = (xs >= 0.7) & (xs <= 0.9)
        mask[0, in_y] = 1
        mask[out_x, 0] = 1
    elif case_name == "double_pipe_2d":
        port_y = ((ys >= 0.15) & (ys <= 0.35)) | ((ys >= 0.65) & (ys <= 0.85))
        mask[0, port_y] = 1
        mask[nx - 1, port_y] = 1
    else:
        raise ValueError(f"Unknown case_name: {case_name}")
    return mask


class OpenFOAMCaseRunner:
    """Manages an isolated /tmp OpenFOAM working directory for brinkmanAdjointFoam."""

    def __init__(
        self,
        case_name: str,
        nx: int,
        ny: int,
        reynolds: float,
        work_dir: Path,
        primal_tol: float = 1e-7,
        adjoint_tol: float = 1e-7,
        max_primal_iter: int = 2500,
        max_adjoint_iter: int = 2500,
        div_scheme: str = "Gauss linear",
    ) -> None:
        self.spec = CASE_SPECS[case_name]
        self.case_name = case_name
        self.nx = nx
        self.ny = ny
        self.reynolds = float(reynolds)
        self.nu = self.spec.u_in * self.spec.d_port / self.reynolds
        self.work_dir = Path(work_dir)
        self.env = get_openfoam_env()
        self.dx = self.spec.lx / nx
        self.dy = self.spec.ly / ny

        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        shutil.copytree(self.spec.template_dir, self.work_dir)

        bm_text = (
            _pipe_bend_blockmesh(nx, ny)
            if case_name == "pipe_bend_2d"
            else _double_pipe_blockmesh(nx, ny)
        )
        (self.work_dir / "system" / "blockMeshDict").write_text(bm_text)

        (self.work_dir / "constant" / "transportProperties").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}}
nu              [0 2 -1 0 0 0 0] {self.nu:.12g};
"""
        )

        (self.work_dir / "system" / "fvSchemes").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}}
ddtSchemes {{ default steadyState; }}
gradSchemes {{ default Gauss linear; }}
divSchemes
{{
    default         none;
    div(phi,U)      {div_scheme};
    div(-phi,Ua)    {div_scheme};
}}
laplacianSchemes {{ default Gauss linear orthogonal; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default orthogonal; }}
"""
        )

        (self.work_dir / "system" / "fvSolution").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}}
solvers
{{
    p
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       {min(primal_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
    U
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       {min(primal_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
    pa
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       {min(adjoint_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
    Ua
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       {min(adjoint_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 0;
    nMaxPrimalIter  {max_primal_iter};
    nMaxAdjointIter {max_adjoint_iter};
    primalTol       {primal_tol:.3e};
    adjointTol      {adjoint_tol:.3e};
    pRefCell        0;
    pRefValue       0;
    paRefCell       0;
    paRefValue      0;
}}
relaxationFactors
{{
    fields {{ p 0.3; pa 0.3; }}
    equations {{ U 0.7; Ua 0.7; }}
}}
"""
        )

        # Save clean zero templates for warm-start resets
        self._primal_tol = primal_tol
        self._adjoint_tol = adjoint_tol
        self._max_primal_iter = max_primal_iter
        self._max_adjoint_iter = max_adjoint_iter
        self._zero_backup = {}
        for fname in ("U", "p", "Ua", "pa"):
            self._zero_backup[fname] = (self.work_dir / "0" / fname).read_text()

        subprocess.run(
            ["blockMesh"],
            cwd=self.work_dir,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        )

        # Build exact cell_id <-> (ix, iy) mapping once
        self._cell_to_ix = None
        self._cell_to_iy = None
        self._grid_to_cell = None
        self._init_cell_map()

    def _init_cell_map(self) -> None:
        zeros = np.zeros((self.nx, self.ny), dtype=np.float64)
        self.write_alpha_uniform(0.0)
        subprocess.run(
            ["brinkmanAdjointFoam", "-primalOnly", "-writeCellSummary"],
            cwd=self.work_dir,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        )
        df = pd.read_csv(self.work_dir / "cell_summary.csv")
        if len(df) != self.nx * self.ny:
            raise RuntimeError(f"Cell count mismatch: {len(df)} != {self.nx * self.ny}")
        ix = np.rint(df["x"].to_numpy() / self.dx - 0.5).astype(np.int64)
        iy = np.rint(df["y"].to_numpy() / self.dy - 0.5).astype(np.int64)
        if np.any(ix < 0) or np.any(ix >= self.nx) or np.any(iy < 0) or np.any(iy >= self.ny):
            raise RuntimeError("Grid index mapping out of range")
        grid_to_cell = np.full((self.nx, self.ny), -1, dtype=np.int64)
        grid_to_cell[ix, iy] = df["cell_id"].to_numpy(dtype=np.int64)
        if np.any(grid_to_cell < 0):
            raise RuntimeError("Non-bijective OpenFOAM cell to grid mapping")
        self._cell_to_ix = ix
        self._cell_to_iy = iy
        self._grid_to_cell = grid_to_cell
        _ = zeros

    def set_relaxation(self, p_rel: float = 0.3, u_rel: float = 0.7) -> None:
        """Update under-relaxation factors in system/fvSolution."""
        (self.work_dir / "system" / "fvSolution").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}}
solvers
{{
    p
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       {min(self._primal_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
    U
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       {min(self._primal_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
    pa
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       {min(self._adjoint_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
    Ua
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       {min(self._adjoint_tol * 1e-2, 1e-10):.3e};
        relTol          0.01;
    }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 0;
    nMaxPrimalIter  {self._max_primal_iter};
    nMaxAdjointIter {self._max_adjoint_iter};
    primalTol       {self._primal_tol:.3e};
    adjointTol      {self._adjoint_tol:.3e};
    pRefCell        0;
    pRefValue       0;
    paRefCell       0;
    paRefValue      0;
}}
relaxationFactors
{{
    fields {{ p {p_rel}; pa {p_rel}; }}
    equations {{ U {u_rel}; Ua {u_rel}; }}
}}
"""
        )

    def reset_fields(self) -> None:
        """Reset U, p, Ua, pa, phi, phia to clean initial state."""
        for fname, content in self._zero_backup.items():
            (self.work_dir / "0" / fname).write_text(content)
        for flux_name in ("phi", "phia"):
            fp = self.work_dir / "0" / flux_name
            if fp.exists():
                fp.unlink()
        t1 = self.work_dir / "1"
        if t1.exists():
            shutil.rmtree(t1)

    def warm_start_from_time1(self) -> None:
        """Copy converged fields from 1/ into 0/ for fast warm-started continuation."""
        t1 = self.work_dir / "1"
        if not t1.exists():
            return
        for fname in ("U", "p", "phi", "Ua", "pa", "phia"):
            src = t1 / fname
            if src.exists():
                shutil.copy2(src, self.work_dir / "0" / fname)

    def write_alpha_uniform(self, val: float) -> None:
        (self.work_dir / "0" / "alpha").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      alpha;
}}
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {val:.16g};
boundaryField
{{
    inlet {{ type zeroGradient; }}
    outlet {{ type zeroGradient; }}
    walls {{ type zeroGradient; }}
    frontAndBack {{ type empty; }}
}}
"""
        )

    def write_alpha(self, alpha_grid: np.ndarray) -> None:
        """Write (nx, ny) alpha field into 0/alpha ordered by OpenFOAM cell_id."""
        assert alpha_grid.shape == (self.nx, self.ny)
        assert self._cell_to_ix is not None and self._cell_to_iy is not None
        vals = alpha_grid[self._cell_to_ix, self._cell_to_iy]
        n = vals.size
        body = "\n".join(f"{v:.16g}" for v in vals)
        (self.work_dir / "0" / "alpha").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      alpha;
}}
dimensions      [0 0 -1 0 0 0 0];
internalField   nonuniform List<scalar>
{n}
(
{body}
)
;
boundaryField
{{
    inlet {{ type zeroGradient; }}
    outlet {{ type zeroGradient; }}
    walls {{ type zeroGradient; }}
    frontAndBack {{ type empty; }}
}}
"""
        )

    def solve(
        self,
        alpha_grid: np.ndarray,
        primal_only: bool = False,
        write_cell_summary: bool = True,
        write_fields: bool = False,
    ) -> Dict[str, object]:
        self.write_alpha(alpha_grid)
        cmd = ["brinkmanAdjointFoam"]
        if primal_only:
            cmd.append("-primalOnly")
        if write_cell_summary:
            cmd.append("-writeCellSummary")
        if write_fields:
            cmd.append("-writeFields")

        proc = subprocess.run(
            cmd,
            cwd=self.work_dir,
            env=self.env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"brinkmanAdjointFoam failed (rc={proc.returncode}) in {self.work_dir}:\n"
                f"{proc.stdout[-1000:]}\n{proc.stderr[-1000:]}"
            )

        metrics: Dict[str, float] = {}
        for line in (self.work_dir / "metrics.txt").read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                metrics[parts[0]] = float(parts[1])

        out: Dict[str, object] = {
            "J": metrics["OBJECTIVE_J"],
            "delta_p": metrics["DELTA_P"],
            "primal_iters": int(metrics["PRIMAL_ITERS"]),
            "primal_res": metrics["PRIMAL_RES"],
            "adjoint_iters": int(metrics["ADJOINT_ITERS"]),
            "adjoint_res": metrics["ADJOINT_RES"],
        }

        if write_cell_summary:
            df = pd.read_csv(self.work_dir / "cell_summary.csv")
            shape = (self.nx, self.ny)
            sens = np.zeros(shape, dtype=np.float64)
            ux = np.zeros(shape, dtype=np.float64)
            uy = np.zeros(shape, dtype=np.float64)
            p_arr = np.zeros(shape, dtype=np.float64)
            ix = self._cell_to_ix
            iy = self._cell_to_iy
            sens[ix, iy] = df["sensitivity"].to_numpy(dtype=np.float64)
            ux[ix, iy] = df["Ux"].to_numpy(dtype=np.float64)
            uy[ix, iy] = df["Uy"].to_numpy(dtype=np.float64)
            p_arr[ix, iy] = df["p"].to_numpy(dtype=np.float64)
            out["sensitivity"] = sens
            out["Ux"] = ux
            out["Uy"] = uy
            out["p"] = p_arr
            out["cell_df"] = df

        return out

    def cleanup(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
