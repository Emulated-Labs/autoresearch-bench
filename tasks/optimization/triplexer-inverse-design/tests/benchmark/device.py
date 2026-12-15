"""The triplexer and its simulation: the region, ports, materials and bands, the fabricated
geometry of a layout under an edge bias and a film thickness, a 2D frequency-domain solve of the
magnetic field Hz, the power in each guide's fundamental mode, and the figure of merit.

Coordinates are in nm from the lower left corner of the 5000 x 4000 nm design region, x to the
right and y up. Arrays are indexed [ix, iy]. The domain is the region with a 500 nm margin and a
200 nm perfectly matched layer (PML) on every side. The four guides ("in", "p1310", "p1490" and "p1550") are 400 nm of silicon
that run from the region's edge out through the margin and the PML.

The fabricated silicon is the drawn silicon (the layout and the four guides) with every edge moved
outward by the edge bias (inward when it is negative), found from distances on a 1.25 nm grid. A
simulation cell takes the permittivity of the 1.25 nm cells it covers, averaged harmonically across
an interface and arithmetically along it, for each of the two in-plane field components (Ex and Ey).
Silicon's permittivity is the squared effective index of the fundamental TE mode of the silicon
film in silica at the wavelength, so it depends on the film's thickness.

A case is one wavelength, edge bias and film thickness. Light enters in mode 0 of "in". At
each guide the fields are projected on the guide's own mode 0, solved on a 1200 nm line across its
guide with the same discretisation as the 2D solve, so that |S|^2 is the fraction of the input
power that leaves in that mode. In a case of a band, T is the power into mode 0 of the band's guide,
X the power into mode 0 of the other two output ports and R the power reflected into mode 0 of
"in", and the case's merit is T - X - R. The figure of merit of a set of cases is its smallest merit.
"""
from __future__ import annotations

import math
import os

import numpy as np
import scipy.sparse as sp
from scipy import ndimage

from pardiso import Factor, set_threads

PIXEL_NM = 10
REGION_NM = (5000, 4000)
SHAPE = (REGION_NM[0] // PIXEL_NM, REGION_NM[1] // PIXEL_NM)  # rows along x, columns along y
PML_NM = 200
MARGIN_NM = 500
GEOMETRY_NM = 1.25  # the grid the edge bias is applied on
GRADE_GRID_NM = 5  # the grid a grade simulates on

N_SILICON = 3.476
N_OXIDE = 1.444
EPS_OXIDE = N_OXIDE**2
FILM_NM = 220.0

GUIDE_NM = 400
WINDOW_NM = 1200  # the line each guide's mode is solved and measured on, centred on it
SOURCE_NM = 100  # from the PML's inner edge to the plane the input is launched from
MONITOR_NM = 200  # from the PML's inner edge to the plane a guide is measured on
# name: (the edge it meets, the centre of its guide along that edge)
PORTS = {"in": ("x-", 2000), "p1310": ("x+", 800), "p1490": ("x+", 2000), "p1550": ("x+", 3200)}
OUTPUTS = ("p1310", "p1490", "p1550")
# Each band: its output guide and the band's edges in nm.
BANDS = (("p1310", 1305.0, 1315.0), ("p1490", 1485.0, 1495.0), ("p1550", 1545.0, 1555.0))

PML_ORDER = 3
PML_LN_R = -30.0


def band_of(wavelength_nm: float) -> str:
    """The output guide of the band a wavelength is in."""
    for name, low, high in BANDS:
        if low - 1e-9 <= wavelength_nm <= high + 1e-9:
            return name
    raise ValueError(f"{wavelength_nm} nm is in none of the bands")


def slab_eps(wavelength_nm: float, film_nm: float = FILM_NM) -> float:
    """The squared effective index of the fundamental TE mode of a symmetric silicon slab of this
    thickness in silica (u tan u = sqrt(V^2 - u^2), solved by bisection)."""
    k0 = 2 * math.pi / wavelength_nm
    v = k0 * film_nm / 2 * math.sqrt(N_SILICON**2 - EPS_OXIDE)
    low, high = 0.0, min(math.pi / 2, v) * (1 - 1e-15)
    for _ in range(200):
        u = (low + high) / 2
        if u * math.tan(u) > math.sqrt(max(v * v - u * u, 0.0)):
            high = u
        else:
            low = u
    u = (low + high) / 2
    return N_SILICON**2 - (2 * u / (k0 * film_nm)) ** 2


def cells(nm: float, grid_nm: float) -> int:
    value = nm / grid_nm
    if abs(value - round(value)) > 1e-9:
        raise ValueError(f"{nm} nm is not a whole number of {grid_nm} nm cells")
    return int(round(value))


class Grid:
    """The domain on a grid of `nm` nm cells: its size, the PML and where the region starts."""

    def __init__(self, nm: float):
        self.nm = nm
        self.npml = cells(PML_NM, nm)
        margin = cells(MARGIN_NM, nm)
        self.nxr, self.nyr = cells(REGION_NM[0], nm), cells(REGION_NM[1], nm)
        self.x0 = self.y0 = self.npml + margin
        self.nx = 2 * self.x0 + self.nxr
        self.ny = 2 * self.y0 + self.nyr

    def guide(self, name: str) -> tuple[slice, slice]:
        """The cells of a guide, from the region's edge out to the domain's."""
        edge, centre = PORTS[name]
        ys = slice(self.y0 + cells(centre - GUIDE_NM / 2, self.nm), self.y0 + cells(centre + GUIDE_NM / 2, self.nm))
        xs = slice(0, self.x0) if edge == "x-" else slice(self.x0 + self.nxr, self.nx)
        return xs, ys

    def window(self, name: str) -> slice:
        """The cells of the line a guide's mode is solved on, across it."""
        _, centre = PORTS[name]
        return slice(self.y0 + cells(centre - WINDOW_NM / 2, self.nm), self.y0 + cells(centre + WINDOW_NM / 2, self.nm))

    def plane(self, name: str, from_pml_nm: float) -> int:
        """The index along x of a plane at this distance from the PML's inner edge on a guide's side."""
        offset = self.npml + cells(from_pml_nm, self.nm)
        return offset if PORTS[name][0] == "x-" else self.nx - 1 - offset


def drawn(layout: np.ndarray, nm: float = GEOMETRY_NM) -> np.ndarray:
    """The drawn silicon on the domain at `nm` nm (a boolean array): the layout (SHAPE, 1 for
    silicon) in the region and the four guides."""
    layout = np.asarray(layout)
    if layout.shape != SHAPE:
        raise ValueError(f"a layout has shape {SHAPE}, not {layout.shape}")
    grid = Grid(nm)
    k = cells(PIXEL_NM, nm)
    silicon = np.zeros((grid.nx, grid.ny), bool)
    silicon[grid.x0:grid.x0 + grid.nxr, grid.y0:grid.y0 + grid.nyr] = np.kron(layout.astype(bool), np.ones((k, k), bool))
    for name in PORTS:
        silicon[grid.guide(name)] = True
    return silicon


class Geometry:
    """A layout's drawn silicon on the 1.25 nm grid with the distance from each cell's centre to
    the nearest cell of the other material, from which each edge bias is a threshold."""

    def __init__(self, layout: np.ndarray):
        self.silicon = drawn(layout)
        # Distance from a cell's centre to the edge between the two materials, in nm: half a cell
        # less than the distance between the centres of the two nearest cells of either side.
        self.inside = (ndimage.distance_transform_edt(self.silicon).astype(np.float32) - 0.5) * GEOMETRY_NM
        self.outside = (ndimage.distance_transform_edt(~self.silicon).astype(np.float32) - 0.5) * GEOMETRY_NM

    def fabricated(self, bias_nm: float) -> np.ndarray:
        """The silicon with every edge moved outward by bias_nm (inward when it is negative)."""
        if bias_nm >= 0:
            return self.silicon | (self.outside < bias_nm)
        return self.silicon & (self.inside >= -bias_nm)

    def fractions(self, bias_nm: float, grid_nm: float) -> "Fractions":
        return Fractions(self.fabricated(bias_nm), grid_nm)


class Fractions:
    """How much of each simulation cell's sub-columns and sub-rows of 1.25 nm cells is silicon,
    at the points where the 2D solve needs Ey (half a cell along x) and Ex (half a cell along y)."""

    def __init__(self, silicon: np.ndarray, grid_nm: float):
        k = cells(grid_nm, GEOMETRY_NM)
        if k % 2:
            raise ValueError("a simulation cell must hold an even number of 1.25 nm cells")
        self.grid = Grid(grid_nm)
        nx, ny, half = self.grid.nx, self.grid.ny, k // 2
        fine = silicon.astype(np.float32)
        # The block centred half a cell further along x (along y), the last cell's block padded
        # with the last column (row) of the domain, whose guides run straight out.
        along_x = np.concatenate([fine, np.repeat(fine[-1:], half, axis=0)], axis=0)[half:half + nx * k]
        self.ey = along_x.reshape(nx, k, ny, k).mean(axis=3)  # (nx, k, ny): each sub-column's share along y
        along_y = np.concatenate([fine, np.repeat(fine[:, -1:], half, axis=1)], axis=1)[:, half:half + ny * k]
        self.ex = along_y.reshape(nx, k, ny, k).mean(axis=1)  # (nx, ny, k): each sub-row's share along x

    def permittivity(self, eps_silicon: float) -> tuple[np.ndarray, np.ndarray]:
        """The permittivity at the Ey points (half a cell along x) and at the Ex points (half a cell
        along y): harmonic across an interface, arithmetic along it."""
        a, b = 1 / EPS_OXIDE, 1 / eps_silicon - 1 / EPS_OXIDE
        eps_y = (1 / (a + b * self.ey)).mean(axis=1)
        eps_x = (1 / (a + b * self.ex)).mean(axis=2)
        return eps_y, eps_x


def _stretch(n: int, npml: int, k0: float, nm: float, at_edges: bool) -> np.ndarray:
    """The PML's complex stretch at the cell centres (or at the edges between cells) along one axis."""
    position = np.arange(n) + (1.0 if at_edges else 0.5)
    depth = np.maximum(np.maximum(npml - position, position - (n - npml)), 0) / npml
    sigma = (PML_ORDER + 1) * -PML_LN_R / (2 * npml * nm) * depth**PML_ORDER
    return 1 - 1j * sigma / k0


def _derivatives(n: int, npml: int, k0: float, nm: float) -> tuple[sp.spmatrix, sp.spmatrix]:
    """Forward and backward differences along one axis with the PML's stretch, zero beyond the ends."""
    forward = sp.diags([-np.ones(n), np.ones(n - 1)], [0, 1]) / nm
    backward = -forward.T
    return (sp.diags(1 / _stretch(n, npml, k0, nm, True)) @ forward,
            sp.diags(1 / _stretch(n, npml, k0, nm, False)) @ backward)


def operator(eps_y: np.ndarray, eps_x: np.ndarray, wavelength_nm: float, nm: float, npml: int) -> sp.csr_matrix:
    """The system matrix of the Hz equation d/dx (1/eps d/dx Hz) + d/dy (1/eps d/dy Hz) + k0^2 Hz,
    on a Yee grid with eps_y at the Ey points and eps_x at the Ex points, and the PML on all sides.
    Hz is raveled in C order ([ix, iy])."""
    nx, ny = eps_y.shape
    k0 = 2 * math.pi / wavelength_nm
    fx, bx = _derivatives(nx, npml, k0, nm)
    fy, by = _derivatives(ny, npml, k0, nm)
    dxf, dxb = sp.kron(fx, sp.eye(ny)), sp.kron(bx, sp.eye(ny))
    dyf, dyb = sp.kron(sp.eye(nx), fy), sp.kron(sp.eye(nx), by)
    return (dxb @ sp.diags(1 / eps_y.ravel()) @ dxf + dyb @ sp.diags(1 / eps_x.ravel()) @ dyf
            + k0**2 * sp.eye(nx * ny)).tocsr()


class Mode:
    """Mode 0 of one guide: solved on its window at the source plane's cross-section with
    the 2D solve's own discretisation, real, peak positive and of unit norm (sum of h^2 / eps = 1)."""

    def __init__(self, eps_y_line: np.ndarray, eps_x_line: np.ndarray, wavelength_nm: float, nm: float):
        n = eps_y_line.size
        k0 = 2 * math.pi / wavelength_nm
        forward = sp.diags([-np.ones(n), np.ones(n - 1)], [0, 1]).toarray() / nm
        transverse = -forward.T @ np.diag(1 / eps_x_line) @ forward + k0**2 * np.eye(n)
        # eps_y T is similar to the symmetric sqrt(eps_y) T sqrt(eps_y).
        root = np.sqrt(eps_y_line)
        values, vectors = np.linalg.eigh(root[:, None] * transverse * root[None, :])
        profile = root * vectors[:, -1]
        self.weight = 1 / eps_y_line
        profile /= math.sqrt(np.sum(self.weight * profile**2))
        self.profile = profile * np.sign(profile[np.argmax(np.abs(profile))])
        beta = 2 / nm * math.asin(math.sqrt(values[-1]) * nm / 2)
        self.beta = beta
        self.flux = math.sin(beta * nm) / nm  # the power a mode of unit norm carries, up to a constant

    def amplitude(self, line: np.ndarray) -> complex:
        return complex(np.sum(self.weight * self.profile * line))


def solve(eps_y: np.ndarray, eps_x: np.ndarray, wavelength_nm: float, grid: Grid, source: np.ndarray) -> np.ndarray:
    factor = Factor(operator(eps_y, eps_x, wavelength_nm, grid.nm, grid.npml))
    try:
        return factor.solve(source.ravel()).reshape(eps_y.shape)
    finally:
        factor.close()


def powers(eps_y: np.ndarray, eps_x: np.ndarray, wavelength_nm: float, grid: Grid) -> dict[str, float]:
    """|S|^2 into mode 0 of every guide for light sent into mode 0 of "in", as fractions of the
    input power ("in" is the reflection)."""
    source_plane = grid.plane("in", SOURCE_NM)
    modes = {}
    for name in PORTS:
        plane, window = grid.plane(name, SOURCE_NM), grid.window(name)
        modes[name] = Mode(eps_y[plane, window], eps_x[plane, window], wavelength_nm, grid.nm)
    launch = modes["in"]
    window_in = grid.window("in")
    source = np.zeros(eps_y.shape, complex)
    source[source_plane, window_in] = launch.weight * launch.profile
    field = solve(eps_y, eps_x, wavelength_nm, grid, source)

    # The incident wave: the same launch into the input guide's own cross-section, extended along
    # x to 300 nm past the monitor plane and the PML.
    monitor_in = grid.plane("in", MONITOR_NM)
    length = monitor_in + cells(300, grid.nm) + grid.npml
    ref_y = np.repeat(eps_y[source_plane][None, :], length, axis=0)
    ref_x = np.repeat(eps_x[source_plane][None, :], length, axis=0)
    ref_source = np.zeros(ref_y.shape, complex)
    ref_source[source_plane, window_in] = launch.weight * launch.profile
    incident = solve(ref_y, ref_x, wavelength_nm, grid, ref_source)[monitor_in, window_in]
    a_in = launch.amplitude(incident)

    out = {}
    for name, mode in modes.items():
        line = field[grid.plane(name, MONITOR_NM), grid.window(name)]
        if name == "in":
            line = line - incident
        out[name] = abs(mode.amplitude(line)) ** 2 * mode.flux / (abs(a_in) ** 2 * launch.flux)
    return out


def merit(power: dict[str, float], wavelength_nm: float) -> dict[str, float]:
    """T, X, R and the merit T - X - R of one case."""
    target = band_of(wavelength_nm)
    t = power[target]
    x = sum(power[name] for name in OUTPUTS if name != target)
    r = power["in"]
    return {"T": t, "X": x, "R": r, "merit": t - x - r}


def _case(job: tuple) -> dict[str, float]:
    eps_y, eps_x, wavelength_nm, grid_nm, threads = job
    set_threads(threads)
    return powers(eps_y, eps_x, wavelength_nm, Grid(grid_nm))


def evaluate(layout: np.ndarray, cases: list[dict], grid_nm: float = GRADE_GRID_NM, geometry: Geometry | None = None,
             workers: int = 1, threads: int | None = None) -> list[dict]:
    """Every case of a layout, each a dict with wavelength_nm, bias_nm and film_nm: the case with
    its powers, T, X, R and merit added, in the order given. With workers > 1 the cases run in that
    many processes at once, each with `threads` threads for the solver (all CPUs shared out by default)."""
    geometry = geometry or Geometry(layout)
    threads = threads or max(1, (os.cpu_count() or 1) // workers)
    jobs = []
    for bias in dict.fromkeys(float(case["bias_nm"]) for case in cases):
        fractions = geometry.fractions(bias, grid_nm)
        for index, case in enumerate(cases):
            if float(case["bias_nm"]) == bias:
                eps_y, eps_x = fractions.permittivity(slab_eps(case["wavelength_nm"], case["film_nm"]))
                jobs.append((index, (eps_y, eps_x, case["wavelength_nm"], grid_nm, threads)))
    if workers > 1:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            found = pool.map(_case, [job for _, job in jobs], chunksize=1)
    else:
        found = [_case(job) for _, job in jobs]
    results: list[dict] = [{} for _ in cases]
    for (index, _), power in zip(jobs, found):
        case = cases[index]
        results[index] = {**case, "power": power, **merit(power, case["wavelength_nm"])}
    return results
