"""Batched GPU/CPU shallow-water solver driving the Warp kernels emitted by `lower`.

State lives on the device as (B, Nx+4, Ny+4) float32 arrays (two ghost layers; float64 with
precision="f64", used by the verification gates to get below the float32 round-off floor;
precision="mixed" keeps float32 arrays but adds a float32 remainder for the water level and does the
level update in float64, which makes long runs mass-conservative at nearly float32 speed);
B independent scenarios (different sites, flows, crest heights...) advance in one
launch.  The time step is computed on the device from the CFL condition, so the
step loop needs no host synchronisation and can be captured as a CUDA graph.
"""
from __future__ import annotations

import time as _time

import numpy as np
import warp as wp

from .dsl import shallow_water
from .lower import generate_module

NG = 2
BC = {"wall": 0, "transmissive": 1, "inflow": 2, "stage": 3, "periodic": 4}
SIDES = ("W", "E", "S", "N")

_wp_ready = False
DEFAULT_PRECISION = "mixed"    # production since 2026-12-09 (float32 leaks mass on long runs, results/diag);
                               # run_vv --precision f32|f64 switches every solver the gates build


def init_warp(quiet=True):
    global _wp_ready
    if not _wp_ready:
        wp.config.quiet = quiet
        wp.init()
        _wp_ready = True


def default_device():
    init_warp()
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def _as3(a, B, nx, ny, dtype=np.float32):
    a = np.asarray(a, dtype=dtype)
    if a.ndim == 0:
        return np.full((B, nx, ny), a, dtype=dtype)
    if a.ndim == 2:
        return np.broadcast_to(a, (B, nx, ny)).copy()
    return a.copy()


class SWESolver:
    """Finite-volume Saint-Venant solver.

    zb: bed elevation, (nx, ny) or (B, nx, ny), interior cells only.
    bc: dict side -> type or (type, profile). profile length nx (S/N) or ny (W/E); may be (B, L).
        'inflow' profile = unit discharge into the domain [m^2/s]; 'stage' profile = water level [m].
    """

    def __init__(self, zb, dx, dy, *, n=0.0, bc=None, order=2, scheme="hll", limiter="minmod",
                 mms_source=None, cfl=0.45, g=9.81, x0=0.0, y0=0.0, device=None, dt_max=1e30,
                 h_dry=1e-3, eps_h=1e-3, precision=None):
        init_warp()
        self.device = device or default_device()
        self.precision = precision or DEFAULT_PRECISION
        f64 = self.precision == "f64"
        self.npt = np.float64 if f64 else np.float32
        R, V = (wp.float64, wp.vec4d) if f64 else (float, wp.vec4)
        zb = np.asarray(zb, dtype=self.npt)
        if zb.ndim == 2:
            zb = zb[None]
        self.B, self.nx, self.ny = zb.shape
        self.Nx, self.Ny = self.nx + 2 * NG, self.ny + 2 * NG
        self.dx, self.dy, self.g, self.cfl = float(dx), float(dy), float(g), float(cfl)
        self.x0, self.y0, self.order, self.dt_max = float(x0), float(y0), int(order), float(dt_max)
        self.law = shallow_water()
        self.mod, self.kernel_path, self.codegen_stats = generate_module(
            self.law, scheme=scheme, order=order, limiter=limiter, mms_source=mms_source, h_dry=h_dry,
            eps_h=eps_h, precision=self.precision)

        bc = dict(bc or {})
        types, vals = [], np.zeros((self.B, 4, max(self.nx, self.ny) + 2 * NG), self.npt)
        for k, s in enumerate(SIDES):
            spec = bc.get(s, "wall")
            typ, prof = (spec, None) if isinstance(spec, str) else spec
            types.append(BC[typ])
            if prof is not None:
                prof = np.asarray(prof, self.npt)
                L = self.ny if s in "WE" else self.nx
                prof = np.broadcast_to(prof, (self.B, L)) if prof.ndim <= 1 else prof
                vals[:, k, NG:NG + L] = prof
        self.bc_types = types
        periodic_x = types[0] == 4
        periodic_y = types[2] == 4
        zpad = np.pad(zb, ((0, 0), (NG, NG), (0, 0)), mode="wrap" if periodic_x else "symmetric")
        zpad = np.pad(zpad, ((0, 0), (0, 0), (NG, NG)), mode="wrap" if periodic_y else "symmetric")
        self.zb_np = zpad

        dev = self.device
        sh = (self.B, self.Nx, self.Ny)
        self.zb = wp.array(zpad, dtype=R, device=dev)
        self.nman = wp.array(np.pad(_as3(n, self.B, self.nx, self.ny, self.npt), ((0, 0), (NG, NG), (NG, NG)),
                                    mode="edge"), dtype=R, device=dev)
        self.bct = wp.array(np.array(types, np.int32), dtype=int, device=dev)
        self.bcv = wp.array(vals, dtype=R, device=dev)
        self.U = [tuple(wp.zeros(sh, dtype=R, device=dev) for _ in range(3)) for _ in range(3)]
        self.mixed = self.precision == "mixed"
        # float32 remainder of the water level for each of the three state buffers (mixed precision only)
        self.Ulo = [wp.zeros(sh, dtype=R, device=dev) for _ in range(3)] if self.mixed else None
        self.sx = wp.zeros(sh, dtype=V, device=dev)
        self.sy = wp.zeros(sh, dtype=V, device=dev)
        self.fx = wp.zeros(sh, dtype=V, device=dev)
        self.fy = wp.zeros(sh, dtype=V, device=dev)
        self.smax = wp.zeros(1, dtype=R, device=dev)
        self.dt_arr = wp.zeros(1, dtype=R, device=dev)
        self.t_arr = wp.zeros(2, dtype=wp.float64 if self.precision == "mixed" else R, device=dev)
        self.budget = wp.zeros((self.B, 4), dtype=wp.float64, device=dev)
        self.t_end = 1e30
        self.steps = 0
        self._graph = None
        self._graph_tend = None

    def reset_time(self):
        self.t_arr.zero_()
        self.budget.zero_()
        self.steps = 0

    # ------------------------------------------------------------------ state io
    def set_state(self, eta, qx=0.0, qy=0.0):
        t = self.npt
        e = _as3(eta, self.B, self.nx, self.ny, t)
        e = np.maximum(e, self.zb_np[:, NG:-NG, NG:-NG])
        if self.mixed:
            e64 = np.maximum(_as3(eta, self.B, self.nx, self.ny, np.float64),
                             self.zb_np[:, NG:-NG, NG:-NG].astype(np.float64))
            lo = np.zeros((self.B, self.Nx, self.Ny), t)
            lo[:, NG:-NG, NG:-NG] = (e64 - e64.astype(t)).astype(t)
            self.Ulo[0].assign(lo)
        for arr, val in zip(self.U[0], (e, _as3(qx, self.B, self.nx, self.ny, t), _as3(qy, self.B, self.nx, self.ny, t))):
            full = np.zeros((self.B, self.Nx, self.Ny), t)
            full[:, NG:-NG, NG:-NG] = val
            if arr is self.U[0][0]:
                full = np.maximum(full, self.zb_np)
            arr.assign(full)
        self._bc(self.U[0])

    def state(self):
        e, a, c = (u.numpy()[:, NG:-NG, NG:-NG] for u in self.U[0])
        if self.mixed:     # hi + lo in float64: the level the update kernel actually carries
            e = e.astype(np.float64) + self.Ulo[0].numpy()[:, NG:-NG, NG:-NG]
        h = np.maximum(e - self.zb_np[:, NG:-NG, NG:-NG], 0.0)
        return {"eta": e, "qx": a, "qy": c, "h": h}

    @property
    def time(self):
        return float(self.t_arr.numpy()[0])

    def mass(self):
        return self.state()["h"].sum(axis=(1, 2), dtype=np.float64) * self.dx * self.dy

    def budget_np(self):
        return self.budget.numpy()

    def face_discharge_x(self):
        """Exact conservative discharge through every x-face (B, nx+1) [m3/s], from the mass component of the
        numerical flux of the last stage (equal to the step flux at steady state)."""
        f = self.fx.numpy()[..., 0]
        return f[:, NG - 1:self.Nx - NG, NG:self.Ny - NG].sum(-1, dtype=np.float64) * self.dy

    def set_n(self, n):
        self.nman.assign(np.pad(_as3(n, self.B, self.nx, self.ny, self.npt), ((0, 0), (NG, NG), (NG, NG)), mode="edge"))

    def set_bc_profile(self, side, prof):
        k = SIDES.index(side)
        vals = self.bcv.numpy()
        L = self.ny if side in "WE" else self.nx
        vals[:, k, NG:NG + L] = np.broadcast_to(np.asarray(prof, self.npt), (self.B, L))
        self.bcv.assign(vals)

    # ------------------------------------------------------------------ kernels
    def _bc(self, U):
        wp.launch(self.mod.bc_kernel, dim=(self.B, self.Nx, self.Ny),
                  inputs=[U[0], U[1], U[2], self.zb, self.bct, self.bcv], device=self.device)

    def _stage(self, kb, kin, kout, alpha, wbud, toff):
        m, d, dim = self.mod, self.device, (self.B, self.Nx, self.Ny)
        Ubase, Uin, Uout = self.U[kb], self.U[kin], self.U[kout]
        lo = [self.Ulo[kb], self.Ulo[kin], self.Ulo[kout]] if self.mixed else []
        self._bc(Uin)
        if self.order == 2:
            wp.launch(m.slopes_kernel, dim=dim, inputs=[*Uin, self.zb, self.sx, self.sy], device=d)
        wp.launch(m.flux_x_kernel, dim=dim, inputs=[*Uin, self.zb, self.sx, self.g, self.fx], device=d)
        wp.launch(m.flux_y_kernel, dim=dim, inputs=[*Uin, self.zb, self.sy, self.g, self.fy], device=d)
        wp.launch(m.update_kernel, dim=dim,
                  inputs=[*Ubase, *Uin, self.zb, self.nman, self.sx, self.sy, self.fx, self.fy,
                          self.dt_arr, self.t_arr, float(alpha), float(wbud), float(toff),
                          self.dx, self.dy, self.g, self.x0, self.y0, *Uout, self.budget, *lo], device=d)

    def _step(self, ks, km, kd):
        m, d, dim = self.mod, self.device, (self.B, self.Nx, self.Ny)
        src, dst = self.U[ks], self.U[kd]
        self._bc(src)
        wp.launch(m.speed_kernel, dim=dim, inputs=[*src, self.zb, self.g, self.dx, self.dy, self.smax], device=d)
        wp.launch(m.dt_kernel, dim=1, inputs=[self.smax, self.dt_arr, self.t_arr, self.cfl, self.dt_max, self.t_end],
                  device=d)
        if self.order == 2:      # SSP-RK2 (Heun)
            self._stage(ks, ks, km, 0.0, 0.5, 0.0)
            self._stage(ks, km, kd, 0.5, 0.5, 1.0)
        else:                    # forward Euler
            self._stage(ks, ks, kd, 0.0, 1.0, 0.0)
        self._bc(dst)

    def _two_steps(self):
        self._step(0, 1, 2)
        self._step(2, 1, 0)

    def advance(self, n_steps, use_graph=True):
        """Advance an even number of steps (rounded up)."""
        pairs = (int(n_steps) + 1) // 2
        cuda = str(self.device).startswith("cuda")
        if cuda and use_graph:
            if self._graph is None or self._graph_tend != self.t_end:
                self._graph_tend = self.t_end
                with wp.ScopedCapture(device=self.device) as cap:
                    self._two_steps()
                self._graph = cap.graph
            for _ in range(pairs):
                wp.capture_launch(self._graph)
        else:
            for _ in range(pairs):
                self._two_steps()
        self.steps += 2 * pairs

    def run_until(self, t_end, chunk=200, max_steps=10**8, callback=None):
        # the clock lives on the device in the solver precision: compare against the target rounded to that
        # precision with a few-ulp tolerance, otherwise a target float32 cannot represent is never "reached"
        if self.mixed:     # float64 clock; the last, clipped step is a float32 dt, which leaves a remainder of at most
            self.t_end, tol = float(t_end), 1e-6     # ~3e-7 s even at dt ~ 5 s (and ~1e-12 s at dt ~ 4e-5 s)
        else:
            self.t_end = float(self.npt(t_end))
            tol = 4.0 * float(np.spacing(self.npt(max(1.0, abs(self.t_end)))))
        t0 = _time.time()
        while self.steps < max_steps:
            self.advance(chunk)
            tnow = self.time
            if callback:
                callback(self)
            if tnow >= self.t_end - tol:
                break
        if str(self.device).startswith("cuda"):
            wp.synchronize_device(self.device)
        return _time.time() - t0

    def run_steps(self, n_steps, chunk=1000, callback=None):
        self.t_end = 1e30
        t0 = _time.time()
        done = 0
        while done < n_steps:
            k = min(chunk, n_steps - done)
            self.advance(k)
            done += k + (k % 2)
            if callback:
                callback(self)
        if str(self.device).startswith("cuda"):
            wp.synchronize_device(self.device)
        return _time.time() - t0
