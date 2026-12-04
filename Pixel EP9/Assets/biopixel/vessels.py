"""BioPixel reusable vascular asset: capillary / venule with endothelium, basement membrane,
plasma and flowing erythrocytes, with an optional localized wall-injury model."""
import numpy as np
from .core import *
from .cells import rbc, C_ENDO, C_BM, C_PLASMA, C_NUCL

C_SVMP = col('e8913a')


class Vessel:
    def __init__(self, p0, d, r_lumen=56.0, wall=9.0, bm=4.0, cell_len=115.0, seed=0, n_rbc=40, spacing=78.0,
                 speed=150.0, rbc_r=None):
        self.p0 = np.array(p0, float); self.d = np.array(d, float) / np.linalg.norm(d)
        self.n = np.array([-self.d[1], self.d[0]])
        self.rl = r_lumen; self.wall = wall; self.bm = bm; self.cell_len = cell_len; self.seed = seed
        rng = np.random.default_rng(seed)
        self.rbc_off = rng.normal(0, 4, n_rbc); self.rbc_ph = rng.uniform(0, 6.28, n_rbc)
        self.rbc_jit = rng.uniform(-10, 10, n_rbc); self.spacing = spacing; self.speed = speed
        self.n_rbc = n_rbc; self.rbc_r = rbc_r or r_lumen * 0.86

    def frame(self, X, Y):
        rx = X - self.p0[0]; ry = Y - self.p0[1]
        return rx * self.d[0] + ry * self.d[1], rx * self.n[0] + ry * self.n[1]

    def render(self, img, cam, t, injury=None, front_alpha=0.32, flow_mod=1.0, skip_rbc=()):
        """injury: dict(along=, w=, open=0..1, bm=0..1)  (wall gap on the +n side)."""
        X, Y = cam.world_grid()
        al, pp = self.frame(X, Y)
        z = cam.zoom
        # endothelial nuclei bulge into the wall
        cell_i = np.floor((al + (pp > 0) * self.cell_len * 0.5) / self.cell_len)
        cpos = np.mod(al + (pp > 0) * self.cell_len * 0.5, self.cell_len) / self.cell_len
        bulge = 7.0 * np.exp(-((cpos - 0.5) / 0.14) ** 2)
        rw = self.rl + self.wall + bulge
        ro = rw + self.bm
        gapm = np.zeros_like(al); bmg = np.zeros_like(al)
        if injury is not None:
            g = np.exp(-((al - injury['along']) / injury['w']) ** 2) * (pp > 0)
            gapm = g * injury.get('open', 0.0)
            bmg = np.exp(-((al - injury['along']) / (injury['w'] * 2.2)) ** 2) * (pp > 0) * injury.get('bm', 0.0)
        ap = np.abs(pp)
        lumen = ap < self.rl
        wallm = (ap >= self.rl) & (ap < rw) & (gapm < 0.5)
        bmm = (ap >= rw) & (ap < ro) & (bmg < 0.6)
        # lumen: plasma seen through the translucent front wall, darker at depth edges
        depth = np.sqrt(clamp01(1 - (pp / self.rl) ** 2))
        plasma = C_PLASMA * (0.45 + 0.5 * depth)[..., None]
        img = np.where(lumen[..., None], plasma, img)
        # erythrocytes, single file (capillary diameter ~ RBC diameter)
        sp = self.spacing
        for k in range(self.n_rbc):
            if k in skip_rbc:
                continue
            a = k * sp + t * self.speed * flow_mod + self.rbc_jit[k]
            base = (np.array([cam.cx, cam.cy]) - self.p0).dot(self.d) - self.n_rbc * sp / 2
            a = np.mod(a - base, self.n_rbc * sp) + base
            p = self.p0 + self.d * a + self.n * self.rbc_off[k]
            sx, sy = cam.to_screen(*p)
            if sx < -80 or sx > W + 80 or sy < -80 or sy > H + 80:
                continue
            tilt = 0.55 + 0.35 * np.sin(t * 1.5 + self.rbc_ph[k])
            rot = np.arctan2(self.d[1], self.d[0]) + np.pi / 2 + 0.25 * np.sin(t + self.rbc_ph[k])
            img = rbc(img, sx, sy, self.rbc_r * z, tilt, rot, deform=0.6)
        # wall (endothelium) + basement membrane, translucent front surface over lumen
        wh = np.sqrt(clamp01(1 - ((ap - self.rl) / (rw - self.rl + 1e-6) * 2 - 1) ** 2)) * (rw - self.rl)
        junction = (np.abs(cpos - 0.02) < 0.012) | (np.abs(cpos - 0.98) < 0.012)
        walb = mix(C_ENDO, C_NUCL, 0.8 * (np.exp(-((cpos - 0.5) / 0.1) ** 2) * (ap > self.rl + 3)))
        walb = mix(walb, C_ENDO * 0.6, 0.6 * junction)
        wsh = shade(wh * z, walb, strength=0.4, amb=0.3, wrap=0.5, spec=0.3, shin=20, sss=0.4, sss_col=col('ff7070'),
                    rim=0.6, rim_col=col('ffd0d0'))
        img = np.where(wallm[..., None], wsh, img)
        fib = 0.75 + 0.25 * np.sin(al * 0.8 + pp * 0.3) * np.sin(al * 0.31)
        bsh = C_BM * fib[..., None] * 0.95
        img = np.where(bmm[..., None], bsh, img)
        # front wall translucency with endothelial cell outlines over the lumen
        cx_ = np.mod(al + 37 * np.floor(pp / 20), self.cell_len)
        front = (np.abs(cx_ - 2) < 1.4) & lumen
        img = over(img, C_ENDO * 1.05, lumen * front_alpha * (0.5 + 0.5 * (1 - depth)))
        img = over(img, C_ENDO * 0.8, front * 0.12)
        # cylindrical vessel shading (light from upper left)
        vs = np.sqrt(clamp01(1 - (pp / ro) ** 2))
        inside = ap < ro
        img = np.where(inside[..., None], img * (0.75 + 0.35 * vs * (1 - 0.3 * (pp / ro)))[..., None], img)
        return img
