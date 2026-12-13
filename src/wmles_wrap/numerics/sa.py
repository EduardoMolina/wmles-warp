"""Spalart-Allmaras turbulence model (negative SA, Allmaras, Johnson & Spalart, ICCFD7 2012),
segregated from the mean flow (RANS stage R2, docs/plan_rans.md).

The working variable nut (nu tilde, nondimensional like nu = mu*/rho) is a padded scalar per
sub-block in the residual precision. Model, as on the NASA TMR "SA-neg" page (no trip term,
with f_t2):

    D nut/Dt = P - D + 1/sigma [div((nu + nut f_n) grad nut) + c_b2 |grad nut|^2]
    nut >= 0:  P = c_b1 (1 - f_t2) S~ nut,   D = (c_w1 f_w - c_b1 f_t2 / kappa^2) (nut / d)^2
    nut <  0:  P = c_b1 (1 - c_t3) Omega nut, D = -c_w1 (nut / d)^2,  f_n = (c_n1 + chi^3)/(c_n1 - chi^3)
    S~ = Omega + S_bar if S_bar >= -c_v2 Omega, else Omega + Omega (c_v2^2 Omega + c_v3 S_bar) /
         ((c_v3 - 2 c_v2) Omega - S_bar),   S_bar = nut f_v2 / (kappa^2 d^2)
    mu_t = rho nut f_v1 for nut > 0, else 0.

Discretization (cell-centred, first order in convection as in the TMR verification codes):
    convection    sum_f min(u_f.S, 0) (nut_j - nut_i)                           (upwind)
    diffusion     1/sigma sum_f [nu_f + nut~_f + c_b2 (nut_f - nut_i)] (nut_j - nut_i) (S.d)/(d.d)
                  with nut~ = nut f_n, from div((nu + nut f_n + c_b2 nut) grad nut) - c_b2 nut lap nut
    source        V (P - D), Omega = |curl u| from the Green-Gauss gradients, d = wall distance.
Boundary ghosts: walls -nut_i (nut = 0 on the wall), slip +nut_i, far field/inflow nut_inf where
the flow enters and the first cell where it leaves (blended smoothly in u_n/a over 0.05),
outflow/extrapolation the first cell.

Corrections (rans.turbulence sa-rc, sa-qcr2000, sa-rc-qcr2000; NASA TMR SA page):
    RC (Spalart-Shur rotation/curvature, Shur et al. AIAA J. 38(5) 2000): the production becomes
    c_b1 (f_r1 - f_t2) S~ nut, with
        f_r1 = (1 + c_r1) 2 r* / (1 + r*) [1 - c_r3 atan(c_r2 r~)] - c_r1,   r* = S / Omega,
        r~ = 2 Omega_ik S_jk DS_ij/Dt / D^4,   D^2 = (S^2 + Omega^2) / 2,
    S^2 = 2 S_ij S_ij, Omega^2 = 2 Omega_ij Omega_ij (no frame rotation), c_r1 = 1, c_r2 = 12,
    c_r3 = 1. DS_ij/Dt = u . grad S_ij (steady: the time derivative is dropped) by Green-Gauss on
    the cell gradients, (1/V) sum_f (S_j - S_i)/2 (u_i . S_f) over the faces to interior and
    interface neighbours (zero difference across physical boundaries). f_r1 is a cell field
    (k_rotation, refreshed by every residual()); the negative-SA branch (nut < 0) is unchanged.
    QCR2000: in the turbulent stress of the mean-flow viscous flux (kernels.py k_flux, Params.qcr).

With dual time stepping (solver.mode: urans) the residual contains the physical time derivative
-V [c0 (nut - nut_n) - c1 (nut_n - nut_{n-1})] and the operator c0 V, as in the mean flow; DS_ij/Dt of
SA-RC keeps its steady form (the time derivative of S_ij is dropped). On a moving grid
(grid/motion.py) the upwind convection uses the velocity relative to the faces, u_f.S - v_g.S; the
equation is in advective form, so V in the time derivative is the new volume and no volume change
enters.

Implicit step (after the mean-flow update, same pseudo-time step and line structure): scalar
backward Euler, (V/dtau + dRes/dnut) dnut = R_nut, with upwind convection, frozen-coefficient
diffusion (coefficients clipped at 0), and the positive part of the full d(D - P)/dnut (finite
difference in the residual precision) on the diagonal.
"""

# NOTE: no "from __future__ import annotations": Warp must resolve closure types in kernel signatures.

import numpy as np
import warp as wp

from ..parallel.streams import launch_concurrent
from ..precision import MixedPrecision, kernel_factory
from .kernels import (BC_DIRICHLET, BC_EXTRAPOLATE, BC_FARFIELD, BC_INFLOW, BC_INFLOW_TOTAL, BC_OUTFLOW,
                      BC_SLIP,
                      BC_WALL_ADIABATIC, BC_WALL_ISOTHERMAL, make_kernels)
from .reductions import SumSquares

# model constants
CB1, SIGMA, CB2, KAPPA = 0.1355, 2.0 / 3.0, 0.622, 0.41
CW2, CW3, CV1, CT3, CT4, CN1, CV2, CV3 = 0.3, 2.0, 7.1, 1.2, 0.5, 16.0, 0.7, 0.9
CW1 = CB1 / KAPPA**2 + (1.0 + CB2) / SIGMA
CR1, CR2, CR3 = 1.0, 12.0, 1.0  # SA-RC


def sa_rotation_numpy(G, DS):
    """f_r1 of SA-RC (numpy, float64) from the velocity gradient G[..., i, j] = du_i/dx_j and
    DS[..., i, j] = DS_ij/Dt; identical to the kernel's rotation_function (verification)."""
    G, DS = np.asarray(G, dtype=np.float64), np.asarray(DS, dtype=np.float64)
    Gt = np.swapaxes(G, -1, -2)
    S, W = 0.5 * (G + Gt), 0.5 * (G - Gt)
    s2 = 2.0 * np.einsum("...ij,...ij->...", S, S)
    w2 = 2.0 * np.einsum("...ij,...ij->...", W, W)
    d2 = 0.5 * (s2 + w2)
    ok = d2 > 1e-30
    d2s = np.where(ok, d2, 1.0)
    rt = 2.0 * np.einsum("...ik,...jk,...ij->...", W, S, DS) / d2s / d2s
    sa, wa = np.sqrt(s2), np.sqrt(w2)
    rstar2 = 2.0 * sa / np.where(ok, sa + wa, 1.0)  # 2 r* / (1 + r*)
    fr1 = (1.0 + CR1) * rstar2 * (1.0 - CR3 * np.arctan(CR2 * rt)) - CR1
    return np.where(ok, fr1, 1.0)


def sa_source_numpy(nt, om, nu, d, fr1=1.0):
    """P - D (numpy, float64), identical to the kernel's source_value (verification); fr1: SA-RC."""
    nt, om, nu, d, fr1 = (np.asarray(a, dtype=np.float64) for a in (nt, om, nu, d, fr1))
    kd2 = KAPPA**2 * d * d
    chi = nt / nu
    fv1 = chi**3 / (chi**3 + CV1**3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    sbar = nt * fv2 / kd2
    st = np.where(sbar >= -CV2 * om, om + sbar,
                  om + om * (CV2**2 * om + CV3 * sbar) / ((CV3 - 2 * CV2) * om - sbar))
    ft2 = CT3 * np.exp(-CT4 * chi**2)
    r = np.where(st > 1e-30, np.minimum(nt / np.where(st > 1e-30, st, 1.0) / kd2, 10.0), 10.0)
    g = r + CW2 * (r**6 - r)
    fw = g * ((1 + CW3**6) / (g**6 + CW3**6)) ** (1 / 6)
    pos = CB1 * (fr1 - ft2) * st * nt - (CW1 * fw - CB1 / KAPPA**2 * ft2) * (nt / d) ** 2
    neg = CB1 * (1 - CT3) * om * nt + CW1 * (nt / d) ** 2
    return np.where(nt >= 0, pos, neg)


@kernel_factory
def sa_kernels(mp: MixedPrecision):
    R = mp.residual
    rs, rv3, rv5 = R.scalar, R.vec3, R.vec5
    s = mp.solve.scalar
    s6 = wp.types.vector(6, s)  # per-face off-diagonal coefficients of a cell (face 2 a + side)
    K = make_kernels(R)
    Params, mat33 = K["Params"], K["mat33"]
    zero, one, half, two = rs(0.0), rs(1.0), rs(0.5), rs(2.0)
    c15, sixth, four_thirds = rs(1.5), rs(1.0 / 6.0), rs(4.0 / 3.0)
    cb1, sigma, cb2, kappa = rs(CB1), rs(SIGMA), rs(CB2), rs(KAPPA)
    cw1, cw2, cw3, cv1 = rs(CW1), rs(CW2), rs(CW3), rs(CV1)
    ct3, ct4, cn1, cv2, cv3 = rs(CT3), rs(CT4), rs(CN1), rs(CV2), rs(CV3)
    cw3_6 = rs(CW3**6)
    cr1, cr2, cr3 = rs(CR1), rs(CR2), rs(CR3)
    cv1_3 = rs(CV1**3)
    rmax = rs(10.0)
    smooth_bc = rs(0.05)
    fd_rel = rs(1e-6)
    tiny = rs(1e-30)
    wall_a, wall_i, slip = BC_WALL_ADIABATIC, BC_WALL_ISOTHERMAL, BC_SLIP
    farfield, inflow, dirichlet = BC_FARFIELD, BC_INFLOW, BC_DIRICHLET
    extrap, outflow, inflow_t = BC_EXTRAPOLATE, BC_OUTFLOW, BC_INFLOW_TOTAL

    @wp.func
    def visc(T: rs, p: Params):
        m = one
        if p.visc_model == 0:
            m = wp.pow(T, c15) * (one + p.s_nd) / (T + p.s_nd)
        elif p.visc_model == 1:
            m = wp.pow(T, p.power_exp)
        return m * p.inv_re

    @wp.func
    def nu_lam(W: rv5, p: Params):
        return visc(W[4] / (W[0] * p.R), p) / W[0]

    @wp.func
    def fv1(chi: rs):
        c3 = chi * chi * chi
        return c3 / (c3 + cv1_3)

    @wp.func
    def nut_diff(nt: rs, nu: rs):
        """nut f_n (negative SA diffusion coefficient part)."""
        out = nt
        if nt < zero:
            c3 = (nt / nu) * (nt / nu) * (nt / nu)
            out = nt * (cn1 + c3) / (cn1 - c3)
        return out

    @wp.func
    def cell(axis: int, n: int, t1: int, t2: int):
        if axis == 0:
            return wp.vec3i(n, t1, t2)
        if axis == 1:
            return wp.vec3i(t1, n, t2)
        return wp.vec3i(t1, t2, n)

    @wp.func
    def face_S(Si: wp.array3d(dtype=rv3), Sj: wp.array3d(dtype=rv3), Sk: wp.array3d(dtype=rv3),
               idx: wp.vec3i, a: int, side: int):
        f = wp.vec3i(idx[0], idx[1], idx[2])
        if side == 1:
            f[a] = f[a] + 1
        S = rv3()
        if a == 0:
            S = Si[f[0], f[1], f[2]]
        elif a == 1:
            S = Sj[f[0], f[1], f[2]]
        else:
            S = Sk[f[0], f[1], f[2]]
        if side == 0:
            S = -S
        return S

    @wp.func
    def rotation_function(G: mat33, DS: mat33):
        """f_r1 of SA-RC from G_ij = du_i/dx_j and DS_ij/Dt (1 where the flow has no gradients)."""
        Sm = half * (G + wp.transpose(G))
        Wm = half * (G - wp.transpose(G))
        s2 = two * wp.ddot(Sm, Sm)
        w2 = two * wp.ddot(Wm, Wm)
        d2 = half * (s2 + w2)
        f = one
        if d2 > tiny:
            rt = two * wp.ddot(Wm * Sm, DS) / d2 / d2  # sum_ij (W S)_ij DS_ij = W_ik S_jk DS_ij (S symmetric)
            sa = wp.sqrt(s2)
            f = (one + cr1) * (two * sa / (sa + wp.sqrt(w2))) * (one - cr3 * wp.atan(cr2 * rt)) - cr1
        return f

    @wp.func
    def source_value(nt: rs, om: rs, nu: rs, d: rs, fr1: rs):
        """P - D of the negative SA model; fr1: SA-RC rotation function (1: standard SA)."""
        kd2 = kappa * kappa * d * d
        src = rs(0.0)
        if nt >= zero:
            chi = nt / nu
            f1 = fv1(chi)
            fv2 = one - chi / (one + chi * f1)
            sbar = nt * fv2 / kd2
            st = om + sbar
            if sbar < -cv2 * om:
                st = om + om * (cv2 * cv2 * om + cv3 * sbar) / ((cv3 - two * cv2) * om - sbar)
            ft2 = ct3 * wp.exp(-ct4 * chi * chi)
            r = rmax
            if st > tiny:
                r = wp.min(nt / (st * kd2), rmax)
            g = r + cw2 * (wp.pow(r, rs(6.0)) - r)
            fw = g * wp.pow((one + cw3_6) / (wp.pow(g, rs(6.0)) + cw3_6), sixth)
            src = cb1 * (fr1 - ft2) * st * nt - (cw1 * fw - cb1 / (kappa * kappa) * ft2) * (nt / d) * (nt / d)
        else:
            src = cb1 * (one - ct3) * om * nt + cw1 * (nt / d) * (nt / d)
        return src

    @wp.func
    def source(nt: rs, W: rv5, G: mat33, d: rs, fr1: rs, p: Params):
        """(P - D, max(-d(P - D)/dnut, 0)); the derivative by a float64 one-sided difference, so
        f_w(r(nut)), S~(nut) and f_t2 are included (dropping them under-estimates the destruction
        derivative near walls by more than half and the iteration oscillates at high CFL)."""
        om = wp.length(rv3(G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]))
        nu = nu_lam(W, p)
        src = source_value(nt, om, nu, d, fr1)
        h = fd_rel * (wp.abs(nt) + nu)
        dsrc = (source_value(nt + h, om, nu, d, fr1) - src) / h
        return wp.vector(src, wp.max(-dsrc, zero))

    @wp.func
    def face_coefs(Wi: rv5, Wj: rv5, nti: rs, ntj: rs, xi: rv3, xj: rv3, S: rv3, vg: rs, p: Params):
        """(min(u_f.S - vg, 0), diffusion coefficient [..] (S.d)/(d.d) / sigma) for face i -> j; vg:
        volume swept by the face per unit time (moving grids, else 0)."""
        uf = half * rv3(Wi[1] + Wj[1], Wi[2] + Wj[2], Wi[3] + Wj[3])
        vn = wp.min(wp.dot(uf, S) - vg, zero)
        dd = xj - xi
        w = wp.dot(S, dd) / wp.dot(dd, dd)
        nui = nu_lam(Wi, p)
        nuj = nu_lam(Wj, p)
        coef = half * (nui + nuj) + half * (nut_diff(nti, nui) + nut_diff(ntj, nuj)) + cb2 * (half * (nti + ntj) - nti)
        return wp.vector(vn, coef * w / sigma)

    # face_coefs in the solve precision, for the line sweeps (FP64 is 1/64 rate on the GPUs; the
    # centroid difference is taken in the residual precision before the conversion)
    sv3, sv5 = mp.solve.vec3, mp.solve.vec5
    s_zero, s_one, s_half, s_c15 = s(0.0), s(1.0), s(0.5), s(1.5)
    s_cb2, s_cn1, s_inv_sigma = s(CB2), s(CN1), s(1.0 / SIGMA)

    @wp.func
    def to_s5(W: rv5):
        return sv5(s(W[0]), s(W[1]), s(W[2]), s(W[3]), s(W[4]))

    @wp.func
    def to_s3(x: rv3):
        return sv3(s(x[0]), s(x[1]), s(x[2]))

    @wp.func
    def nu_lam_s(W: sv5, p: Params):
        T = W[4] / (W[0] * s(p.R))
        m = s_one
        if p.visc_model == 0:
            sn = s(p.s_nd)
            m = wp.pow(T, s_c15) * (s_one + sn) / (T + sn)
        elif p.visc_model == 1:
            m = wp.pow(T, s(p.power_exp))
        return m * s(p.inv_re) / W[0]

    @wp.func
    def nut_diff_s(nt: s, nu: s):
        out = nt
        if nt < s_zero:
            c3 = (nt / nu) * (nt / nu) * (nt / nu)
            out = nt * (s_cn1 + c3) / (s_cn1 - c3)
        return out

    @wp.func
    def face_coefs_s(Wi: sv5, Wj: sv5, nti: s, ntj: s, dd: sv3, S: sv3, p: Params):
        """face_coefs in the solve precision; dd = x_j - x_i."""
        uf = s_half * sv3(Wi[1] + Wj[1], Wi[2] + Wj[2], Wi[3] + Wj[3])
        vn = wp.min(wp.dot(uf, S), s_zero)
        w = wp.dot(S, dd) / wp.dot(dd, dd)
        nui = nu_lam_s(Wi, p)
        nuj = nu_lam_s(Wj, p)
        coef = (s_half * (nui + nuj) + s_half * (nut_diff_s(nti, nui) + nut_diff_s(ntj, nuj))
                + s_cb2 * (s_half * (nti + ntj) - nti))
        return wp.vector(vn, coef * w * s_inv_sigma)

    @wp.func
    def ghost_factor(code: int, Wi: rv5, S: rv3, p: Params):
        """B in dnut_ghost = B dnut_i for the implicit operator (0: explicit)."""
        b = zero
        if code == wall_a or code == wall_i:
            b = -one
        elif code == slip or code == extrap or code == outflow:
            b = one
        elif code == farfield or code == inflow or code == inflow_t:
            un = wp.dot(rv3(Wi[1], Wi[2], Wi[3]), S / wp.length(S))
            b = half * (one + wp.tanh(un / (smooth_bc * wp.sqrt(p.gamma * Wi[4] / Wi[0]))))
        return b

    # ---- ghosts, eddy viscosity, residual -----------------------------------------------------
    @wp.kernel(module="unique")
    def k_ghost(nut: wp.array3d(dtype=rs), W: wp.array3d(dtype=rv5), S: wp.array3d(dtype=rv3), axis: int, side: int,
                ng: int, nc: int, code: int, nut_inf: rs, moving: int, vgrid: wp.array2d(dtype=wp.vec3d), p: Params):
        t1, t2 = wp.tid()
        fp = ng
        first = ng
        if side == 1:
            fp = ng + nc
            first = ng + nc - 1
        fi = cell(axis, fp, t1, t2)
        Sf = S[fi[0], fi[1], fi[2]]
        if side == 0:
            Sf = -Sf
        ci = cell(axis, first, t1, t2)
        W1 = W[ci[0], ci[1], ci[2]]
        n1 = nut[ci[0], ci[1], ci[2]]
        # far field/inflow: nut_inf where the flow enters, extrapolation where it leaves, blended
        # smoothly in u_n (as the mean-flow far field) so the residual stays smooth at u_n = 0
        u1 = rv3(W1[1], W1[2], W1[3])
        if moving == 1:  # relative to the boundary face
            vd = vgrid[t1, t2]
            u1 = u1 - rv3(rs(vd[0]), rs(vd[1]), rs(vd[2]))
        un = wp.dot(u1, Sf / wp.length(Sf))
        wgt = half * (one + wp.tanh(un / (smooth_bc * wp.sqrt(p.gamma * W1[4] / W1[0]))))
        for m in range(1, ng + 1):
            g = ng - m
            i = ng + m - 1
            if side == 1:
                g = ng + nc - 1 + m
                i = ng + nc - m
            i = wp.min(wp.max(i, ng), ng + nc - 1)
            gi = cell(axis, g, t1, t2)
            ii = cell(axis, i, t1, t2)
            v = n1
            if code == wall_a or code == wall_i:
                v = -nut[ii[0], ii[1], ii[2]]
            elif code == slip:
                v = nut[ii[0], ii[1], ii[2]]
            elif code == dirichlet:
                v = nut_inf
            elif code == farfield or code == inflow or code == inflow_t:
                v = wgt * n1 + (one - wgt) * nut_inf
            nut[gi[0], gi[1], gi[2]] = v

    @wp.kernel(module="unique")
    def k_mut(W: wp.array3d(dtype=rv5), nut: wp.array3d(dtype=rs), p: Params, mut: wp.array3d(dtype=rs)):
        i, j, k = wp.tid()
        Wc = W[i, j, k]
        nt = nut[i, j, k]
        m = zero
        if nt > zero:
            m = Wc[0] * nt * fv1(nt / nu_lam(Wc, p))
        mut[i, j, k] = m

    @wp.kernel(module="unique")
    def k_rotation(
        W: wp.array3d(dtype=rv5),
        GU: wp.array3d(dtype=mat33),
        Si: wp.array3d(dtype=rv3),
        Sj: wp.array3d(dtype=rv3),
        Sk: wp.array3d(dtype=rv3),
        vol: wp.array3d(dtype=rs),
        ng: int,
        nc: wp.vec3i,
        fcode: wp.array(dtype=int),
        fr1: wp.array3d(dtype=rs),
    ):
        """SA-RC f_r1 per interior cell; DS/Dt = u . grad S by Green-Gauss on the cell gradients
        (interior and interface neighbours; no contribution across physical boundaries)."""
        a0, b0, c0 = wp.tid()
        idx = wp.vec3i(a0 + ng, b0 + ng, c0 + ng)
        Wi = W[idx[0], idx[1], idx[2]]
        ui = rv3(Wi[1], Wi[2], Wi[3])
        G = GU[idx[0], idx[1], idx[2]]
        Si_ = half * (G + wp.transpose(G))
        acc = mat33()
        for a in range(3):
            for side in range(2):
                nb = wp.vec3i(idx[0], idx[1], idx[2])
                if side == 0:
                    nb[a] = nb[a] - 1
                else:
                    nb[a] = nb[a] + 1
                inside = nb[a] >= ng and nb[a] < ng + nc[a]
                if inside or fcode[2 * a + side] < 0:
                    Gn = GU[nb[0], nb[1], nb[2]]
                    S = face_S(Si, Sj, Sk, idx, a, side)
                    acc = acc + (half * wp.dot(ui, S)) * (half * (Gn + wp.transpose(Gn)) - Si_)
        fr1[a0, b0, c0] = rotation_function(G, acc / vol[idx[0], idx[1], idx[2]])

    @wp.kernel(module="unique")
    def k_residual(
        W: wp.array3d(dtype=rv5),
        GU: wp.array3d(dtype=mat33),
        nut: wp.array3d(dtype=rs),
        dwall: wp.array3d(dtype=rs),
        xc: wp.array3d(dtype=rv3),
        Si: wp.array3d(dtype=rv3),
        Sj: wp.array3d(dtype=rv3),
        Sk: wp.array3d(dtype=rv3),
        vol: wp.array3d(dtype=rs),
        fr1: wp.array3d(dtype=rs),
        rc: int,
        ng: int,
        p: Params,
        nut_n: wp.array3d(dtype=rs),
        nut_m: wp.array3d(dtype=rs),
        has_dt: int,
        ct0: rs,
        ct1: rs,
        moving: int,
        Vi: wp.array3d(dtype=wp.float64),
        Vj: wp.array3d(dtype=wp.float64),
        Vk: wp.array3d(dtype=wp.float64),
        Rn: wp.array3d(dtype=rs),
    ):
        a0, b0, c0 = wp.tid()
        idx = wp.vec3i(a0 + ng, b0 + ng, c0 + ng)
        Wi = W[idx[0], idx[1], idx[2]]
        nti = nut[idx[0], idx[1], idx[2]]
        xi = xc[idx[0], idx[1], idx[2]]
        acc = rs(0.0)
        for a in range(3):
            for side in range(2):
                nb = wp.vec3i(idx[0], idx[1], idx[2])
                if side == 0:
                    nb[a] = nb[a] - 1
                else:
                    nb[a] = nb[a] + 1
                S = face_S(Si, Sj, Sk, idx, a, side)
                ntj = nut[nb[0], nb[1], nb[2]]
                vg = zero  # outward swept-volume rate of the face (moving grids)
                if moving == 1:
                    if a == 0:
                        vg = rs(Vi[a0 + side, b0, c0])
                    elif a == 1:
                        vg = rs(Vj[a0, b0 + side, c0])
                    else:
                        vg = rs(Vk[a0, b0, c0 + side])
                    if side == 0:
                        vg = -vg
                c = face_coefs(Wi, W[nb[0], nb[1], nb[2]], nti, ntj, xi, xc[nb[0], nb[1], nb[2]], S, vg, p)
                acc = acc + (c[1] - c[0]) * (ntj - nti)
        V = vol[idx[0], idx[1], idx[2]]
        fr = rs(1.0)
        if rc == 1:
            fr = fr1[a0, b0, c0]
        src = source(nti, Wi, GU[idx[0], idx[1], idx[2]], dwall[idx[0], idx[1], idx[2]], fr, p)
        res = acc + V * src[0]
        if has_dt == 1:  # physical time derivative (dual time)
            nn = nut_n[idx[0], idx[1], idx[2]]
            res = res - V * (ct0 * (nti - nn) - ct1 * (nn - nut_m[idx[0], idx[1], idx[2]]))
        Rn[a0, b0, c0] = res

    # ---- implicit step --------------------------------------------------------------------------
    @wp.kernel(module="unique")
    def k_assemble(
        W: wp.array3d(dtype=rv5),
        GU: wp.array3d(dtype=mat33),
        nut: wp.array3d(dtype=rs),
        mut: wp.array3d(dtype=rs),
        dwall: wp.array3d(dtype=rs),
        xc: wp.array3d(dtype=rv3),
        Si: wp.array3d(dtype=rv3),
        Sj: wp.array3d(dtype=rv3),
        Sk: wp.array3d(dtype=rv3),
        vol: wp.array3d(dtype=rs),
        fr1: wp.array3d(dtype=rs),
        rc: int,
        cfl: rs,
        ct0: rs,
        ng: int,
        nc: wp.vec3i,
        la: int,
        fcode: wp.array(dtype=int),
        p: Params,
        Dn: wp.array3d(dtype=s),
        Ln: wp.array3d(dtype=s),
        Un: wp.array3d(dtype=s),
        Cn: wp.array3d(dtype=s6),
    ):
        a0, b0, c0 = wp.tid()
        idx = wp.vec3i(a0 + ng, b0 + ng, c0 + ng)
        Wi = W[idx[0], idx[1], idx[2]]
        nti = nut[idx[0], idx[1], idx[2]]
        xi = xc[idx[0], idx[1], idx[2]]
        V = vol[idx[0], idx[1], idx[2]]
        ui = rv3(Wi[1], Wi[2], Wi[3])
        snd = wp.sqrt(p.gamma * Wi[4] / Wi[0])
        lam = rs(0.0)
        ssum = rs(0.0)
        for a in range(3):
            sa = half * (face_S(Si, Sj, Sk, idx, a, 1) - face_S(Si, Sj, Sk, idx, a, 0))
            lam = lam + wp.abs(wp.dot(ui, sa)) + snd * wp.length(sa)
            ssum = ssum + wp.dot(sa, sa)
        mu = visc(Wi[4] / (Wi[0] * p.R), p) + mut[idx[0], idx[1], idx[2]]
        lam = lam + two * mu / Wi[0] * wp.max(four_thirds, p.gamma / p.prandtl) * ssum / V
        diag = lam / cfl + ct0 * V  # pseudo time plus physical time derivative (0 when steady)
        lo = rs(0.0)
        up = rs(0.0)
        Wi_s = to_s5(Wi)
        nti_s = s(nti)
        cn = s6()
        for a in range(3):
            for side in range(2):
                nb = wp.vec3i(idx[0], idx[1], idx[2])
                if side == 0:
                    nb[a] = nb[a] - 1
                else:
                    nb[a] = nb[a] + 1
                S = face_S(Si, Sj, Sk, idx, a, side)
                # face coefficients in the solve precision, as in k_line (the blocks are stored in it)
                c = face_coefs_s(Wi_s, to_s5(W[nb[0], nb[1], nb[2]]), nti_s, s(nut[nb[0], nb[1], nb[2]]),
                                 to_s3(xc[nb[0], nb[1], nb[2]] - xi), to_s3(S), p)
                dc = wp.max(c[1], s_zero)
                own = rs(dc - c[0])  # dRes_i/dnut_i
                off_s = c[0] - dc
                off = rs(off_s)  # dRes_i/dnut_j
                cn[2 * a + side] = off_s  # k_line: the neighbours off the line solve
                diag = diag + own
                inside = nb[a] >= ng and nb[a] < ng + nc[a]
                code = fcode[2 * a + side]
                if (not inside) and code >= 0:
                    diag = diag + off * ghost_factor(code, Wi, S, p)
                elif a == la and inside:
                    if side == 0:
                        lo = off
                    else:
                        up = off
        fr = rs(1.0)
        if rc == 1:
            fr = fr1[a0, b0, c0]
        src = source(nti, Wi, GU[idx[0], idx[1], idx[2]], dwall[idx[0], idx[1], idx[2]], fr, p)
        diag = diag + V * src[1]
        Dn[idx[0], idx[1], idx[2]] = s(diag)
        Ln[idx[0], idx[1], idx[2]] = s(lo)
        Un[idx[0], idx[1], idx[2]] = s(up)
        Cn[idx[0], idx[1], idx[2]] = cn

    @wp.kernel(module="unique")
    def k_factor(
        ng: int,
        nc: wp.vec3i,
        la: int,
        Dn: wp.array3d(dtype=s),
        Ln: wp.array3d(dtype=s),
        Un: wp.array3d(dtype=s),
        Pv: wp.array3d(dtype=s),
        G: wp.array3d(dtype=s),
    ):
        """Thomas forward elimination of every line, once per assembled system: pivots
        Pv = Dn - Ln G_prev and G = Un / Pv."""
        t1, t2 = wp.tid()
        n = nc[la]
        gp = s(0.0)
        for c in range(n):
            idx = cell(la, c + ng, t1 + ng, t2 + ng)
            dc = Dn[idx[0], idx[1], idx[2]]
            if c > 0:
                dc = dc - Ln[idx[0], idx[1], idx[2]] * gp
            gp = Un[idx[0], idx[1], idx[2]] / dc
            Pv[idx[0], idx[1], idx[2]] = dc
            G[idx[0], idx[1], idx[2]] = gp

    @wp.kernel(module="unique")
    def k_line(
        ng: int,
        nc: wp.vec3i,
        la: int,
        fcode: wp.array(dtype=int),
        Ln: wp.array3d(dtype=s),
        Cn: wp.array3d(dtype=s6),
        Pv: wp.array3d(dtype=s),
        G: wp.array3d(dtype=s),
        Rn: wp.array3d(dtype=rs),
        dn_in: wp.array3d(dtype=s),
        color: int,
        offset: int,
        n2: int,
        Y: wp.array3d(dtype=s),
        dn_out: wp.array3d(dtype=s),
    ):
        """One line sweep with the stored off-line coefficients (k_assemble) and the k_factor
        elimination; zebra colours as the mean-flow k_line."""
        t1, h2 = wp.tid()
        t2 = h2
        if color >= 0:
            t2 = 2 * h2 + (offset + t1 + color) % 2
            if t2 >= n2:
                return
        n = nc[la]
        yp = s(0.0)
        for c in range(n):
            idx = cell(la, c + ng, t1 + ng, t2 + ng)
            r = s(Rn[idx[0] - ng, idx[1] - ng, idx[2] - ng])
            cn = Cn[idx[0], idx[1], idx[2]]
            for a in range(3):
                for side in range(2):
                    nb = wp.vec3i(idx[0], idx[1], idx[2])
                    if side == 0:
                        nb[a] = nb[a] - 1
                    else:
                        nb[a] = nb[a] + 1
                    inside = nb[a] >= ng and nb[a] < ng + nc[a]
                    code = fcode[2 * a + side]
                    use = (not (a == la and inside)) and (inside or code < 0)
                    if use:
                        r = r - cn[2 * a + side] * dn_in[nb[0], nb[1], nb[2]]
            if c > 0:
                r = r - Ln[idx[0], idx[1], idx[2]] * yp
            yp = r / Pv[idx[0], idx[1], idx[2]]
            Y[idx[0], idx[1], idx[2]] = yp
        x = s(yp)
        last = cell(la, n - 1 + ng, t1 + ng, t2 + ng)
        dn_out[last[0], last[1], last[2]] = x
        for cc in range(n - 1):
            c = n - 2 - cc
            idx = cell(la, c + ng, t1 + ng, t2 + ng)
            x = Y[idx[0], idx[1], idx[2]] - G[idx[0], idx[1], idx[2]] * x
            dn_out[idx[0], idx[1], idx[2]] = x

    @wp.kernel(module="unique")
    def k_update(dn: wp.array3d(dtype=s), ng: int, nut: wp.array3d(dtype=rs)):
        a0, b0, c0 = wp.tid()
        nut[a0 + ng, b0 + ng, c0 + ng] = nut[a0 + ng, b0 + ng, c0 + ng] + rs(dn[a0 + ng, b0 + ng, c0 + ng])

    return k_ghost, k_mut, k_rotation, k_residual, k_assemble, k_factor, k_line, k_update


class SAModel:
    """SA state, ghosts, eddy viscosity, residual and implicit step for one Solver."""

    def __init__(self, solver):
        from .implicit import line_layout

        self.s = solver
        self.mp = solver_mixed(solver)
        (self.k_ghost, self.k_mut, self.k_rotation, self.k_residual, self.k_assemble, self.k_factor, self.k_line,
         self.k_update) = sa_kernels(self.mp)
        model = solver.cfg.rans.turbulence
        self.rc = model in ("sa-rc", "sa-rc-qcr2000")  # rotation/curvature correction (f_r1 field)
        g = solver.gas
        self.nut_inf = solver.cfg.rans.nut_inf_ratio * float(g.mu(np.float64(1.0))) / 1.0  # rho_inf = 1
        ng = solver.ng
        rp, sp = self.mp.residual, self.mp.solve
        self.layout = line_layout(solver)
        self.exact_fn = None  # verification: (x (N, 3), t) -> nut at dirichlet ghosts
        self.source_fn = None  # verification: (x (N, 3), t) -> nut forcing per unit volume
        self._src = {}  # sid -> (t, V * source)
        # time levels n and n - 1 (dual time, shift_time_levels)
        self.nut_n: dict[int, wp.array] = {}
        self.nut_m: dict[int, wp.array] = {}
        self._sumsq: SumSquares | None = None  # residual norm reduction, built on first use
        self.nut, self.R, self.D, self.L, self.U, self.Pv, self.G, self.Y, self.dn, self.dn2 = ({} for _ in range(10))
        self.C = {}  # off-line coefficients per cell (k_assemble -> k_line)
        # SA-RC f_r1 per interior cell, from the last residual(); without RC a single 1 that the kernels
        # do not read (a full FP64 field would be 8 B/cell)
        self.fr1 = {}
        self.factored = False  # Pv, G match the assembled D, L, U
        for sb in solver.subs:
            pad = sb.padded_shape_cells(ng)
            dev = sb.device
            self.nut[sb.id] = wp.full(pad, rp.scalar(self.nut_inf), dtype=rp.scalar, device=dev)
            self.R[sb.id] = wp.zeros(sb.nc, dtype=rp.scalar, device=dev)
            self.fr1[sb.id] = wp.full(sb.nc if self.rc else (1, 1, 1), rp.scalar(1.0), dtype=rp.scalar, device=dev)
            for arr in (self.D, self.L, self.U, self.Pv, self.G, self.Y, self.dn, self.dn2):
                arr[sb.id] = wp.zeros(pad, dtype=sp.scalar, device=dev)
            self.C[sb.id] = wp.zeros(pad, dtype=wp.types.vector(6, sp.scalar), device=dev)

    # ---- called from Integrator.rhs ---------------------------------------------------------
    def fill_ghosts(self, t: float = 0.0) -> None:
        """nu tilde ghosts in the order of Integrator.fill_ghosts (with overset interpolation)."""
        s = self.s
        s.halo.exchange(self.nut, stages=(0,))
        self._apply_bcs(t)
        s.halo.exchange(self.nut, stages=(1, 2))
        if s.overset is not None:
            s.overset.interpolate(self.nut)
            self._apply_bcs(t)
            s.halo.exchange(self.nut, stages=(1, 2))

    def _apply_bcs(self, t: float) -> None:
        s, ng = self.s, self.s.ng
        rs = self.mp.residual.scalar
        for sid, d in s.integrator.data.items():
            m = s.metrics[sid]
            S = (m.Si, m.Sj, m.Sk)
            for b in d.bcs:
                wp.launch(self.k_ghost, dim=b.dims,
                          inputs=[self.nut[sid], d.W, S[b.axis], b.axis, b.side, ng, d.sub.nc[b.axis], b.code,
                                  rs(self.nut_inf), *s.integrator.face_motion(sid, b.axis, b.side),
                                  s.integrator.params], device=d.sub.device)
            if self.exact_fn is not None:
                from ..parallel.halo import _kernels as halo_kernels

                scatter = halo_kernels(self.mp.residual.scalar)[1]
                for dr in d.dirichlet:
                    vals = wp.array(np.asarray(self.exact_fn(dr.xc, t)).astype(self.mp.residual.np_dtype),
                                    dtype=rs, device=d.sub.device)
                    wp.launch(scatter, dim=len(dr.xc), inputs=[vals, dr.idx], outputs=[self.nut[sid]],
                              device=d.sub.device)

    def eddy_viscosity(self, sid: int, d) -> None:
        wp.launch(self.k_mut, dim=d.W.shape, inputs=[d.W, self.nut[sid], self.s.integrator.params], outputs=[d.mut],
                  device=d.sub.device)

    # ---- residual and implicit step -----------------------------------------------------------
    def residual(self) -> None:
        """R_nut at the state of the last Integrator.rhs (ghosts, W, GU are current); with SA-RC
        also f_r1 (used by the next assemble)."""
        s, ng = self.s, self.s.ng
        dw = s.wall_distance().d
        if self.rc:
            self.rotation()
        rs, (c0, c1), t = self.mp.residual.scalar, s.integrator.bdf, s.integrator.t
        for sid, d in s.integrator.data.items():
            m = s.metrics[sid]
            nut_n = self.nut_n.get(sid, self.nut[sid])
            wp.launch(self.k_residual, dim=d.sub.nc,
                      inputs=[d.W, d.GU, self.nut[sid], dw[sid], m.xc, m.Si, m.Sj, m.Sk, m.vol, self.fr1[sid],
                              int(self.rc), ng, s.integrator.params, nut_n, self.nut_m.get(sid, nut_n), int(c0 > 0.0),
                              rs(c0), rs(c1), int(s.integrator.motion is not None),
                              *(s.integrator.swept(sid, ax) for ax in range(3))],
                      outputs=[self.R[sid]], device=d.sub.device)
            if self.source_fn is not None:
                if sid not in self._src or self._src[sid][0] != t:
                    xc = d.xc_interior.reshape(-1, 3)
                    v = s.interior(m.vol.numpy()).astype(np.float64)
                    self._src[sid] = (t, v * np.asarray(self.source_fn(xc, t)).reshape(d.sub.nc))
                self.R[sid] = wp.array((self.R[sid].numpy() + self._src[sid][1]).astype(self.mp.residual.np_dtype),
                                       dtype=self.mp.residual.scalar, device=d.sub.device)
        if s.overset is not None:
            s.overset.mask_interior(self.R)

    def shift_time_levels(self) -> None:
        """Dual time, at the start of a physical step: level n - 1 := n, n := the current nut."""
        for sid, a in self.nut.items():
            if sid not in self.nut_n:
                self.nut_n[sid] = wp.zeros_like(a)
            if sid not in self.nut_m:
                self.nut_m[sid] = wp.zeros_like(a)
            self.nut_n[sid], self.nut_m[sid] = self.nut_m[sid], self.nut_n[sid]
            wp.copy(self.nut_n[sid], a)

    def rotation(self) -> None:
        """SA-RC f_r1 at the state of the last Integrator.rhs (W, GU current)."""
        s, ng = self.s, self.s.ng
        for sid, d in s.integrator.data.items():
            m = s.metrics[sid]
            wp.launch(self.k_rotation, dim=d.sub.nc,
                      inputs=[d.W, d.GU, m.Si, m.Sj, m.Sk, m.vol, ng, wp.vec3i(*d.sub.nc), self.layout[sid].fcode],
                      outputs=[self.fr1[sid]], device=d.sub.device)

    def residual_norm(self) -> float:
        if self._sumsq is None:
            self._sumsq = SumSquares(self.s, 1)
        tot, n = self._sumsq(self.R)
        if self.s.overset is not None:
            n = self.s.overset.n_field
        return float(np.sqrt(tot[0] / max(n, 1))) / self.nut_inf

    def implicit_step(self, cfl: float, rcfg, zebra: bool) -> None:
        """Segregated scalar backward-Euler step: assemble, line sweeps, nut += dnut."""
        self.assemble(cfl)
        self.relax(rcfg, zebra)
        self.update()

    def assemble(self, cfl: float, c0: float | None = None) -> None:
        """Scalar line blocks from the state of the last Integrator.rhs; zeroes dnut. ``c0``: coefficient
        of V on the diagonal (default: the physical time derivative of the dual time stepping)."""
        c0 = self.s.integrator.bdf[0] if c0 is None else c0
        s, ng = self.s, self.s.ng
        dw = s.wall_distance().d
        P = s.integrator.params
        rs = self.mp.residual.scalar
        for sid, d in s.integrator.data.items():
            L, m = self.layout[sid], s.metrics[sid]
            wp.launch(self.k_assemble, dim=d.sub.nc,
                      inputs=[d.W, d.GU, self.nut[sid], d.mut, dw[sid], m.xc, m.Si, m.Sj, m.Sk, m.vol, self.fr1[sid],
                              int(self.rc), rs(cfl), rs(c0), ng, wp.vec3i(*d.sub.nc), L.la, L.fcode,
                              P],
                      outputs=[self.D[sid], self.L[sid], self.U[sid], self.C[sid]], device=d.sub.device)
            self.dn[sid].zero_()
            self.dn2[sid].zero_()
        if s.overset is not None:
            s.overset.mask_rows(self.L, self.U, {sid: L.la for sid, L in self.layout.items()})
        self.factored = False

    def factor(self, streams: int) -> None:
        """Forward elimination of every line (k_factor) for the assembled scalar blocks."""
        s, ng = self.s, self.s.ng
        launch_concurrent([(self.k_factor, self.layout[sid].dims,
                            [ng, wp.vec3i(*d.sub.nc), self.layout[sid].la, self.D[sid], self.L[sid], self.U[sid]],
                            [self.Pv[sid], self.G[sid]], d.sub.device) for sid, d in s.integrator.data.items()],
                          streams)
        self.factored = True

    def relax(self, rcfg, zebra: bool, rhs: dict | None = None, sweeps: int | None = None) -> int:
        """Line sweeps on the assembled scalar system with right-hand side ``rhs`` (sub id ->
        interior array in the residual precision; default the residual R_nut), starting from the
        current dnut. ``sweeps`` None: adaptive, as the mean flow. Returns the number of sweeps."""
        from .implicit import sweep_converged

        s, ng = self.s, self.s.ng
        rhs = self.R if rhs is None else rhs
        fixed = sweeps is not None
        if not self.factored:
            self.factor(rcfg.line_streams)
        done = 0
        for sweep in range(sweeps if fixed else rcfg.sweeps):
            check = (not fixed) and sweep + 1 >= rcfg.min_sweeps
            if check and zebra:
                for sid in self.dn:
                    wp.copy(self.dn2[sid], self.dn[sid])
            for color in ((0, 1) if zebra else (-1,)):
                launches = []
                for sid, d in s.integrator.data.items():
                    L = self.layout[sid]
                    out = self.dn[sid] if zebra else self.dn2[sid]
                    n1, n2 = L.dims
                    launches.append((self.k_line, (n1, (n2 + 1) // 2) if zebra else L.dims,
                                     [ng, wp.vec3i(*d.sub.nc), L.la, L.fcode, self.L[sid], self.C[sid], self.Pv[sid],
                                      self.G[sid], rhs[sid], self.dn[sid], color, L.offset, n2, self.Y[sid]],
                                     [out], d.sub.device))
                launch_concurrent(launches, rcfg.line_streams)
                if not zebra:
                    self.dn, self.dn2 = self.dn2, self.dn
                if s.overset is not None:
                    s.overset.mask_padded(self.dn)
                s.halo.exchange(self.dn, stages=(0,))
            done = sweep + 1
            if check and sweep_converged([(self.dn[i], self.dn2[i]) for i in self.dn], ng, rcfg.sweep_tolerance,
                                         self.mp.solve):
                break
        return done

    def update(self) -> None:
        s, ng = self.s, self.s.ng
        for sid, d in s.integrator.data.items():
            wp.launch(self.k_update, dim=d.sub.nc, inputs=[self.dn[sid], ng], outputs=[self.nut[sid]],
                      device=d.sub.device)

    # ---- parent-block layout (restart, output) --------------------------------------------------
    def parent_nut(self, arrays: dict[int, wp.array] | None = None) -> list[np.ndarray]:
        """Interior nut (or another padded scalar field per sub-block) per parent block."""
        s = self.s
        arrays = self.nut if arrays is None else arrays
        out = [np.zeros(tuple(n - 1 for n in x.shape[:3])) for x in s.parent_blocks]
        for sb in s.subs:
            lo, hi = sb.lo, sb.hi
            out[sb.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = s.interior(arrays[sb.id].numpy())
        return out

    def load_parent_nut(self, arrays: list[np.ndarray], into: dict[int, wp.array] | None = None) -> None:
        """Set nut (or ``into``, a time level) from per-parent-block interior arrays."""
        into = self.nut if into is None else into
        s, g = self.s, self.s.ng
        for sb in s.subs:
            a = np.full(sb.padded_shape_cells(g), self.nut_inf)
            lo, hi = sb.lo, sb.hi
            a[g:-g, g:-g, g:-g] = arrays[sb.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            into[sb.id] = wp.array(a.astype(self.mp.residual.np_dtype), dtype=self.mp.residual.scalar,
                                   device=sb.device)


def solver_mixed(solver) -> MixedPrecision:
    from ..precision import get_mixed

    return get_mixed(solver.prec.name, solver.cfg.rans.solve_precision)
