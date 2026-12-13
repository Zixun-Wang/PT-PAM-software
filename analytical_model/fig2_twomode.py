#!/usr/bin/env python3
"""fig2_twomode.py v1.4 -- paper Fig. 2a, 2b: general two-mode theory
in the rotating-wave approximation (RWA), hardening case lambda > 0.  No C2 / C4 labels, no 6 K / 295 K labels.
v1.4: align the figure and caption notation with the Nature manuscript.
v1.1 (subtraction and labelling only; science unchanged; v1.0 frozen as fig2_twomode_v1.0.py, outputs results/fig2/):
  a -- fold curves and their legend entry removed; new thin dotted line = edges of the stable rotating set other than the transverse boundary
       (H = 0 and, for d > 6, the rotating fold), i.e. the boundary of the grey gap; exact Hopf tip (H = dH/dI = 0) replaces the grid estimate.
  b -- fold inset and its arrow removed; branch points labelled p^2 = 2 and 50/3; legend grouped as branch colours / stability line styles.
  captions rewritten accordingly; new data files for the dotted line and the D = 0 line styles; outputs results/fig2_v1.1/.
v1.2 (v1.1 frozen as fig2_twomode_v1.1.py): a -- d = 2 section line vermilion (Okabe-Ito #D55E00) instead of thin black; b -- stability line-style
  legend keys black instead of grey (no grey line is plotted); outputs results/fig2_v1.2/.
v1.3 (v1.2 frozen as fig2_twomode_v1.2.py): b -- legend entries "Linear, D = 0" and "Stable" (identical black solid keys) merged into
  "Linear, D = 0, stable"; the dashed key reads "Linear, D = 0, unstable"; outputs results/fig2_v1.3/.

Model: Q1'' + gamma Q1' + dV/dQ1 = F cos(Omega t), Q2'' + gamma Q2' + dV/dQ2 = 0,
  V = omega0^2 r^2 / 2 + lambda r^4, r^2 = Q1^2 + Q2^2.
RWA: Qj = Re[aj e^{-i Omega t}], b± = sqrt(|lambda|/(gamma Omega)) (a1 ∓ i a2), tau = gamma t/2,
  db±/dtau = (-1 + i delta)b± - i(n± + 2 n∓)b± + i p, n± = |b±|^2.
  Here delta = (Omega^2 - omega0^2)/(gamma Omega), p = F sqrt|lambda| / (gamma Omega)^{3/2},
  I = (n+ + n-)/2, D = (n+ - n-)/2, and L̄_parallel = Lambda gamma Omega^2 D / (2|lambda|).
  The internal variable and CSV column d denote the same reduced detuning delta.
Steady states: n± [1 + (n± + 2 n∓ - d)^2] = p^2.  Linear response n+ = n- = I: p^2 = I [1 + (3I - d)^2] (up to three roots).
Rotating response D ≠ 0: D^2 = -1 - d^2 + 4 d I - 3 I^2, p^2 = 2(3I - d)[1 + (2I - d)^2]; physical iff D^2 > 0 (then n± > 0 and 3I - d > 0 follow).
Stability (perturbations of the four real envelope coordinates): Jacobian in (n+, th+, n-, th-) = -1 + K, det(mu - K) = mu^4 + b mu^2 + c, so the
  eigenvalues are -1 ± sqrt(roots of z^2 + b z + c); Routh-Hurwitz: stable iff b + 2 > 0, 1 + b + c > 0, (b + 4)^2 > 4c.
  Linear response: c = T L, b = T + L, T = (I - d)(3I - d) (transverse, antisymmetric), L = (3I - d)(9I - d) (longitudinal, symmetric):
    transverse growth -1 ± sqrt(-T), longitudinal -1 ± sqrt(-L) (PROJECT.md §4 in reduced units); stable iff 1 + T > 0 and 1 + L > 0 (1 + L = dp^2/dI).
  Rotating response (sympy, see checks): b + 2 = 4[(3I - d)^2 + 1] > 0; 1 + b + c = 2 D^2 dp^2/dI (fold criterion);
    (b + 4)^2 - 4c = 16 H, H = 189 I^4 - 348 d I^3 + (239 d^2 + 81) I^2 - (72 d^3 + 68 d) I + 8 d^4 + 14 d^2 + 6 (Hopf criterion).
Map (Fig. 2a): for every column d the stable p^2 sets are exact unions of intervals: linear -- images of the stable I ranges between the analytic
  fold (1 + L = 0) and transverse (1 + T = 0) roots; rotating -- images of the I ranges between the real roots of dp^2/dI and H in (Imin, Imax).
  Boundaries are zero-growth loci; no tolerance, interpolation or smoothing enters the classification.
Cross-checks: symbolic derivations; brute-force grid (all real roots of both cubics, residuals, physical filters, eigenvalues of the analytic
  4 x 4 Cartesian Jacobian vs the analytic criteria vs the interval map); short time integrations of the reduced amplitude equations.
Output: results/fig2_v1.4/ (or --out): fig2a, fig2b, fig2ab (side by side) .svg / .pdf / .png, plotted data (csv), checks.json, checks.md,
captions.md, MANIFEST.json.  Refuses to write into an existing non-empty directory.
"""
import os, sys, re, json, hashlib, argparse, time
import numpy as np

VERSION = "1.4"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", f"fig2_v{VERSION}")
S3 = np.sqrt(3.0)
D_CUT = 2.0                                              # Fig. 2b section
XLIM_A = (-2.0, 7.0); YLIM_A = (0.1, 2000.0)             # Fig. 2a (log p^2); full rotating region of every plotted column lies inside
XLIM_B = (0.0, 25.0); YLIM_B = (-0.72, 0.72)             # Fig. 2b (range kept from v1.0; p^2 > 50/3 holds the 50/3 label)
DOT = (0, (0.8, 1.0))                                    # rotating-stability boundary in a
SEC_C = "#D55E00"                                        # d = 2 section line in a (Okabe-Ito vermilion)
NCOL = 3601                                              # columns of the exact interval map
# colours: chirality as in Fig. 1 (cyan / purple; replace with the exact Fig. 1 values if they differ), regions low saturation
C_PLUS, C_MINUS, C_LIN = "#1A9FB0", "#7B4FA6", "#000000"
REG = {"L": dict(fc="#ECECEC", hatch=None, label="Stable linear response only"),
       "R": dict(fc="#F4DBAA", hatch=None, label="Stable rotating response only"),
       "LR": dict(fc="#C5D8EB", hatch="////", label="Stable linear and rotating responses coexist"),
       "none": dict(fc="#FFFFFF", hatch="xxxx", label="No stable steady state")}
HATCH_C = "#5E7FA3"; LINE_C = "#333333"
DASH = (0, (3.0, 2.0))
MM = 1 / 25.4
SIZE_A = (85.0, 72.0); SIZE_B = (85.0, 62.0); SIZE_AB = (178.0, 72.0)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ----------------------------------------------------------------------------------------------------------------------------- theory
P2L = lambda I, d: I * (1 + (3 * I - d) ** 2)
P2R = lambda I, d: 2 * (3 * I - d) * (1 + (2 * I - d) ** 2)
D2R = lambda I, d: -1 - d * d + 4 * d * I - 3 * I * I
T_ = lambda I, d: (I - d) * (3 * I - d)
L_ = lambda I, d: (3 * I - d) * (9 * I - d)
H_COEF = lambda d: np.array([189.0, -348 * d, 239 * d * d + 81, -72 * d ** 3 - 68 * d, 8 * d ** 4 + 14 * d * d + 6])
DP2R_COEF = lambda d: np.array([36.0, -32 * d, 7 * d * d + 3])          # dp^2/dI = 2 (36 I^2 - 32 d I + 7 d^2 + 3)
LIN_CUBIC = lambda d, p2: [9.0, -6 * d, 1 + d * d, -p2]                  # 9 I^3 - 6 d I^2 + (1 + d^2) I - p^2
ROT_CUBIC = lambda d, p2: [24.0, -32 * d, 6 + 14 * d * d, -2 * d - 2 * d ** 3 - p2]


def bc_general(I, D2, d):
    b = -2 * D2 + 30 * I ** 2 - 16 * I * d + 2 * d ** 2
    c = -15 * D2 ** 2 + 126 * D2 * I ** 2 - 80 * D2 * I * d + 14 * D2 * d ** 2 + 81 * I ** 4 - 144 * I ** 3 * d + 78 * I ** 2 * d ** 2 - 16 * I * d ** 3 + d ** 4
    return b, c


def roots_in(coef, a, b):
    r = np.roots(coef); r = r[np.abs(r.imag) <= 1e-12 * max(1.0, np.abs(r).max())].real
    return np.sort(r[(r > a) & (r < b)])


def lin_breaks(d):
    if d <= S3:
        return None
    s = np.sqrt(d * d - 3); return dict(nF=((2 * d - s) / 9, (2 * d + s) / 9), nT=((2 * d - s) / 3, (2 * d + s) / 3))


def linear_stable(d):
    """exact stable p^2 intervals of the linear response (fold roots of 1 + L, transverse roots of 1 + T)"""
    br = lin_breaks(d)
    if br is None:
        return [(0.0, np.inf)]
    (f1, f2), (t1, t2) = br["nF"], br["nT"]
    return [(0.0, P2L(f1, d)), (P2L(f2, d), P2L(t1, d)), (P2L(t2, d), np.inf)]


def rot_segments(d):
    """I segments of the rotating branch between Imin, Imax and the real roots of dp^2/dI and H; each with its stability and cause"""
    if d <= S3:
        return []
    s = np.sqrt(d * d - 3); Imin, Imax = (2 * d - s) / 3, (2 * d + s) / 3
    kind = {}                 # breakpoint -> zero-growth locus: pitchfork (D^2 = 0, transverse boundary of the linear response), fold, hopf
    for x, k in ([(Imin, "pitchfork"), (Imax, "pitchfork")] + [(r, "fold") for r in roots_in(DP2R_COEF(d), Imin, Imax)]
                 + [(r, "hopf") for r in roots_in(H_COEF(d), Imin, Imax)]):
        x = float(x); kind[x] = kind[x] + "+" + k if x in kind else k
    bp = sorted(kind); seg = []
    for a, b in zip(bp[:-1], bp[1:]):
        m = 0.5 * (a + b); fold = np.polyval(DP2R_COEF(d), m) <= 0; hopf = np.polyval(H_COEF(d), m) <= 0
        seg.append(dict(I0=a, I1=b, stable=bool(not fold and not hopf), cause="fold" if fold else ("hopf" if hopf else ""), k0=kind[a], k1=kind[b]))
    return seg


def rotating_stable(d):
    return [(P2R(s["I0"], d), P2R(s["I1"], d)) for s in rot_segments(d) if s["stable"]]


def rot_stable_union(d):
    """union of the stable rotating p^2 intervals of one column (p^2 increases along a stable segment, dp^2/dI > 0); each end carries the
    zero-growth locus that bounds it and its I.  Intervals that touch to 1e-11 relative are joined (as in classes_column)"""
    iv = sorted((P2R(s["I0"], d), P2R(s["I1"], d), s["k0"], s["k1"], s["I0"], s["I1"]) for s in rot_segments(d) if s["stable"]); out = []
    for lo, hi, k0, k1, I0, I1 in iv:
        if out and lo <= out[-1][1] * (1 + 1e-11):
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi, out[-1][2], k1, out[-1][4], I1)
        else:
            out.append((lo, hi, k0, k1, I0, I1))
    return out


def rot_gap_edges(ds):
    """edges of the stable rotating set other than the pitchfork (transverse) points: for every column the gaps between union intervals"""
    rows = []; outer_pitchfork = True; max_gaps = 0
    for d in ds:
        U = rot_stable_union(d)
        if not U:
            continue
        outer_pitchfork &= (U[0][2] == "pitchfork" and U[-1][3] == "pitchfork"); max_gaps = max(max_gaps, len(U) - 1)
        for A_, B_ in zip(U[:-1], U[1:]):
            rows.append(dict(d=float(d), lo=A_[1], k_lo=A_[3], I_lo=A_[5], hi=B_[0], k_hi=B_[2], I_hi=B_[4]))
    return rows, outer_pitchfork, max_gaps


def hopf_tip():
    """onset of the grey gap: double root of H on the rotating branch (H = dH/dI = 0), solved to 30 digits"""
    import sympy as sp
    I, d = sp.symbols("I d")
    H = 189 * I ** 4 - 348 * d * I ** 3 + (239 * d ** 2 + 81) * I ** 2 - (72 * d ** 3 + 68 * d) * I + 8 * d ** 4 + 14 * d ** 2 + 6
    It, dt = sp.nsolve([H, sp.diff(H, I)], [I, d], [1.9, 5.1], prec=30); It, dt = float(It), float(dt); s = np.sqrt(dt * dt - 3)
    # exact switch of the upper gap edge at d = 6: H(7/3) = 0 and dp^2/dI(17/6) = 0 give the same p^2 = 50/9
    P = 2 * (3 * I - d) * (1 + (2 * I - d) ** 2); r = {I: sp.Rational(7, 3), d: 6}; q = {I: sp.Rational(17, 6), d: 6}
    sw = dict(H_7_3=str(H.subs(r)), dp2dI_17_6=str(sp.diff(P, I).subs(q)), p2_hopf=str(P.subs(r)), p2_fold=str(P.subs(q)))
    return dict(d=dt, I=It, p2=float(P2R(It, dt)), inside_branch=bool((2 * dt - s) / 3 < It < (2 * dt + s) / 3), switch_d6=sw)


def classes_column(d):
    """exact class segments along p^2 for one column: list of (lo, hi, cls)"""
    L, R = linear_stable(d), rotating_stable(d)
    # shared analytic boundaries (e.g. the pitchfork points p2(Imin) = p2_T-, p2(Imax) = p2_T+, computed from two formulas) are one point:
    # end points that agree to 1e-11 relative are identified, so no zero-width segments arise
    raw = sorted(set(x for iv in L + R for x in iv if np.isfinite(x))); rep = {}
    for x in raw:
        prev = [r for r in rep.values() if abs(r - x) <= 1e-11 * max(1.0, abs(x))]
        rep[x] = prev[0] if prev else x
    snap = lambda x: rep.get(x, x)
    L = [(snap(lo), snap(hi)) for lo, hi in L]; R = [(snap(lo), snap(hi)) for lo, hi in R]
    L = [(lo, hi) for lo, hi in L if hi > lo]; R = [(lo, hi) for lo, hi in R if hi > lo]
    pts = sorted(set([0.0, np.inf] + [x for iv in L + R for x in iv]))
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if not b > a:
            continue
        m = 0.5 * (a + b) if np.isfinite(b) else a * 2 + 1
        inL = any(lo < m < hi for lo, hi in L); inR = any(lo < m < hi for lo, hi in R)
        c = {(True, False): "L", (False, True): "R", (True, True): "LR", (False, False): "none"}[(inL, inR)]
        if out and out[-1][2] == c and out[-1][1] == a:
            out[-1] = (out[-1][0], b, c)
        else:
            out.append((a, b, c))
    return out


def rhs(z, d, p):
    a, b = z[0] + 1j * z[1], z[2] + 1j * z[3]
    fa = -a + 1j * d * a - 1j * (abs(a) ** 2 + 2 * abs(b) ** 2) * a + 1j * p
    fb = -b + 1j * d * b - 1j * (abs(b) ** 2 + 2 * abs(a) ** 2) * b + 1j * p
    return np.array([fa.real, fa.imag, fb.real, fb.imag])


def jac_cart(a, b, d):
    """analytic real 4 x 4 Jacobian of the reduced amplitude equations at (a+, a-) = (a, b)"""
    def blk(al, be):          # al * dz + be * conj(dz) in real coordinates
        return np.array([[(al + be).real, -(al - be).imag], [(al + be).imag, (al - be).real]])
    na, nb = abs(a) ** 2, abs(b) ** 2
    Aa = -1 + 1j * d - 1j * (2 * na + 2 * nb); Ba = -1j * a * a; Ca = -2j * a * np.conj(b); Ea = -2j * a * b
    Ab = -1 + 1j * d - 1j * (2 * nb + 2 * na); Bb = -1j * b * b; Cb = -2j * b * np.conj(a); Eb = -2j * b * a
    J = np.zeros((4, 4)); J[0:2, 0:2] = blk(Aa, Ba); J[0:2, 2:4] = blk(Ca, Ea); J[2:4, 2:4] = blk(Ab, Bb); J[2:4, 0:2] = blk(Cb, Eb)
    return J


def state(npl, nmi, d, p):
    a = 1j * p / (1 + 1j * (npl + 2 * nmi - d)); b = 1j * p / (1 + 1j * (nmi + 2 * npl - d)); return a, b


def all_solutions(d, p2):
    """every physical steady state at (d, p^2): kind, I, D, residuals, analytic stability, max Re eigenvalue"""
    p = np.sqrt(p2); sols = []
    for kind, coef in (("linear", LIN_CUBIC(d, p2)), ("rotating", ROT_CUBIC(d, p2))):
        r = np.roots(coef)
        for x in r:
            if abs(x.imag) > 1e-9 * max(1.0, abs(x)):
                continue
            I = x.real
            if kind == "linear":
                if I <= 0:
                    continue
                Ds = [0.0]
            else:
                D2 = D2R(I, d)
                if D2 <= 1e-12 or 3 * I - d <= 0:
                    continue
                Ds = [np.sqrt(D2), -np.sqrt(D2)]
            for D in Ds:
                npl, nmi = I + D, I - D; a, b = state(npl, nmi, d, p)
                res_n = max(abs(abs(a) ** 2 - npl), abs(abs(b) ** 2 - nmi)); res_f = float(np.abs(rhs(np.array([a.real, a.imag, b.real, b.imag]), d, p)).max())
                ev = np.linalg.eigvals(jac_cart(a, b, d)); mre = float(ev.real.max())
                if kind == "linear":
                    st = bool(1 + T_(I, d) > 0 and 1 + L_(I, d) > 0); margin = min(abs(1 + T_(I, d)), abs(1 + L_(I, d)))
                else:
                    st = bool(np.polyval(DP2R_COEF(d), I) > 0 and np.polyval(H_COEF(d), I) > 0)
                    margin = min(abs(np.polyval(DP2R_COEF(d), I)), abs(np.polyval(H_COEF(d), I)))
                sols.append(dict(kind=kind, I=float(I), D=float(D), res_n=float(res_n), res_f=res_f, stable=st, maxre=mre, margin=float(margin)))
    return sols


# ----------------------------------------------------------------------------------------------------------------------------- checks
def symbolic_checks():
    import sympy as sp
    I, D, d, mu = sp.symbols("I D d mu", real=True); out = {}
    nup, num = I + D, I - D; up, um = 3 * I - D - d, 3 * I + D - d
    diff = sp.factor(sp.expand(nup * (1 + up ** 2) - num * (1 + um ** 2)))
    D2 = -1 - d ** 2 + 4 * d * I - 3 * I ** 2
    out["steady_difference"] = str(diff); out["D2_formula_ok"] = bool(sp.simplify(sp.cancel(diff / (2 * D)) - (D ** 2 - D2)) == 0)
    p2 = sp.expand((nup * (1 + up ** 2) + num * (1 + um ** 2)) / 2); p2 = sp.expand(p2.subs(D ** 2, D2).subs(D ** 3, D * D2))
    out["p2_formula_ok"] = bool(sp.simplify(p2 - 2 * (3 * I - d) * (1 + (2 * I - d) ** 2)) == 0)
    ap_, bp_ = 2 * nup * up, -1 - up / (2 * nup); am_, bm_ = 2 * num * um, -1 - um / (2 * num)
    K = sp.Matrix([[0, ap_, 0, 0], [bp_, 0, -2, 0], [0, 0, 0, am_], [-2, 0, bm_, 0]]); cp = sp.expand((mu * sp.eye(4) - K).det())
    b_, c_ = bc_general(I, D ** 2, d); out["charpoly_biquadratic_ok"] = bool(sp.simplify(cp - (mu ** 4 + sp.expand(b_) * mu ** 2 + sp.expand(c_))) == 0)
    T, L = (I - d) * (3 * I - d), (3 * I - d) * (9 * I - d)
    out["linear_factorisation_ok"] = bool(sp.simplify(sp.expand(cp.subs(D, 0)) - sp.expand((mu ** 2 + T) * (mu ** 2 + L))) == 0)
    bR, cR = sp.expand(b_.subs(D ** 2, D2)), sp.expand(c_.subs(D ** 2, D2).subs(D ** 4, D2 ** 2))
    out["rot_b_plus_2"] = str(sp.factor(bR + 2)); out["rot_1_b_c"] = str(sp.factor(sp.expand(1 + bR + cR)))
    out["rot_1_b_c_equals_2D2_dp2dI"] = bool(sp.simplify(sp.expand(1 + bR + cR) - 2 * D2 * sp.diff(2 * (3 * I - d) * (1 + (2 * I - d) ** 2), I)) == 0)
    Hs = 189 * I ** 4 - 348 * d * I ** 3 + (239 * d ** 2 + 81) * I ** 2 - (72 * d ** 3 + 68 * d) * I + 8 * d ** 4 + 14 * d ** 2 + 6
    out["rot_hopf_equals_16H"] = bool(sp.simplify(sp.expand((bR + 4) ** 2 - 4 * cR) - 16 * Hs) == 0)
    lam = sp.symbols("lam"); P = sp.expand((lam + 1) ** 4 + sp.Symbol("b") * (lam + 1) ** 2 + sp.Symbol("c"))
    out["hurwitz_note"] = "P(l) = (l+1)^4 + b (l+1)^2 + c = l^4 + 4 l^3 + (6+b) l^2 + (4+2b) l + (1+b+c); H3 = a1 a2 a3 - a3^2 - a1^2 a4 = 4[(b+4)^2 - 4c]"
    out["hurwitz_H3_ok"] = bool(sp.simplify(4 * (6 + sp.Symbol("b")) * (4 + 2 * sp.Symbol("b")) - (4 + 2 * sp.Symbol("b")) ** 2 - 16 * (1 + sp.Symbol("b") + sp.Symbol("c")) - 4 * ((sp.Symbol("b") + 4) ** 2 - 4 * sp.Symbol("c"))) == 0)
    return out


def thresholds():
    from scipy.optimize import brentq
    g = lambda d: P2L((2 * d - np.sqrt(d * d - 3)) / 9, d) - P2R((2 * d - np.sqrt(d * d - 3)) / 3, d)
    dC = brentq(g, 2.0, 4.0, xtol=1e-14)
    def hmin(d):
        s = np.sqrt(d * d - 3); I = np.linspace((2 * d - s) / 3, (2 * d + s) / 3, 4001); return np.polyval(H_COEF(d), I).min()
    dH = brentq(hmin, 4.5, 5.19, xtol=1e-12); tip = hopf_tip()
    return dict(d_sqrt3=float(S3), d_coexistence_onset=float(dC), d_coexistence_onset_vs_5_over_sqrt3=float(dC - 5 / S3), p2_at_coexistence_onset=float(P2R((2 * dC - np.sqrt(dC * dC - 3)) / 3, dC)),
                d_hopf_onset=tip["d"], I_hopf_onset=tip["I"], p2_hopf_onset=tip["p2"], hopf_onset_inside_branch=tip["inside_branch"],
                d_hopf_onset_grid_estimate_v10=float(dH), upper_gap_edge_switch_d6=tip["switch_d6"], d_rotating_fold_onset=float(3 * S3))


def grid_crosscheck(nd=181, npp=181):
    ds = np.linspace(XLIM_A[0], XLIM_A[1], nd); ps = np.logspace(np.log10(YLIM_A[0]), np.log10(YLIM_A[1]), npp)
    n_sol = 0; n_cmp = 0; n_dis = 0; n_marg = 0; res_n = 0.0; res_f = 0.0; n_cls = 0; n_cls_dis = 0; dis = []; cls_dis = []; min_abs_maxre_agree = np.inf
    for d in ds:
        col = classes_column(d)
        for p2 in ps:
            S = all_solutions(d, p2); n_sol += len(S)
            for s in S:
                res_n = max(res_n, s["res_n"]); res_f = max(res_f, s["res_f"])
                if abs(s["maxre"]) < 1e-7 or s["margin"] < 1e-9:
                    n_marg += 1; continue
                n_cmp += 1
                if s["stable"] != (s["maxre"] < 0):
                    n_dis += 1; dis.append((float(d), float(p2), s["kind"], s["I"], s["maxre"]))
            sl = any(s["kind"] == "linear" and s["maxre"] < 0 for s in S); sr = any(s["kind"] == "rotating" and s["maxre"] < 0 for s in S)
            brute = {(True, False): "L", (False, True): "R", (True, True): "LR", (False, False): "none"}[(sl, sr)]
            mapc = [c for lo, hi, c in col if lo < p2 < hi]
            if not mapc or any(abs(s["maxre"]) < 1e-7 for s in S):
                continue
            n_cls += 1
            if mapc[0] != brute:
                n_cls_dis += 1; cls_dis.append((float(d), float(p2), mapc[0], brute))
    return dict(grid=f"{nd} x {npp} (d {XLIM_A[0]}..{XLIM_A[1]} linear, p^2 {YLIM_A[0]}..{YLIM_A[1]} log)", solutions=n_sol, compared=n_cmp, marginal_skipped=n_marg,
                stability_disagreements=n_dis, examples=dis[:5], max_residual_n=res_n, max_residual_rhs=res_f, class_points=n_cls, class_disagreements=n_cls_dis, class_examples=cls_dis[:5])


def time_checks():
    from scipy.integrate import solve_ivp
    out = {}
    def run(z0, d, p, T):
        s = solve_ivp(lambda t, z: rhs(z, d, p), (0, T), z0, method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True); return s
    # 1) d = 2, I = 4/3 (p^2 = 52/9, D = +1/sqrt3): stable rotating -> perturbation decays
    d, I = 2.0, 4 / 3; D = np.sqrt(D2R(I, d)); p = np.sqrt(P2R(I, d)); a, b = state(I + D, I - D, d, p); z = np.array([a.real, a.imag, b.real, b.imag])
    e = 1e-4 * np.array([1, -0.5, 0.3, 0.7]); s = run(z + e, d, p, 40.0); dev = np.linalg.norm(s.y[:, -1] - z)
    ev = np.linalg.eigvals(jac_cart(a, b, d)).real.max()
    out["stable_rotating_d2"] = dict(I=I, D=D, p2=p * p, max_re_eig=float(ev), dev0=float(np.linalg.norm(e)), dev_tau40=float(dev), expected_factor=float(np.exp(ev * 40)), ok=bool(dev < 1e-3 * np.linalg.norm(e)))
    # 2) d = 6, I = 2.2 (Hopf segment): unstable rotating -> small perturbation grows at ~ max Re eig
    d, I = 6.0, 2.2; D = np.sqrt(D2R(I, d)); p = np.sqrt(P2R(I, d)); a, b = state(I + D, I - D, d, p); z = np.array([a.real, a.imag, b.real, b.imag])
    J = jac_cart(a, b, d); w, V = np.linalg.eig(J); k = np.argmax(w.real); e = 1e-8 * np.real(V[:, k]) / np.linalg.norm(np.real(V[:, k]))
    s = run(z + e, d, p, 30.0); tt = np.linspace(15, 30, 400); dv = np.linalg.norm(s.sol(tt) - z[:, None], axis=0); rate = np.polyfit(tt, np.log(dv), 1)[0]
    out["hopf_rotating_d6"] = dict(I=I, D=D, p2=p * p, eig=[complex(x) for x in w[np.argsort(-w.real)][:2]], max_re_eig=float(w.real.max()), fitted_growth=float(rate), H=float(np.polyval(H_COEF(d), I)),
                                   ok=bool(abs(rate - w.real.max()) < 0.05 * abs(w.real.max()) and abs(w[k].imag) > 0))
    # 3) d = 2, p^2 = 8: linear response transversally unstable -> a small y seed ends on the rotating branch with D(p^2 = 8)
    d, p2 = 2.0, 8.0; p = np.sqrt(p2); Il = [x.real for x in np.roots(LIN_CUBIC(d, p2)) if abs(x.imag) < 1e-12 and x.real > 0][0]; a, b = state(Il, Il, d, p)
    z = np.array([a.real, a.imag, b.real, b.imag]) + np.array([0, 0, 1e-6, 0]); s = run(z, d, p, 400.0); af, bf = s.y[0, -1] + 1j * s.y[1, -1], s.y[2, -1] + 1j * s.y[3, -1]
    Dend = (abs(af) ** 2 - abs(bf) ** 2) / 2; Ir = [x.real for x in np.roots(ROT_CUBIC(d, p2)) if abs(x.imag) < 1e-12 and D2R(x.real, d) > 0]
    out["linear_to_rotating_d2_p8"] = dict(I_linear=float(Il), T_plus_1=float(1 + T_(Il, d)), D_end=float(Dend), I_end=float((abs(af) ** 2 + abs(bf) ** 2) / 2),
                                           rotating_branch=[dict(I=x, D=float(np.sqrt(D2R(x, d)))) for x in Ir],
                                           ok=bool(any(abs(abs(Dend) - np.sqrt(D2R(x, d))) < 1e-6 for x in Ir)))
    return out


def gap_checks(rows, step=10, eps=1e-5):
    """brute force (all roots + eigenvalues) across the dotted line and inside the grey gap"""
    has_st_rot = lambda d, p2: any(s["kind"] == "rotating" and s["maxre"] < 0 for s in all_solutions(d, p2))
    n = 0; bad = []; n_mid = 0; bad_mid = []; marg = 0
    for r in rows[::step] + rows[-1:]:
        d = r["d"]; tests = [(r["lo"] * (1 - eps), True), (r["lo"] * (1 + eps), False), (r["hi"] * (1 - eps), False), (r["hi"] * (1 + eps), True)]
        for p2, want in tests:
            S = all_solutions(d, p2)
            if any(abs(s["maxre"]) < 1e-9 for s in S):
                marg += 1; continue
            n += 1
            if has_st_rot(d, p2) != want:
                bad.append((d, p2, want))
        pm = np.sqrt(r["lo"] * r["hi"]); S = all_solutions(d, pm); n_mid += 1
        rot = [s for s in S if s["kind"] == "rotating"]; lin_st = any(s["kind"] == "linear" and s["maxre"] < 0 for s in S)
        if not (rot and all(s["maxre"] > 0 for s in rot) and lin_st):
            bad_mid.append((d, pm))
    return dict(edge_points=n, edge_disagreements=len(bad), edge_examples=bad[:5], marginal_skipped=marg, eps_rel=eps,
                gap_midpoints=n_mid, gap_midpoints_not_as_described=len(bad_mid), gap_examples=bad_mid[:5])


def d0_check(pT1, pT2, n=25001):
    """Fig. 2b D = 0 line: drawn solid (p^2 < pT1 or > pT2) iff at least one linear solution is locally stable (eigenvalues)"""
    n_cmp = 0; dis = []; multi = []; marg = 0
    for p2 in np.linspace(XLIM_B[0], XLIM_B[1], n)[1:]:
        S = [s for s in all_solutions(D_CUT, p2) if s["kind"] == "linear"]
        if any(abs(s["maxre"]) < 1e-9 for s in S):
            marg += 1; continue
        n_cmp += 1; any_st = any(s["maxre"] < 0 for s in S); solid = (p2 < pT1) or (p2 > pT2)
        if any_st != solid:
            dis.append(float(p2))
        if len(S) > 1:
            multi.append((float(p2), len(S), sum(s["maxre"] < 0 for s in S)))
    return dict(samples=n_cmp, disagreements=len(dis), examples=dis[:5], marginal_skipped=marg, multi_solution_samples=len(multi),
                multi_solution_p2_range=[min(m[0] for m in multi), max(m[0] for m in multi)] if multi else None,
                multi_solution_min_stable=min(m[2] for m in multi) if multi else None, multi_solution_counts=sorted(set(m[1] for m in multi)))


# ----------------------------------------------------------------------------------------------------------------------------- map polygons
def build_map():
    """exact class intervals per column -> vector polygons: a band continues while it overlaps exactly one interval of the next column and that
    interval overlaps only this band; otherwise the old band ends at the new column and the new band starts at the previous column, so
    same-class polygons overlap by one column width (no anti-aliasing seam; boundary displacement < one column = 0.0025 in d)"""
    ds = np.linspace(XLIM_A[0], XLIM_A[1], NCOL); cols = [classes_column(d) for d in ds]
    rows = [(float(d), lo, hi, c) for d, col in zip(ds, cols) for lo, hi, c in col]
    ylo, yhi = YLIM_A[0] / 1.5, YLIM_A[1] * 1.5; half = 0.5 * (ds[1] - ds[0]); polys = {c: [] for c in REG}
    for cls in REG:
        active = []
        def close(bd, xend):
            xs = [bd["x0"]] + bd["x"] + [xend]; lo = [bd["lo"][0]] + bd["lo"] + [bd["lo"][-1]]; hi = [bd["hi"][0]] + bd["hi"] + [bd["hi"][-1]]
            polys[cls].append(np.column_stack([xs + xs[::-1], lo + hi[::-1]]))
        for j, (d, col) in enumerate(zip(ds, cols)):
            iv = [(max(lo, ylo), min(hi, yhi)) for lo, hi, c in col if c == cls and min(hi, yhi) > max(lo, ylo)]
            O = [[k for k, (lo, hi) in enumerate(iv) if lo <= bd["last"][1] and hi >= bd["last"][0]] for bd in active]
            nb = {k: sum(k in o for o in O) for k in range(len(iv))}; nxt = []; used = set()
            for bd, o in zip(active, O):
                if len(o) == 1 and nb[o[0]] == 1:
                    k = o[0]; used.add(k); bd["x"].append(float(d)); bd["lo"].append(iv[k][0]); bd["hi"].append(iv[k][1]); bd["last"] = iv[k]; nxt.append(bd)
                else:
                    close(bd, float(d))
            for k, (lo, hi) in enumerate(iv):
                if k not in used:
                    nxt.append(dict(x0=float(ds[j - 1]) if j else float(d), x=[float(d)], lo=[lo], hi=[hi], last=(lo, hi)))
            active = nxt
        for bd in active:
            close(bd, float(ds[-1]))
    return ds, rows, polys


def boundary_curves(n=4001):
    d = np.linspace(S3, XLIM_A[1], n); s = np.sqrt(np.maximum(d * d - 3, 0))
    return dict(d=d, T_lo=P2L((2 * d - s) / 3, d), T_hi=P2L((2 * d + s) / 3, d), F_hi=P2L((2 * d - s) / 9, d), F_lo=P2L((2 * d + s) / 9, d))


def gap_line(rows, TH):
    """dotted line of a: lower gap edge (right to left), exact tip, upper gap edge (left to right); columns must be contiguous"""
    ds = np.linspace(XLIM_A[0], XLIM_A[1], NCOL); dd = np.array([r["d"] for r in rows]); j = np.searchsorted(ds, dd[0] - 1e-12)
    assert np.allclose(dd, ds[j:j + len(dd)]) and dd[0] > TH["d_hopf_onset"] and abs(dd[-1] - XLIM_A[1]) < 1e-12, "gap columns not contiguous"
    x = np.concatenate([dd[::-1], [TH["d_hopf_onset"]], dd]); y = np.concatenate([[r["lo"] for r in rows[::-1]], [TH["p2_hopf_onset"]], [r["hi"] for r in rows]])
    return np.column_stack([x, y])


def branch_b(n=4001):
    d = D_CUT; s = np.sqrt(d * d - 3); Imin, Imax = (2 * d - s) / 3, (2 * d + s) / 3
    I = np.linspace(Imin, Imax, n); D = np.sqrt(np.maximum(D2R(I, d), 0)); D[0] = D[-1] = 0.0; p2 = P2R(I, d)
    st = (np.polyval(DP2R_COEF(d), I) > 0) & (np.polyval(H_COEF(d), I) > 0)
    mre = np.array([np.linalg.eigvals(jac_cart(*state(x + y, x - y, d, np.sqrt(q)), d)).real.max() for x, y, q in zip(I, D, p2)])
    Il = np.linspace(1e-6, 3.0, 60001); pl = P2L(Il, d); stT = 1 + T_(Il, d) > 0; stL = 1 + L_(Il, d) > 0
    return dict(I=I, D=D, p2=p2, stable=st, maxre=mre, Il=Il, pl=pl, stT=stT, stL=stL, br=lin_breaks(d), seg=rot_segments(d))


# ----------------------------------------------------------------------------------------------------------------------------- plotting
def setup_mpl(A):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.font_manager as fm
    for f in (A.arial, A.arial_bold):
        if f:
            fm.fontManager.addfont(f)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "stix",
                         "font.size": 6, "axes.labelsize": 6.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.8,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
                         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
                         "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "xtick.direction": "out", "ytick.direction": "out",
                         "axes.unicode_minus": True, "legend.frameon": False, "hatch.linewidth": 0.35,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "path.simplify": False,
                         "lines.dash_capstyle": "butt", "lines.solid_capstyle": "butt"})
    import matplotlib.pyplot as plt
    reg = fm.findfont(fm.FontProperties(family=["sans-serif"])); bold = fm.findfont(fm.FontProperties(family=["sans-serif"], weight="bold"))
    return plt, dict(regular=reg, bold=bold, arial=("arial" in os.path.basename(reg).lower()))


def draw_a(fig, rect, M, BC, GL, letter, present):
    from matplotlib.patches import PathPatch, Patch
    from matplotlib.path import Path
    from matplotlib.lines import Line2D
    ax = fig.add_axes(rect); ds, rows, polys = M
    for cls, st in REG.items():
        if not polys[cls]:
            continue
        # one compound path per class, every sub-polygon counter-clockwise, nonzero fill: overlapping bands merge without internal seams
        verts, codes = [], []
        for P in polys[cls]:
            x, y = P[:, 0], np.log10(P[:, 1]); area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
            Q = P if area > 0 else P[::-1]
            verts += [tuple(v) for v in Q] + [tuple(Q[0])]; codes += [Path.MOVETO] + [Path.LINETO] * (len(Q) - 1) + [Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=st["fc"], edgecolor=HATCH_C if st["hatch"] else "none", hatch=st["hatch"], lw=0.0, zorder=1))
    ax.plot(BC["d"], BC["T_lo"], color=LINE_C, lw=0.8, zorder=3); ax.plot(BC["d"], BC["T_hi"], color=LINE_C, lw=0.8, zorder=3)
    ax.plot(GL[:, 0], GL[:, 1], color=LINE_C, lw=0.6, ls=DOT, zorder=3)          # rotating-stability boundary (grey gap)
    ax.axvline(S3, color=LINE_C, lw=0.6, ls=(0, (3.5, 2.0)), zorder=4)
    ax.axvline(D_CUT, color=SEC_C, lw=0.6, zorder=4)
    ax.set_xlim(*XLIM_A); ax.set_yscale("log"); ax.set_ylim(*YLIM_A)
    ax.set_yticks([0.1, 1, 10, 100, 1000]); ax.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_xticks(range(int(XLIM_A[0]), int(XLIM_A[1]) + 1))
    ax.set_xlabel(r"Reduced detuning $\delta$"); ax.set_ylabel(r"Reduced drive intensity $p^{2}$")
    ax.text(S3 - 0.06, 1.012, r"$\delta=\sqrt{3}$", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=5.5)
    for sp in ax.spines.values():
        sp.set_zorder(5)
    # hatched swatch = unstroked hatched fill + separate outline (a stroked hatched patch makes Ghostscript 9.52 report a content-stream error
    # when rendering with GraphicsAlphaBits = 4; other viewers unaffected, appearance identical)
    from matplotlib.legend_handler import HandlerTuple
    # v1.1: plain swatches layered the same way (a filled + stroked swatch renders dark grey in Ghostscript 9.52 with GraphicsAlphaBits = 4, also in v1.0)
    sw = lambda c: (Patch(facecolor=REG[c]["fc"], edgecolor=HATCH_C if REG[c]["hatch"] else "none", hatch=REG[c]["hatch"], lw=0.0),
                    Patch(facecolor="none", edgecolor="#999999", lw=0.3))
    h = [sw(c) for c in REG if c in present]; lab = [REG[c]["label"] for c in REG if c in present]
    h += [Line2D([], [], color=LINE_C, lw=0.8, label="Transverse instability of linear response"),
          Line2D([], [], color=LINE_C, lw=0.6, ls=DOT, label="Rotating stability boundary"),
          Line2D([], [], color=LINE_C, lw=0.6, ls=(0, (3.5, 2.0)), label=r"$\delta=\sqrt{3}$"),
          Line2D([], [], color=SEC_C, lw=0.6, label=r"Section shown in b ($\delta=2$)")]
    lab += [x.get_label() for x in h[len(lab):]]
    leg = ax.legend(h, lab, handler_map={tuple: HandlerTuple(ndivide=1)}, loc="upper left", bbox_to_anchor=(-0.13, -0.17), ncol=2, handlelength=1.8, handleheight=0.9, columnspacing=1.0, labelspacing=0.35, borderaxespad=0.0)
    return ax, leg


def draw_b(fig, rect, Bd, letter, legend_pos="top"):
    from matplotlib.lines import Line2D
    ax = fig.add_axes(rect); d = D_CUT
    # linear response D = 0: solid where at least one linear solution is stable, dashed where the (single) linear solution is unstable
    br = Bd["br"]; (f1, f2), (t1, t2) = br["nF"], br["nT"]; pT1, pT2 = P2L(t1, d), P2L(t2, d)
    ax.plot([XLIM_B[0], pT1], [0, 0], color=C_LIN, lw=0.9, zorder=3); ax.plot([pT1, pT2], [0, 0], color=C_LIN, lw=0.9, ls=DASH, zorder=3)
    ax.plot([pT2, XLIM_B[1]], [0, 0], color=C_LIN, lw=0.9, zorder=3)
    # rotating branches, stable solid / unstable dashed, segment by segment
    st = Bd["stable"]; edges = np.flatnonzero(np.diff(st.astype(int))) + 1; parts = np.split(np.arange(len(st)), edges)
    for idx in parts:
        if len(idx) < 2:
            continue
        ls = "-" if st[idx[0]] else DASH
        ax.plot(Bd["p2"][idx], Bd["D"][idx], color=C_PLUS, lw=0.9, ls=ls, zorder=4)
        ax.plot(Bd["p2"][idx], -Bd["D"][idx], color=C_MINUS, lw=0.9, ls=ls, zorder=4)
    ax.set_xlim(*XLIM_B); ax.set_ylim(*YLIM_B); ax.set_xticks([0, 5, 10, 15, 20, 25]); ax.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
    ax.set_xlabel(r"Reduced drive intensity $p^{2}$"); ax.set_ylabel(r"Circular imbalance $D$")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.text(0.012, 0.985, r"$\delta=2$", transform=ax.transAxes, ha="left", va="top", fontsize=6)
    # branch points of the rotating window (pitchforks on the linear response), labelled just right of each point, below D = 0
    assert abs(pT1 - 2.0) < 1e-12 and abs(pT2 - 50 / 3) < 1e-12, (pT1, pT2)
    lab = [ax.text(pT1 + 0.45, -0.035, r"$p^{2}=2$", ha="left", va="top", fontsize=5.5, zorder=5),
           ax.text(pT2 + 0.45, -0.035, r"$p^{2}=50/3$", ha="left", va="top", fontsize=5.5, zorder=5)]
    # legend: row 1 branch colours, row 2 stability line styles (column-major fill, one blank slot)
    # v1.3: row 1 rotating branches (stable throughout at d = 2, solid), row 2 the linear branch, stable solid / unstable dashed (v1.2 had
    # separate "Linear, D = 0" and "Stable" entries with identical black solid keys)
    h = [Line2D([], [], color=C_PLUS, lw=0.9), Line2D([], [], color=C_LIN, lw=0.9), Line2D([], [], color=C_MINUS, lw=0.9),
         Line2D([], [], color=C_LIN, lw=0.9, ls=DASH)]
    t = [r"Rotating, $D>0$", r"Linear, $D=0$, stable", r"Rotating, $D<0$", r"Linear, $D=0$, unstable"]
    kw = dict(ncol=2, handlelength=2.0, columnspacing=1.2, borderaxespad=0.0, handletextpad=0.5, labelspacing=0.35)
    if legend_pos == "top":
        leg = ax.legend(h, t, loc="lower left", bbox_to_anchor=(-0.02, 1.02), **kw)
    else:
        leg = ax.legend(h, t, loc="upper left", bbox_to_anchor=(-0.13, -0.17), **kw)
    return ax, leg, lab


def panel_label(fig, x_mm, y_mm, letter):
    W, H = fig.get_figwidth() / MM, fig.get_figheight() / MM
    fig.text(x_mm / W, 1 - y_mm / H, letter, fontsize=8, fontweight="bold", ha="left", va="top")


def save(fig, out, stem, prov):
    paths = []; cre = f"fig2_twomode.py v{VERSION}"
    meta = {"pdf": {"Creator": cre, "Title": prov["title"], "Subject": prov["subject"], "Keywords": prov["keywords"]},
            "svg": {"Creator": cre, "Title": prov["title"], "Description": prov["subject"], "Source": prov["keywords"]},
            "png": {"Software": cre, "Title": prov["title"], "Description": prov["subject"], "Source": prov["keywords"]}}
    for ext in ("svg", "pdf", "png"):
        p = os.path.join(out, f"{stem}.{ext}"); assert not os.path.exists(p), p
        fig.savefig(p, dpi=600 if ext == "png" else None, metadata=meta[ext]); paths.append(p)
        if ext == "svg":
            s = open(p).read()
            s = re.sub(r"font-family: 'Liberation Sans'(?=[;\"])", "font-family: 'Arial', 'Liberation Sans', sans-serif", s)
            s = re.sub(r"font-family: 'STIXGeneral'(?=[;\"])", "font-family: 'STIXGeneral', 'STIX Two Text', 'STIX Two Math', serif", s)
            open(p, "w").write(s)
    return paths


def layout_report(fig, items):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); tb = fig.get_tightbbox(r)
    rep = dict(tight_bbox_in=[round(x, 4) for x in tb.bounds], figure_in=[round(fig.get_figwidth(), 4), round(fig.get_figheight(), 4)],
               inside_figure=bool(tb.x0 >= -1e-3 and tb.y0 >= -1e-3 and tb.x1 <= fig.get_figwidth() + 1e-3 and tb.y1 <= fig.get_figheight() + 1e-3))
    for name, (art, ax, pts) in items.items():
        bb = art.get_window_extent(r); P = ax.transData.transform(pts)
        rep[f"points_inside_{name}"] = int(np.sum((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)))
    return rep


def write_csv(path, header, cols, fmt):
    assert not os.path.exists(path), path
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="# ", fmt=fmt)


def cmd_run(A):
    out = os.path.abspath(A.out)
    if os.path.isdir(out) and os.listdir(out):
        raise SystemExit(f"{out} exists and is not empty (no overwrite)")
    os.makedirs(out, exist_ok=True); t0 = time.time(); files = []
    print("symbolic checks ..."); SY = symbolic_checks(); print(json.dumps(SY, indent=1))
    assert all(v for k, v in SY.items() if k.endswith("_ok") or k.endswith("_equals_2D2_dp2dI") or k.endswith("_equals_16H")), "symbolic check failed"
    TH = thresholds(); print("thresholds", TH)
    print("grid cross-check ..."); GC = grid_crosscheck(); print(json.dumps(GC, indent=1, default=str))
    assert GC["stability_disagreements"] == 0 and GC["class_disagreements"] == 0 and GC["max_residual_rhs"] < 1e-9, "grid cross-check failed"
    print("time integrations ..."); TC = time_checks(); print(json.dumps(TC, indent=1, default=str)); assert all(v["ok"] for v in TC.values()), "time check failed"
    M = build_map(); BC = boundary_curves(); Bd = branch_b()
    present = sorted(set(r[3] for r in M[1] if r[1] < YLIM_A[1] and r[2] > YLIM_A[0]), key=list(REG).index)
    gap_cols = sorted(set(round(r[0], 6) for r in M[1] if r[3] == "none"))
    agree_b = bool(np.all((Bd["maxre"][1:-1] < 0) == Bd["stable"][1:-1]))
    print("classes present in Fig. 2a:", present, "| columns with no stable steady state:", len(gap_cols), "| Fig. 2b rotating stability criterion vs eigenvalues agree:", agree_b)
    # dotted line of a: edges of the stable rotating set other than the pitchfork points (grey gap); must coincide with the L segments of the map
    GR, outer_pf, max_gaps = rot_gap_edges(np.linspace(XLIM_A[0], XLIM_A[1], NCOL)); GL = gap_line(GR, TH)
    seg_by_d = {}
    for d, lo, hi, c in M[1]:
        seg_by_d.setdefault(round(d, 9), []).append((lo, hi, c))
    match = sum(any(c == "L" and abs(lo - r["lo"]) <= 1e-11 * r["lo"] and abs(hi - r["hi"]) <= 1e-11 * r["hi"] for lo, hi, c in seg_by_d[round(r["d"], 9)]) for r in GR)
    kinds = sorted(set((r["k_lo"], r["k_hi"]) for r in GR)); sw = [r["d"] for r in GR if r["k_hi"] == "fold"]
    GE = dict(columns=len(GR), d_range=[GR[0]["d"], GR[-1]["d"]], outer_ends_are_pitchforks=bool(outer_pf), max_gaps_per_column=max_gaps, edge_kinds=kinds,
              upper_edge_fold_from_d=min(sw) if sw else None, upper_edge_hopf_up_to_d=max(r["d"] for r in GR if r["k_hi"] == "hopf"), columns_matching_map_L_segment=int(match))
    print("gap edges", GE); assert outer_pf and max_gaps == 1 and match == len(GR), "gap edges inconsistent with the map"
    print("gap brute-force checks ..."); GX = gap_checks(GR); print(GX); assert GX["edge_disagreements"] == 0 and GX["gap_midpoints_not_as_described"] == 0, "gap check failed"
    (t1, t2) = Bd["br"]["nT"]; pT1, pT2 = P2L(t1, D_CUT), P2L(t2, D_CUT)
    print("D = 0 line check ..."); D0 = d0_check(pT1, pT2); print(D0); assert D0["disagreements"] == 0 and D0["multi_solution_min_stable"] >= 1, "D = 0 line check failed"
    # data
    p = os.path.join(out, "fig2a_class_segments.csv"); assert not os.path.exists(p)
    with open(p, "w") as fh:
        fh.write(f"# Fig. 2a exact class segments per column ({NCOL} columns, d {XLIM_A[0]}..{XLIM_A[1]}); p2 intervals are exact (analytic breakpoints); "
                 "class L = stable linear only, R = stable rotating only, LR = both, none = no stable steady state; p2_hi = inf means unbounded\nd,p2_lo,p2_hi,class\n")
        for d, lo, hi, c in M[1]:
            fh.write(f"{d:.6f},{lo:.10e},{hi:.10e},{c}\n")
    files.append(p)
    p = os.path.join(out, "fig2a_transverse_boundary.csv")
    write_csv(p, "Fig. 2a solid line, d >= sqrt3: zero transverse growth of the linear response, p2 at I = (2d -+ sqrt(d^2-3))/3 (the rotating responses branch "
                 "from the linear response here)\nd,p2_transverse_lower,p2_transverse_upper", [BC["d"], BC["T_lo"], BC["T_hi"]], ["%.8f", "%.10e", "%.10e"]); files.append(p)
    p = os.path.join(out, "fig2a_rotating_stability_boundary.csv"); assert not os.path.exists(p)
    with open(p, "w") as fh:
        fh.write(f"# Fig. 2a dotted line: edges of the stable rotating set other than the pitchfork points = edges of the grey gap, per map column; "
                 f"kind hopf = H(I) = 0, fold = dp2/dI = 0 on the rotating branch, I = rotating-branch intensity at the edge; plotted as lower edge (right to left), "
                 f"exact tip (H = dH/dI = 0) d = {TH['d_hopf_onset']:.12f}, I = {TH['I_hopf_onset']:.12f}, p2 = {TH['p2_hopf_onset']:.12f}, upper edge (left to right)\n"
                 "d,p2_lower_edge,kind_lower,I_lower,p2_upper_edge,kind_upper,I_upper\n")
        for r in GR:
            fh.write(f"{r['d']:.6f},{r['lo']:.10e},{r['k_lo']},{r['I_lo']:.10f},{r['hi']:.10e},{r['k_hi']},{r['I_hi']:.10f}\n")
    files.append(p)
    p = os.path.join(out, "fig2b_rotating_branch.csv")
    write_csv(p, f"Fig. 2b rotating branch at d = {D_CUT}: I, D (> 0; the mirror branch is -D), p2, analytic stability (dp2/dI > 0 and H > 0), max Re eigenvalue of the "
                 "Cartesian Jacobian (endpoints are the pitchfork points, D = 0)\nI,D,p2,stable_analytic,max_re_eig",
              [Bd["I"], Bd["D"], Bd["p2"], Bd["stable"].astype(int), Bd["maxre"]], ["%.10f", "%.10e", "%.10e", "%d", "%.6e"]); files.append(p)
    p = os.path.join(out, "fig2b_linear_D0_segments.csv"); assert not os.path.exists(p)
    (f1, f2) = Bd["br"]["nF"]; pF = sorted([P2L(f1, D_CUT), P2L(f2, D_CUT)]); edges = [XLIM_B[0], pF[0], pF[1], pT1, pT2, XLIM_B[1]]
    with open(p, "w") as fh:
        fh.write(f"# Fig. 2b D = 0 line at d = {D_CUT}: p2 segments, number of linear solutions, number locally stable, drawn style "
                 "(solid = at least one linear solution locally stable, dashed = none)\np2_lo,p2_hi,n_linear,n_stable,style\n")
        for lo, hi in zip(edges[:-1], edges[1:]):
            S = [x for x in all_solutions(D_CUT, 0.5 * (lo + hi)) if x["kind"] == "linear"]; ns = sum(x["maxre"] < 0 for x in S)
            fh.write(f"{lo:.10e},{hi:.10e},{len(S)},{ns},{'solid' if ns else 'dashed'}\n")
    files.append(p)
    s = slice(0, len(Bd["Il"]), 10)
    p = os.path.join(out, "fig2b_linear_response.csv")
    write_csv(p, f"Fig. 2b linear response at d = {D_CUT} (D = 0; all solutions, overlapping in the panel): I, p2, 1 + T (transverse; < 0 unstable), 1 + L (longitudinal = dp2/dI; "
                 "< 0 unstable); every 10th of 60001 samples\nI,p2,one_plus_T,one_plus_L", [Bd["Il"][s], Bd["pl"][s], (1 + T_(Bd["Il"], D_CUT))[s], (1 + L_(Bd["Il"], D_CUT))[s]],
              ["%.8f", "%.10e", "%.6e", "%.6e"]); files.append(p)
    # figures
    plt, fonts = setup_mpl(A); print("fonts", fonts); lay = {}
    me = sha(os.path.abspath(__file__))[:16]
    prov = lambda t: dict(title=t, subject=f"Two-mode RWA theory, hardening lambda > 0, reduced units delta, p^2, I, D; computed by fig2_twomode.py v{VERSION} (sha256 {me}); "
                                            "no simulation data; checks in checks.md", keywords="two-mode RWA; parametric rotation; local stability; project 9.PT-PAM-hBN")
    pa = np.vstack([np.column_stack([BC["d"], BC["T_lo"]]), GL])
    W, H = SIZE_A; fig = plt.figure(figsize=(W * MM, H * MM)); ax, leg = draw_a(fig, [11.5 / W, 24.0 / H, (W - 14.5) / W, (H - 28.5) / H], M, BC, GL, "a", present)
    panel_label(fig, 1.0, 1.0, "a"); lay["fig2a"] = layout_report(fig, {"legend": (leg, ax, pa)}); files += save(fig, out, "fig2a", prov("Fig. 2a: two-mode RWA response map")); plt.close(fig)
    W, H = SIZE_B; fig = plt.figure(figsize=(W * MM, H * MM)); ax, leg, lab = draw_b(fig, [11.5 / W, 8.5 / H, (W - 14.5) / W, (H - 19.5) / H], Bd, "b")
    panel_label(fig, 1.0, 1.0, "b")
    pts = np.vstack([np.column_stack([Bd["p2"], Bd["D"]]), np.column_stack([Bd["p2"], -Bd["D"]]), np.column_stack([np.linspace(*XLIM_B, 400), np.zeros(400)])])
    lay["fig2b"] = layout_report(fig, {"legend": (leg, ax, pts), "label_p2_2": (lab[0], ax, pts), "label_p2_50_3": (lab[1], ax, pts)})
    files += save(fig, out, "fig2b", prov("Fig. 2b: bifurcation diagram at delta = 2")); plt.close(fig)
    W, H = SIZE_AB; fig = plt.figure(figsize=(W * MM, H * MM)); wa = SIZE_A[0] - 14.5
    axa, lega = draw_a(fig, [11.5 / W, 24.0 / H, wa / W, (H - 28.5) / H], M, BC, GL, "a", present)
    axb, legb, labb = draw_b(fig, [(SIZE_A[0] + 11.5 + 4.0) / W, 24.0 / H, wa / W, (H - 28.5) / H], Bd, "b", legend_pos="bottom")
    panel_label(fig, 1.0, 1.0, "a"); panel_label(fig, SIZE_A[0] + 5.0, 1.0, "b")
    lay["fig2ab"] = layout_report(fig, {"legend_b": (legb, axb, pts), "label_p2_2_b": (labb[0], axb, pts), "label_p2_50_3_b": (labb[1], axb, pts), "legend_a": (lega, axa, pa)})
    files += save(fig, out, "fig2ab", prov("Fig. 2a, 2b side by side")); plt.close(fig)
    print(json.dumps(lay, indent=1))
    assert all(v for L_ in lay.values() for k, v in L_.items() if k == "inside_figure") and all(v == 0 for L_ in lay.values() for k, v in L_.items() if k.startswith("points_inside")), "layout check failed"
    CH = dict(script=f"fig2_twomode.py v{VERSION}", symbolic=SY, thresholds=TH, grid_crosscheck=GC, time_checks=TC, classes_present=present, columns_without_stable_state=len(gap_cols),
              gap_edges=GE, gap_checks=GX, d0_check=D0,
              fig2b_rotating_criterion_vs_eigenvalues_agree=agree_b, fig2b_segments=Bd["seg"], fig2b_linear_breaks=dict(nF=list(Bd["br"]["nF"]), nT=list(Bd["br"]["nT"]),
              p2_folds=[P2L(x, D_CUT) for x in Bd["br"]["nF"]], p2_transverse=[P2L(x, D_CUT) for x in Bd["br"]["nT"]]), fonts=fonts, layout=lay)
    p = os.path.join(out, "checks.json"); json.dump(CH, open(p, "w"), indent=1, default=str); files.append(p)
    files += write_docs(out, CH)
    man = dict(script=f"fig2_twomode.py v{VERSION}", script_sha256=sha(os.path.abspath(__file__)), wall_s=time.time() - t0, outputs={os.path.basename(f): sha(f) for f in files})
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1); print(f"done in {time.time() - t0:.0f} s -> {out}")


def write_docs(out, CH):
    TH, GC, TC, SY, GE, GX, D0 = CH["thresholds"], CH["grid_crosscheck"], CH["time_checks"], CH["symbolic"], CH["gap_edges"], CH["gap_checks"], CH["d0_check"]
    br = CH["fig2b_linear_breaks"]
    none_txt = ("No region without a stable steady state occurs" if "none" not in CH["classes_present"] else "Hatched white: no stable steady state")
    cap = [f"# Fig. 2 captions (fig2_twomode.py v{VERSION})", "",
           "**Fig. 2 | Steady states of the driven two-mode model in the rotating-wave approximation (hardening, λ > 0).** Reduced detuning δ = (Ω² − ω₀²)/(γΩ), reduced drive amplitude p = F√|λ|/(γΩ)^{3/2}, "
           "I = (n₊ + n₋)/2 and D = (n₊ − n₋)/2 with n± the reduced circular intensities. \"Stable\" means local stability of a steady state of the RWA amplitude "
           "equations against all four envelope perturbations; it does not imply stability of the full crystal or that a given start-up protocol reaches the "
           "state. The softening case (λ < 0) maps onto the same diagram by reversing the signs of λ and of the detuning.", "",
           f"**a,** Overall map of the stable responses (logarithmic p² axis). Colours indicate the existence and local stability of steady-state solutions of "
           f"the RWA amplitude equations: grey, only the linear response is stable; yellow, only the rotating responses are stable; hatched blue, stable linear "
           f"and rotating responses coexist. Solid line: transverse instability boundary of the linear response, where the rotating responses branch from it; "
           f"rotating solutions exist only for δ > √3 (dashed line). Dotted line: boundary at which the rotating responses lose local stability (an oscillatory "
           f"instability; for δ > 6 the upper edge is a fold of the rotating branch). It encloses the grey gap for δ > {TH['d_hopf_onset']:.2f}, in which rotating "
           f"solutions exist but none is stable: at fixed δ in this range a stable rotating response exists just above the solid line, none inside the gap and "
           f"again one above it, so the stability of rotation does not change monotonically with drive. Coexistence occurs for δ > 5/√3 ≈ "
           f"{TH['d_coexistence_onset']:.3f}; it shows which steady states are available, not which one a given drive history selects. {none_txt} "
           f"(checked for −5 ≤ δ ≤ 40). Vermilion vertical line: δ = 2, the section shown in b.", "",
           f"**b,** Section at δ = 2: the two mirror-related rotating responses emerge from the linear response and merge back into it (signed imbalance D against p²). "
           f"Linear response, D = 0 (black): stable for p² < 2 and p² > 50/3 (solid), transversally unstable in between (dashed). Rotating responses with "
           f"D > 0 (cyan) and D < 0 (purple) are mirror images; they branch from the linear response at p² = 2, merge back into it at p² = 50/3 and are stable "
           f"over the whole window. Where several linear solutions overlap at D = 0, the solid line indicates that at least one is locally stable. "
           f"D is proportional to the period-averaged vibrational angular momentum along e₃, L̄∥ = ΛγΩ²D/(2|λ|).", ""]
    p1 = os.path.join(out, "captions.md"); assert not os.path.exists(p1); open(p1, "w").write("\n".join(cap))
    L = [f"# Fig. 2 checks (fig2_twomode.py v{VERSION})", "",
         "Two-mode RWA theory. Figure notation follows the Nature manuscript. The calculation and the CSV column named d use the same reduced detuning δ.", "",
         "## Changes in v1.3 (from v1.2: results/fig2_v1.2/, script frozen as scripts/fig2_twomode_v1.2.py)", "",
         "- b: legend entries \"Linear, D = 0\" and \"Stable\" had identical black solid keys; merged into \"Linear, D = 0, stable\" (solid), and the dashed key "
         "now reads \"Linear, D = 0, unstable\". Legend 2 × 2: rotating branches (row 1; stable throughout at d = 2, see caption), linear branch (row 2).",
         "- Nothing else changed: same equations, checks, data (csv files byte-identical to v1.2) and captions.", "",
         "## Changes in v1.2 (from v1.1: results/fig2_v1.1/, script frozen as scripts/fig2_twomode_v1.1.py)", "",
         f"- a: d = 2 section line vermilion {SEC_C} (Okabe–Ito), 0.6 pt (v1.1: black 0.45 pt, easily confused with the black transverse boundary); legend key and caption follow.",
         "- b: stability line-style legend keys (Stable solid, Unstable dashed) black instead of grey #777777: no grey line is plotted, the black linear branch "
         "is the only line with solid and dashed parts, and at d = 2 the rotating branches are stable throughout (solid).",
         "- Nothing else changed: same equations, checks and data (csv files byte-identical to v1.1).", "",
         "## Changes in v1.1 (from v1.0: results/fig2/, script frozen as scripts/fig2_twomode_v1.0.py)", "",
         "- Science unchanged: same equations, criteria, map columns and class segments (fig2a_class_segments.csv is produced by the same code path).",
         "- a: fold curves of the linear response and their legend entry removed. New thin dotted line = edges of the stable rotating set other than the "
         "pitchfork points (transverse boundary), i.e. the boundary of the grey gap; solid line (transverse boundary), dashed d = √3 and the d = 2 section line kept.",
         "- b: fold inset and its arrow removed; branch points labelled p² = 2 and p² = 50/3 (inline fraction for legibility at 5.5 pt); legend grouped as "
         "branch colours (row 1) and stability line styles (row 2). Plotted range unchanged (0 ≤ p² ≤ 25).",
         f"- Hopf onset now solved exactly (H = ∂H/∂I = 0): d = {TH['d_hopf_onset']:.10f}; v1.0 reported {TH['d_hopf_onset_grid_estimate_v10']:.6f} from the minimum of H on "
         f"a 4001-point I grid (difference {TH['d_hopf_onset_grid_estimate_v10'] - TH['d_hopf_onset']:.1e}; only the quoted threshold, not the v1.0 map, which used exact roots per column).",
         "- Data: fig2a_boundaries.csv (with fold columns) replaced by fig2a_transverse_boundary.csv; new fig2a_rotating_stability_boundary.csv and fig2b_linear_D0_segments.csv.",
         "- Legend swatches of a: every swatch is now an unstroked fill plus a separate outline. In v1.0 the plain grey and yellow swatches (filled and stroked) render "
         "dark grey in Ghostscript 9.52 with GraphicsAlphaBits = 4 (300 and 600 dpi); matplotlib's PNG and renders without graphics anti-aliasing were correct. "
         "This was not caught by the v1.0 render check, which tested only for errors; fixed and re-rendered here (Ghostscript, GraphicsAlphaBits 4, 300 and 600 dpi).",
         "", "## Formula sources", "",
         "- Equations of motion: x'' + γx' + ∂V/∂x = F cos Ωt, y'' + γy' + ∂V/∂y = 0, V = ω₀²r²/2 + λr⁴ (PROJECT.md §3).",
         "- RWA envelopes x = Re[X e^{−iΩt}], A± = (X ∓ iY)/√2: dA±/dt = −(h + iδ)A± − ig(|A±|² + 2|A∓|²)A± + if, h = γ/2, g = λ/Ω, f = F/(2√2 Ω) (PROJECT.md §4); "
         "here δ = (ω₀² − Ω²)/(2Ω), which gives exactly d = −δ/h = (Ω² − ω₀²)/(γΩ) (PROJECT.md writes δ = ω₀ − Ω, equal to first order).",
         "- Reduced form, τ = ht, a± = √(g/h) A±: da±/dτ = −a± + i d a± − i(n± + 2n∓)a± + i p, n± = |a±|², p² = g f²/h³ = F²|λ|/(γΩ)³; L̄_z = Ω(|A₊|² − |A₋|²)/2 × Λ = ΛγΩ²D/(2|λ|).",
         f"- Symbolic checks (sympy): rotating D² and p² formulas from the steady-state equations: {SY['D2_formula_ok']} / {SY['p2_formula_ok']}; Jacobian char. polynomial "
         f"biquadratic μ⁴ + bμ² + c: {SY['charpoly_biquadratic_ok']}; linear-response factorisation (μ² + T)(μ² + L) (PROJECT.md growth rates): {SY['linear_factorisation_ok']}; "
         f"rotating b + 2 = {SY['rot_b_plus_2']}; 1 + b + c = 2D² dp²/dI: {SY['rot_1_b_c_equals_2D2_dp2dI']}; (b + 4)² − 4c = 16H: {SY['rot_hopf_equals_16H']}; Hurwitz H₃ = 4[(b+4)² − 4c]: {SY['hurwitz_H3_ok']}.",
         "", "## Root selection and physical conditions", "",
         "- Linear response: all real roots of 9I³ − 6dI² + (1 + d²)I − p² = 0 with I > 0.",
         "- Rotating response: all real roots of 24I³ − 32dI² + (6 + 14d²)I − 2d − 2d³ − p² = 0 with D² = −1 − d² + 4dI − 3I² > 0 (then n± = I ± D > 0 and 3I − d > 0); each root gives the pair ±D.",
         "- Real root: |Im| ≤ 1e−9 max(1, |root|) (grid check); breakpoints of the exact map: real roots of quadratics / quartics with |Im| ≤ 1e−12 max(1, |root|).",
         f"- Residuals over the check grid: max ||a±|² − n±| = {GC['max_residual_n']:.1e}, max |RHS| = {GC['max_residual_rhs']:.1e}.",
         "", "## Stability criteria", "",
         "- Linear response: transverse growth −1 ± √(−T), T = (I − d)(3I − d); longitudinal −1 ± √(−L), L = (3I − d)(9I − d) (units of γ/2); stable iff 1 + T > 0 and 1 + L > 0.",
         "- Rotating response: stable iff dp²/dI > 0 and H > 0, H = 189I⁴ − 348dI³ + (239d² + 81)I² − (72d³ + 68d)I + 8d⁴ + 14d² + 6 (b + 2 > 0 holds identically).",
         "- Boundaries are zero-growth loci (1 + T = 0, 1 + L = 0, dp²/dI = 0, H = 0, D² = 0); the map uses exact interval end points, no interpolation or smoothing. "
         "The pitchfork points are shared by two formulas (p²(I_min) of the rotating branch = p²_T− of the linear response, likewise at I_max); interval end points that "
         "agree to 1e−11 relative are identified as one boundary, which removes zero-width segments (v1.0 development run: 778 columns with spurious slivers).",
         "", "## Thresholds", "",
         f"- d = √3 = {TH['d_sqrt3']:.6f}: onset of rotating solutions and of linear-response folds.",
         f"- d = {TH['d_coexistence_onset']:.10f} (5/√3 to {abs(TH['d_coexistence_onset_vs_5_over_sqrt3']):.0e}), p² = {TH['p2_at_coexistence_onset']:.6f}: onset of coexistence (upper end of the lower linear branch reaches the rotating onset).",
         f"- d = {TH['d_hopf_onset']:.10f}, I = {TH['I_hopf_onset']:.10f}, p² = {TH['p2_hopf_onset']:.10f}: H first vanishes inside the rotating branch (double root, H = ∂H/∂I = 0; "
         f"inside (I_min, I_max): {TH['hopf_onset_inside_branch']}) -- tip of the grey gap.",
         f"- d = 3√3 = {TH['d_rotating_fold_onset']:.6f}: folds on the rotating branch.",
         f"- d = 6: the upper gap edge switches from H = 0 to the rotating fold; exact check H(7/3; d = 6) = {TH['upper_gap_edge_switch_d6']['H_7_3']}, dp²/dI(17/6; d = 6) = "
         f"{TH['upper_gap_edge_switch_d6']['dp2dI_17_6']}, p² = {TH['upper_gap_edge_switch_d6']['p2_hopf']} at both points (fold point: {TH['upper_gap_edge_switch_d6']['p2_fold']}); map columns: "
         f"upper edge H = 0 up to d = {GE['upper_edge_hopf_up_to_d']:.4f}, fold from d = {GE['upper_edge_fold_from_d']:.4f}.",
         f"- Classes present in a: {CH['classes_present']}; columns with no stable steady state: {CH['columns_without_stable_state']} (also none for −5 ≤ d ≤ 40 in the v1.0 development scan).",
         "", "## Dotted line of a (rotating-stability boundary)", "",
         f"- Per map column, union of the stable rotating p² intervals (each end tagged by its zero-growth locus); edges other than the pitchfork points: {GE['columns']} columns, "
         f"d = {GE['d_range'][0]:.4f} … {GE['d_range'][1]:.4f}, at most {GE['max_gaps_per_column']} gap per column, edge kinds (lower, upper) {GE['edge_kinds']}; the outer ends of "
         f"the stable rotating set are the pitchfork points in every column: {GE['outer_ends_are_pitchforks']}. The polyline joins lower edge, exact tip and upper edge.",
         f"- The edges coincide with the grey (L) class segment of the map in {GE['columns_matching_map_L_segment']} of {GE['columns']} columns (1e−11 relative).",
         f"- Brute force (all roots + eigenvalues) at p² × (1 ∓ {GX['eps_rel']:.0e}) across both edges: {GX['edge_points']} points, {GX['edge_disagreements']} disagreements with "
         f"'stable rotating outside, none inside' ({GX['marginal_skipped']} marginal skipped); gap midpoints: {GX['gap_midpoints']} checked, {GX['gap_midpoints_not_as_described']} "
         "not showing 'rotating solutions present, all unstable, a stable linear solution present'.",
         "", "## Cross-validation", "",
         f"- Grid {GC['grid']}: {GC['solutions']} steady states; analytic stability vs eigenvalues of the analytic 4 × 4 Cartesian Jacobian: {GC['compared']} compared, "
         f"{GC['stability_disagreements']} disagreements, {GC['marginal_skipped']} skipped as marginal (|max Re λ| < 1e−7 or criterion < 1e−9).",
         f"- Map class vs brute force (all roots + eigenvalues) at {GC['class_points']} grid points: {GC['class_disagreements']} disagreements.",
         f"- Fig. 2b rotating branch: analytic criterion vs eigenvalues agree at every sample: {CH['fig2b_rotating_criterion_vs_eigenvalues_agree']}; segments {CH['fig2b_segments']}.",
         f"- Fig. 2b linear response: folds at p² = {br['p2_folds'][1]:.6f} and {br['p2_folds'][0]:.6f} (I = {br['nF'][1]:.6f}, {br['nF'][0]:.6f}); transverse boundaries at p² = {br['p2_transverse'][0]:.6f} and {br['p2_transverse'][1]:.6f}.",
         f"- Fig. 2b D = 0 line (solid iff at least one linear solution is locally stable, eigenvalues): {D0['samples']} samples in 0 < p² ≤ {XLIM_B[1]:.0f}, {D0['disagreements']} disagreements "
         f"({D0['marginal_skipped']} marginal skipped); several linear solutions at {D0['multi_solution_samples']} samples, p² ∈ [{D0['multi_solution_p2_range'][0]:.4f}, {D0['multi_solution_p2_range'][1]:.4f}], "
         f"counts {D0['multi_solution_counts']}, at least {D0['multi_solution_min_stable']} stable there.",
         f"- Time integration (DOP853, rtol 1e−11): stable rotating d = 2, p² = 52/9: deviation {TC['stable_rotating_d2']['dev0']:.1e} → {TC['stable_rotating_d2']['dev_tau40']:.1e} at τ = 40 "
         f"(max Re λ = {TC['stable_rotating_d2']['max_re_eig']:.4f}); Hopf-unstable rotating d = 6, I = 2.2: fitted growth {TC['hopf_rotating_d6']['fitted_growth']:.5f} vs max Re λ "
         f"{TC['hopf_rotating_d6']['max_re_eig']:.5f}; linear response d = 2, p² = 8 with a 1e−6 y seed ends at D = {TC['linear_to_rotating_d2_p8']['D_end']:+.6f} "
         f"(rotating branch {TC['linear_to_rotating_d2_p8']['rotating_branch']}).",
         "- Fig. 1 example point d = 2, p² = 52/9: lies on the rotating branch at I = 4/3, D = ±1/√3 (the maximum of |D| at d = 2) and is locally stable; not marked, because the Fig. 1 parameter source was not checked.",
         "", "## Ranges and typesetting", "",
         f"- a: d ∈ [{XLIM_A[0]}, {XLIM_A[1]}], p² ∈ [{YLIM_A[0]}, {YLIM_A[1]}] (log), {NCOL} exact columns joined into vector polygons; the whole rotating region of every plotted column lies inside the p² range.",
         f"- b: p² ∈ [{XLIM_B[0]}, {XLIM_B[1]}], D ∈ [{YLIM_B[0]}, {YLIM_B[1]}]; the rotating branch spans 2 < p² < 50/3 and |D| ≤ 1/√3.",
         f"- Chirality colours D > 0 {C_PLUS}, D < 0 {C_MINUS} (cyan / purple as requested for Fig. 1; replace by the exact Fig. 1 values if they differ); stable solid, unstable dashed.",
         "- Regions: " + ", ".join(k + " " + v["fc"] + (" hatched" if v["hatch"] else "") for k, v in REG.items()) + ". Lines in a: transverse boundary solid 0.8 pt, "
         f"rotating-stability boundary dotted {DOT} 0.6 pt, d = √3 dashed, d = 2 section solid {SEC_C} 0.6 pt. Legend of b: rotating branches (row 1), linear branch stable / unstable (row 2).",
         f"- Fonts: {CH['fonts']}; math STIX. Sizes: a {SIZE_A[0]:.0f} × {SIZE_A[1]:.0f} mm, b {SIZE_B[0]:.0f} × {SIZE_B[1]:.0f} mm, side by side {SIZE_AB[0]:.0f} × {SIZE_AB[1]:.0f} mm.",
         f"- Layout (no plotted point inside a legend or label box; tight bounding box inside the figure): {json.dumps(CH['layout'])}.", ""]
    p2 = os.path.join(out, "checks.md"); assert not os.path.exists(p2); open(p2, "w").write("\n".join(L))
    return [p1, p2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"]); ap.add_argument("--out", default=OUT)
    ap.add_argument("--arial", default=None); ap.add_argument("--arial-bold", default=None)
    A = ap.parse_args(); cmd_run(A)


if __name__ == "__main__":
    main()
