"""Mass-weighted MgO optical coordinates, eighth-order BO fit and linear depolarization."""
import json
import os
import numpy as np
from scipy.integrate import solve_ivp

T0_PS = 0.32194
CM1 = 16.48615
LUNIT_HBAR = 0.4891
FRAME = np.array([[1,1,-2],[-1,1,0],[1,1,1]]) / np.sqrt([[6],[2],[3]])
PNAMES = ["k","l1","l2","c1","c2","c3"]
PN8 = PNAMES + ["d1","d2","d3","d4"]
PN10 = PN8 + ["e1","e2","e3","e4","e5"]

def invariants(q):
    u = np.asarray(q, float) @ FRAME             # cubic components: u_i = sum_a q_a e_a,i
    p2 = float((u ** 2).sum()); p4 = float((u ** 4).sum()); p6 = float((u ** 6).sum())
    return np.array([0.5 * p2, p2 ** 2, p4, p2 ** 3, p2 * p4, p6])

def V_of(params, q):
    return float(sum(params.get(n, 0.0) * I for n, I in zip(PNAMES, invariants(q))))
def inv10(q):
    u = np.asarray(q, float) @ FRAME; p2 = float((u ** 2).sum()); p4 = float((u ** 4).sum()); p6 = float((u ** 6).sum())
    return np.array([0.5 * p2, p2 ** 2, p4, p2 ** 3, p2 * p4, p6, p2 ** 4, p2 ** 2 * p4, p4 ** 2, p2 * p6, p2 ** 5, p2 ** 3 * p4, p2 * p4 ** 2, p2 ** 2 * p6, p4 * p6])

def grad_inv10(q, h=1e-6):
    G = np.zeros((15, 3))
    for a in range(3):
        qa = np.array(q, float); qa[a] += h; qb = np.array(q, float); qb[a] -= h; G[:, a] = (inv10(qa) - inv10(qb)) / (2 * h)
    return G

def design(points, use, W_E=0.1):
    idx = [PN10.index(n) for n in use]; rows = []; rhs = []
    for p in points:
        I = inv10(p["q"]); G = grad_inv10(p["q"]); rows.append(W_E * I[idx]); rhs.append(W_E * p.get("E_meV", 0.0))
        for a in range(3):
            rows.append(-G[idx, a]); rhs.append(p["f"][a] if "f" in p else 0.0)
    return np.array(rows), np.array(rhs)

def fitN(points, use, W_E=0.1):
    """joint energy + force least squares (same weighting as mgo_analysis.fit / mgo_ext.fit8)"""
    A, b = design(points, use, W_E); c, *_ = np.linalg.lstsq(A, b, rcond=None); res = A @ c - b
    resE = res[0::4] / W_E; resF = np.delete(res, np.arange(0, len(res), 4)); cov = np.linalg.pinv(A.T @ A) * (res @ res) / max(len(b) - len(c), 1); sv = np.linalg.svd(A, compute_uv=False)
    return dict(params=dict(zip(use, map(float, c))), se=dict(zip(use, np.sqrt(np.diag(cov)).tolist())), rms_E=float(np.sqrt(np.mean(resE ** 2))), max_E=float(np.abs(resE).max()),
                rms_F=float(np.sqrt(np.mean(resF ** 2))), max_F=float(np.abs(resF).max()), cond=float(sv[0] / sv[-1]), n=len(points))
def analytic_grad_hess(p, q3):
    """V = 1/2 k p2 + l1 p2^2 + l2 p4 + c1 p2^3 + c2 p2 p4 + c3 p6 + V8 in cubic components u = R^T q; returns grad_q, hess_q."""
    u = np.asarray(q3, float) @ FRAME; u2 = u * u; p2 = u2.sum(); p4 = (u2 * u2).sum(); p6 = (u2 * u2 * u2).sum()
    k, l1, l2, c1, c2, c3 = (p.get(n, 0.0) for n in ("k", "l1", "l2", "c1", "c2", "c3"))
    d1, d2, d3, d4 = (p.get(n, 0.0) for n in ("d1", "d2", "d3", "d4"))          # optional degree-8 invariants d1 p2^4 + d2 p2^2 p4 + d3 p4^2 + d4 p2 p6; zero by default
    A = 0.5 * k + 2 * l1 * p2 + 3 * c1 * p2 ** 2 + c2 * p4 + 4 * d1 * p2 ** 3 + 2 * d2 * p2 * p4 + d4 * p6; Bc = l2 + c2 * p2 + d2 * p2 ** 2 + 2 * d3 * p4; C6 = c3 + d4 * p2
    u3 = u * u2; u5 = u3 * u2
    g_u = 2 * A * u + 4 * Bc * u3 + 6 * C6 * u5
    dA = (2 * l1 + 6 * c1 * p2 + 12 * d1 * p2 ** 2 + 2 * d2 * p4) * 2 * u + (c2 + 2 * d2 * p2) * 4 * u3 + d4 * 6 * u5; dB = (c2 + 2 * d2 * p2) * 2 * u + 2 * d3 * 4 * u3; dC = d4 * 2 * u
    H_u = np.outer(2 * u, dA) + np.outer(4 * u3, dB) + np.outer(6 * u5, dC) + np.diag(2 * A + 12 * Bc * u2 + 30 * C6 * u2 * u2)
    R = FRAME                                   # q = R u  (rows e_a)
    return R @ g_u, R @ H_u @ R.T

class Model:
    """Two transverse coordinates or three coordinates with linear LO correction."""
    def __init__(self, params, nmodes=3, wz_cm=None, gam=None, F=0.0, Omega=None, envelope=None):
        self.p = dict(params); self.n = nmodes; k = self.p["k"]; self.wTO = np.sqrt(k)
        self.dz = 0.0 if (wz_cm is None or nmodes == 2) else (wz_cm / CM1) ** 2 - k      # extra harmonic z stiffness
        self.gam = np.array(gam if gam is not None else [0.0] * nmodes, float); self.F = F; self.Omega = Omega or self.wTO; self.w = envelope or (lambda t: 1.0)

    def q3(self, q):
        return np.array([q[0], q[1], q[2] if self.n == 3 else 0.0])

    def V(self, q):
        q3 = self.q3(q); u = np.asarray(q3, float) @ FRAME; p2 = (u ** 2).sum(); p4 = (u ** 4).sum(); p6 = (u ** 6).sum()
        V8 = self.p.get("d1", 0.0) * p2 ** 4 + self.p.get("d2", 0.0) * p2 ** 2 * p4 + self.p.get("d3", 0.0) * p4 ** 2 + self.p.get("d4", 0.0) * p2 * p6
        return V_of(self.p, q3) + V8 + 0.5 * self.dz * q3[2] ** 2

    def force(self, q):
        q3 = self.q3(q); g, _ = analytic_grad_hess(self.p, q3); f = -g; f[2] -= self.dz * q3[2]
        return f[:self.n]

    def hess(self, q):
        q3 = self.q3(q); _, H = analytic_grad_hess(self.p, q3); H = H.copy(); H[2, 2] += self.dz
        return H[:self.n, :self.n]

    def rhs(self, t, s):
        q, v = s[:self.n], s[self.n:]; a = self.force(q) - self.gam * v; a[0] += self.F * self.w(t) * np.cos(self.Omega * t)
        return np.concatenate([v, a])

    def rhs_var(self, t, s):
        n = self.n; q, v = s[:n], s[n:2 * n]; a = self.force(q) - self.gam * v; a[0] += self.F * self.w(t) * np.cos(self.Omega * t)
        H = self.hess(q); J = np.zeros((2 * n, 2 * n)); J[:n, n:] = np.eye(n); J[n:, :n] = -H; J[n:, n:] = -np.diag(self.gam)
        M = s[2 * n:].reshape(2 * n, 2 * n); return np.concatenate([v, a, (J @ M).ravel()])

    @property
    def T(self):
        return 2 * np.pi / self.Omega

    QMAX = 1.5      # A sqrt(amu): abort integration beyond this (blow-up guard)

    def strobe(self, s0, variational=True, rtol=1e-10, atol=1e-13):
        n = self.n; y0 = np.concatenate([s0, np.eye(2 * n).ravel()]) if variational else np.asarray(s0, float)
        def blow(t, y):
            return self.QMAX - np.linalg.norm(y[:n])
        blow.terminal = True; blow.direction = -1
        sol = solve_ivp(self.rhs_var if variational else self.rhs, (0, self.T), y0, method="DOP853", rtol=rtol, atol=atol, max_step=self.T / 50, dense_output=True, events=blow)
        if sol.status == 1:
            return None, None, sol
        s1 = sol.y[:2 * n, -1]; M = sol.y[2 * n:, -1].reshape(2 * n, 2 * n) if variational else None
        return s1, M, sol

    def shoot(self, s0, maxit=20, tol=1e-11):
        s = np.array(s0, float); n = self.n
        for it in range(maxit):
            s1, M, sol = self.strobe(s)
            if s1 is None:
                return dict(s=s, M=None, residual=float("inf"), converged=False, sol=sol, iters=it, blowup=True)
            r = s1 - s
            if np.abs(r).max() < tol:
                return dict(s=s, M=M, residual=float(np.abs(r).max()), converged=True, sol=sol, iters=it)
            ds = np.linalg.lstsq(M - np.eye(len(s)), -r, rcond=None)[0]
            # damped Newton: limit the position step to 0.3*|q| + 0.02 and the velocity step accordingly
            qn = np.linalg.norm(s[:n]); cap = 0.3 * qn + 0.02; dq = np.linalg.norm(ds[:n])
            if dq > cap:
                ds *= cap / dq
            s = s + ds
        s1, M, sol = self.strobe(s)
        if s1 is None:
            return dict(s=s, M=None, residual=float("inf"), converged=False, sol=sol, iters=maxit, blowup=True)
        return dict(s=s, M=M, residual=float(np.abs(s1 - s).max()), converged=False, sol=sol, iters=maxit)

    def rwa_guess(self, branch="upper"):
        """planar Duffing RWA: [(Delta - 3 lam A^2/(2 w0))^2 + (gamma/2)^2] A^2 = (F/(2 w0))^2, lam = l1 + l2/2;
        returns the state at t=0 for x = A cos(Omega t - phi) on the requested branch (largest/smallest real root)."""
        k = self.p["k"]; w0 = np.sqrt(k); lam = self.p.get("l1", 0.0) + 0.5 * self.p.get("l2", 0.0); Delta = self.Omega - w0; g = self.gam[0]
        a3 = (3 * lam / (2 * w0)) ** 2; a2 = -2 * Delta * 3 * lam / (2 * w0); a1 = Delta ** 2 + (g / 2) ** 2; c0 = -(self.F / (2 * w0)) ** 2
        roots = np.roots([a3, a2, a1, c0]) if abs(a3) > 0 else np.array([-c0 / a1])
        u = sorted(float(r.real) for r in roots if abs(r.imag) < 1e-9 * max(1.0, abs(r.real)) and r.real > 0)
        if not u:
            return self.linear_guess()
        A = np.sqrt(u[-1] if branch == "upper" else u[0]); phi = np.arctan2(g / 2, Delta - 3 * lam * A ** 2 / (2 * w0))   # x = A cos(Omega t - phi)
        sgn = -1.0 if (Delta - 3 * lam * A ** 2 / (2 * w0)) < 0 else 1.0
        X = A * np.exp(-1j * phi) * sgn if False else A * np.exp(-1j * phi)
        s = np.zeros(2 * self.n); s[0] = X.real; s[self.n] = np.real(1j * self.Omega * X)
        # the RWA sign convention: ddot x + g xdot + w0^2 x + 4 lam x^3 = F cos(Omega t) -> x = A cos(Omega t - phi), tan(phi) = (g Omega)/(w0^2 + 3 lam A^2 - Omega^2)
        phi = np.arctan2(g * self.Omega, k + 3 * lam * A ** 2 - self.Omega ** 2); X = A * np.exp(-1j * phi); s[0] = X.real; s[self.n] = np.real(1j * self.Omega * X)
        return s

    def linear_guess(self):
        """harmonic driven response x = A cos(Omega t - phi) at t=0 (velocity state)."""
        k = self.p["k"]; D = k - self.Omega ** 2 + 1j * self.gam[0] * self.Omega; X = self.F / D     # x(t) = Re[X e^{i Omega t}]
        s = np.zeros(2 * self.n); s[0] = X.real; s[self.n] = np.real(1j * self.Omega * X); return s

def orbit_stats(m, orb, npts=512):
    t = np.linspace(0, m.T, npts, endpoint=False); Y = np.array([orb["sol"].sol(ti)[:2 * m.n] for ti in t]).T
    n = m.n; L = np.mean(Y[0] * Y[n + 1] - Y[1] * Y[n]); r = np.hypot(Y[0], Y[1]); amp = {k: float(abs(2 * np.mean(Y[i] * np.exp(-1j * m.Omega * t)))) for k, i in (("x", 0), ("y", 1))}
    out = dict(Lz=float(L), Lz_hbar=float(L * LUNIT_HBAR), rE_max=float(r.max()), rE_min=float(r.min()), A_x=amp["x"], A_y=amp["y"])
    if n == 3:
        out["z_max"] = float(np.abs(Y[2]).max()); out["z_dc"] = float(np.mean(Y[2])); out["z_1W"] = float(abs(2 * np.mean(Y[2] * np.exp(-1j * m.Omega * t)))); out["z_3W"] = float(abs(2 * np.mean(Y[2] * np.exp(-3j * m.Omega * t))))
    return out

def floquet(orb, T):
    mu = np.linalg.eigvals(orb["M"]); return dict(mu=mu, max_abs=float(np.abs(mu).max()), sigma_max=float(np.log(np.abs(mu)).max() / T), stable=bool(np.abs(mu).max() < 1 - 1e-9))

def load_params(path):
    d = json.load(open(path)); return {k: float(v) for k, v in d["fit_full"]["params"].items()}

def read_wLO(gamma_dir):
    """omega_LO (cm-1) from dynmat_q111.out at the PBE lattice; None if missing."""
    f = os.path.join(gamma_dir, "dynmat_q111.out")
    if not os.path.isfile(f):
        return None, None
    fr = [float(l.split()[7]) for l in open(f) if l.strip().startswith("freq (")]
    return max(fr), sorted(fr)[3]

def make_model(p, model, wz_cm, g, Omega):
    if model not in ("2mode", "3mode_LO"):
        raise ValueError(model)
    n = 2 if model == "2mode" else 3
    if n == 3 and not wz_cm:
        raise ValueError("Missing LO frequency")
    return Model(p, n, wz_cm=wz_cm, gam=[g] * n, Omega=Omega)
