"""Continuation from rest and transverse Floquet instability."""
import numpy as np
import time
import model as md
TOL0 = 1e-8

def mu_split(o, n):
    """planar orbit (y = 0): mirror symmetry y -> -y decouples the monodromy into the transverse block (y, v_y) and the
    in-plane block; returns (max|mu| transverse, max|mu| in-plane, largest off-block |M| element as a check)."""
    M = o["M"]; it = [1, n + 1]; ip = [k for k in range(2 * n) if k not in it]
    mt = float(np.abs(np.linalg.eigvals(M[np.ix_(it, it)])).max()); mp = float(np.abs(np.linalg.eigvals(M[np.ix_(ip, ip)])).max())
    off = float(max(np.abs(M[np.ix_(it, ip)]).max(), np.abs(M[np.ix_(ip, it)]).max())); return mt, mp, off
def F0_for(gr, W=None):
    if gr == 0:
        return 0.01 * min(1.0, (W - 1) / 0.002) ** 1.5
    return 0.01 * min(1.0, gr / 0.002) ** 1.5

def tols(gr):
    """(stable if mt < 1 + ts; middle branch if mp > 1 + tm): gamma = 0 multipliers of a stable orbit sit on |mu| = 1"""
    return (-1e-9, 1e-9) if gr > 0 else (TOL0, TOL0)

def task_map(args):
    """Follow planar orbits on a damping-scaled grid and refine the first transverse instability."""
    p, model, wz, gr, Wf, Amax, F0 = args
    wTO = np.sqrt(p["k"]); g = gr * wTO; m = md.make_model(p, model, wz, g, Wf * wTO); t0 = time.time(); n = m.n; ts, tm = tols(gr)
    lam = p.get("l1", 0.0) + 0.5 * p.get("l2", 0.0); Delta = m.Omega - wTO
    F_hi = 2 * wTO * Amax * np.sqrt((Delta - 3 * lam * Amax ** 2 / (2 * wTO)) ** 2 + (g / 2) ** 2)
    F_up = list(F0 * 1.12 ** np.arange(0, int(np.log(F_hi / F0) / np.log(1.12)) + 2))
    rows = []; s_prev = None; last = None; found = None; offmax = 0.0; prevA = None; cjump = None
    for F in F_up:
        if time.time() - t0 > 200:
            rows.append(dict(F=F, timeout=True)); break
        m.F = F; o = m.shoot(s_prev if s_prev is not None else m.rwa_guess("lower"))
        if not o["converged"]:
            o = m.shoot(m.rwa_guess("lower"))
        if not (o["converged"] and o["M"] is not None):
            rows.append(dict(F=F, converged=False)); s_prev = None; continue
        st = md.orbit_stats(m, o)
        if st["A_y"] > 1e-6 * max(st["A_x"], 1e-12):
            rows.append(dict(F=F, left_plane=True)); s_prev = None; continue
        mt, mp, off = mu_split(o, n); offmax = max(offmax, off)
        rows.append(dict(F=F, A_x=st["A_x"], mu_t=mt, mu_p=mp, sigma_t=np.log(mt) / m.T))
        if mp > 1 + tm:
            rows[-1]["middle"] = True; s_prev = None; continue
        s_prev = o["s"]
        if prevA is not None and st["A_x"] > 1.3 * prevA and cjump is None:
            cjump = F                          # fold passed inside this coarse step: lower -> upper branch
        prevA = st["A_x"]
        if mt < 1 + ts:
            last = (F, o["s"], st["A_x"])
        else:
            found = (F, o["s"], st["A_x"], np.log(mt) / m.T); break
        if st["A_x"] > Amax:
            break
    low = dict(coarse_F=found[0] if found else None, coarse_A_x=found[2] if found else None, coarse_sigma_t=found[3] if found else None, F_c=None)

    def solve_at(F, starts):
        nonlocal offmax
        m.F = F
        for s0 in starts:
            if s0 is None:
                continue
            o = m.shoot(m.rwa_guess(s0) if isinstance(s0, str) else s0)
            if not (o["converged"] and o["M"] is not None):
                continue
            st = md.orbit_stats(m, o)
            if st["A_y"] > 1e-6 * max(st["A_x"], 1e-12):
                continue
            mt, mp, off = mu_split(o, n); offmax = max(offmax, off)
            if mp > 1 + tm:
                continue
            return o["s"], st["A_x"], mt
        return None, None, None

    if found and last:
        F, sc, Ac = last; Fb, sb, Ab, _ = found; up = False; jumpF = None; br = None; nfine = 0
        while br is None:
            F1 = F * 1.004
            if F1 >= Fb:
                br = (F, Fb, sc, sb, Ac, Ab); break
            s1, A1, mt = solve_at(F1, [sc] if up else [sc, "lower"]); nfine += 1
            if s1 is None or (not up and A1 > 1.3 * Ac):
                s1, A1, mt = solve_at(F1, [sb, "upper"]); up = True; jumpF = jumpF or F1
                if s1 is None:
                    low["fine_note"] = f"no orbit at F={F1:.6g}"; br = (F, Fb, sc, sb, Ac, Ab); break
            if mt >= 1 + ts:
                br = (F, F1, sc, s1, Ac, A1); break
            F, sc, Ac = F1, s1, A1
        Fa, Fh, sa, sh, Aa, Ah = br; nb = 0
        while (Fh - Fa) / Fa > 1e-3 and nb < 6:
            Fm = 0.5 * (Fa + Fh); nb += 1
            s1, A1, mt = solve_at(Fm, [sa])
            if s1 is None:
                s1, A1, mt = solve_at(Fm, [sh, "upper"])
            if s1 is None:
                low["bisect_note"] = f"no orbit at F={Fm:.6g}"; break
            if mt < 1 + ts:
                Fa, sa, Aa = Fm, s1, A1
            else:
                Fh, sh, Ah = Fm, s1, A1
        cj = cjump if (cjump is not None and cjump <= last[0]) else None     # jump before the fine stage started (missed by v1.0)
        kind = "fold-jump" if Ah > 1.15 * Aa else ("upper-after-fold" if (jumpF or cj) else "continuous-lower")
        low.update(F_c=0.5 * (Fa + Fh), bracket=[Fa, Fh], A_x_stable=Aa, A_x_unstable=Ah, kind=kind, fold_jump_F=jumpF or cj, coarse_jump_F=cj, n_fine=nfine, n_bisect=nb)
    elif found:
        low["note"] = "transversely unstable at the first converged point"
    else:
        low["note"] = f"no transverse instability on the from-rest path up to A_x {Amax}"
    if any(r.get("timeout") for r in rows):
        raise TimeoutError("Continuation exceeded the time limit")
    return low
