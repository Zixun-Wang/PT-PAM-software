"""Reproduce the MgO model curves and test the corresponding periodic orbits."""
import argparse
import json
from pathlib import Path
import numpy as np
import model as md
from threshold import task_map, F0_for

PARAM = Path(__file__).resolve().parent / "parameters"


def trajectory(m, duration_ps):
    """Damped position Verlet with zero initial velocities and a transverse seed."""
    dt = 20 * 2 * 2.4188843265857e-2  # fs
    h = dt / (1000 * md.T0_PS)
    t = np.arange(int(np.ceil(duration_ps * 1000 / dt))) * h
    Q = np.zeros((len(t), 3))
    V = np.zeros_like(Q)
    drive = m.F * np.sin(0.5 * np.pi * np.minimum(t / 30, 1))**2 * np.cos(m.Omega * t)
    q = np.array([0., 1e-3, 0.])
    old = q + 0.5 * m.force(q) * h**2
    half = 0.5 * m.gam[0] * h
    for i, force in enumerate(drive):
        a = m.force(q)
        a[0] += force
        new = (2*q - (1-half)*old + a*h*h) / (1+half)
        Q[i], V[i] = q, (new-old)/(2*h)
        old, q = q, new
    return t, Q, V


def run(case, p, lo, out, scan):
    gr, W = case["gamma_ratio"], case["frequency_ratio"]
    w = np.sqrt(p["k"])
    m = md.make_model(p, "3mode_LO", lo, gr*w, W*w)
    m.F = case["F"]
    t, Q, V = trajectory(m, case["duration_ps"])
    n = int(t[-1] / m.T)
    edges = np.searchsorted(t, np.arange(n+1) * m.T)
    L = (Q[:,0]*V[:,1] - Q[:,1]*V[:,0]) * md.LUNIT_HBAR
    avg = np.array([L[i:j].mean() for i,j in zip(edges[:-1], edges[1:])])
    path = out / f"gamma_{gr}"
    path.mkdir(parents=True, exist_ok=True)
    np.savetxt(path/"periods.csv", np.c_[(np.arange(n)+0.5)*m.T*md.T0_PS, avg],
               delimiter=",", header="midpoint_ps,L_parallel_hbar", comments="")
    sel = slice(edges[-2],edges[-1])
    np.savetxt(path/"orbit.csv", np.c_[t[sel]*md.T0_PS,Q[sel]], delimiter=",",
               header="time_ps,Q1,Q2,Q3", comments="")
    # Match the drive phase for Newton shooting of the continuous-time system.
    start = np.r_[[np.interp(n*m.T,t,x) for x in Q.T],
                  [np.interp(n*m.T,t,x) for x in V.T]]
    orbit = m.shoot(start)
    if not orbit["converged"]:
        raise RuntimeError("Newton shooting failed")
    fl = md.floquet(orbit,m.T)
    report = dict(gamma_ratio=gr, mean_last_ten_hbar=float(avg[-10:].mean()),
                  complete_periods=n, continuous_orbit_hbar=md.orbit_stats(m,orbit)["Lz_hbar"],
                  max_abs_multiplier=fl["max_abs"], stable=fl["stable"],
                  shooting_residual=orbit["residual"])
    if scan:
        for name in ("2mode","3mode_LO"):
            low = task_map((p,name,lo,gr,W,0.75,F0_for(gr,W)))
            fc = low["F_c"]
            if not fc:
                raise RuntimeError(str(low))
            report[name] = dict(F_c=float(fc), kind=low["kind"],
                p_squared=float(fc**2*(p["l1"]+p["l2"]/2)/(gr*W*p["k"])**3))
    text = json.dumps(report,indent=2,allow_nan=False)
    print(text,flush=True)
    (path/"summary.json").write_text(text+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--thresholds",action="store_true",help="Also run the slower threshold continuation")
    args = parser.parse_args()
    points = json.loads((PARAM/"points.json").read_text())
    p = md.load_params(PARAM/"params_R_ext10_deg8_refit.json")
    lo,_ = md.read_wLO(PARAM)
    for case in points:
        run(case,p,lo,args.out,args.thresholds)
