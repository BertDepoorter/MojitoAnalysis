"""Time offset between FEW v2 and FEW v3 detector-frame polarisations for one Mojito EMRI.

Run twice, once in an environment with FEW v2 and once with FEW v3 (CPU is fine), then compare:

    python scripts/compare_few_v2_v3.py generate --out /tmp/h_v2.npy --source 0 --days 7   # FEW v2 env
    python scripts/compare_few_v2_v3.py generate --out /tmp/h_v3.npy --source 0 --days 7   # FEW v3 env
    python scripts/compare_few_v2_v3.py compare /tmp/h_v2.npy /tmp/h_v3.npy

The parameters and angle conventions are those of PE_validation.py (catalogue -> ecliptic angles; v3 uses
delta = pi/2 - qS, alpha = phiS, thetazS = qK, phizS = phiK). The comparison fits
arg(H_v2 conj(H_v3)) = phi0 + 2 pi f tau: tau != 0 with phi0 ~ 0 (or pi) means the two versions are
shifted in time by tau (v3 lags v2 for tau > 0).
"""
import argparse
import os

import numpy as np

YEAR = 31558149.763545603  # sidereal year in s, as FEW's YRSID_SI


def catalogue_params(path, source):
    import h5py
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    with h5py.File(path, "r") as f:
        b = f["Binaries"]
        p = {k: b[k][source] for k in b}
    ecl = SkyCoord(ra=p["RightAscension"] * u.rad, dec=p["Declination"] * u.rad,
                   frame="icrs").barycentrictrueecliptic
    return dict(
        m1=p["PrimaryMassSSBFrame"], m2=p["SecondaryMassSSBFrame"], a=p["PrimarySpinParameter"],
        p0=p["SemiLatusRectum"], e0=p["Eccentricity"], x0=np.cos(p["InclinationAngle"]),
        dist=p["LuminosityDistance"] * 1e-3, qS=np.pi / 2 - ecl.lat.rad, phiS=ecl.lon.rad,
        qK=p["PolarAnglePrimarySpin"], phiK=p["AzimuthalAnglePrimarySpin"],
        Phi_phi0=p["AzimuthalPhase"], Phi_theta0=p["PolarPhase"], Phi_r0=p["RadialPhase"],
    )


def generate(args):
    import few

    import json

    if args.params:  # parameters saved by an earlier run (e.g. an env without astropy)
        with open(args.params) as fh:
            q = json.load(fh)
    else:
        q = {k: float(v) for k, v in catalogue_params(args.catalogue, args.source).items()}
    with open(args.out + ".params.json", "w") as fh:
        json.dump(q, fh)
    T = args.days * 86400.0
    major = int(str(few.__version__).split(".")[0]) if str(few.__version__)[0].isdigit() else 3
    print("few", few.__version__, "-> API v%d" % (2 if major == 2 else 3))
    print({k: float(v) for k, v in q.items()})
    if major == 2:
        from few.waveform import GenerateEMRIWaveform

        gen = GenerateEMRIWaveform("FastKerrEccentricEquatorialFlux", return_list=False, frame="detector",
                                   sum_kwargs=dict(pad_output=True), force_backend="cpu")
        h = gen(q["m1"], q["m2"], q["a"], q["p0"], q["e0"], q["x0"], q["dist"], q["qS"], q["phiS"],
                q["qK"], q["phiK"], q["Phi_phi0"], q["Phi_theta0"], q["Phi_r0"],
                T=T / YEAR, dt=args.dt, mode_selection_threshold=args.threshold)
    else:
        from few.waveform import GSFEccentricWaveform

        model = GSFEccentricWaveform(force_backend="cpu")
        g = model(
            dict(m1=q["m1"], m2=q["m2"], chi1=q["a"], p=q["p0"], e=q["e0"], x=q["x0"], distance=q["dist"],
                 delta=np.pi / 2 - q["qS"], alpha=q["phiS"], thetazS=q["qK"], phizS=q["phiK"],
                 Phi_phi=q["Phi_phi0"], Phi_theta=q["Phi_theta0"], Phi_r=q["Phi_r0"]),
            trajectory_kwargs=dict(duration=T),
            amplitude_kwargs=dict(mode_selector_kwargs=dict(mode_selection_threshold=args.threshold)),
        )
        h = g.get_polarisations(dt=args.dt)
    h = np.asarray(h.get() if hasattr(h, "get") else h)
    if args.window is not None:  # keep only [start, end] days (e.g. the weeks before the plunge)
        i0, i1 = (int(d * 86400.0 / args.dt) for d in args.window)
        h = h[i0:i1]
    np.save(args.out, np.stack([h, np.full_like(h, args.dt)]))
    print(f"saved {h.size} samples to {args.out}")


def compare(args):
    a, b = np.load(args.h_v2), np.load(args.h_v3)
    dt = float(a[1, 0].real)
    n = min(a.shape[1], b.shape[1])
    h2, h3 = a[0, :n], b[0, :n]
    print(f"{n} samples, dt = {dt} s;  |h_v3| / |h_v2| = {np.linalg.norm(h3) / np.linalg.norm(h2):.5f}")
    for name, h in (("v2", h2), ("v3", h3)):
        nz = np.nonzero(np.abs(h))[0]
        if nz.size and nz[-1] < n - 1:  # waveform ends inside the window: plunge
            print(f"{name}: last non-zero sample at {nz[-1] * dt:.1f} s into the window (plunge)")
    print(f"overlap as is: {np.vdot(h2, h3).real / (np.linalg.norm(h2) * np.linalg.norm(h3)):+.6f}")
    w = np.hanning(n)
    H2, H3 = np.fft.fft(h2 * w), np.fft.fft(h3 * w)
    f = np.fft.fftfreq(n, d=dt)
    C = H2 * np.conj(H3)
    keep = np.abs(C) > 1e-3 * np.abs(C).max()
    ww, ff, ph = np.abs(C[keep]), f[keep], np.angle(C[keep])
    # ph = phi0 + 2 pi f tau, with phi0 allowed near pi (sign convention): fit on exp(i ph) in two steps
    taus = np.arange(-30, 30, 0.01)
    score = [abs(np.sum(ww * np.exp(1j * (ph - 2 * np.pi * ff * t)))) for t in taus]
    tau = taus[int(np.argmax(score))]
    phi0 = np.angle(np.sum(ww * np.exp(1j * (ph - 2 * np.pi * ff * tau))))
    best = max(score) / np.sum(ww)
    print(f"best fit: tau = {tau:+.2f} s (v3 lags v2 if > 0), phi0 = {phi0:+.4f} rad, coherence {best:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--source", type=int, default=0)
    g.add_argument("--days", type=float, default=7.0)
    g.add_argument("--dt", type=float, default=2.5)
    g.add_argument("--threshold", type=float, default=1e-5)
    g.add_argument("--params", default=None, help="JSON parameters written by a previous generate run")
    g.add_argument("--window", type=float, nargs=2, default=None, metavar=("START", "END"),
                   help="Save only this time window [days] of a --days long waveform")
    g.add_argument("--catalogue", default=os.path.join(os.path.dirname(__file__), "..",
                                                       "mojito_catalog_standardized_processed.hdf5"))
    c = sub.add_parser("compare")
    c.add_argument("h_v2")
    c.add_argument("h_v3")
    args = ap.parse_args()
    generate(args) if args.cmd == "generate" else compare(args)
