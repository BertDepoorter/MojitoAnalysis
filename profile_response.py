'''
Profile fastlisaresponse on the eight Mojito EMRI sources.

t_response = t_full - t_waveform

with t_full = ResponseWrapper call (FEW waveform + projections + TDI) and
t_waveform = the bare FEW call with the exact args/kwargs the wrapper passes.

Uses IPython's %timeit, so run with ipython, not python:
    ipython profile_response.py -- --sources 0 1 2 3 4 5 6 7 --repeat 5
'''
import os
os.environ["GPUBACKENDTOOLS_FORCE_BACKEND"] = "cuda12x"

import argparse
import glob
import warnings

import numpy as np
import cupy as cp
from IPython import get_ipython

from fastlisaresponse import ResponseWrapper
from fastlisaresponse.tdiconfig import TDIConfig
from fastlisaresponse.utils.parallelbase import ParallelModuleBase
from few.waveform import GenerateEMRIWaveform
from lisatools.detector import Orbits
from lisaconstants import ASTRONOMICAL_YEAR
from lisaorbits import OEMOrbits
from dotenv import load_dotenv
from mojito import MojitoL1File
from mojito.download import get_source_params

warnings.filterwarnings("ignore")
load_dotenv()

ipy = get_ipython()
if ipy is None:
    raise RuntimeError("Run this script with `ipython`, %timeit needs an IPython shell.")

parser = argparse.ArgumentParser()
parser.add_argument("--sources", type=int, nargs="+", default=list(range(8)))
parser.add_argument("--cluster", type=str, default="vsc")
parser.add_argument("--dt", type=float, default=2.5, help="cadence of the response (s)")
parser.add_argument("--mode_threshold", type=float, default=0.0)
parser.add_argument("--repeat", type=int, default=5, help="%%timeit -r")
parser.add_argument("--number", type=int, default=1, help="%%timeit -n")
args = parser.parse_args()

if args.cluster == "vsc":
    scratch = "/scratch/leuven/367/vsc36785/MojitoLight/SIM_data/brickmarket/mojito_light_v1_0_0/data/EMRI/L1_0p4Hz"
    orbit_file = "/data/leuven/367/vsc36785/LISA/Mojito_analysis/esa-trailing-orbits-mojito_validation_test_2.h5"
elif args.cluster == "puhti":
    scratch = "/scratch/project_2004833/common_data/mojito/brickmarket/mojito_v1_0_0/data/EMRI/L1_0p4Hz"
    orbit_file = os.path.join(os.getcwd(), "esa-trailing-orbits-mojito_validation_test_2.h5")

force_backend = "cuda12x"
n_samples, offset, Tobs = 1000, 550, 2
t_dltt_orbits = 10.0
t0_orbits = float(OEMOrbits.from_included("esa-trailing").t_start) + t_dltt_orbits

inspiral_kwargs = {"DENSE_STEPPING": 0, "max_init_len": int(1e8)}
sum_kwargs = {"pad_output": True}


class EMRIWave(ParallelModuleBase):
    '''FEW wrapper that records the last call so it can be replayed in isolation.'''

    def __init__(self, mode_threshold, force_backend=None):
        super().__init__(force_backend=force_backend)
        self.mode_threshold = mode_threshold
        self.waveform_gen = GenerateEMRIWaveform(
            "FastKerrEccentricEquatorialFlux",
            return_list=False,
            inspiral_kwargs=inspiral_kwargs,
            sum_kwargs=sum_kwargs,
            amplitude_kwargs={},
            frame="detector",
        )
        self.last_call = None

    @classmethod
    def supported_backends(cls):
        return ["fastlisaresponse_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def __call__(self, *params, T=2, dt=5, **kwargs):
        self.last_call = (params, dict(T=T, dt=dt, **kwargs))
        return self.waveform_gen(*params, T=T, dt=dt,
                                 mode_selection_threshold=self.mode_threshold)


def icrs_to_ecliptic(ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra=ra * u.rad, dec=dec * u.rad, frame="icrs").barycentrictrueecliptic
    return c.lon.rad, c.lat.rad


def mojito_params(source_index):
    p = get_source_params("emri", source_id=source_index,
                          username=os.getenv("LISA_CONSORTIUM_KEY"),
                          token=os.getenv("LISA_CONSORTIUM_NAME"))
    lam, beta = icrs_to_ecliptic(p["RightAscension"], p["Declination"])
    return [
        p["PrimaryMassSSBFrame"], p["SecondaryMassSSBFrame"], p["PrimarySpinParameter"],
        p["SemiLatusRectum"], p["Eccentricity"], np.cos(p["InclinationAngle"]),
        p["LuminosityDistance"] * 1e-3, np.pi / 2 - beta, lam,
        p["PolarAnglePrimarySpin"], p["AzimuthalAnglePrimarySpin"],
        p["AzimuthalPhase"], p["PolarPhase"], p["RadialPhase"],
    ]


def t_init_for(source_index):
    files = sorted(glob.glob(os.path.join(scratch, f"EMRI_731d_2.5s_L1_source{source_index}_*.h5")))
    if not files:
        raise FileNotFoundError(f"No L1 file for source {source_index}")
    with MojitoL1File(files[-1]) as f:
        ts = f.tdis.time_sampling
        return ts.t0 - 1000 * ts.dt - offset


esa = Orbits(filename=orbit_file, use_gpu=True, force_backend=force_backend,
             linear_interp_setup=False, t0=t0_orbits)
tdi_kwargs = dict(orbits=esa, order=40, tdi=TDIConfig("2nd generation"), tdi_chan="XYZ")

dt = args.dt
T = Tobs + (2 * offset + 2 * n_samples * dt) / ASTRONOMICAL_YEAR
emri_waveform = EMRIWave(args.mode_threshold)
sync = cp.cuda.Device().synchronize

###################################
# START TIMING SECTION
###################################

timeit_flags = f"-o -q -r {args.repeat} -n {args.number}"
results = {}

for src in args.sources:
    print(f"\n=== source {src} ===")
    params = mojito_params(src)
    response = ResponseWrapper(
        emri_waveform, T, dt, 8, 7,
        t0=t_init_for(src), t_buffer=10000.0, flip_hx=True,
        force_backend=force_backend, remove_sky_coords=False,
        is_ecliptic_latitude=False, remove_garbage=False, **tdi_kwargs,
    )

    # warm-up (CUDA context, kernel loading, memory pools) + capture the waveform call
    response(*params); sync()
    wf_args, wf_kwargs = emri_waveform.last_call

    def run_full():
        response(*params); sync()

    def run_waveform():
        emri_waveform(*wf_args, **wf_kwargs); sync()

    run_waveform()  # warm-up for isolated call

    t_full = ipy.run_line_magic("timeit", f"{timeit_flags} run_full()")
    t_wf = ipy.run_line_magic("timeit", f"{timeit_flags} run_waveform()")

    full, wf = np.array(t_full.all_runs) / t_full.loops, np.array(t_wf.all_runs) / t_wf.loops
    resp_mean = full.mean() - wf.mean()
    resp_std = np.hypot(full.std(), wf.std())
    results[src] = (wf.mean(), wf.std(), resp_mean, resp_std, full.mean(), full.std())
    print(f"full     : {t_full}")
    print(f"waveform : {t_wf}")
    print(f"response : {resp_mean:.3f} s ± {resp_std:.3f} s  (full - waveform)")

    del response
    cp.get_default_memory_pool().free_all_blocks()

print(f"\n{'src':>3} | {'waveform [s]':>16} | {'response [s]':>16} | {'full [s]':>16} | resp/full")
for src, (wm, ws, rm, rs, fm, fs) in results.items():
    print(f"{src:>3} | {wm:8.3f} ± {ws:5.3f} | {rm:8.3f} ± {rs:5.3f} | {fm:8.3f} ± {fs:5.3f} | {rm / fm:6.1%}")
