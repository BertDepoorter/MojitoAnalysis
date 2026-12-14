'''
Code to validate the Mojito dataset with PE using fast template
This is also a test for the FEW review.
'''

# The GPU backend has to be selected before importing anything built on
# gpubackendtools (few, lisatools, fastlisaresponse).
from email import generator
import os
os.environ["GPUBACKENDTOOLS_FORCE_BACKEND"] = "cuda12x"

import argparse
import glob
import logging
import time
import warnings

_t_start = time.time()  # wall-clock budget is measured from process start (includes setup)

import h5py
import numpy as np
import cupy as cp

# eryn still calls np.in1d, which NumPy 2.4 removed. np.in1d(a, b) is np.isin(a, b) on the
# flattened input, this thin wrapper is used to provide the missing function without changing source code
if not hasattr(np, "in1d"):
    def _in1d(ar1, ar2, assume_unique=False, invert=False, **kwargs):
        return np.isin(np.ravel(ar1), ar2, assume_unique=assume_unique, invert=invert, **kwargs)
    np.in1d = _in1d

from scipy.signal.windows import tukey
from scipy.interpolate import CubicSpline

# fastlisaresponse was absorbed into lisatools (l2d-dev) as lisatools.response
try:
    from lisatools.response import ResponseWrapper, TDIConfig
    from lisatools.response import FastLISAResponseParallelModule as ParallelModuleBase
    _BACKEND_PREFIX = "lisatools_"
# for backward compatibility with the old fastlisaresponse package
except ImportError:
    from fastlisaresponse import ResponseWrapper
    from fastlisaresponse.tdiconfig import TDIConfig
    from fastlisaresponse.utils.parallelbase import ParallelModuleBase
    _BACKEND_PREFIX = "fastlisaresponse_"
from few.waveform import GSFEccentricWaveform

from lisatools.detector import Orbits
from lisaconstants import ASTRONOMICAL_YEAR
from lisaorbits import OEMOrbits

try:
    from dotenv import load_dotenv
except ImportError:  # credentials can also come straight from the environment
    def load_dotenv(*_args, **_kwargs):
        return False

# Import features from eryn
from eryn.ensemble import EnsembleSampler
from eryn.moves import StretchMove
from eryn.prior import ProbDistContainer, uniform_dist
from eryn.backends import HDFBackend as _ErynHDFBackend


class HDFBackend(_ErynHDFBackend):
    """eryn's HDFBackend with key_order read back as lists.

    eryn stores the key order of each branch as an HDF5 attribute, which h5py returns as an
    ndarray. On a restart EnsembleSampler compares it with the list-valued key order of the
    priors (`self.key_order != self.backend.key_order`); comparing a list with an ndarray inside
    a dict raises "truth value of an array ... is ambiguous". Returning lists makes the check work.
    """

    @property
    def key_order(self):
        return {key: [int(i) for i in np.atleast_1d(value)] for key, value in super().key_order.items()}
# need to install the Mojito package for reading in parameters and data
from mojito import MojitoL1File
from mojito.download import get_source_params

YRSID_SI = ASTRONOMICAL_YEAR

warnings.filterwarnings("ignore")

# Set logging level to INFO (more verbose and informative)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Load variables from the .env file (repo root, independent of the working directory)
load_dotenv(os.path.join(REPO_ROOT, ".env"))
my_password = os.getenv("LISA_CONSORTIUM_KEY")
my_username = os.getenv("LISA_CONSORTIUM_NAME")

# read in source index from parser
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=int, help = "WHich source to sample", default=0)
parser.add_argument("--cluster", type=str, help = "Which cluster are you using", default='vsc')
parser.add_argument("--sampling_cadence", type=float, help = "which sampling cadence to use for sampling", default=2.5)
parser.add_argument("--chain", type=int, default=0,
                    help="Index of this independent chain (one per GPU); sets output file name and seed")
parser.add_argument("--nwalkers", type=int, default=40, help="Number of walkers of this chain")
parser.add_argument("--iterations", type=int, default=20000, help="Maximum number of sampler steps")
parser.add_argument("--max_runtime_hours", type=float, default=None,
                    help="Stop sampling cleanly once this wall-clock time (since process start) is exceeded")
parser.add_argument("--output_dir", type=str, default=None,
                    help="Directory for the sampler HDF5 file (default: <repo>/output/source_<i>)")
parser.add_argument("--orbit_file", type=str,
                    default=os.path.join(REPO_ROOT, "esa-trailing-orbits-mojito_validation_test_2.h5"))
parser.add_argument("--data_dir", type=str, default=None, help="Override the EMRI L1 data directory")
parser.add_argument("--noise_file", type=str, default=None, help="Override the noise L1 file")
parser.add_argument("--catalog_file", type=str, default=None,
                    help="Local EMRI catalogue (default: <mojito release>/catalogues/emri_cat_mojito_lite_processed_MT.hdf5); "
                         "downloaded only if it does not exist")
parser.add_argument("--catalog_cache", type=str, default=None,
                    help="Cache directory of the Mojito catalogue (pre-fetch it on the login node)")
parser.add_argument("--seed", type=int, default=None, help="RNG seed (default: derived from source and chain)")
parser.add_argument("--reset", action="store_true", help="Delete an existing sampler file and start over")
parser.add_argument("--template_time_shift", type=float, default=0.0,
                    help="Delay [s] applied to every template (frequency domain, H -> H exp(-2 pi i f tau)), "
                         "same convention as the --diagnose time-shift scan. Empirical: -6.5 s for FEW 3.0.0rc0 "
                         "+ lisatools l2d-dev against the Mojito Light data (cause not yet understood).")
parser.add_argument("--max_mismatch", type=float, default=2,
                    help="Abort before sampling if the injection template mismatches the data by more than this")
parser.add_argument("--plots", action="store_true",
                    help="Save time- and frequency-domain plots of injection, template at the truth, residual and "
                         "noise level (before the mismatch check, so they are also made when it stops the run)")
parser.add_argument("--plot_dir", type=str, default=None,
                    help="Directory for --plots (default: <output_dir>/plots)")
parser.add_argument("--diagnose", action="store_true",
                    help="Print the data/template agreement per time segment, then stop (no sampling)")
args = parser.parse_args()
source_index = args.source

seed = args.seed if args.seed is not None else 1000 * source_index + args.chain
np.random.seed(seed)

import few
import lisatools
import gpubackendtools
logger.info(f''' Package versions:
few:              {few.__version__}
lisatools:        {lisatools.__version__}
gpubackendtools:  {gpubackendtools.__version__}
''')
logger.info(f"source={source_index} chain={args.chain} nwalkers={args.nwalkers} seed={seed} "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

# fetch correct dataset
# change this to dataset location
if args.cluster == 'vsc':
    mojito_data = '/scratch/leuven/367/vsc36785/MojitoLight/SIM_data/brickmarket/mojito_light_v1_0_0/data'
    scratch = f'{mojito_data}/EMRI/L1_0p4Hz'
elif args.cluster == 'puhti':
    mojito_data = '/scratch/project_2004833/common_data/mojito/brickmarket/mojito_v1_0_0/data'
    scratch = f'{mojito_data}/EMRI/L1_0p4Hz'
elif args.cluster == 'roihu':
    mojito_data = '/scratch/project_2004833/common_data/mojito/brickmarket/mojito_light_v1_0_0/data'
    scratch = f'{mojito_data}/EMRI/L1_0p4Hz'
else:
    raise ValueError(f"Unknown cluster {args.cluster!r}")
if args.data_dir is not None:
    scratch = args.data_dir

# Use * as a wildcard for the parts that change
pattern = os.path.join(scratch, f'EMRI_731d_2.5s_L1_source{source_index}_*.h5')
files = glob.glob(pattern)
output = f'{os.getcwd()}/output'
if files:
    # If multiple versions, sort on stimestamps
    L1_file_path = sorted(files)[-1]
    print(f"Selected: {L1_file_path}")
else:
    raise FileNotFoundError(f"No file found for source {source_index}: {pattern}")

# The Mojito data are opened read-only (also enforced by the read-only bind mount on Roihu).
with MojitoL1File(L1_file_path, mode="r") as f:
    tdi_time_sampling = f.tdis.time_sampling
    tdi_dt = tdi_time_sampling.dt
    
    # TDI observables
    CENTRAL_FREQ = f.laser_frequency
    
    x2 = f.tdis.x2[:] / CENTRAL_FREQ  # TDI X2 observable in Hz
    y2 = f.tdis.y2[:] / CENTRAL_FREQ # TDI Y2 observable in Hz
    z2 = f.tdis.z2[:] / CENTRAL_FREQ # TDI Z2 observable in Hz
   
# timings
dt = delta_t = tdi_dt
len_waveform = int(x2.shape[0] + 2* (550/dt + 1000))
Time = len_waveform / ASTRONOMICAL_YEAR *dt
oemorbits =  "esa-trailing"
t_dltt_orbits = 10.

t0_l1 = tdi_time_sampling.t0
t0_l0 = t0_l1 - 1000*dt
t_init = t0_l0 - 550

inspiral_kwargs = {}
amplitude_kwargs = dict(mode_selector_kwargs=dict(mode_selection_threshold=0.0))
sum_kwargs = {}

class EMRIWave_base(ParallelModuleBase):
    def __init__(self, force_backend=None, 
                use_gpu=True, 
                 inspiral_kwargs=inspiral_kwargs,
                 sum_kwargs=sum_kwargs,
                 amplitude_kwargs=amplitude_kwargs,
                 mode_selection_threshold=1e-5,
                 t_init=33568152.5,
                 t0_orbits=33568152.5,
                 dt=5, 
                 n_samples=1000,
                 offset=550, # seconds
                 time=2.0
                ):
                 
        super().__init__(force_backend=force_backend)
        
        self.use_gpu = use_gpu
        self.mode_threshold = mode_selection_threshold
        
        # Initialize waveform generator

        self.waveform_gen = GSFEccentricWaveform()
        
            # GenerateEMRIWaveform(
            #     "FastKerrEccentricEquatorialFlux",
            #     return_list=False,    # returns hp - i*hx as a complex cupy array
            #     inspiral_kwargs=inspiral_kwargs,
            #     sum_kwargs=sum_kwargs,
            #     amplitude_kwargs=amplitude_kwargs,
            #     frame="detector"
            # )
        self.t_init = t_init
        self.t0_orbits = t0_orbits
    
    @classmethod
    def supported_backends(cls):
        return [_BACKEND_PREFIX + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def __call__(self, *params, T=2, dt=5):
        '''
        Call FEW waveform model and return the strain as h_+ - ih_x
        '''
        # # define correct time grid for waveform generation.
        # waveform_kwargs['T'] = T
        # waveform_kwargs['dt'] = dt
        # waveform_kwargs['mode_selection_threshold'] = self.mode_threshold
        # strain = self.waveform_gen(*params, **waveform_kwargs)


        chi1, x = params[2], params[5]
        qK, phiK, Phi_phi0 = params[9], params[10], params[11]
        # The Mojito data were made with FEW v2 GenerateEMRIWaveform, which maps a retrograde orbit onto a prograde one before generating:
        # a -> -a, 
        # x -> -x, 
        # qK -> pi - qK,
        # phiK -> phiK + pi, 
        # Phi_phi0 -> 
        # Phi_phi0 + pi. 

        # FEW v3 instead keeps x < 0 and applies the spin-flip symmetry internally with the spin axis 
        # and phase left as given, which is a different parametrisation of the source. 
        # Apply the v2 mapping here so that v3 receives exactly the prograde configuration v2 generated.
        if x < 0:
            chi1, x = -chi1, -x
            qK, phiK, Phi_phi0 = np.pi - qK, phiK + np.pi, Phi_phi0 + np.pi

        generator = self.waveform_gen(
                dict(
                    m1=params[0],
                    m2=params[1],
                    chi1=chi1,
                    p=params[3],
                    e=params[4],
                    x=x,
                    distance=params[6],
                    # params[7] is the ecliptic polar angle qS (the response wrapper is set up with
                    # is_ecliptic_latitude=False) FEW v3 wants the latitude delta = pi/2 - qS
                    delta=np.pi / 2 - params[7],
                    alpha=params[8],
                    thetazS=qK,
                    phizS=phiK,
                    Phi_phi=Phi_phi0,
                    Phi_theta=params[12],
                    Phi_r=params[13],),
                trajectory_kwargs=dict(duration=T*ASTRONOMICAL_YEAR),  # seconds, replaces T (years)
                # FEW v3: the mode selection threshold is an option of the mode selector
                amplitude_kwargs=dict(mode_selector_kwargs=dict(mode_selection_threshold=self.mode_threshold))
            )
        
        strain = generator.get_polarisations(dt=dt, )

        # No sign flip: FEW v3 releases that include the amplitude sign inversion (FEW PR #157,
        return strain
    
# get t0_orbits as done in Mojito simulation
orbits = OEMOrbits.from_included(oemorbits)
t0_orbits = float(orbits.t_start) + t_dltt_orbits

n_samples = 1000 # necessary to do the TDI delays
Tobs = 2 # years
offset = 550  # seconds

T = Tobs + (2* offset + 2*n_samples*dt)/ASTRONOMICAL_YEAR

use_gpu=True
t_smooth=0
waveform_model='Kerr'
mode_selection_threshold = 0.0

f_s = 1/dt   
home_folder = os.getcwd()

def check_memory():
    free, total = cp.cuda.Device(0).mem_info
    print(f'Free memory  : {free/1e9:.2f} Gb\nUsed memory  : {(total-free)/1e9:.2f} Gb\nTotal memory : {total/1e9:.2f} Gb\n')
check_memory()


emri_waveform = EMRIWave_base(use_gpu=use_gpu, 
                         mode_selection_threshold=mode_selection_threshold,
                         t0_orbits=t0_orbits,
                         t_init=t_init,
                         dt=dt, 
                         n_samples=n_samples,
                         offset=offset, # seconds
                        )
check_memory()

# Source parameters: read the catalogue next to the data (same release); download it only if it is not there
catalog_file = args.catalog_file or os.path.join(
    os.path.dirname(mojito_data), "catalogues", "emri_cat_mojito_lite_processed_MT.hdf5")
if os.path.isfile(catalog_file):
    logger.info(f"Reading source parameters from {catalog_file}")
    params = {}
    # same layout as mojito.download.get_source_params: one dataset per parameter, indexed by source
    with h5py.File(catalog_file, "r") as f:
        for key, dataset in f["Binaries"].items():
            if source_index >= dataset.size:
                raise ValueError(f"Source {source_index} not in {catalog_file} ({dataset.size} sources)")
            params[key] = dataset[source_index]
else:
    logger.info(f"{catalog_file} not found: downloading the catalogue")
    params = get_source_params("emri", source_id=source_index, cache_dir=args.catalog_cache,
                               username=my_username, token=my_password)
for key in params.keys():
    logger.info(f'{key} = %s', params[key])
    
def icrs_to_ecliptic(ra, dec):
    """Convert ICRS coordinates (ra, dec) to ecliptic coordinates (lambda, beta)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    icrs_coord = SkyCoord(ra=ra * u.rad, dec=dec * u.rad, frame='icrs')
    ecliptic_coord = icrs_coord.barycentrictrueecliptic

    lambda_ecl = ecliptic_coord.lon.rad
    beta_ecl = ecliptic_coord.lat.rad

    return lambda_ecl, beta_ecl

ra = params['RightAscension']
dec = params['Declination']

lam_ecl, beta_ecl = icrs_to_ecliptic(ra, dec)
qS_ecl = np.pi / 2 - beta_ecl
phiS_ecl = lam_ecl

logger.info('Creating FEW-compatible parameter array')
# create array with True parameters
params_mojito = [
    params['PrimaryMassSSBFrame'],
    params['SecondaryMassSSBFrame'],
    params['PrimarySpinParameter'], #* np.sign(np.cos(params['InclinationAngle'])),
    params['SemiLatusRectum'],
    params['Eccentricity'],
    np.cos(params['InclinationAngle']),
    params['LuminosityDistance']*1e-3,
    qS_ecl,  # np.pi/2 - beta
    phiS_ecl,  # lambda
    params['PolarAnglePrimarySpin'],
    params['AzimuthalAnglePrimarySpin'],
    params['AzimuthalPhase'],
    params['PolarPhase'],
    params['RadialPhase'],
]

# response
logger.info('Setting up orbits object')
home_folder = REPO_ROOT
orbit_file = args.orbit_file
force_backend = 'cuda12x'
esa = Orbits(filename=orbit_file, 
            use_gpu=use_gpu, 
            force_backend=force_backend, 
            linear_interp_setup=True,
            t0=t0_orbits)

force_backend = "cuda12x" if use_gpu else None

index_beta = 7
index_lambda = 8

tdi_kwargs_esa = dict(
            orbits=esa,
            order=40,
            tdi=TDIConfig('2nd generation'),
            tdi_chan="XYZ",
        )

check_memory()

logger.info("Create time arrays and spline the Mojito data to fastlisaresponse-compatible time array data")
# Process Mojito data onto correct time array
time_sim_L1 = cp.arange(t_init + 850.5, x2.shape[0]*delta_t + t_init + 850.5, dt)[:-1]  
if args.sampling_cadence != dt:
    dt = args.sampling_cadence
    delta_t = dt
    
logger.info('Setting up response object')
logger.info(f"Time array: t_init={t_init:.1f}, dt={dt:.3f}, T={T:.3f} years, n_samples={len(time_sim_L1)}")
emri_TDI_list = ResponseWrapper(
    emri_waveform,
    T,
    dt,
    index_lambda,
    index_beta,
    t0=t_init,
    t_buffer = 10000.0,
    flip_hx=True,  # set to True if waveform is h+ - ihx
    force_backend=force_backend,
    remove_sky_coords=False,  # True if the waveform generator does not take sky coordinates
    is_ecliptic_latitude=False,  # False if using polar angle (theta)
    remove_garbage=False,  # removes the beginning of the signal that has bad information
    # orbits=esa,
    **tdi_kwargs_esa,
)

check_memory()

def emri_TDI(*params):
    # The Mojito orbit file is in ICRS, while the sky angles we sample (and give FEW) are ecliptic.
    # The old fastlisaresponse ("mojito match") converted (lambda, beta) -> (RA, Dec) before the
    # projections, lisatools.response no longer does so by default, hence convert_to_ra_dec=True.
    return cp.asarray(emri_TDI_list(*params, convert_to_ra_dec=True))

# test
chans = emri_TDI(*params_mojito)

time_flr_L1 = cp.arange(t_init, chans.shape[1]*delta_t + t_init, dt)[:-1] 

check_memory()

data = np.asarray([x2, y2, z2])

# from scipy.interpolate import CubicSpline
window = cp.asarray(tukey(len(time_flr_L1), alpha=0.01))
check_memory()
# This data array is splined onto the same time array that is returned by fastlisaresponse. 
# Otherwise no perfect subtraction possible

data_splined = cp.asarray(CubicSpline(time_sim_L1.get(), data, axis=1)(time_flr_L1.get()) )

# Mask the template times outside the span of the injection data: there the spline above extrapolates
# (the template grid starts 850.5 s before the first data sample). The window multiplies the data and every
# template, so zeroing it there removes those samples from the likelihood, the SNRs and the diagnostics.
data_available = (time_flr_L1 >= time_sim_L1[0]) & (time_flr_L1 <= time_sim_L1[-1])
n_masked = int(data_available.size - cp.count_nonzero(data_available))
logger.info(f"Masking {n_masked} template samples ({n_masked * dt:.1f} s) outside the data span "
            f"[{float(time_sim_L1[0]):.1f}, {float(time_sim_L1[-1]):.1f}] s")
window = window * data_available
data_splined = data_splined * data_available   # no extrapolated values anywhere downstream

logger.info('Create residuals')
# Compute residual
xyz_residual = data_splined - chans
xyz_residual_windowed = xyz_residual * window


logger.info('Creating frequency array and mask')
N_t = len(data_splined[0])
freqs = cp.fft.rfftfreq(N_t, d=dt)

f_max = 1/(2*dt) # Nyquist frequency
f_min = 1e-5 # minimum frequency to consider
mask = (freqs >= f_min) & (freqs <= f_max)
freqs_inband = freqs[mask]
logger.info("Transforming data into frequency domain")
# Empirical template time shift (see --template_time_shift); 1 when no shift is requested
template_shift = cp.exp(-2j * np.pi * freqs_inband * args.template_time_shift)[None, :]
if args.template_time_shift != 0.0:
    logger.info(f"Templates delayed by {args.template_time_shift:+.3f} s (empirical correction)")
xyz_data_fft = cp.fft.rfft(data_splined * window, axis=1)[:, mask]
xyz_template_fft = cp.fft.rfft(chans * window, axis=1)[:, mask] * template_shift
xyz_residual_windowed_fft = xyz_data_fft - xyz_template_fft

# Load and process noise model
logger.info('Loading and initializing covariance matrices')
if args.cluster == 'vsc':
    noise_file = '/scratch/leuven/367/vsc36785/MojitoLight/SIM_data/brickmarket/mojito_light_v1_0_0/data/NOISE/L1/NOISE_731d_2.5s_L1_source0_0_20251206T220508924302Z.h5'
elif args.cluster == 'puhti': 
    noise_file = f"/scratch/project_2004833/common_data/mojito/brickmarket/mojito_v1_0_0/data/INSTRUMENT/L1_0p4Hz/NOISE_731d_2.5s_L1_source0_0_20251206T220508924302Z.h5"
elif args.cluster == 'roihu':
    # the noise brick sits next to the EMRI brick; its subfolder name differs between releases
    noise_candidates = sorted(glob.glob(f"{mojito_data}/*/*/NOISE_731d_2.5s_L1_source0_*.h5"))
    if not noise_candidates:
        raise FileNotFoundError(f"No NOISE_731d_2.5s_L1_source0_*.h5 under {mojito_data}/*/*/")
    noise_file = noise_candidates[-1]
if args.noise_file is not None:
    noise_file = args.noise_file
logger.info(f"Noise file: {noise_file}")

with h5py.File(noise_file, "r") as f:
    xyz_noise_estimate = np.mean(f['noise_estimates/XYZ'][:], axis=0) / CENTRAL_FREQ**2
    fmin_noise_psd = f['noise_estimates/log_frequency_sampling'].attrs['fmin']
    fmax_noise_psd = f['noise_estimates/log_frequency_sampling'].attrs['fmax']
    size_noise_psd = f['noise_estimates/log_frequency_sampling'].attrs['size']

    noise_freqs = np.logspace(np.log10(fmin_noise_psd), np.log10(fmax_noise_psd), size_noise_psd)

# Interpolate noise curves
freqs_inband_np = np.asarray(freqs_inband.get())

splined_noise_psd = np.array([
    CubicSpline(noise_freqs, xyz_noise_estimate[:, i, i])(freqs_inband_np) for i in range(3)
])

splined_noise_csd_real = np.array([
    CubicSpline(noise_freqs, xyz_noise_estimate[:, i, j].real)(freqs_inband_np) for i in range(3) for j in range(i, 3)
])

splined_noise_psd_imag = np.array([
    CubicSpline(noise_freqs, xyz_noise_estimate[:, i, j].imag)(freqs_inband_np) for i in range(3) for j in range(i, 3)   
])


# now re-assemble the covariance matrix
covariance_matrices = np.zeros((3, 3, len(freqs_inband)), dtype=complex)
for i in range(3):
    covariance_matrices[i, i, :] = splined_noise_psd[i]
    for j in range(i+1, 3):
        covariance_matrices[i, j, :] = splined_noise_csd_real[i*3 + j - (i+1)*i//2] + 1j * splined_noise_psd_imag[i*3 + j - (i+1)*i//2]
        covariance_matrices[j, i, :] = np.conj(covariance_matrices[i, j, :])

invC = cp.asarray(np.linalg.inv(covariance_matrices.transpose(2, 0, 1)))
del covariance_matrices
del x2, y2, z2
pre_fact = 2 * dt / N_t
invC *= pre_fact

logger.info('Create inner product, loglikelihood and SNR functions')

def inner_prod_tdi(a_fft, b_fft, cov_inv_matrices):
    """
    Compute noise-weighted inner product for TDI multi-channel data with correlated noise.
    Time-Delay Interferometry (TDI) produces three channels (X, Y, Z) with correlated
    noise. This function computes the proper inner product accounting for these
    correlations using the inverse covariance matrix.
    Mathematical form:
        ⟨a|b⟩ = 2 Re[Σₖ aₖ† Σₖ⁻¹ bₖ]
    where at each frequency bin k:
        - aₖ, bₖ are 3D complex vectors [X_k, Y_k, Z_k]
        - Σₖ⁻¹ is the 3×3 inverse covariance matrix
    Parameters
    ----------
    a_fft : array-like, complex, shape (3, n_freq)
        First frequency-domain TDI waveform [X, Y, Z] × frequencies
    b_fft : array-like, complex, shape (3, n_freq)
        Second frequency-domain TDI waveform [X, Y, Z] × frequencies
    cov_inv_matrices : array-like, float, shape (n_freq, 3, 3)
        Inverse covariance matrices for each frequency bin
        Pre-multiplied by prefactor (typically 2*dt/N)
    Returns
    -------
    float
        Noise-weighted inner product accounting for correlations between channels
    Notes
    -----
    - Uses Einstein summation (einsum) for efficient vectorized computation
    - At each frequency: result[k] = conj(a[k]).T @ Σ⁻¹[k] @ b[k]
    - The covariance matrix is NOT diagonal due to TDI channel correlations
    - Essential for computing SNRs and Fisher matrices in TDI analysis
    Implementation Details
    ----------------------
    The computation uses Einstein notation 'fj,fjk,fk->f' which means:
        f : frequency index
        j : first TDI channel index (for a)
        k : second TDI channel index (for b)
    This computes: Σⱼₖ conj(a[f,j]) * Σ⁻¹[f,j,k] * b[f,k] for each frequency
    See Also
    --------
    inner_prod : Simpler inner product for single-channel data
    """
    # Reshape from (3, n_freq) to (n_freq, 3) to align with covariance matrix indexing
    # This makes frequency the leading dimension for efficient vectorized operations
    a_fft_T = a_fft.T  # Shape: (n_freq, 3) - [X, Y, Z] for each frequency
    b_fft_T = b_fft.T  # Shape: (n_freq, 3) - [X, Y, Z] for each frequency
    # Compute matrix product for each frequency: aₖ† Σₖ⁻¹ bₖ
    # Einstein summation notation 'fj,fjk,fk->f' performs:
    #   f = frequency index (output dimension)
    #   j = TDI channel for left vector (a)
    #   k = TDI channel for right vector (b)
    #
    # For each frequency f, computes:
    #   Σⱼ Σₖ conj(a[f,j]) * Σ⁻¹[f,j,k] * b[f,k]
    # which is equivalent to the matrix product: a†[f] @ Σ⁻¹[f] @ b[f]
    inner_per_freq = cp.einsum('fj,fjk,fk->f',
                               np.conj(a_fft_T),
                               cov_inv_matrices,
                               b_fft_T)
    # Sum over all frequencies and extract real part
    # Factor of 2 accounts for positive and negative frequencies (one-sided spectrum)
    inner_product = 2 * cp.real(cp.sum(inner_per_freq))
    return inner_product

# likelihood
def llike(params):
    """
    Inputs: Parameters to sample over
    Outputs: log-whittle likelihood
    """
    # define params with constant inclination and Polar phase
    # Intrinsic Parameters
    M_val = float(params[0])
    mu_val =  float(params[1])
    a_val =  float(params[2])            
    p0_val = float(params[3])
    e0_val = float(params[4])
    x_I0_val = params_mojito[5]
    
    # Luminosity distance 
    D_val = float(params[5])

    # Angular Parameters
    qS_val = float(params[6])
    phiS_val = float(params[7])
    qK_val = float(params[8])
    phiK_val = float(params[9])

    # Angular parameters
    Phi_phi0_val = float(params[10])
    Phi_theta0_val = params_mojito[12]
    Phi_r0_val = float(params[11])

    waveform_prop = emri_TDI(*[M_val, mu_val, a_val, p0_val, e0_val, 
                                  x_I0_val, D_val, qS_val, phiS_val, qK_val, phiK_val,
                                    Phi_phi0_val, Phi_theta0_val, Phi_r0_val])  # EMRI waveform across X, Y, Z.

    # Compute in frequency domain
    EMRI_XYZ_fft_prop = cp.fft.rfft(waveform_prop * window, axis=1)[:, mask] * template_shift
    
    # Compute (d - h| d- h)
    diff_f_XYZ = xyz_data_fft - EMRI_XYZ_fft_prop
    
    inn_prod = inner_prod_tdi(
        diff_f_XYZ,
        diff_f_XYZ, 
        invC)
                         
    
    # Return log-likelihood value as numpy val. 
    llike_val_np = cp.asnumpy(-0.5 * inn_prod) 
    return (llike_val_np)

# Perform sanity checks and make plots as in notebook
def SNR(signal, invC):
    return np.sqrt(inner_prod_tdi(signal, signal, invC))

def match(s1, s2, invC):
    ip12 = inner_prod_tdi(s1, s2, invC)
    ip11 = inner_prod_tdi(s1, s1, invC)
    ip22 = inner_prod_tdi(s2, s2, invC)
    return ip12 / np.sqrt(ip11 * ip22)

def mismatch(s1, s2, invC):
    return 1 - match(s1, s2, invC)

SNR_data = SNR(xyz_data_fft, invC)
SNR_wf = SNR(xyz_template_fft, invC)
SNR_residual = SNR(xyz_residual_windowed_fft, invC)
mismatch = mismatch(xyz_template_fft, xyz_data_fft, invC)
logging.info(f"SNR of data:     {SNR_data:.2f}")
logging.info(f"SNR of template: {SNR_wf:.2f}")
logging.info(f"SNR of residual: {SNR_residual:.2f}")
logging.info(f"Mismatch between template and data: {mismatch:.2e}")


def make_plots(plot_dir):
    """Injection, template at the injected parameters, residual and noise level, per TDI channel.

    Time domain: full span (decimated) and zooms on the start and on the end of the signal (the plunge, if it
    happens inside the data). Frequency domain: amplitude spectral densities on the scale of the noise model,
    ASD(f) = sqrt(2 dt |FFT(w x)|^2 / (N mean(w^2))), with the window w and band of the likelihood.
    The template includes --template_time_shift, as in the likelihood.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)
    channels = ["X", "Y", "Z"]
    n = data_splined.shape[1]
    t_days = (time_flr_L1 - time_flr_L1[0]) / 86400.0

    # template delayed by --template_time_shift in the time domain (circular shift of a few s: harmless here)
    f_all = cp.fft.rfftfreq(n, d=dt)
    template_td = cp.fft.irfft(cp.fft.rfft(chans, axis=1)
                               * cp.exp(-2j * np.pi * f_all * args.template_time_shift)[None, :], n=n, axis=1)
    data_td = data_splined * data_available
    template_td = template_td * data_available
    residual_td = data_td - template_td

    # end of the signal: last sample with data above 1e-3 of the peak (the plunge, or the end of the data)
    amp = cp.abs(data_td).max(axis=0)
    i_end = int(cp.nonzero(amp > 1e-3 * float(amp.max()))[0][-1])
    i_start = int(cp.argmax(window > 0.99))            # first sample past the window taper
    zoom = int(4 * 3600 / dt)                          # 4 h zooms
    zooms = [("start", i_start, min(i_start + zoom, n)),
             ("plunge" if i_end < n - zoom else "end", max(i_end - zoom, 0), min(i_end + zoom // 8, n))]
    stride = max(1, n // 20000)

    fig, axes = plt.subplots(3, 3, figsize=(18, 11), gridspec_kw=dict(width_ratios=[2, 1, 1]))
    for c, name in enumerate(channels):
        ax = axes[c, 0]
        ax.plot(cp.asnumpy(t_days[::stride]), cp.asnumpy(data_td[c, ::stride]), lw=0.5, label="injection")
        ax.plot(cp.asnumpy(t_days[::stride]), cp.asnumpy(template_td[c, ::stride]), lw=0.5, ls="--",
                color="k", alpha=0.7, label="template at truth")
        ax.plot(cp.asnumpy(t_days[::stride]), cp.asnumpy(residual_td[c, ::stride]), lw=0.5, color="C3",
                label="residual")
        ax.set(ylabel=f"TDI {name}2", xlim=(0, float(t_days[-1])))
        for k, (label, i0, i1) in enumerate(zooms):
            ax = axes[c, k + 1]
            tt = cp.asnumpy(t_days[i0:i1])
            ax.plot(tt, cp.asnumpy(data_td[c, i0:i1]), lw=0.8, label="injection")
            ax.plot(tt, cp.asnumpy(template_td[c, i0:i1]), lw=0.8, ls="--", color="k", label="template at truth")
            ax.plot(tt, cp.asnumpy(residual_td[c, i0:i1]), lw=0.8, color="C3", label="residual")
            if c == 0:
                ax.set_title(f"zoom: {label}")
    axes[0, 0].set_title(f"source {source_index}: full span (every {stride}th sample)")
    axes[0, 0].legend(loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("time since start of template grid [days]")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"source_{source_index}_TD.png"), dpi=150)
    plt.close(fig)

    # frequency domain, on the scale of the noise ASD
    norm = np.sqrt(2 * dt / (n * float(cp.mean(window ** 2))))
    f_np = cp.asnumpy(freqs_inband)
    fstride = max(1, f_np.size // 20000)
    spectra = [("injection", xyz_data_fft, dict()),
               ("template at truth", xyz_template_fft, dict(color="k", ls="--", alpha=0.8)),
               ("residual", xyz_residual_windowed_fft, dict(color="C3", alpha=0.8))]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    for c, (ax, name) in enumerate(zip(axes, channels)):
        for label, spec, kw in spectra:
            ax.loglog(f_np[::fstride], norm * cp.asnumpy(cp.abs(spec[c, ::fstride])), lw=0.6, label=label, **kw)
        ax.loglog(noise_freqs, np.sqrt(np.abs(xyz_noise_estimate[:, c, c])), color="C2", lw=1.5,
                  label="noise ASD (model)")
        ax.set(title=f"TDI {name}2", xlabel="frequency [Hz]", xlim=(f_np[0], f_np[-1]))
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel(r"ASD [1/$\sqrt{\mathrm{Hz}}$]")
    axes[0].legend(loc="lower left")
    fig.suptitle(f"source {source_index}: SNR data {SNR_data:.2f}, template {SNR_wf:.2f}, residual "
                 f"{SNR_residual:.2f}, mismatch {mismatch:.2e} (template shift {args.template_time_shift:+.2f} s)")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"source_{source_index}_FD.png"), dpi=150)
    plt.close(fig)
    del template_td, residual_td, data_td
    logger.info(f"Plots saved in {plot_dir}")


if args.plots:
    make_plots(args.plot_dir or os.path.join(args.output_dir or f"{REPO_ROOT}/output/source_{source_index}",
                                              "plots"))


def segment_agreement(d, h, n_seg=16):
    """Agreement of data d and template h (3 x N, time domain) in n_seg consecutive segments.

    Each segment is Tukey-windowed and Fourier transformed on its own (no leakage between segments).
    With the cross spectrum C(f) = sum_XYZ D(f) conj(H(f)), per segment:
        amp ratio = sqrt(sum|H|^2 / sum|D|^2)
        |match|   = |sum C| / sqrt(sum|D|^2 sum|H|^2)      (after the best constant phase)
        phi0, tau = weighted fit  arg C(f) = phi0 + 2 pi f tau   (weights |C|)
    Unweighted by the noise: shows the trend in time, not the noise-weighted mismatch.
    tau constant and phi0 ~ 0  -> time offset;  phi0 constant and tau ~ 0 -> phase / polarisation offset;
    both drifting with time -> dephasing (trajectory).
    """
    n = d.shape[1]
    edges = np.linspace(0, n, n_seg + 1).astype(int)
    e_max = max(float(cp.sum(d[:, edges[k]:edges[k + 1]] ** 2)) for k in range(n_seg))
    logger.info("segment  t_mid[d]  f_mean[mHz]  amp ratio   |match|   phi0[rad]   tau[s]")
    for k in range(n_seg):
        seg_d, seg_h = d[:, edges[k]:edges[k + 1]], h[:, edges[k]:edges[k + 1]]
        if float(cp.sum(seg_d ** 2)) < 1e-6 * e_max:
            logger.info(f"{k:7d}  (no signal in the data: after plunge)")
            continue
        w = cp.asarray(tukey(seg_d.shape[1], alpha=0.1))
        D, H = cp.fft.rfft(seg_d * w, axis=1), cp.fft.rfft(seg_h * w, axis=1)
        f = cp.fft.rfftfreq(seg_d.shape[1], d=dt)
        C = cp.sum(D * cp.conj(H), axis=0)
        dd, hh = float(cp.sum(cp.abs(D) ** 2)), float(cp.sum(cp.abs(H) ** 2))
        wts = cp.abs(C)
        keep = wts > 1e-3 * float(wts.max())
        fw, ph, ww = f[keep], cp.angle(C[keep]), wts[keep]
        # weighted least squares for ph = phi0 + 2 pi f tau
        A = cp.stack([cp.ones_like(fw), 2 * np.pi * fw], axis=1) * ww[:, None]
        coef = cp.linalg.lstsq(A, ph * ww, rcond=None)[0]
        f_mean = float(cp.sum(fw * ww) / cp.sum(ww))
        t_mid = 0.5 * (edges[k] + edges[k + 1]) * dt / 86400
        logger.info(f"{k:7d}  {t_mid:8.1f}  {1e3 * f_mean:11.3f}  {np.sqrt(hh / dd):9.4f}  "
                    f"{abs(complex(cp.sum(C))) / np.sqrt(dd * hh):8.5f}  {float(coef[0]):+9.4f}  {float(coef[1]):+8.3f}")


def complex_inner(a_fft, b_fft, cov_inv):
    """Noise-weighted complex inner product (the real part is inner_prod_tdi)."""
    return 2 * complex(cp.sum(cp.einsum('fj,fjk,fk->f', cp.conj(a_fft.T), cov_inv, b_fft.T)))


def offset_scans():
    """Noise-weighted mismatch of the injection template after simple corrections."""
    dd = float(inner_prod_tdi(xyz_data_fft, xyz_data_fft, invC))
    hh = float(inner_prod_tdi(xyz_template_fft, xyz_template_fft, invC))
    norm = np.sqrt(dd * hh)

    def shifted(tau):  # template delayed by tau seconds
        return xyz_template_fft * cp.exp(-2j * np.pi * freqs_inband * tau)[None, :]

    taus = np.arange(-30.0, 30.0 + 1e-9, 0.25)
    real_match = np.array([float(inner_prod_tdi(xyz_data_fft, shifted(t), invC)) / norm for t in taus])
    cplx_match = np.array([abs(complex_inner(xyz_data_fft, shifted(t), invC)) / norm for t in taus])
    phase0 = np.angle(complex_inner(xyz_data_fft, xyz_template_fft, invC))
    logger.info(f"as is:                         mismatch {1 - real_match[np.argmin(np.abs(taus))]:.3e}")
    logger.info(f"best constant phase only:      mismatch {1 - cplx_match[np.argmin(np.abs(taus))]:.3e}"
                f"  (phase {phase0:+.4f} rad)")
    k = np.argmax(real_match)
    logger.info(f"best time shift only:          mismatch {1 - real_match[k]:.3e}  (tau = {taus[k]:+.2f} s)")
    k = np.argmax(cplx_match)
    logger.info(f"best time shift + phase:       mismatch {1 - cplx_match[k]:.3e}  (tau = {taus[k]:+.2f} s)")

    # offsets of the initial phases, with the full waveform + response
    for name, idx in (("Phi_phi", 11), ("Phi_r", 13)):
        best = (np.inf, 0.0)
        for delta in np.linspace(-0.3, 0.3, 25):
            p_try = list(params_mojito)
            p_try[idx] = params_mojito[idx] + delta
            h_fft = cp.fft.rfft(emri_TDI(*p_try) * window, axis=1)[:, mask] * template_shift
            mm = 1 - float(match(h_fft, xyz_data_fft, invC))
            best = min(best, (mm, delta))
        logger.info(f"best {name:8s} offset only:     mismatch {best[0]:.3e}  (delta = {best[1]:+.3f} rad)")


if args.diagnose:
    segment_agreement(data_splined * window, chans * window)
    offset_scans()
    raise SystemExit("--diagnose: stopping before sampling")

if not mismatch < args.max_mismatch:
    raise RuntimeError(
        f"Template at the injected parameters does not reproduce the data (mismatch {mismatch:.2e} > "
        f"{args.max_mismatch:.0e}). Not starting the sampler; run with --diagnose to see where it differs.")

logging.info("Starting PE run: setting up parameters")
iterations = args.iterations  # The number of steps to run of each walker
burnin = 0 # I always set burnin when I analyse my samples
d = 0.1
nwalkers = args.nwalkers
ntemps = 1        
Reset_Backend = args.reset
tempering_kwargs=dict(ntemps=ntemps)  # Sampler requires the number of temperatures as a dictionary

logger.info(f"PE run settings: ")
logger.info(f"iterations={iterations}")
logger.info(f"burnin={burnin}")
logger.info(f"nwalkers={nwalkers}")
logger.info(f"ntemps={ntemps}")
logger.info(f"Reset_backend={Reset_Backend}")
logger.info(f"tempering_kwargs={tempering_kwargs}")
logger.info(f"d = {d}")
logger.info("Setting up priors and initial values...")
# set priors
logger.info('Determine prior for spin a based on sign')
if params_mojito[2] >=0:
    prior_a = uniform_dist(params_mojito[2]*0.9, min(params_mojito[2]*1.1, 0.999)) # Spin parameter a
else:
    prior_a = uniform_dist(max(params_mojito[2]*1.1, -0.999), params_mojito[2]*0.9) # Spin parameter a
priors_in = {
    # Intrinsic parameters
    0: uniform_dist(params_mojito[0]*0.9, params_mojito[0]*1.1), # Primary Mass M
    1: uniform_dist(params_mojito[1]*0.9, params_mojito[1]*1.1), # Secondary Mass mu
    2: prior_a, # Spin parameter a
    3: uniform_dist(params_mojito[3]*0.9, params_mojito[3]*1.1), # semi-latus rectum p0
    4: uniform_dist(params_mojito[4]*0.9, min(params_mojito[4]*1.1, 0.8)), # eccentricity e0
    5: uniform_dist(params_mojito[6]*0.9, params_mojito[6]*1.1), # distance D
    # Extrinsic parameters -- Angular parameters
    6: uniform_dist(0, np.pi), # Polar angle (sky position)
    7: uniform_dist(0, 2*np.pi), # Azimuthal angle (sky position)
    8: uniform_dist(0, np.pi),  # Polar angle (spin vec)
    9: uniform_dist(0, 2*np.pi), # Azimuthal angle (spin vec)
    # Initial phases
    10: uniform_dist(0, 2*np.pi), # Phi_phi0
    11: uniform_dist(0, 2*np.pi) # Phi_r0
}  


# set initialization for PE run
# This must be extremely close to the true values
# We start the sampler exceptionally close to the true parameters and let it run. This is reasonable 
# if and only if we are quantifying how well we can measure parameters. We are not performing a search. 
logger.info("Setting up initial values for the sampler...")
# Intrinsic Parameters

start_M = params_mojito[0]*(1. + d * 1e-7 * np.random.randn(nwalkers,1))   
start_mu = params_mojito[1]*(1. + d * 1e-7 * np.random.randn(nwalkers,1))
start_a = params_mojito[2]*(1. + d * 1e-7 * np.random.randn(nwalkers,1))

start_p0 = params_mojito[3]*(1. + d * 1e-8 * np.random.randn(nwalkers, 1))
start_e0 = params_mojito[4]*(1. + d * 1e-7 * np.random.randn(nwalkers, 1))

# Luminosity distance
start_D = params_mojito[6]*(1 + d * 1e-6 * np.random.randn(nwalkers,1))

# Angular parameters
start_qS = params_mojito[7]*(1. + d * 1e-6 * np.random.randn(nwalkers,1))
start_phiS = params_mojito[8]*(1. + d * 1e-6 * np.random.randn(nwalkers,1))
start_qK = params_mojito[9]*(1. + d * 1e-6 * np.random.randn(nwalkers,1))
start_phiK = params_mojito[10]*(1. + d * 1e-6 * np.random.randn(nwalkers,1))

# Initial phases 
start_Phi_Phi0 = params_mojito[11]*(1. + d * 1e-6 * np.random.randn(nwalkers, 1))
start_Phi_r0 = params_mojito[13]*(1. + d * 1e-6 * np.random.randn(nwalkers, 1))

start = np.hstack((start_M,start_mu, start_a, start_p0, start_e0, start_D, 
start_qS, start_phiS, start_qK, start_phiK,start_Phi_Phi0, start_Phi_r0))

if ntemps > 1:
    # If we decide to use parallel tempering, we fall into this if statement. We assign each *group* of walkers
    # an associated temperature. We take the original starting values and "stack" them on top of each other. 
    start = np.tile(start,(ntemps,1,1))

if np.size(start.shape) == 1:
    start = start.reshape(start.shape[-1], 1)
    ndim = 1
else:
    ndim = start.shape[-1]

priors = ProbDistContainer(priors_in)   # Set up priors so they can be used with the sampler.

# =================== SET UP PROPOSAL ==================
moves_stretch = StretchMove(a=2.0, use_gpu=True)

# Quick checks
if ntemps > 1:
    print("Value of starting log-likelihood points", llike(start[0][0])) 
    if np.isinf(sum(priors.logpdf(np.asarray(start[0])))):
        print("You are outside the prior range, you fucked up")
        quit()
else:
    print("Value of starting log-likelihood points", llike(start[0])) 

# clear out memory
del chans
del xyz_residual_windowed_fft
del xyz_template_fft
    
logger.info("Setting up backend  and sampler...")
data_dir = args.output_dir or f'{home_folder}/output/source_{source_index}'
os.makedirs(data_dir, exist_ok=True)
# one file per chain, so that the chains running on the different GPUs never share a file
fp = f"{data_dir}/PE_run_source_{source_index}_chain{args.chain}.h5"

logger.info(f"Backend set up at {fp}")
if Reset_Backend and os.path.exists(fp):
    os.remove(fp) # Manually get rid of backend
backend = HDFBackend(fp)
if backend.initialized and backend.iteration > 0:
    # restarting a run: continue from the last stored sample
    if backend.nwalkers != nwalkers:
        raise ValueError(f"{fp} holds {backend.nwalkers} walkers, not {nwalkers}: use --reset or another --output_dir")
    logger.info(f"Resuming from iteration {backend.iteration} of {fp}")
    start = backend.get_last_sample()
    iterations = max(iterations - backend.iteration, 0)
    
# set up sampler
logger.info('Setting up sampler')
ensemble = EnsembleSampler(
                            nwalkers,          
                            ndim,
                            llike,
                            priors,
                            backend = backend,                 # Store samples to a .h5 file
                            tempering_kwargs=tempering_kwargs,  # Allow tempering!
                            moves = moves_stretch
                            # vectorize=True
                            )

logger.info("Starting MCMC sampling...")
if args.max_runtime_hours is None:
    out = ensemble.run_mcmc(start, iterations, progress=True)  # Run the sampler
else:
    # Stop between two steps when the wall-clock budget is used up, so that the job is not
    # killed by SLURM in the middle of an HDF5 write. Every step is already stored in the backend.
    deadline = _t_start + 3600 * args.max_runtime_hours
    step = 0
    for _state in ensemble.sample(start, iterations=iterations, progress=False):
        step += 1
        if step % 100 == 0:
            logger.info(f"step {step}/{iterations}, elapsed {(time.time() - _t_start) / 3600:.2f} h")
        if time.time() > deadline:
            logger.info(f"Wall-clock budget of {args.max_runtime_hours} h reached after {step} steps")
            break
logger.info(f"Done: {backend.iteration} iterations stored in {fp}")
