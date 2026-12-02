import numpy as np
from dataclasses import dataclass
from src.config import OFDMConfig, PAPER_CONFIG


@dataclass(frozen=True)
class PropagationPath:
    range_m: float
    velocity_mps: float

    aod_rad: float = 0.0
    aoa_rad: float = 0.0

    gain: complex = 1.0

    def __post_init__(self):
        if self.range_m < 0:
            raise ValueError("Path range cannot be negative")
        

def propagation_delay(path: PropagationPath, config: OFDMConfig = PAPER_CONFIG):
    return path.range_m / config.c


def doppler_frequency(path: PropagationPath, config: OFDMConfig = PAPER_CONFIG):
    return path.velocity_mps / config.wavelength


def steering_vector(num_antennas: int, angle_rad: float, config: OFDMConfig = PAPER_CONFIG):
    if num_antennas <= 0:
        raise ValueError("Number of antennas must be positive")
    
    indices = np.arange(num_antennas)
    phase = (
        2 * np.pi
        * config.antenna_spacing
        / config.wavelength
        * indices
        * np.sin(angle_rad)
    )

    return np.exp(1j * phase) / np.sqrt(num_antennas)


def channel_amplitude(path: PropagationPath, config: OFDMConfig = PAPER_CONFIG):
    dt = steering_vector(config.Nt, path.aod_rad, config)
    dr = steering_vector(config.Nr, path.aoa_rad, config)

    Ha = path.gain * np.outer(dr, dt.conj())

    return Ha


def channel_phase_vectors(path: PropagationPath, config: OFDMConfig = PAPER_CONFIG):
    tau = propagation_delay(path, config)
    fd = doppler_frequency(path, config)

    n = np.arange(config.N)
    m = np.arange(config.M)

    frequencies = config.fc + n * config.delta_f
    delay_phase = np.exp(-2j * np.pi * frequencies * tau)
    doppler_phase = np.exp(2j * np.pi * fd * m * config.T)

    return delay_phase, doppler_phase


def channel_phase_grid(path: PropagationPath, config: OFDMConfig = PAPER_CONFIG):
    delay_phase, doppler_phase = channel_phase_vectors(path, config)

    return doppler_phase[:, None] * delay_phase[None, :]


def large_scale_fading(r1_m: float, r2_m: float, rcs_m2: float = 1.0, config: OFDMConfig = PAPER_CONFIG):
    if r1_m <= 0 or r2_m <= 0:
        raise ValueError("Distances must be positive")
    
    if rcs_m2 < 0:
        raise ValueError("RCS cannot be negative")
    
    return rcs_m2 * config.wavelength ** 2 / ((4 * np.pi) ** 3 * (r1_m * r2_m) ** 2)


def small_scale_fading(shape: float = 2.0, scale: float = 1.0, rng=None):
    if shape <= 0 or scale <= 0:
        raise ValueError("Weibull parameters must be positive")
    
    if rng is None:
        rng = np.random.default_rng()

    return scale * rng.weibull(shape)


def create_reflected_path(
    r1_m: float,
    r2_m: float,
    velocity_mps: float,
    aod_rad: float = 0.0,
    aoa_rad: float = 0.0,
    rcs_m2: float = 1.0,
    weibull_shape: float = 2.0,
    weibull_scale: float = 1.0,
    config: OFDMConfig = PAPER_CONFIG,
    rng=None
):
    F = large_scale_fading(r1_m, r2_m, rcs_m2, config)
    f = small_scale_fading(weibull_shape, weibull_scale, rng)

    return PropagationPath(
        range_m=r1_m + r2_m,
        velocity_mps=velocity_mps,
        aod_rad=aod_rad,
        aoa_rad=aoa_rad,
        gain=f * F
    )


def apply_single_path(
    grid: np.ndarray,
    path: PropagationPath,
    config: OFDMConfig = PAPER_CONFIG,
    w: np.ndarray | None = None
):
    if grid.shape != (config.M, config.N):
        raise ValueError("Grid shape does not match configuration")
    
    Ha = channel_amplitude(path, config)

    if w is None:
        w = np.ones(config.Nt, dtype=np.complex128)
    else:
        w = np.asarray(w, dtype=np.complex128)

        if w.shape != (config.Nt,):
            raise ValueError("Invalid transmit weight shape")
        
        if not np.all(np.isfinite(w)):
            raise ValueError("Transmit weights must be finite")

    spatial_gain = Ha @ w

    delay_phase, doppler_phase = channel_phase_vectors(path, config)

    path_grid = grid * delay_phase[None, :] * doppler_phase[:, None]

    return spatial_gain[:, None, None] * path_grid[None, :, :]


def apply_channel(
    grid: np.ndarray,
    paths,
    config: OFDMConfig = PAPER_CONFIG,
    flatten: bool = False,
    w: np.ndarray | None = None
):
    if grid.shape != (config.M, config.N):
        raise ValueError("Grid shape does not match configuration")
    
    received = np.zeros((config.Nr, config.M, config.N), dtype=np.complex128)

    for path in paths:
        received += apply_single_path(grid, path, config, w)

    if flatten:
        return received.reshape(config.Nr, config.M * config.N)
    
    return received
