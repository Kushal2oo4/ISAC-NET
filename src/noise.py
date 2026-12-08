import numpy as np


def average_power(signal: np.ndarray):
    signal = np.asarray(signal)

    if signal.size == 0:
        raise ValueError("Signal cannot be empty")
    
    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite values")
    
    return float(np.mean(np.abs(signal) ** 2))


def db_to_linear(snr_db: float):
    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite")
    
    return 10.0 ** (snr_db / 10.0)


def noise_power_from_snr(signal_power: float, snr_db: float):
    if not np.isfinite(signal_power) or signal_power <= 0:
        raise ValueError("Signal power must be positive and finite")
    
    return signal_power / db_to_linear(snr_db)


def generate_awgn(shape, noise_power: float, rng=None):
    if not np.isfinite(noise_power) or noise_power < 0:
        raise ValueError("Noise power must be non-negative and finite")
    
    if rng is None:
        rng = np.random.default_rng()

    sigma = np.sqrt(noise_power / 2)

    real_noise = rng.standard_normal(shape)
    imag_noise = rng.standard_normal(shape)

    return sigma * (real_noise + 1j * imag_noise)


def add_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng=None,
    return_noise: bool = False
):
    """Add complex AWGN at a specified received SNR."""

    signal = np.asarray(signal)

    signal_power = average_power(signal)

    noise_power = noise_power_from_snr(
        signal_power,
        snr_db
    )

    noise = generate_awgn(
        signal.shape,
        noise_power,
        rng
    )

    noisy_signal = signal + noise

    if return_noise:
        return noisy_signal, noise

    return noisy_signal


def add_awgn(signal: np.ndarray, snr_db: float, rng=None, return_noise: bool = False):
    signal = np.asarray(signal)

    signal_power = average_power(signal)
    noise_power = noise_power_from_snr(signal_power, snr_db)

    noise = generate_awgn(signal.shape, noise_power, rng)

    noisy_signal = signal + noise

    if return_noise:
        return noisy_signal, noise
    
    return noisy_signal


def measure_snr(clean_signal: np.ndarray, noise: np.ndarray):
    if clean_signal.shape != noise.shape:
        raise ValueError("Signal and noise shapes must match")

    signal_power = average_power(clean_signal)
    noise_power = average_power(noise)

    if signal_power <= 0:
        raise ValueError("Signal power must be positive")

    if noise_power == 0:
        return np.inf

    return 10 * np.log10(signal_power / noise_power)