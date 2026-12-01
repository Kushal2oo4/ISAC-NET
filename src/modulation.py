import numpy as np

_GRAY_AMPLITUDES = np.array([-3, -1, 3, 1])
_NORMALISATION = np.sqrt(10.0)

def generate_bits(num_bits, rng=None):
    if not isinstance(num_bits, (int, np.integer)) or num_bits < 0:
        raise ValueError("num_bits must be a non-negative integer")
    
    if rng is None:
        rng = np.random.default_rng()

    return rng.integers(0, 2, size=num_bits, dtype=np.uint8)

def qam16_modulate(bits):
    bits = np.asarray(bits)

    if bits.ndim != 1 or bits.size % 4 != 0:
        raise ValueError("Input must be a 1D array with length divisible by 4")

    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Bits must contain only 0 and 1")
    
    bits = bits.astype(np.uint8).reshape(-1, 4)

    i_index = 2 * bits[:, 0] + bits[:, 1]
    q_index = 2 * bits[:, 2] + bits[:, 3]

    i = _GRAY_AMPLITUDES[i_index]
    q = _GRAY_AMPLITUDES[q_index]

    return (i + 1j * q) / _NORMALISATION

def qam16_demodulate(symbols):
    symbols = np.asarray(symbols)

    if symbols.ndim != 1:
        raise ValueError("Symbols must be a 1D array")

    scaled = symbols * _NORMALISATION

    i_distances = np.abs(scaled.real[:, None] - _GRAY_AMPLITUDES[None, :])
    q_distances = np.abs(scaled.imag[:, None] - _GRAY_AMPLITUDES[None, :])

    i_index = np.argmin(i_distances, axis=1).astype(np.uint8)
    q_index = np.argmin(q_distances, axis=1).astype(np.uint8)

    bits = np.empty((symbols.size, 4), dtype=np.uint8)

    bits[:, 0] = i_index >> 1
    bits[:, 1] = i_index & 1
    bits[:, 2] = q_index >> 1
    bits[:, 3] = q_index & 1

    return bits.reshape(-1)
