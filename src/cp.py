
import numpy as np
import pytest

from src.modulation import (
    generate_bits,
    qam16_modulate,
    qam16_demodulate,
)


def test_generate_bits():
    rng = np.random.default_rng(42)
    bits = generate_bits(1000, rng=rng)

    assert bits.shape == (1000,)
    assert bits.dtype == np.uint8
    assert np.all((bits == 0) | (bits == 1))


def test_number_of_symbols():
    bits = generate_bits(400)
    symbols = qam16_modulate(bits)

    assert symbols.shape == (100,)
    assert np.iscomplexobj(symbols)


def test_all_16_constellation_points():
    # Enumerate every possible four-bit input.
    values = np.arange(16, dtype=np.uint8)
    bits = ((values[:, None] >> np.arange(3, -1, -1)) & 1)
    symbols = qam16_modulate(bits.reshape(-1))

    assert len(np.unique(symbols)) == 16

    recovered = qam16_demodulate(symbols)
    np.testing.assert_array_equal(recovered, bits.reshape(-1))


def test_gray_mapping():
    # Bits 0111 -> I = -1, Q = +1.
    bits = np.array([0, 1, 1, 1], dtype=np.uint8)
    symbol = qam16_modulate(bits)

    expected = (-1 + 1j) / np.sqrt(10)

    np.testing.assert_allclose(symbol[0], expected)


def test_average_symbol_power():
    # Use all constellation points with equal frequency.
    values = np.arange(16, dtype=np.uint8)
    bits = ((values[:, None] >> np.arange(3, -1, -1)) & 1)
    symbols = qam16_modulate(bits.reshape(-1))

    average_power = np.mean(np.abs(symbols) ** 2)

    np.testing.assert_allclose(average_power, 1.0)


def test_noiseless_round_trip():
    rng = np.random.default_rng(123)
    bits = generate_bits(40000, rng=rng)

    symbols = qam16_modulate(bits)
    recovered_bits = qam16_demodulate(symbols)

    np.testing.assert_array_equal(bits, recovered_bits)


def test_invalid_bit_length():
    with pytest.raises(ValueError):
        qam16_modulate([0, 1, 1])


def test_invalid_bits():
    with pytest.raises(ValueError):
        qam16_modulate([0, 1, 2, 0])


def test_invalid_bit_count():
    with pytest.raises(ValueError):
        generate_bits(-1)
