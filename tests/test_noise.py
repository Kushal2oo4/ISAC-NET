import numpy as np
import pytest

from src.noise import (
    average_power,
    db_to_linear,
    noise_power_from_snr,
    generate_awgn,
    add_awgn,
    measure_snr,
)


def test_average_power():
    signal = np.array([1, -1, 1j, -1j])

    assert average_power(signal) == 1.0


@pytest.mark.parametrize(
    "snr_db, expected",
    [
        (-20, 0.01),
        (-10, 0.1),
        (0, 1.0),
        (10, 10.0),
        (20, 100.0),
        (60, 1e6),
    ]
)
def test_db_to_linear(snr_db, expected):
    np.testing.assert_allclose(
        db_to_linear(snr_db),
        expected
    )


def test_noise_power():
    np.testing.assert_allclose(
        noise_power_from_snr(2.0, 10),
        0.2
    )


def test_noise_shape():
    noise = generate_awgn(
        (8, 32, 64),
        noise_power=0.1
    )

    assert noise.shape == (8, 32, 64)
    assert np.iscomplexobj(noise)


def test_noise_mean():
    noise = generate_awgn(
        (200000,),
        noise_power=1.0,
        rng=np.random.default_rng(42)
    )

    assert abs(noise.mean()) < 0.01


def test_noise_variance():
    noise = generate_awgn(
        (200000,),
        noise_power=0.2,
        rng=np.random.default_rng(42)
    )

    np.testing.assert_allclose(
        np.var(noise.real),
        0.1,
        rtol=0.02
    )

    np.testing.assert_allclose(
        np.var(noise.imag),
        0.1,
        rtol=0.02
    )

    np.testing.assert_allclose(
        average_power(noise),
        0.2,
        rtol=0.02
    )


def test_noise_independence():
    noise = generate_awgn(
        (200000,),
        noise_power=1.0,
        rng=np.random.default_rng(42)
    )

    correlation = np.corrcoef(
        noise.real,
        noise.imag
    )[0, 1]

    assert abs(correlation) < 0.01


def test_noise_whiteness():
    noise = generate_awgn(
        (200000,),
        noise_power=1.0,
        rng=np.random.default_rng(42)
    )

    correlation = np.mean(
        noise[1:] * noise[:-1].conj()
    ) / average_power(noise)

    assert abs(correlation) < 0.01


def test_reproducible_noise():
    noise_1 = generate_awgn(
        (100,),
        0.1,
        rng=np.random.default_rng(42)
    )

    noise_2 = generate_awgn(
        (100,),
        0.1,
        rng=np.random.default_rng(42)
    )

    np.testing.assert_array_equal(
        noise_1, noise_2
    )


@pytest.mark.parametrize(
    "snr_db",
    [-20, -10, 0, 10, 20, 40, 60]
)
def test_requested_snr(snr_db):
    signal = np.ones(
        (200000,),
        dtype=np.complex128
    )

    noisy_signal, noise = add_awgn(
        signal,
        snr_db,
        rng=np.random.default_rng(42),
        return_noise=True
    )

    measured = measure_snr(signal, noise)

    assert abs(measured - snr_db) < 0.1

    np.testing.assert_allclose(
        noisy_signal,
        signal + noise
    )


def test_small_signal_power():
    signal = np.full(
        (200000,),
        1e-15,
        dtype=np.complex128
    )

    _, noise = add_awgn(
        signal,
        snr_db=10,
        rng=np.random.default_rng(42),
        return_noise=True
    )

    assert abs(
        measure_snr(signal, noise) - 10
    ) < 0.1

    np.testing.assert_allclose(
        average_power(noise),
        1e-31,
        rtol=0.02,
        atol=0
    )


def test_scale_invariance():
    signal = np.ones(
        (10000,),
        dtype=np.complex128
    )

    scale = 1e-12

    Y1, Z1 = add_awgn(
        signal,
        10,
        rng=np.random.default_rng(42),
        return_noise=True
    )

    Y2, Z2 = add_awgn(
        scale * signal,
        10,
        rng=np.random.default_rng(42),
        return_noise=True
    )

    np.testing.assert_allclose(
        Y2, scale * Y1,
        rtol=1e-12,
        atol=0
    )

    np.testing.assert_allclose(
        Z2, scale * Z1,
        rtol=1e-12,
        atol=0
    )


def test_zero_noise():
    noise = generate_awgn(
        (100,),
        noise_power=0
    )

    np.testing.assert_array_equal(
        noise, np.zeros(100)
    )


def test_zero_signal():
    with pytest.raises(ValueError):
        add_awgn(np.zeros(100), 10)


def test_negative_noise_power():
    with pytest.raises(ValueError):
        generate_awgn((100,), -1.0)


def test_empty_signal():
    with pytest.raises(ValueError):
        average_power(np.array([]))


def test_invalid_snr():
    with pytest.raises(ValueError):
        db_to_linear(np.nan)


def test_mismatched_shapes():
    with pytest.raises(ValueError):
        measure_snr(
            np.ones(10),
            np.ones(20)
        )
