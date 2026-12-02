import pytest
import numpy as np

from src.config import (
    OFDMConfig,
    PAPER_CONFIG,
    DEBUG_CONFIG,
)

from src.ofdm import (
    generate_ofdm_frame,
    expand_to_antennas,
)

from src.channel import (
    PropagationPath,
    propagation_delay,
    doppler_frequency,
    steering_vector,
    channel_amplitude,
    channel_phase_vectors,
    channel_phase_grid,
    large_scale_fading,
    small_scale_fading,
    create_reflected_path,
    apply_single_path,
    apply_channel,
)


def test_propagation_delay():
    np.testing.assert_allclose(
        propagation_delay(PropagationPath(50, 10)),
        5 / 3e7
    )


def test_doppler_frequency():
    np.testing.assert_allclose(
        doppler_frequency(PropagationPath(50, 10)),
        400 / 3
    )


def test_steering_vector_norm():
    np.testing.assert_allclose(
        np.linalg.norm(steering_vector(8, np.pi / 6)),
        1.0
    )


def test_broadside_steering():
    np.testing.assert_allclose(
        steering_vector(8, 0.0),
        np.ones(8) / np.sqrt(8)
    )


def test_steering_phase_difference():
    d = steering_vector(8, np.pi / 6)

    np.testing.assert_allclose(
        d[1:] / d[:-1],
        1j,
        atol=1e-12
    )


def test_amplitude_matrix():
    Ha = channel_amplitude(PropagationPath(
        range_m=50,
        velocity_mps=10,
        aod_rad=0.3,
        aoa_rad=-0.2,
        gain=0.5
    ))

    assert Ha.shape == (8, 8)
    assert np.linalg.matrix_rank(Ha) == 1

    np.testing.assert_allclose(np.linalg.norm(Ha), 0.5)


def test_phase_grid_unit_magnitude():
    np.testing.assert_allclose(
        np.abs(channel_phase_grid(PropagationPath(50, 10), DEBUG_CONFIG)),
        1.0
    )


def test_zero_delay_zero_doppler():
    np.testing.assert_allclose(
        channel_phase_grid(PropagationPath(0, 0), DEBUG_CONFIG),
        1.0
    )


def test_delay_phase_difference():
    config = DEBUG_CONFIG
    path = PropagationPath(50, 0)
    delay, _ = channel_phase_vectors(path, config)

    np.testing.assert_allclose(
        delay[1:] / delay[:-1],
        np.exp(-2j * np.pi * config.delta_f * propagation_delay(path, config)),
        atol=1e-10
    )


def test_doppler_phase_difference():
    config = DEBUG_CONFIG
    path = PropagationPath(0, 10)
    _, doppler = channel_phase_vectors(path, config)

    np.testing.assert_allclose(
        doppler[1:] / doppler[:-1],
        np.exp(2j * np.pi * doppler_frequency(path, config) * config.T)
    )


def test_identity_channel():
    config = DEBUG_CONFIG
    frame = generate_ofdm_frame(config)

    path = PropagationPath(
        range_m=0,
        velocity_mps=0,
        gain=1.0
    )

    Y = apply_channel(frame.grid, [path], config)

    np.testing.assert_allclose(Y[0], frame.grid)


def test_multipath_superposition():
    config = DEBUG_CONFIG
    frame = generate_ofdm_frame(config)

    p1 = PropagationPath(50, 10, gain=1.0)
    p2 = PropagationPath(80, -5, gain=0.5)

    Y1 = apply_single_path(frame.grid, p1, config)
    Y2 = apply_single_path(frame.grid, p2, config)

    Y = apply_channel(frame.grid, [p1, p2], config)

    np.testing.assert_allclose(Y, Y1 + Y2)


def test_received_dimensions():
    config = PAPER_CONFIG
    frame = generate_ofdm_frame(config)

    path = PropagationPath(50, 10)

    Y = apply_channel(frame.grid, [path], config)

    assert Y.shape == (8, 256, 1024)


def test_explicit_matrix_equivalence():
    config = OFDMConfig(M=4, N=8, Nt=3, Nr=2)

    frame = generate_ofdm_frame(config)

    path = PropagationPath(
        range_m=50,
        velocity_mps=10,
        aod_rad=0.2,
        aoa_rad=-0.3,
        gain=0.7 + 0.2j
    )

    X = expand_to_antennas(frame.grid, config, flatten=True)

    Ha = channel_amplitude(path, config)
    Hphi = np.diag(channel_phase_grid(path, config).reshape(-1))

    Y_explicit = Ha @ X @ Hphi
    Y_optimized = apply_channel(frame.grid, [path], config, flatten=True)

    np.testing.assert_allclose(
        Y_optimized,
        Y_explicit,
        atol=1e-12
    )


def test_large_scale_fading():
    F1 = large_scale_fading(20, 30)
    F2 = large_scale_fading(40, 60)

    assert F1 > 0

    np.testing.assert_allclose(
        F2 / F1,
        1 / 16
    )


def test_reproducible_fading():
    f1 = small_scale_fading(rng=np.random.default_rng(42))
    f2 = small_scale_fading(rng=np.random.default_rng(42))

    assert f1 == f2
    assert f1 >= 0


def test_reflected_path():
    path = create_reflected_path(
        r1_m=20,
        r2_m=30,
        velocity_mps=10,
        rng=np.random.default_rng(42)
    )

    assert path.range_m == 50
    assert path.velocity_mps == 10
    assert path.gain > 0


def test_default_transmit_weights():
    config = OFDMConfig(M=4, N=8, Nt=8, Nr=2)
    frame = generate_ofdm_frame(config)
    path = PropagationPath(50, 10)

    Y_default = apply_channel(frame.grid, [path], config)
    Y_explicit = apply_channel(frame.grid, [path], config, w=np.ones(config.Nt))

    np.testing.assert_allclose(Y_default, Y_explicit)


def test_normalized_transmit_weights():
    config = OFDMConfig(M=4, N=8, Nt=8, Nr=2)
    frame = generate_ofdm_frame(config)

    paths = [
        PropagationPath(50, 10, gain=1.0),
        PropagationPath(80, -5, gain=0.5)
    ]

    w = np.ones(config.Nt) / np.sqrt(config.Nt)

    Y_default = apply_channel(frame.grid, paths, config)
    Y_normalized = apply_channel(frame.grid, paths, config, w=w)

    np.testing.assert_allclose(
        Y_normalized,
        Y_default / np.sqrt(config.Nt)
    )


def test_invalid_transmit_weights():
    config = OFDMConfig(M=4, N=8, Nt=8, Nr=2)
    frame = generate_ofdm_frame(config)
    path = PropagationPath(50, 10)
    invalid_w = np.ones(4)

    with pytest.raises(ValueError):
        apply_channel(
            frame.grid,
            [path],
            config,
            w=invalid_w
        )


def test_weighted_matrix_equivalence():
    config = OFDMConfig(M=4, N=8, Nt=3, Nr=2)
    frame = generate_ofdm_frame(config)

    path = PropagationPath(
        range_m=50,
        velocity_mps=10,
        aod_rad=0.2,
        aoa_rad=-0.3,
        gain=0.7 + 0.2j
    )

    w = np.array([1, 1j, -1], dtype=np.complex128)
    w /= np.linalg.norm(w)

    X = w[:, None] * frame.grid.reshape(1, -1)

    Ha = channel_amplitude(path, config)
    Hphi = np.diag(channel_phase_grid(path, config).reshape(-1))

    Y_explicit = Ha @ X @ Hphi
    Y_optimized = apply_channel(frame.grid, [path], config, flatten=True, w=w)

    np.testing.assert_allclose(
        Y_optimized,
        Y_explicit,
        atol=1e-12
    )
    