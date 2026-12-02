import pytest
import numpy as np

from src.modulation import qam16_demodulate

from src.config import (
    OFDMConfig,
    PAPER_CONFIG,
    DEBUG_CONFIG,
)

from src.ofdm import (
    get_pilot_indices,
    get_data_indices,
    generate_pilots,
    generate_ofdm_frame,
    expand_to_antennas,
)


def test_paper_configuration():
    config = PAPER_CONFIG

    assert config.M == 256
    assert config.N == 1024
    assert config.Nt == 8
    assert config.Nr == 8

    assert np.isclose(config.bandwidth, 1.2288e8)
    assert np.isclose(config.Tp, 1 / 1.2e5)
    assert np.isclose(config.Tc, 0.25 / 1.2e5)
    assert np.isclose(config.T, 1.25 / 1.2e5)


def test_ofdm_timing():
    config = OFDMConfig(delta_f=6e4)

    assert np.isclose(config.Tp * config.delta_f, 1.0)
    assert np.isclose(config.Tc / config.Tp, 0.25)
    assert np.isclose(config.T, config.Tp + config.Tc)


def test_pilot_indices():
    indices = get_pilot_indices(PAPER_CONFIG)

    assert len(indices) == 19
    assert indices[0] == 0
    assert indices[-1] == 252

    assert np.all(np.diff(indices) == 14)


def test_pilot_data_partition():
    config = PAPER_CONFIG
    pilots = get_pilot_indices(config)
    data = get_data_indices(config)

    assert np.intersect1d(pilots, data).size == 0

    np.testing.assert_array_equal(
        np.sort(np.concatenate([pilots, data])),
        np.arange(config.M)
    )


def test_fixed_pilots():
    config = DEBUG_CONFIG
    pilots1 = generate_pilots(config)
    pilots2 = generate_pilots(config)

    np.testing.assert_array_equal(
        pilots1,
        pilots2
    )


def test_frame_dimensions():
    frame = generate_ofdm_frame(PAPER_CONFIG)

    assert frame.grid.shape == (256, 1_024)
    assert frame.pilots.shape == (19, 1_024)
    assert frame.data.shape == (237, 1_024)
    assert frame.data_bits.size == 970_752


def test_pilots_fixed_data_random():
    frame1 = generate_ofdm_frame(DEBUG_CONFIG)
    frame2 = generate_ofdm_frame(DEBUG_CONFIG)

    np.testing.assert_array_equal(
        frame1.pilots,
        frame2.pilots
    )

    assert not np.array_equal(
        frame1.data_bits,
        frame2.data_bits
    )


def test_reproducible_frame():
    frame1 = generate_ofdm_frame(
        DEBUG_CONFIG, 
        rng=np.random.default_rng(42)
    )

    frame2 = generate_ofdm_frame(
        DEBUG_CONFIG,
        rng=np.random.default_rng(42)
    )

    np.testing.assert_array_equal(
        frame1.grid,
        frame2.grid
    )


def test_noiseless_data_recovery():
    frame = generate_ofdm_frame(DEBUG_CONFIG)

    recovered_bits = qam16_demodulate(frame.data.reshape(-1))

    np.testing.assert_array_equal(
        recovered_bits,
        frame.data_bits
    )


def test_multiple_antennas():
    frame = generate_ofdm_frame(PAPER_CONFIG)

    tx_grid = expand_to_antennas(
        frame.grid,
        PAPER_CONFIG
    )

    assert tx_grid.shape == (8, 256, 1_024)

    for antenna in range(8):
        np.testing.assert_array_equal(
            tx_grid[antenna],
            frame.grid
        )


def test_flatten_tx_matrix():
    frame = generate_ofdm_frame(PAPER_CONFIG)

    tx_grid_flat = expand_to_antennas(
        frame.grid,
        PAPER_CONFIG,
        flatten=True
    )

    assert tx_grid_flat.shape == (8, 262_144)

    np.testing.assert_array_equal(
        tx_grid_flat[0],
        frame.grid.reshape(-1)
    )


def test_invalid_grid_dimensions():
    grid = np.zeros((10, 10))

    with pytest.raises(ValueError):
        expand_to_antennas(grid, PAPER_CONFIG)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        OFDMConfig(M=0)
