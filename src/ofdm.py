import numpy as np
from dataclasses import dataclass
from src.config import OFDMConfig, PAPER_CONFIG
from src.modulation import generate_bits, qam16_modulate


@dataclass
class OFDMFrame:
    grid: np.ndarray
    data_bits: np.ndarray
    pilot_indices: np.ndarray
    data_indices: np.ndarray

    @property
    def pilots(self):
        return self.grid[self.pilot_indices, :]
    
    @property
    def data(self):
        return self.grid[self.data_indices, :]


def get_pilot_indices(config: OFDMConfig):
    return np.arange(
        0, 
        config.M, 
        config.pilot_interval
    )


def get_data_indices(config: OFDMConfig):
    return np.setdiff1d(
        np.arange(config.M), 
        get_pilot_indices(config)
    )


def generate_pilots(config: OFDMConfig):
    pilot_indices = get_pilot_indices(config)

    num_pilots = len(pilot_indices)
    num_pilot_bits = num_pilots * config.N * config.bits_per_symbol

    pilot_rng = np.random.default_rng(config.pilot_seed)

    pilot_bits = generate_bits(
        num_pilot_bits, 
        rng=pilot_rng
    )

    pilot_symbols = qam16_modulate(pilot_bits)

    return pilot_symbols.reshape(
        num_pilots, 
        config.N
    )


def generate_ofdm_frame(
    config: OFDMConfig = PAPER_CONFIG, 
    rng=None
):
    if rng is None:
        rng = np.random.default_rng()

    pilot_indices = get_pilot_indices(config)
    data_indices = get_data_indices(config)

    pilots = generate_pilots(config)

    num_data_bits = len(data_indices) * config.N * config.bits_per_symbol

    data_bits = generate_bits(
        num_data_bits, 
        rng=rng
    )

    data_symbols = qam16_modulate(data_bits).reshape(
        len(data_indices), 
        config.N
    )

    grid = np.zeros(
        (config.M, config.N), 
        dtype=np.complex128
    )

    grid[pilot_indices, :] = pilots
    grid[data_indices, :] = data_symbols

    return OFDMFrame(
        grid=grid,
        data_bits=data_bits,
        pilot_indices=pilot_indices,
        data_indices=data_indices
    )


def expand_to_antennas(
    grid: np.ndarray,
    config: OFDMConfig = PAPER_CONFIG,
    flatten=False
):
    if grid.shape != (config.M, config.N):
        raise ValueError("Grid dimensions do not match configuration")
    
    tx_grid = np.broadcast_to(
        grid[None, :, :],
        (config.Nt, config.M, config.N)
    )

    if flatten:
        return tx_grid.reshape(
            config.Nt,
            config.M * config.N
        )
    
    return tx_grid
