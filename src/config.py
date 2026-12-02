from dataclasses import dataclass

@dataclass(frozen=True)
class OFDMConfig:
    c: float = 3e8

    M: int = 256
    N: int = 1024

    Nt: int = 8
    Nr: int = 8

    fc: float = 4e9
    delta_f: float = 1.2e5

    cp_ratio: float = 0.25

    modulation_order: int = 16
    pilot_interval: int = 14
    pilot_seed: int = 42

    def __post_init__(self):
        if min(self.M, self.N, self.Nt, self.Nr, self.pilot_interval) <= 0:
            raise ValueError("Dimensions must be positive")
        
        if self.modulation_order != 16:
            raise ValueError("Only 16-QAM is supported")
        
        if self.fc <= 0 or self.delta_f <= 0:
            raise ValueError("Frequencies must be positive")
        
        if self.cp_ratio < 0:
            raise ValueError("Cyclic prefix ratio cannot be negative")
        
        if self.c <= 0:
            raise ValueError("Speed of light must be positive")
        
    @property
    def Tp(self):
        return 1 / self.delta_f
    
    @property
    def Tc(self):
        return self.cp_ratio * self.Tp
        
    @property
    def T(self):
        return self.Tp + self.Tc
    
    @property
    def bandwidth(self):
        return self.N * self.delta_f
    
    @property
    def bits_per_symbol(self):
        return 4
    
    @property
    def frame_duration(self):
        return self.M * self.T
    
    @property
    def wavelength(self):
        return self.c / self.fc

    @property
    def antenna_spacing(self):
        return self.wavelength / 2
    
PAPER_CONFIG = OFDMConfig()
DEBUG_CONFIG = OFDMConfig(M=32, N=64, Nt=1, Nr=1)
