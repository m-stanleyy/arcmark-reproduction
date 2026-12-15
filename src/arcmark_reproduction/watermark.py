from .config import ArcMarkConfig
import numpy as np
from . import encoder

class ArcMark:

    def __init__(
        self,
        config: ArcMarkConfig,
        key: int,
    ) -> None:
        self.config = config
        self.key = key
        self.m = None

    def add_message(self):
        ''' add the message to be encoded '''
        bits = np.array([0,1,0,1], dtype=np.uint8)
        if len(bits) != self.config.message_bits:
            raise ValueError("Message bit-width (k) != config message_bits.")
        self.m = bits
        
    def _encode(self):
        if self.m is None:
            raise ValueError("A message has not yet been added to be encoded.")

        z_t = encoder.encode_message(self.m, 
                                      np.array([0, 20, 0, 11], dtype=np.int64),
                                      5, 
                                      self.config.p,
                                      self.config.r,
                                      self.config.phi,
                                      )
        
        return z_t