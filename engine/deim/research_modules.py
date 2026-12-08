"""Named research modules reproducing the DEIM0609 experiments.

Reuse the existing operators so that padding, activations, residuals and
state_dict keys match the old implementations.
"""

from ..extre_module.custom_nn.module.DWR import DWR
from ..extre_module.custom_nn.upsample.eucb_sc import EUCB_SC
from ..extre_module.ultralytics_nn.block import C3k2_Block


class MSC2f(C3k2_Block):
    """Multi-Scale Context C2f Module (MS-C2f), implemented as C3k2 + DWR."""

    def __init__(self, c1, c2, n=1):
        # DEIM0609 did not pass the encoder's expansion into C3k2_Block.
        super().__init__(c1, c2, module=DWR, n=n, c3k=True, e=0.5)


class ESCUB(EUCB_SC):
    """Efficient channel-shift upsampling; identical to the original EUCB_SC."""
