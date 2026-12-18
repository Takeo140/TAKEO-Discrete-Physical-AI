import numpy as np,torch
from takeo_physical_ai.physics import simulate,SYSTEMS
from takeo_physical_ai.model import PhysicalPredictor,pack_complex,unpack_complex

def test_complex_pack_roundtrip():
    x=torch.randn(4,4); assert torch.allclose(x,unpack_complex(pack_complex(x)))
def test_simulators_finite():
    for s in SYSTEMS: assert np.isfinite(simulate(s,80,rng=np.random.default_rng(4))).all()
def test_model_gradients():
    m=PhysicalPredictor(8); y=m(torch.randn(3,12,4)); assert y.shape==(3,4)
    y.square().mean().backward(); assert m.cell.wx.grad is not None
