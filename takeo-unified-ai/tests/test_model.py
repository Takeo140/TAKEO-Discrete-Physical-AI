import torch
from model import UnifiedPhysicalAI, Ensemble, count_parameters
from physics import make_dataset


def test_forward_shape():
    m = UnifiedPhysicalAI(d=48, layers=3, qlayers=3)
    x = torch.randn(4, 16, 4)
    assert m(x).shape == (4, 4)
    pred, reg = m(x, return_reg=True)
    assert torch.isfinite(pred).all() and torch.isfinite(reg)


def test_ensemble_and_params():
    members = [UnifiedPhysicalAI(d=32, layers=1, qlayers=1) for _ in range(2)]
    ens = Ensemble(members)
    assert ens(torch.randn(2, 16, 4)).shape == (2, 4)
    assert count_parameters(members[0]) > 0


def test_dataset():
    data = make_dataset(10, 160, seed=1)
    assert data.shape == (10, 160, 4)
