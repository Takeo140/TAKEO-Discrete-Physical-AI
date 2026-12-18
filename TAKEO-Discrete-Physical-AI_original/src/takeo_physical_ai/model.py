import torch
from torch import nn

def pack_complex(x):
    if x.shape[-1] != 4: raise ValueError("state must have 4 real coordinates")
    a=torch.complex(x[...,0],x[...,1]).unsqueeze(-1)
    b=torch.complex(x[...,2],x[...,3]).unsqueeze(-1)
    return torch.cat((a,b),dim=-1)

def unpack_complex(z):
    return torch.stack((z.real[...,0],z.imag[...,0],z.real[...,1],z.imag[...,1]),dim=-1)

class ComplexStateCell(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__(); self.hidden_size=hidden_size
        scale=hidden_size**-.5
        self.wx=nn.Parameter(torch.randn(2,hidden_size,dtype=torch.cfloat)*scale)
        self.wh=nn.Parameter(torch.randn(hidden_size,hidden_size,dtype=torch.cfloat)*scale)
        self.b=nn.Parameter(torch.zeros(hidden_size,dtype=torch.cfloat))
        self.wo=nn.Parameter(torch.randn(hidden_size,2,dtype=torch.cfloat)*scale)
        self.bo=nn.Parameter(torch.zeros(2,dtype=torch.cfloat))
    def forward(self,sequence):
        z=pack_complex(sequence)
        h=torch.zeros(sequence.shape[0],self.hidden_size,dtype=torch.cfloat,device=sequence.device)
        for t in range(z.shape[1]):
            h=torch.tanh(z[:,t]@self.wx+h@self.wh+self.b)
        return unpack_complex(h@self.wo+self.bo)

class PhysicalPredictor(nn.Module):
    def __init__(self,hidden_size=32):
        super().__init__(); self.cell=ComplexStateCell(hidden_size)
    def forward(self,x): return self.cell(x)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
