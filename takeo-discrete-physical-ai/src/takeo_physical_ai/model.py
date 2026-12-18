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
    """Gated complex recurrent cell with difference inputs and residual readout.

    Inputs at each step are the complex-packed state and its (scaled)
    step-to-step difference, which exposes velocity-like information that
    identifies the underlying dynamics.  The readout predicts a correction to linear extrapolation
    (last state plus last step change), so training starts near a strong
    physics baseline instead of predicting the absolute state from scratch.
    """
    def __init__(self, hidden_size=48):
        super().__init__(); self.hidden_size=hidden_size
        scale=hidden_size**-.5
        self.wx=nn.Parameter(torch.randn(4,hidden_size,dtype=torch.cfloat)*scale)
        self.wh=nn.Parameter(torch.randn(hidden_size,hidden_size,dtype=torch.cfloat)*scale)
        self.b=nn.Parameter(torch.zeros(hidden_size,dtype=torch.cfloat))
        self.wgx=nn.Parameter(torch.randn(8,hidden_size)*scale)
        self.wgh=nn.Parameter(torch.randn(hidden_size,hidden_size)*scale)
        self.bg=nn.Parameter(torch.zeros(hidden_size))
        self.wo=nn.Parameter(torch.randn(hidden_size,2,dtype=torch.cfloat)*scale*0.1)
        self.bo=nn.Parameter(torch.zeros(2,dtype=torch.cfloat))
    def forward(self,sequence):
        z=pack_complex(sequence)
        dz=torch.zeros_like(z); dz[:,1:]= (z[:,1:]-z[:,:-1])*10.0
        inp=torch.cat((z,dz),dim=-1)                       # (B,T,4) complex
        inp_real=torch.cat((sequence,torch.cat((torch.zeros_like(sequence[:,:1]),(sequence[:,1:]-sequence[:,:-1])*10.0),dim=1)),dim=-1)
        h=torch.zeros(sequence.shape[0],self.hidden_size,dtype=torch.cfloat,device=sequence.device)
        for t in range(z.shape[1]):
            cand=torch.tanh(inp[:,t]@self.wx+h@self.wh+self.b)
            gate=torch.sigmoid(inp_real[:,t]@self.wgx+h.real@self.wgh+self.bg)
            h=(1-gate)*h+gate*cand
        delta=unpack_complex(h@self.wo+self.bo)
        return sequence[:,-1]+(sequence[:,-1]-sequence[:,-2])+0.5*delta

class ComplexStateCellV2(nn.Module):
    """V2 gated complex recurrent cell.

    Adds second-difference (acceleration-like) inputs, separate update and
    reset gates driven by the real inputs plus both parts of the complex
    hidden state, and a real MLP readout alongside the complex readout.
    Like V1 it predicts a correction to linear extrapolation.
    """
    def __init__(self, hidden_size=64):
        super().__init__(); self.hidden_size=hidden_size; H=hidden_size; s=H**-.5
        self.wx=nn.Parameter(torch.randn(6,H,dtype=torch.cfloat)*s)
        self.wh=nn.Parameter(torch.randn(H,H,dtype=torch.cfloat)*s)
        self.b=nn.Parameter(torch.zeros(H,dtype=torch.cfloat))
        # real gates (update, reset, spare) from real inputs + h.real/h.imag
        self.wgx=nn.Parameter(torch.randn(12,3*H)*s)
        self.wgh=nn.Parameter(torch.randn(2*H,3*H)*s)
        self.bg=nn.Parameter(torch.zeros(3*H))
        self.wo=nn.Parameter(torch.randn(H,2,dtype=torch.cfloat)*s*0.1)
        self.bo=nn.Parameter(torch.zeros(2,dtype=torch.cfloat))
        self.readout=nn.Sequential(nn.Linear(2*H+4,H),nn.GELU(),nn.Linear(H,4))
        nn.init.zeros_(self.readout[-1].weight); nn.init.zeros_(self.readout[-1].bias)
    def forward(self,sequence):
        z=pack_complex(sequence)
        dz=torch.zeros_like(z); dz[:,1:]=(z[:,1:]-z[:,:-1])*10.0
        ddz=torch.zeros_like(z); ddz[:,2:]=(z[:,2:]-2*z[:,1:-1]+z[:,:-2])*50.0
        inp=torch.cat((z,dz,ddz),dim=-1)
        d1=torch.cat((torch.zeros_like(sequence[:,:1]),(sequence[:,1:]-sequence[:,:-1])*10.0),dim=1)
        d2=torch.zeros_like(sequence); d2[:,2:]=(sequence[:,2:]-2*sequence[:,1:-1]+sequence[:,:-2])*50.0
        inp_real=torch.cat((sequence,d1,d2),dim=-1)
        H=self.hidden_size
        h=torch.zeros(sequence.shape[0],H,dtype=torch.cfloat,device=sequence.device)
        for t in range(z.shape[1]):
            gates=torch.sigmoid(inp_real[:,t]@self.wgx+torch.cat((h.real,h.imag),dim=-1)@self.wgh+self.bg)
            upd,rst=gates[:,:H],gates[:,H:2*H]
            cand=torch.tanh(inp[:,t]@self.wx+(rst*h)@self.wh+self.b)
            h=(1-upd)*h+upd*cand
        delta=unpack_complex(h@self.wo+self.bo)
        last_diff=(sequence[:,-1]-sequence[:,-2])*10.0
        delta=delta+self.readout(torch.cat((h.real,h.imag,last_diff),dim=-1))
        return sequence[:,-1]+(sequence[:,-1]-sequence[:,-2])+0.5*delta

class PhysicalPredictor(nn.Module):
    def __init__(self,hidden_size=64,arch="v2"):
        super().__init__(); self.arch=arch
        self.cell=ComplexStateCellV2(hidden_size) if arch=="v2" else ComplexStateCell(hidden_size)
    def forward(self,x): return self.cell(x)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
