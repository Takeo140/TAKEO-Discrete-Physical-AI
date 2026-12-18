import torch
from torch.utils.data import Dataset
from .physics import make_dataset

class WindowDataset(Dataset):
    def __init__(self,data,window=16):
        self.data=torch.tensor(data,dtype=torch.float32); self.window=window
        self.indices=[(i,t) for i in range(len(data)) for t in range(window,data.shape[1])]
    def __len__(self): return len(self.indices)
    def __getitem__(self,k):
        i,t=self.indices[k]
        return self.data[i,t-self.window:t],self.data[i,t]

def build_loaders(trajectories=300,steps=160,window=16,batch_size=128,seed=7):
    data=make_dataset(trajectories,steps,seed); split=max(1,int(.8*len(data)))
    train=WindowDataset(data[:split],window); test=WindowDataset(data[split:],window)
    return (torch.utils.data.DataLoader(train,batch_size=batch_size,shuffle=True),
            torch.utils.data.DataLoader(test,batch_size=batch_size))
