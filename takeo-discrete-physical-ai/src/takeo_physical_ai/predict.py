import argparse
import numpy as np
import torch
from .model import PhysicalPredictor

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="artifacts/physical_ai.pt")
    p.add_argument("--steps",type=int,default=16); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    model=PhysicalPredictor(ck["hidden_size"],ck.get("arch","v1")); model.load_state_dict(ck["model"]); model.eval()
    dt=.025; theta=.35; omega=0.; seq=[]
    for _ in range(a.steps):
        seq.append([theta,omega,0.,0.]); theta,omega=theta+dt*omega,omega+dt*(-np.sin(theta)-.035*omega)
    with torch.no_grad(): pred=model(torch.tensor([seq],dtype=torch.float32))[0].numpy()
    print("last observed:",seq[-1]); print("predicted next:",pred)
if __name__=="__main__": main()
