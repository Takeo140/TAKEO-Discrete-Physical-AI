import argparse,copy,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .physics import make_dataset
from .model import PhysicalPredictor,count_parameters

def windows(data,window,stride=2):
    xs=[];ys=[]
    for traj in data:
        for t in range(window,len(traj),stride):
            xs.append(traj[t-window:t]);ys.append(traj[t])
    return torch.tensor(np.array(xs)),torch.tensor(np.array(ys))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=8); p.add_argument("--trajectories",type=int,default=1600)
    p.add_argument("--steps",type=int,default=160); p.add_argument("--window",type=int,default=16)
    p.add_argument("--hidden",type=int,default=64); p.add_argument("--seed",type=int,default=7)
    p.add_argument("--lr",type=float,default=7e-4); p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--arch",default="v2"); p.add_argument("--stride",type=int,default=2)
    p.add_argument("--out",default="artifacts/physical_ai.pt"); a=p.parse_args()
    torch.manual_seed(a.seed); device="cuda" if torch.cuda.is_available() else "cpu"
    data=make_dataset(a.trajectories,a.steps,seed=a.seed)
    split=max(1,int(.8*len(data)))
    xtr,ytr=windows(data[:split],a.window,a.stride); xte,yte=windows(data[split:],a.window,2)
    xtr,ytr,xte,yte=[t.to(device) for t in (xtr,ytr,xte,yte)]
    model=PhysicalPredictor(a.hidden,a.arch).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    steps_per_epoch=(len(xtr)+a.batch-1)//a.batch
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,total_steps=a.epochs*steps_per_epoch,pct_start=0.1)
    loss_fn=nn.MSELoss(); history=[]; best_val=float("inf"); best_state=None
    g=torch.Generator().manual_seed(a.seed)
    for epoch in range(a.epochs):
        model.train(); perm=torch.randperm(len(xtr),generator=g); total=0.
        for i in range(0,len(xtr),a.batch):
            idx=perm[i:i+a.batch]; x,y=xtr[idx],ytr[idx]; opt.zero_grad()
            loss=loss_fn(model(x),y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
            total+=loss.item()*len(x)
        model.eval(); val=0.
        with torch.no_grad():
            for i in range(0,len(xte),4096):
                val+=loss_fn(model(xte[i:i+4096]),yte[i:i+4096]).item()*len(xte[i:i+4096])
        val/=len(xte)
        if val<best_val:
            best_val=val; best_state=copy.deepcopy(model.state_dict())
        history.append({"epoch":epoch+1,"train_mse":total/len(xtr),"validation_mse":val})
        print(f"epoch {epoch+1}/{a.epochs}: train={total/len(xtr):.6f} val={val:.6f}",flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"hidden_size":a.hidden,"window":a.window,"arch":a.arch,"history":history,"best_validation_mse":best_val},out)
    out.with_suffix(".metrics.json").write_text(json.dumps({"arch":a.arch,"parameters":count_parameters(model),"best_validation_mse":best_val,"history":history},indent=2))
    print("saved",out,"best_validation_mse",best_val)
if __name__=="__main__": main()
