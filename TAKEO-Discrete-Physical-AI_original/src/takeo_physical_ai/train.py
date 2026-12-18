import argparse,json
from pathlib import Path
import torch
from torch import nn
from .data import build_loaders
from .model import PhysicalPredictor,count_parameters

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=12); p.add_argument("--trajectories",type=int,default=300)
    p.add_argument("--steps",type=int,default=160); p.add_argument("--window",type=int,default=16)
    p.add_argument("--hidden",type=int,default=32); p.add_argument("--seed",type=int,default=7)
    p.add_argument("--out",default="artifacts/physical_ai.pt"); a=p.parse_args()
    torch.manual_seed(a.seed); device="cuda" if torch.cuda.is_available() else "cpu"
    tr,te=build_loaders(a.trajectories,a.steps,a.window,seed=a.seed)
    model=PhysicalPredictor(a.hidden).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    loss_fn=nn.MSELoss(); history=[]
    for epoch in range(a.epochs):
        model.train(); total=0.
        for x,y in tr:
            x=x.to(device); y=y.to(device); opt.zero_grad()
            loss=loss_fn(model(x),y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=loss.item()*len(x)
        train_loss=total/len(tr.dataset); model.eval(); val=0.
        with torch.no_grad():
            for x,y in te: val+=loss_fn(model(x.to(device)),y.to(device)).item()*len(x)
        val/=max(1,len(te.dataset))
        history.append({"epoch":epoch+1,"train_mse":train_loss,"validation_mse":val})
        print(f"epoch {epoch+1}/{a.epochs}: train={train_loss:.6f} val={val:.6f}")
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"hidden_size":a.hidden,"window":a.window,"history":history},out)
    out.with_suffix(".metrics.json").write_text(json.dumps({"parameters":count_parameters(model),"history":history},indent=2))
    print("saved",out)
if __name__=="__main__": main()
