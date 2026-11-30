"""Run/reuse the documented small APTOS validation search; never select on test data."""
import csv, json, random, shutil, sys
from pathlib import Path
import numpy as np
import torch, yaml
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.pipeline import Fundus, load_model, manifest

# Fifteen practical candidates: six weighted settings already screened, plus a
# compact 3x3 unweighted learning-rate/weight-decay grid.
CANDIDATES=[
 ("baseline_lr0.0003_wd0.0001",3e-4,1e-4,"inverse_sqrt","tuned_candidate_baseline.pt"),
 ("weighted_lr0.0001_wd0.0001",1e-4,1e-4,"inverse_sqrt","tuned_candidate_lr_1e-4.pt"),
 ("weighted_lr0.00001_wd0.0001",1e-5,1e-4,"inverse_sqrt","tuned_candidate_lr_1e-5.pt"),
 ("weighted_lr0.00003_wd0.0001",3e-5,1e-4,"inverse_sqrt","tuned_candidate_lr_3e-5.pt"),
 ("weighted_lr0.00003_wd0.00001",3e-5,1e-5,"inverse_sqrt","tuned_candidate_wd_1e-5.pt"),
 ("weighted_lr0.00003_wd0.001",3e-5,1e-3,"inverse_sqrt","tuned_candidate_wd_1e-3.pt"),
]+[(f"lr{lr:g}_wd{wd:g}",lr,wd,"none",f"grid_lr{lr:g}_wd{wd:g}.pt") for lr in (1e-5,3e-5,1e-4) for wd in (1e-5,1e-4,1e-3)]

def main():
    ckpts=ROOT/"artifacts/checkpoints"; reports=ROOT/"reports"
    base_path=ckpts/"best_model_pre_tuning.pt"
    if not base_path.is_file(): raise FileNotFoundError(f"Missing preserved starting checkpoint: {base_path}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(min(4,torch.get_num_threads()))
    _,base=load_model(base_path,device); cfg=dict(base["config"]); cfg["data_dir"]="data/aptos"; seed=int(base["seed"])
    rows=manifest(float(cfg["validation_fraction"]),seed,save=False,cfg=cfg)
    tr=rows.loc[rows.split=="train"].reset_index(drop=True); va=rows.loc[rows.split=="validation"].reset_index(drop=True)
    saved_path=reports/"hyperparameter_search.json"; saved={}
    if saved_path.is_file():
        try: saved={x["candidate"]:x for x in json.loads(saved_path.read_text(encoding="utf-8"))["candidates"]}
        except (KeyError,ValueError,json.JSONDecodeError): saved={}
    counts=tr.label.value_counts().reindex(range(5),fill_value=0).to_numpy()
    weights=torch.tensor(np.sqrt(counts.sum()/counts),dtype=torch.float32,device=device); weights/=weights.mean()
    records=[]
    for name,lr,wd,mode,checkpoint_name in CANDIDATES:
        dest=ckpts/checkpoint_name
        if name in saved and dest.is_file():
            rec=dict(saved[name]); records.append(rec); print(f"Reused {name}: validation Macro-F1={rec['validation_macro_f1']:.4f}",flush=True); continue
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        tl=DataLoader(Fundus(tr,int(cfg["image_size"]),True),batch_size=int(cfg["batch_size"]),shuffle=True,num_workers=0,pin_memory=device.type=="cuda")
        vl=DataLoader(Fundus(va,int(cfg["image_size"]),False),batch_size=int(cfg["batch_size"]),shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
        net,_=load_model(base_path,device); net.train(); loss_fn=nn.CrossEntropyLoss(weight=weights if mode=="inverse_sqrt" else None); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
        for x,y,_ in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(net(x),y); loss.backward(); opt.step()
        net.eval(); truth=[]; pred=[]; vsum=vn=0
        with torch.inference_mode():
            for x,y,_ in vl:
                x,y=x.to(device),y.to(device); z=net(x); vsum+=loss_fn(z,y).item()*len(y); vn+=len(y); truth.extend(y.cpu().tolist()); pred.extend(z.argmax(1).cpu().tolist())
        torch.save({"model_state":net.state_dict(),"config":dict(cfg,learning_rate=lr,weight_decay=wd,loss_weighting=mode),"seed":seed,"loss_weighting":mode,"best_validation_loss":vsum/vn},dest)
        rec={"candidate":name,"learning_rate":lr,"weight_decay":wd,"loss_weighting":mode,"additional_epochs":1,"validation_accuracy":float(accuracy_score(truth,pred)),"validation_macro_f1":float(f1_score(truth,pred,average="macro",zero_division=0)),"validation_qwk":float(cohen_kappa_score(truth,pred,weights="quadratic")),"validation_loss":vsum/vn}
        records.append(rec); print(f"{name}: Macro-F1={rec['validation_macro_f1']:.4f}",flush=True)
    records.sort(key=lambda r:(r["validation_macro_f1"],r["validation_qwk"],r["validation_accuracy"]),reverse=True)
    winner=records[0]; selected=dict(cfg,learning_rate=winner["learning_rate"],weight_decay=winner["weight_decay"],loss_weighting=winner["loss_weighting"])
    info={"dataset":"APTOS 2019","method":"Stepwise search: six inverse-square-root weighted candidates and a 3x3 unweighted learning-rate/weight-decay grid; one continuation epoch per candidate from the same preserved checkpoint","search_space":{"learning_rate":[1e-5,3e-5,1e-4],"weight_decay":[1e-5,1e-4,1e-3],"loss_weighting":["inverse_sqrt","none"]},"fixed":{"seed":seed,"split":"same stratified train/validation/test manifest","image_size":cfg["image_size"],"batch_size":cfg["batch_size"]},"selection_metric":"validation Macro-F1; tie-break quadratic weighted kappa then accuracy","held_out_test_used_for_selection":False,"selected":winner,"candidates":records,"note":"This is stepwise, not a complete 2x3x3 factorial grid. Only listed combinations were tested."}
    saved_path.write_text(json.dumps(info,indent=2),encoding="utf-8")
    fields=list(dict.fromkeys(key for rec in records for key in rec))
    with (reports/"hyperparameter_search.csv").open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
    (ROOT/"configs/aptos.yaml").write_text(yaml.safe_dump(selected,sort_keys=False),encoding="utf-8"); (ROOT/"configs/aptos_tuned.yaml").write_text(yaml.safe_dump(selected,sort_keys=False),encoding="utf-8")
    shutil.copy2(ckpts/winner.get("checkpoint", next((c[4] for c in CANDIDATES if c[0]==winner["candidate"]),"")),ckpts/"best_model.pt")
    print(f"Selected {winner['candidate']} by validation Macro-F1={winner['validation_macro_f1']:.4f}; held-out test was not consulted.",flush=True)

if __name__=="__main__": main()
