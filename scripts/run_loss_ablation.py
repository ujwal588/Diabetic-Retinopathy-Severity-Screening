"""Paired one-epoch APTOS validation comparison for class-loss weighting."""
import argparse, csv, json, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.pipeline import Fundus, load_model, manifest, CLASSES

def main():
    baseline=ROOT/"artifacts/checkpoints/best_model_pre_tuning.pt"
    if not baseline.is_file(): raise FileNotFoundError("Missing best_model_pre_tuning.pt; restore the preserved APTOS baseline first.")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _,base=load_model(baseline,device); cfg=dict(base["config"]); cfg["data_dir"]="data/aptos"; seed=int(base["seed"])
    rows=manifest(float(cfg["validation_fraction"]),seed,save=False,cfg=cfg)
    train_rows=rows.loc[rows.split=="train"].reset_index(drop=True); val_rows=rows.loc[rows.split=="validation"].reset_index(drop=True)
    counts=train_rows.label.value_counts().reindex(range(5),fill_value=0).to_numpy()
    weighted=torch.tensor(np.sqrt(counts.sum()/counts),dtype=torch.float32,device=device); weighted/=weighted.mean()
    records=[]; checkpoints=ROOT/"artifacts/checkpoints"; reports=ROOT/"reports"
    for mode in ("inverse_sqrt","none"):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        train_loader=DataLoader(Fundus(train_rows,int(cfg["image_size"]),True),batch_size=int(cfg["batch_size"]),shuffle=True,num_workers=0,pin_memory=device.type=="cuda")
        val_loader=DataLoader(Fundus(val_rows,int(cfg["image_size"]),False),batch_size=int(cfg["batch_size"]),shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
        net,_=load_model(baseline,device); net.train()
        criterion=nn.CrossEntropyLoss(weight=weighted if mode=="inverse_sqrt" else None)
        optimizer=torch.optim.AdamW(net.parameters(),lr=float(cfg["learning_rate"]),weight_decay=float(cfg["weight_decay"]))
        for x,y,_ in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True); loss=criterion(net(x),y); loss.backward(); optimizer.step()
        net.eval(); truth=[]; pred=[]; loss_total=0; n=0; recalls=[]
        with torch.inference_mode():
            for x,y,_ in val_loader:
                x,y=x.to(device),y.to(device); logits=net(x); loss_total+=criterion(logits,y).item()*len(y); n+=len(y); truth.extend(y.cpu().tolist()); pred.extend(logits.argmax(1).cpu().tolist())
        ckpt_name=f"aptos_loss_{mode}.pt"; out=checkpoints/ckpt_name
        torch.save({"model_state":net.state_dict(),"config":cfg,"seed":seed,"loss_weighting":mode,"best_validation_loss":loss_total/n},out)
        truth=np.asarray(truth); pred=np.asarray(pred)
        recalls=[float(np.mean(pred[truth==k]==k)) if np.any(truth==k) else 0.0 for k in range(5)]
        records.append({"loss_weighting":mode,"checkpoint":ckpt_name,"n_validation":len(truth),"validation_accuracy":float(accuracy_score(truth,pred)),"validation_macro_f1":float(f1_score(truth,pred,average="macro",zero_division=0)),"validation_qwk":float(cohen_kappa_score(truth,pred,weights="quadratic")),**{f"recall_{k}_{CLASSES[k]}":recalls[k] for k in range(5)}})
        print(f"{mode}: validation accuracy={records[-1]['validation_accuracy']:.4f}; Macro-F1={records[-1]['validation_macro_f1']:.4f}; QWK={records[-1]['validation_qwk']:.4f}",flush=True)
    records.sort(key=lambda r:(r["validation_macro_f1"],r["validation_qwk"],r["validation_accuracy"]),reverse=True)
    with (reports/"loss_weighting_ablation_aptos.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    chosen=records[0]
    selection={"dataset":"APTOS 2019","method":"baseline-only loss-weighting ablation: same pre-tuning checkpoint, original optimizer settings (learning rate 0.0003, weight decay 0.0001), one additional epoch per candidate","selection_metric":"validation Macro-F1; tie-break QWK then accuracy","test_used_for_selection":False,"scope":"This identifies the better loss method at the original optimizer settings only; it does not make the final joint optimizer/loss selection.","winner_at_baseline_optimizer":chosen,"candidates":records}
    (reports/"loss_weighting_ablation_aptos.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    print("Better loss method at the baseline optimizer settings:",chosen["loss_weighting"],flush=True)
if __name__=="__main__": main()
