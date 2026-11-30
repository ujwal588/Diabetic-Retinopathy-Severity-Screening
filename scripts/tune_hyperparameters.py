"""Validation-only warm-start search for EfficientNet-B0 learning rate and decay."""
import argparse, csv, json, random, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import Fundus, load_model, manifest

TRIALS = [
    (3e-4, 1e-4, "baseline"),
    (1e-4, 1e-4, "lr_1e-4"),
    (3e-5, 1e-4, "lr_3e-5"),
    (1e-5, 1e-4, "lr_1e-5"),
    (3e-5, 1e-5, "wd_1e-5"),
    (3e-5, 1e-3, "wd_1e-3"),
]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--repo",type=Path,required=True); args=ap.parse_args()
    root=args.repo.resolve(); checkpoint_dir=root/"artifacts/checkpoints"; backup_path=checkpoint_dir/"best_model_pre_tuning.pt"; base_path=backup_path if backup_path.is_file() else checkpoint_dir/"best_model.pt"
    if not base_path.is_file(): raise FileNotFoundError(f"Baseline checkpoint missing: {base_path}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    base_net,base_ck=load_model(base_path,device); cfg=dict(base_ck["config"]); cfg["data_dir"]="data/aptos"; seed=int(base_ck["seed"])
    rows=manifest(float(cfg["validation_fraction"]),seed,save=False,cfg=cfg)
    train_rows=rows.loc[rows.split=="train"].reset_index(drop=True)
    val_rows=rows.loc[rows.split=="validation"].reset_index(drop=True)
    train_loader=DataLoader(Fundus(train_rows,int(cfg["image_size"]),True),batch_size=int(cfg["batch_size"]),shuffle=True,num_workers=0,pin_memory=device.type=="cuda")
    val_loader=DataLoader(Fundus(val_rows,int(cfg["image_size"]),False),batch_size=int(cfg["batch_size"]),shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
    counts=train_rows.label.value_counts().reindex(range(5),fill_value=0).to_numpy()
    weights=torch.tensor(np.sqrt(counts.sum()/counts),dtype=torch.float32,device=device); weights/=weights.mean()
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    ckpt_dir=root/"artifacts/checkpoints"; report_dir=root/"reports"; report_dir.mkdir(exist_ok=True)
    records=[]
    print(f"Validation-only warm-start search: {len(TRIALS)} candidates; one additional training epoch each; device={device}; train={len(train_rows)}, validation={len(val_rows)}",flush=True)
    for lr,wd,name in TRIALS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        net,_=load_model(base_path,device); net.train()
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
        total=seen=0
        for x,y,_ in train_loader:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            logits=net(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            total+=loss.item()*len(y); seen+=len(y)
        net.eval(); truths=[]; preds=[]; val_loss=0; val_n=0
        with torch.inference_mode():
            for x,y,_ in val_loader:
                x,y=x.to(device),y.to(device); logits=net(x); loss=loss_fn(logits,y)
                val_loss+=loss.item()*len(y); val_n+=len(y); truths.extend(y.cpu().tolist()); preds.extend(logits.argmax(1).cpu().tolist())
        val_acc=accuracy_score(truths,preds); macro=f1_score(truths,preds,average="macro",zero_division=0); qwk=cohen_kappa_score(truths,preds,weights="quadratic")
        ckpt_name=f"tuned_candidate_{name}.pt"; ckpt_path=ckpt_dir/ckpt_name
        new_cfg=dict(cfg,learning_rate=lr,weight_decay=wd)
        torch.save({"model_state":net.state_dict(),"config":new_cfg,"seed":seed,"loss_weighting":"inverse_sqrt","best_validation_loss":val_loss/val_n},ckpt_path)
        records.append({"candidate":name,"learning_rate":lr,"weight_decay":wd,"additional_epochs":1,"validation_loss":val_loss/val_n,"validation_accuracy":val_acc,"validation_macro_f1":macro,"validation_qwk":qwk})
        print(f"{name}: lr={lr:g}, wd={wd:g}; validation Macro-F1={macro:.4f}, QWK={qwk:.4f}, accuracy={val_acc:.4f}",flush=True)
    records.sort(key=lambda r:(r["validation_macro_f1"],r["validation_qwk"],r["validation_accuracy"]),reverse=True)
    with (report_dir/"hyperparameter_search.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    winner=records[0]; selected_cfg=dict(cfg,learning_rate=winner["learning_rate"],weight_decay=winner["weight_decay"])
    (root/"configs/aptos_tuned.yaml").write_text(__import__("yaml").safe_dump(selected_cfg,sort_keys=False),encoding="utf-8")
    (report_dir/"hyperparameter_search.json").write_text(json.dumps({"method":"six-candidate warm-start search","search_space":{"learning_rate":[1e-5,3e-5,1e-4,3e-4],"weight_decay":[1e-5,1e-4,1e-3]},"selection_metric":"validation Macro-F1, with QWK then accuracy as tie-breaks","candidate_training":"each candidate started from the same baseline checkpoint and received one additional epoch on the training split","class_weighting":"inverse-square-root frequency weighted cross-entropy, held fixed","held_out_test_used_for_selection":False,"selected":winner,"candidates":records},indent=2),encoding="utf-8")
    best_ckpt=ckpt_dir/f"tuned_candidate_{winner['candidate']}.pt"
    backup=ckpt_dir/"best_model_pre_tuning.pt"
    if not backup.exists(): shutil.copy2(base_path,backup)
    shutil.copy2(best_ckpt,base_path)
    print(f"Selected: {winner['candidate']} (lr={winner['learning_rate']:g}, weight_decay={winner['weight_decay']:g}); selected checkpoint installed as best_model.pt; original preserved as {backup.name}",flush=True)
    (root/"configs/aptos.yaml").write_text(__import__("yaml").safe_dump(selected_cfg,sort_keys=False),encoding="utf-8")
    return winner

if __name__=="__main__": main()





