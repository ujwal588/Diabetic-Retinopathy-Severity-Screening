"""IDRiD EfficientNet-B0 training, held-out evaluation, inference, and Grad-CAM."""
import argparse, hashlib, json, random
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, cohen_kappa_score

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"B. Disease Grading"
CLASSES=("No DR","Mild","Moderate","Severe","Proliferative DR")

def _read(part):
    pfx="a" if part=="Training" else "b"
    matches=list((DATA/"2. Groundtruths").glob(f"{pfx}.*Labels.csv"))
    if len(matches)!=1: raise FileNotFoundError(f"Expected {part} IDRiD labels in {DATA/'2. Groundtruths'}")
    df=pd.read_csv(matches[0],skipinitialspace=True); df.columns=[str(c).strip() for c in df.columns]
    idc=next((c for c in df if c.lower().startswith("image name")),None)
    lab=next((c for c in df if c.lower()=="retinopathy grade"),None)
    if idc is None or lab is None: raise ValueError(f"Unexpected IDRiD label columns: {list(df.columns)}")
    folder=DATA/"1. Original Images"/("a. Training Set" if part=="Training" else "b. Testing Set")
    out=df[[idc,lab]].rename(columns={idc:"image_id",lab:"label"})
    out.image_id=out.image_id.astype(str).str.strip(); out.label=pd.to_numeric(out.label,errors="raise").astype(int)
    if out.image_id.duplicated().any() or not out.label.between(0,4).all(): raise ValueError("Duplicate IDs or invalid labels")
    out["image_path"]=out.image_id.map(lambda x:str(folder/f"{x}.jpg"))
    missing=[p for p in out.image_path if not Path(p).is_file()]
    if missing: raise FileNotFoundError(f"Missing image: {missing[0]}")
    return out

def _read_aptos(data_dir, cache_size=224):
    src=Path(data_dir)
    csv_path=src/"train.csv"
    img_dir=src/"train_images"
    if not csv_path.is_file() or not img_dir.is_dir():
        raise FileNotFoundError(f"Expected APTOS train.csv and train_images in {src}")
    df=pd.read_csv(csv_path,skipinitialspace=True)
    df.columns=[str(c).strip() for c in df.columns]
    if "id_code" not in df or "diagnosis" not in df:
        raise ValueError(f"Unexpected APTOS label columns: {list(df.columns)}")
    out=df[["id_code","diagnosis"]].rename(columns={"id_code":"image_id","diagnosis":"label"})
    out.image_id=out.image_id.astype(str).str.strip()
    out.label=pd.to_numeric(out.label,errors="raise").astype(int)
    if out.image_id.duplicated().any() or not out.label.between(0,4).all():
        raise ValueError("Duplicate IDs or invalid labels in APTOS train.csv")
    out["source_path"]=out.image_id.map(lambda x:str(img_dir/f"{x}.png"))
    missing=[p for p in out.source_path if not Path(p).is_file()]
    if missing: raise FileNotFoundError(f"Missing image: {missing[0]}")
    cache_dir=ROOT/"data"/f"aptos_cache_letterbox_{cache_size}"
    cache_dir.mkdir(parents=True,exist_ok=True)
    hashes={}; keep=[]; excluded=[]
    for idx,r in enumerate(out.itertuples()):
        h=hashlib.sha256(Path(r.source_path).read_bytes()).hexdigest()
        if h in hashes:
            excluded.append({"image_id":r.image_id,"split":"all","duplicate_of":hashes[h],"duplicate_split":"all"})
            continue
        hashes[h]=r.image_id; keep.append(idx)
    if excluded:
        print(f"Excluded {len(excluded)} exact duplicate image(s) before splitting.")
    out=out.iloc[keep].reset_index(drop=True)
    cached_paths=[]
    created=0
    for r in out.itertuples():
        dst=cache_dir/f"{r.image_id}.png"
        if not dst.is_file():
            with Image.open(r.source_path) as im:
                letterbox(im.convert("RGB"),cache_size).save(dst,format="PNG",optimize=True)
            created+=1
        cached_paths.append(str(dst))
    if created:
        print(f"Cached {created} resized ({cache_size}x{cache_size}) APTOS images in {cache_dir}")
    out["image_path"]=cached_paths
    return out[["image_id","label","image_path"]], excluded

def manifest_aptos(data_dir, val_fraction=.15, test_fraction=.15, seed=42, save=True, calibration_fraction=.20):
    if not 0<val_fraction<1 or not 0<test_fraction<1 or val_fraction+test_fraction>=1:
        raise ValueError("validation_fraction and test_fraction must be in (0,1) and sum to < 1")
    if not 0<=calibration_fraction<1:
        raise ValueError("calibration_fraction must be between 0 and 1")
    split_file=ROOT/"data"/"splits"/"aptos_split.csv"
    source=Path(data_dir)
    source_available=(source/"train.csv").is_file() and (source/"train_images").is_dir()
    saved=None
    excluded=[]
    if split_file.is_file():
        saved=pd.read_csv(split_file)
        saved["image_path"]=saved["image_path"].map(lambda p:str((ROOT/p).resolve()))
        missing=[p for p in saved.image_path if not Path(p).is_file()]
        if missing:
            # A saved split may point at the repository-relative data folder
            # while the real local dataset is configured elsewhere.
            if not source_available:
                raise FileNotFoundError(f"Saved APTOS split references a missing image: {missing[0]}")
            saved=None
    if saved is not None and {"train","validation","test","calibration"}.issubset(set(saved.split)):
        return saved
    if saved is not None and not save:
        # Keep the established validation and test IDs fixed. Carve calibration
        # only from the prior training partition, with a deterministic seed.
        base=saved.copy()
        train_pool=base[base.split=="train"].copy()
        if calibration_fraction:
            tr,cal=train_test_split(train_pool,test_size=calibration_fraction,random_state=seed+1,stratify=train_pool.label)
            tr=tr.copy(); tr["split"]="train"; cal=cal.copy(); cal["split"]="calibration"
            other=base[base.split!="train"]
            return pd.concat([tr,cal,other],ignore_index=True)
        return base
    if saved is not None and save and not source_available:
        base=saved.copy()
        if "calibration" not in set(base.split) and calibration_fraction:
            tr,cal=train_test_split(base[base.split=="train"],test_size=calibration_fraction,random_state=seed+1,stratify=base.loc[base.split=="train","label"])
            tr=tr.copy(); tr["split"]="train"; cal=cal.copy(); cal["split"]="calibration"
            base=pd.concat([tr,cal,base[base.split!="train"]],ignore_index=True)
        result=base
    else:
        unique_df, excluded=_read_aptos(data_dir)
        tr_val, te=train_test_split(unique_df,test_size=test_fraction,random_state=seed,stratify=unique_df.label)
        rel_val=val_fraction/(1.0-test_fraction)
        tr, va=train_test_split(tr_val,test_size=rel_val,random_state=seed,stratify=tr_val.label)
        frames=[]
        for name,frame in (("train",tr),("validation",va),("test",te)):
            f=frame.copy(); f["split"]=name; frames.append(f)
        base=pd.concat(frames,ignore_index=True)
        if calibration_fraction:
            train_pool=base[base.split=="train"]
            tr,cal=train_test_split(train_pool,test_size=calibration_fraction,random_state=seed+1,stratify=train_pool.label)
            tr=tr.copy(); tr["split"]="train"; cal=cal.copy(); cal["split"]="calibration"
            base=pd.concat([tr,cal,base[base.split!="train"]],ignore_index=True)
        result=base
    if save:
        split_file.parent.mkdir(parents=True,exist_ok=True)
        saved=result.sort_values(["split","image_id"]).copy()
        saved["image_path"]=saved["image_path"].map(lambda p:Path(p).resolve().relative_to(ROOT).as_posix())
        saved.to_csv(split_file,index=False)
        pd.DataFrame(excluded,columns=["image_id","split","duplicate_of","duplicate_split"]).to_csv(split_file.parent/"aptos_excluded_exact_duplicates.csv",index=False)
    return result

def manifest(val_fraction=.2,seed=42,save=True,cfg=None):
    if cfg and cfg.get("dataset")=="aptos":
        return manifest_aptos(cfg["data_dir"],float(cfg.get("validation_fraction",val_fraction)),float(cfg.get("test_fraction",0.15)),seed,save=save,calibration_fraction=float(cfg.get("calibration_fraction",.20)))
    if not 0<val_fraction<1: raise ValueError("validation_fraction must be between 0 and 1")
    tv=_read("Training"); test=_read("Testing")
    tr,va=train_test_split(tv,test_size=val_fraction,random_state=seed,stratify=tv.label)
    frames=[]
    for name,frame in (("train",tr),("validation",va),("test",test)):
        frame=frame.copy(); frame["split"]=name; frames.append(frame)
    result=pd.concat(frames,ignore_index=True)
    hashes={}; keep=[]; excluded=[]
    for idx,r in enumerate(result.itertuples()):
        h=hashlib.sha256(Path(r.image_path).read_bytes()).hexdigest()
        if h in hashes:
            prior=hashes[h]
            excluded.append({"image_id":r.image_id,"split":r.split,"duplicate_of":prior[1],"duplicate_split":prior[0]})
            continue
        hashes[h]=(r.split,r.image_id); keep.append(idx)
    if excluded:
        print("Excluded exact duplicate image(s): "+", ".join(f"{x['image_id']} ({x['split']}) duplicates {x['duplicate_of']} ({x['duplicate_split']})" for x in excluded))
    result=result.iloc[keep].reset_index(drop=True)
    if save:
        dest=ROOT/"data"/"splits"/"idrid_split.csv"; dest.parent.mkdir(parents=True,exist_ok=True)
        saved=result.sort_values(["split","image_id"]).copy()
        saved["image_path"]=saved["image_path"].map(lambda p:Path(p).resolve().relative_to(ROOT).as_posix())
        saved.to_csv(dest,index=False)
        pd.DataFrame(excluded,columns=["image_id","split","duplicate_of","duplicate_split"]).to_csv(dest.parent/"excluded_exact_duplicates.csv",index=False)
    return result

def letterbox(image,size,fill=(0,0,0)):
    """Fit the full image into a square without stretching or cropping."""
    fitted=ImageOps.contain(image,(size,size),method=Image.Resampling.LANCZOS)
    canvas=Image.new("RGB",(size,size),fill)
    canvas.paste(fitted,((size-fitted.width)//2,(size-fitted.height)//2))
    return canvas

def transform(size,train,geometry="stretch"):
    if geometry=="letterbox": ops=[transforms.Lambda(lambda image: letterbox(image,size))]
    elif geometry=="stretch": ops=[transforms.Resize((size,size))]
    else: raise ValueError(f"Unknown image geometry: {geometry}")
    if train: ops += [transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(12)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])

class Fundus(Dataset):
    def __init__(self,rows,size,train,geometry="stretch"): self.rows=rows.reset_index(drop=True); self.tf=transform(size,train,geometry)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows.iloc[i]
        try:
            with Image.open(r.image_path) as im: x=self.tf(im.convert("RGB"))
            return x,int(r.label),str(r.image_id)
        except Exception as e: raise RuntimeError(f"Image load failed: {r.image_path}: {e}") from e

def model(pretrained=False):
    net=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    net.classifier[1]=nn.Linear(net.classifier[1].in_features,5)
    return net

def load_model(checkpoint,device):
    ck=torch.load(checkpoint,map_location=device,weights_only=False)
    net=model(False); net.load_state_dict(ck["model_state"]); return net.to(device).eval(),ck

def train(args):
    import yaml
    cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8")); seed=int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows=manifest(float(cfg["validation_fraction"]),seed,cfg=cfg)
    frames={s:rows[rows.split==s].reset_index(drop=True) for s in ("train","validation")}
    for s,f in frames.items(): print(f"{s}: {len(f)}; grades={f.label.value_counts().sort_index().to_dict()}")
    geometry=cfg.get("image_geometry","stretch")
    loaders={s:DataLoader(Fundus(f,int(cfg["image_size"]),s=="train",geometry),batch_size=int(cfg["batch_size"]),shuffle=s=="train",num_workers=0,pin_memory=device.type=="cuda") for s,f in frames.items()}
    net=model(not args.no_pretrained).to(device)
    counts=frames["train"].label.value_counts().reindex(range(5),fill_value=0).to_numpy()
    if (counts==0).any(): raise ValueError(f"Training split misses class: {counts.tolist()}")
    weighting=args.loss_weighting or cfg.get("loss_weighting","inverse_sqrt")
    class_weights=None
    if weighting=="inverse_sqrt":
        class_weights=torch.tensor(np.sqrt(counts.sum()/counts),dtype=torch.float32,device=device); class_weights/=class_weights.mean()
    loss_fn=nn.CrossEntropyLoss(weight=class_weights); opt=torch.optim.AdamW(net.parameters(),lr=float(cfg["learning_rate"]),weight_decay=float(cfg["weight_decay"]))
    out=ROOT/"artifacts"/"checkpoints"; out.mkdir(parents=True,exist_ok=True); best=float("inf"); stale=0; history=[]
    for epoch in range(1,int(cfg["epochs"])+1):
        row={"epoch":epoch}
        for phase in ("train","validation"):
            net.train(phase=="train"); total=correct=n=0
            for x,y,_ in loaders[phase]:
                x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase=="train"):
                    z=net(x); loss=loss_fn(z,y)
                    if phase=="train": loss.backward(); opt.step()
                total+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); n+=len(y)
            row[phase+"_loss"]=total/n; row[phase+"_accuracy"]=correct/n
        history.append(row); print(f"epoch {epoch}: train loss {row['train_loss']:.4f}; val loss {row['validation_loss']:.4f}; val acc {row['validation_accuracy']:.3f}")
        if row["validation_loss"]<best:
            best=row["validation_loss"]; stale=0
            torch.save({"model_state":net.state_dict(),"config":cfg,"seed":seed,"loss_weighting":weighting,"best_validation_loss":best},out/args.checkpoint_name)
        else:
            stale+=1
            if stale>=int(cfg["patience"]): print("Early stopping."); break
    (ROOT/"reports").mkdir(exist_ok=True)
    hist_text=json.dumps(history,indent=2)
    (ROOT/"reports"/f"training_history_{Path(args.checkpoint_name).stem}.json").write_text(hist_text,encoding="utf-8")
    if Path(args.checkpoint_name).stem=="best_model":
        (ROOT/"reports"/"training_history.json").write_text(hist_text,encoding="utf-8")
    print(f"Checkpoint: {out/args.checkpoint_name}\nNext: python demo.py --accuracy")

def evaluate(checkpoint=None, split="test"):
    path=Path(checkpoint or ROOT/"artifacts"/"checkpoints"/"best_model.pt")
    if not path.is_file(): raise FileNotFoundError(f"Train first; missing checkpoint {path}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); net,ck=load_model(path,device); cfg=ck["config"]
    if split not in ("validation","test"): raise ValueError("split must be validation or test")
    rows=manifest(float(cfg["validation_fraction"]),int(ck["seed"]),save=False,cfg=cfg); subset=rows[rows.split==split].reset_index(drop=True)
    loader=DataLoader(Fundus(subset,int(cfg["image_size"]),False,cfg.get("image_geometry","stretch")),batch_size=int(cfg["batch_size"]),shuffle=False,num_workers=0)
    ys=[]; ps=[]; names=[]; probs=[]
    with torch.inference_mode():
        for x,y,n in loader:
            q=net(x.to(device)).softmax(1).cpu().numpy(); probs.extend(q); ps.extend(q.argmax(1)); ys.extend(y.numpy()); names.extend(n)
    y=np.array(ys); p=np.array(ps); cm=confusion_matrix(y,p,labels=np.arange(5))
    rep=classification_report(y,p,labels=np.arange(5),target_names=CLASSES,output_dict=True,zero_division=0)
    ry=y>=2; rp=p>=2; tp=int((ry&rp).sum()); fn=int((ry&~rp).sum()); tn=int((~ry&~rp).sum()); fp=int((~ry&rp).sum())
    ds_name="APTOS 2019" if cfg.get("dataset")=="aptos" else "IDRiD"
    split_name=("held-out test partition" if ds_name=="APTOS 2019" else "official testing set") if split=="test" else "validation partition"
    result={"dataset":ds_name,"split":split_name,"n":len(y),"accuracy":float(accuracy_score(y,p)),
      "macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),"quadratic_weighted_kappa":float(cohen_kappa_score(y,p,weights="quadratic")),
      "confusion_matrix":cm.tolist(),"partition_sizes":{name:int((rows.split==name).sum()) for name in ("train","calibration","validation","test")},"per_class":{c:{k:float(rep[c][k]) for k in ("precision","recall","f1-score","support")} for c in CLASSES},
      "referable_definition":"five-class argmax grades 2-4","referable_sensitivity":tp/(tp+fn) if tp+fn else None,
      "referable_specificity":tn/(tn+fp) if tn+fp else None,"referable_confusion":{"tn":tn,"fp":fp,"fn":fn,"tp":tp}}
    out=ROOT/"reports"; out.mkdir(exist_ok=True)
    prefix="test" if split=="test" else f"validation_{path.stem}"
    (out/f"{prefix}_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    import csv
    with (out/f"{prefix}_predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["image_id","true_grade","predicted_grade",*[f"prob_grade_{i}" for i in range(5)]])
        w.writerows([[names[i],int(y[i]),int(p[i]),*map(float,probs[i])] for i in range(len(y))])
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,6)); ax.imshow(cm,cmap="Blues"); ax.set(xticks=range(5),yticks=range(5),xticklabels=range(5),yticklabels=range(5),xlabel="Predicted grade",ylabel="True grade",title=f"{ds_name} {split} confusion matrix")
    for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
    fig.tight_layout(); fig.savefig(out/f"{prefix}_confusion_matrix.png",dpi=160); plt.close(fig)
    print(json.dumps(result,indent=2)); return result

@lru_cache(maxsize=1)
def calibration_temperature():
    """Read the fitted APTOS temperature; fall back to raw scores if absent."""
    path=ROOT/"reports"/"calibration_metrics.json"
    try:
        value=float(json.loads(path.read_text(encoding="utf-8"))["temperature"])
        return value if np.isfinite(value) and value>0 else 1.0
    except (OSError, ValueError, KeyError, TypeError):
        return 1.0

def predict_image(image,net,cfg,device):
    """Run local inference, Grad-CAM, and an occlusion sensitivity check."""
    image=image.convert("RGB")
    geometry=cfg.get("image_geometry","stretch")
    x=transform(int(cfg["image_size"]),False,geometry)(image).unsqueeze(0).to(device)
    temperature=calibration_temperature() if cfg.get("dataset")=="aptos" else 1.0
    with torch.inference_mode():
        logits=net(x)
        raw_probs=logits.softmax(1)[0].cpu().tolist()
        probs=(logits/temperature).softmax(1)[0].cpu().tolist()
    grade=int(np.argmax(probs)); activations=[]; gradients=[]; layer=net.features[-1]
    handle_a=layer.register_forward_hook(lambda m,i,o:activations.append(o))
    handle_g=layer.register_full_backward_hook(lambda m,gi,go:gradients.append(go[0]))
    try:
        with torch.enable_grad():
            net.zero_grad(set_to_none=True); net(x)[0,grade].backward()
    finally:
        handle_a.remove(); handle_g.remove()
    cam=torch.relu((gradients[-1][0].mean((1,2),keepdim=True)*activations[-1][0]).sum(0))
    box=int(cfg["image_size"])
    cam=torch.nn.functional.interpolate(cam[None,None],size=(box,box),mode="bilinear",align_corners=False)[0,0].detach().cpu().numpy()
    if geometry=="letterbox":
        fitted=ImageOps.contain(image,(box,box),method=Image.Resampling.LANCZOS)
        left=(box-fitted.width)//2; top=(box-fitted.height)//2
        cam=cam[top:top+fitted.height,left:left+fitted.width]
    scale=min(1.0,1200/max(image.size))
    map_size=(max(1,round(image.height*scale)),max(1,round(image.width*scale)))
    cam=np.asarray(Image.fromarray(cam).resize((map_size[1],map_size[0]),Image.Resampling.BILINEAR))
    cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    display_image=image.resize((map_size[1],map_size[0]),Image.Resampling.LANCZOS) if scale<1 else image
    base=np.asarray(display_image).astype(np.float32); heat=np.zeros_like(base); heat[:,:,0]=cam*255
    overlay=(.58*base+.42*heat).clip(0,255).astype("uint8")
    # Occlusion sensitivity: replace overlapping 32x32 regions with normalized
    # channel means (zero), then measure the selected class-probability drop.
    # Mini-batches keep the additional explanation pass bounded in memory.
    size=box; patch=32; stride=24
    starts=list(range(0,max(1,size-patch+1),stride))
    if starts[-1] != size-patch: starts.append(size-patch)
    locations=[(top,left) for top in starts for left in starts]
    batches=[]; batch_locs=[]
    with torch.inference_mode():
        base_score=float((net(x)/temperature).softmax(1)[0,grade].item())
        for offset in range(0,len(locations),16):
            part=locations[offset:offset+16]
            masked=x.expand(len(part),-1,-1,-1).clone()
            for idx,(top,left) in enumerate(part):
                masked[idx,:,top:top+patch,left:left+patch]=0
            scores=(net(masked)/temperature).softmax(1)[:,grade].detach().cpu().numpy()
            batches.extend(np.maximum(0.0,base_score-scores).tolist())
            batch_locs.extend(part)
    occ=np.zeros((size,size),dtype=np.float32); hits=np.zeros_like(occ)
    for score,(top,left) in zip(batches,batch_locs):
        occ[top:top+patch,left:left+patch]+=float(score)
        hits[top:top+patch,left:left+patch]+=1
    occ/=np.maximum(hits,1)
    if float(occ.max())>0: occ/=float(occ.max())
    if geometry=="letterbox":
        fitted=ImageOps.contain(image,(box,box),method=Image.Resampling.LANCZOS)
        left_pad=(box-fitted.width)//2; top_pad=(box-fitted.height)//2
        occ=occ[top_pad:top_pad+fitted.height,left_pad:left_pad+fitted.width]
    occ=np.asarray(Image.fromarray(occ).resize((map_size[1],map_size[0]),Image.Resampling.BILINEAR)).clip(0,1)
    occ_base=np.asarray(display_image).astype(np.float32); occ_heat=np.zeros_like(occ_base)
    occ_heat[:,:,2]=occ*255
    occ_overlay=(.58*occ_base+.42*occ_heat).clip(0,255).astype("uint8")
    return {"grade":grade,"class_name":CLASSES[grade],"probabilities":probs,"raw_probabilities":raw_probs,"calibration_temperature":temperature,"referable":grade>=2,"gradcam":Image.fromarray(overlay),"occlusion":Image.fromarray(occ_overlay)}

def predict(image_path,checkpoint=None):
    path=Path(checkpoint or ROOT/"artifacts"/"checkpoints"/"best_model.pt")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net,ck=load_model(path,device)
    with Image.open(image_path) as im: result=predict_image(im,net,ck["config"],device)
    dest=ROOT/"artifacts"/"gradcam"; dest.mkdir(parents=True,exist_ok=True)
    overlay_path=dest/(Path(image_path).stem+"_gradcam.png"); result["gradcam"].save(overlay_path)
    print(f"Grade {result['grade']}: {result['class_name']}; referable: {'YES' if result['referable'] else 'NO'}")
    print("Probabilities: "+", ".join(f"{CLASSES[i]}={result['probabilities'][i]:.3f}" for i in range(5)))
    print(f"Grad-CAM: {overlay_path}\nResearch prototype only; not a clinical diagnosis.")
    result["gradcam_path"]=overlay_path
    return result


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("train"); t.add_argument("--config",default=str(ROOT/"configs"/"aptos.yaml")); t.add_argument("--no-pretrained",action="store_true")
    t.add_argument("--loss-weighting",choices=("inverse_sqrt","none"),default=None,help="override the selected config's loss_weighting setting")
    t.add_argument("--checkpoint-name",default="best_model.pt")
    e=sub.add_parser("evaluate"); e.add_argument("--checkpoint"); e.add_argument("--split",choices=("validation","test"),default="test")
    p=sub.add_parser("predict"); p.add_argument("--image",required=True); p.add_argument("--checkpoint")
    a=ap.parse_args()
    if a.cmd=="train": train(a)
    elif a.cmd=="evaluate": evaluate(a.checkpoint,a.split)
    else: predict(a.image,a.checkpoint)

if __name__=="__main__": main()
