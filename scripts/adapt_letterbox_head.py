from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from src.pipeline import ROOT, Fundus, manifest, load_model


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',default='data/aptos')
    ap.add_argument('--base-checkpoint',default='artifacts/checkpoints/best_model.pt')
    ap.add_argument('--output',default='artifacts/checkpoints/best_model_letterbox.pt')
    args=ap.parse_args()
    torch.set_num_threads(min(8,torch.get_num_threads()))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base=ROOT/args.base_checkpoint
    net,ck=load_model(base,device)
    cfg=dict(ck['config']); cfg['data_dir']=args.data_dir; cfg['image_geometry']='letterbox'
    rows=manifest(float(cfg['validation_fraction']),int(ck['seed']),save=False,cfg=cfg)
    features={}; labels={}
    for split in ('train','validation'):
        part=rows[rows.split==split].reset_index(drop=True)
        loader=DataLoader(Fundus(part,int(cfg['image_size']),False,'letterbox'),batch_size=32,shuffle=False,num_workers=0)
        fs=[]; ys=[]
        with torch.inference_mode():
            for x,y,_ in loader:
                x=x.to(device); z=net.avgpool(net.features(x)).flatten(1)
                fs.append(z.cpu().numpy()); ys.append(y.numpy())
        features[split]=np.concatenate(fs); labels[split]=np.concatenate(ys)
        print(f'{split}: extracted {len(labels[split])} real images',flush=True)
    counts=np.bincount(labels['train'],minlength=5)
    class_weight={i:float(np.sqrt(counts.sum()/max(1,n))) for i,n in enumerate(counts)}
    candidates=[]
    for c in (.01,.1,1.,10.):
        head=LogisticRegression(C=c,class_weight=class_weight,max_iter=500,solver='lbfgs',random_state=int(ck['seed']))
        head.fit(features['train'],labels['train'])
        pred=head.predict(features['validation'])
        row={'C':c,'accuracy':float(accuracy_score(labels['validation'],pred)),'macro_f1':float(f1_score(labels['validation'],pred,average='macro',zero_division=0)),'qwk':float(cohen_kappa_score(labels['validation'],pred,weights='quadratic'))}
        candidates.append((row,head)); print(row,flush=True)
    chosen,head=max(candidates,key=lambda pair:(pair[0]['macro_f1'],pair[0]['qwk'],pair[0]['accuracy']))
    state=net.state_dict(); layer=net.classifier[1]
    weight=np.zeros((5,layer.in_features),dtype=np.float32); bias=np.zeros(5,dtype=np.float32)
    for i,k in enumerate(head.classes_): weight[int(k)]=head.coef_[i]; bias[int(k)]=head.intercept_[i]
    with torch.no_grad(): layer.weight.copy_(torch.from_numpy(weight).to(device)); layer.bias.copy_(torch.from_numpy(bias).to(device))
    cfg['image_geometry']='letterbox'
    out=ROOT/args.output; out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model_state':net.state_dict(),'config':cfg,'seed':int(ck['seed']),'loss_weighting':'inverse_sqrt','letterbox_adaptation':True,'selected_C':chosen['C'],'validation_metrics':chosen},out)
    report={'method':'Fixed EfficientNet-B0 feature extractor; inverse-square-root-weighted logistic head fit on letterboxed APTOS train images; C selected on validation Macro-F1, then QWK and accuracy','selected':chosen,'candidates':[r for r,_ in candidates],'test_used_for_selection':False,'image_geometry':'letterbox','input_size':int(cfg['image_size']),'data':'real APTOS images only'}
    (ROOT/'reports'/'letterbox_head_adaptation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('checkpoint:',out,flush=True)
if __name__=='__main__': main()
