# 고정한 20 cm 모델을 Validation에서만 다시 평가한다.
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
import train, train_velocity
from train_pool import configure

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT, help='Project containing data/dataset and data/bev_sequences')
    parser.add_argument('--reference', type=Path, help='Optional original Validation predictions CSV')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = parser.parse_args()
    ref = args.reference.resolve() if args.reference else None
    os.chdir(args.root)
    ck = ROOT / 'checkpoints/bev'
    summary = json.loads((ck/'summary.json').read_text(encoding='utf8'))
    sc = json.loads((ck/'scaler-final.json').read_text(encoding='utf8'))
    device = torch.device(args.device)
    directory = Path('data/bev_sequences')
    paths = [directory / f'validation_{i:05d}.zip' for i in range(900,912)]
    data = train_velocity.Motion(directory,12,'20cm',11,'all',return_time=True,
                                 target_crop=True,paths=paths,expected_split='validation')
    assert len(data)==summary['val_n'] and sc['fit_n']==summary['fit_n']
    model = configure(train.network(data.in_channels,'20cm',64,0.2,True,'relu',
                      model_type='resnet',time_head=True,target_crop=True,time_detach=True),'avg').to(device)
    model.load_state_dict(torch.load(ck/'best.pt',map_location=device,weights_only=True))
    mean, std = torch.tensor(sc['mean']), torch.tensor(sc['std'])
    def forward(net, images, target):
        full, crop, v = images
        z = ((v-mean)/std).to(target)
        def view(x):
            return train_velocity.augment(x.to(target,dtype=torch.float32),z)
        return net(view(full),view(crop))
    train.forward_batch = forward
    loader = train.make_loader(data,64,args.workers,device)
    with torch.inference_mode():
        s, _, times = train.predict(model,loader,np.arange(len(data)),device,summary['prior_shift_logit'],True)
    t = summary['threshold']
    y = np.asarray(data.y)
    result = dict(python=sys.version.split()[0],torch=torch.__version__,device=str(device),n=len(s),
                  ap=float(average_precision_score(y,s)),f1=float(f1_score(y,s>=t)),
                  threshold=t,confusion=confusion_matrix(y,s>=t).tolist())
    if ref:
        with ref.open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==len(s) and all(r['sample_id']==d['sample_id'] and int(r['label'])==int(v)
                         for r,d,v in zip(rows,data.rows,y))
        orig = np.array([float(r['score']) for r in rows])
        result.update(max_score_error=float(abs(orig-s).max()),changed=int(((orig>=t)!=(s>=t)).sum()),
                      max_time_error=float(abs(times-np.array([float(r['time_pred_s']) for r in rows])).max()))
    print(json.dumps(result,indent=2))
    assert abs(result['ap']-summary['metrics']['average_precision'])<1e-6
    assert abs(result['f1']-summary['metrics']['f1'])<1e-6 and result.get('changed',0)==0
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/bev_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
