import json, numpy as np
from scipy.stats import wilcoxon
K="/tmp/hrathai-ma/merged/"
uv=json.load(open(K+"metrics_uv.json"))["records"]; rl=json.load(open(K+"metrics_relit.json"))["records"]
def per_obj(recs, m, f):
    d={}
    for r in recs:
        if r["method"]==m: d.setdefault(r["item"],[]).append(f(r))
    return {k:np.mean(v) for k,v in d.items()}
def mean(recs,m,f): return np.mean([f(r) for r in recs if r["method"]==m])
fs={"bc":(uv,lambda r:r["uv"]["base_color"]["MAE"],-1),"rough":(uv,lambda r:r["uv"]["roughness"]["MAE"],-1),
    "metal":(uv,lambda r:r["uv"]["metallic"]["MAE"],-1),
    "PSNR":(rl,lambda r:np.mean([e["PSNR"] for e in r["relit"].values()]),1),
    "SSIM":(rl,lambda r:np.mean([e["SSIM"] for e in r["relit"].values()]),1),
    "LPIPS":(rl,lambda r:np.mean([e["LPIPS"] for e in r["relit"].values()]),-1)}
for m in ["Material Anything","SuperMat","guided_nu_delight+sm16_rm"]:
    print(f"{m:28s}", " ".join(f"{k} {mean(recs,m,f):.3f}" for k,(recs,f,s) in fs.items()))
A="guided_nu_delight+sm16_rm"; rng=np.random.default_rng(0)
for B in ["Material Anything"]:
  print("ours -",B)
  for name,(recs,f,sgn) in fs.items():
    a,b=per_obj(recs,A,f),per_obj(recs,B,f); ks=sorted(a); d=np.array([a[k]-b[k] for k in ks])
    bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(5000)]
    print(f"  {name:6s} diff {d.mean():+.4f} CI [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] p={wilcoxon(d).pvalue:.2g} better {int((sgn*d>0).sum())}/{len(d)}")
