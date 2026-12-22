"""Reduced reproduction of Lakshminarayanan et al. (2017).
Run: python experiment.py [--data-dir data] [--output-dir results]
"""
from pathlib import Path
import argparse, gzip, json, struct, time, urllib.request, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit, logsumexp
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import sklearn, scipy, platform

SEEDS = [42, 43, 44, 45, 46]
COLORS = ["#546d8b", "#b45309", "#087f8c"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "axes.grid": True, "grid.alpha": .14})

class Regressor:
    """Two tanh hidden layers. Gaussian model outputs mean and positive variance."""
    def __init__(self, seed, probabilistic):
        rng = np.random.default_rng(seed)
        sizes = [1, 64, 64, 2 if probabilistic else 1]
        self.p = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.p.extend([rng.normal(0, np.sqrt(2/(a+b)), (a,b)), np.zeros((1,b))])
        self.probabilistic = probabilistic

    def forward(self, x):
        w1,b1,w2,b2,w3,b3 = self.p
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        z = h2 @ w3 + b3
        return h1, h2, z

    def fit(self, x, y, steps=2500, lr=.005):
        # Full-batch Adam; input and output scaled to aid optimization.
        x, y = x/4, y/64
        m = [np.zeros_like(p) for p in self.p]
        v = [np.zeros_like(p) for p in self.p]
        for t in range(1, steps+1):
            h1,h2,z = self.forward(x)
            error = z[:,:1]-y
            if self.probabilistic:
                raw = z[:,1:2]
                var = np.logaddexp(0, raw) + .0004
                dz = np.concatenate([error/var, .5*(1/var-error**2/var**2)*expit(raw)], axis=1)/len(x)
            else:
                dz = 2*error/len(x)
            d2 = (dz @ self.p[4].T)*(1-h2**2)
            d1 = (d2 @ self.p[2].T)*(1-h1**2)
            grads = [x.T@d1,d1.sum(0,keepdims=True),h1.T@d2,d2.sum(0,keepdims=True),
                     h2.T@dz,dz.sum(0,keepdims=True)]
            # Global gradient clipping makes variance optimization stable.
            scale = min(1., 10/(np.sqrt(sum(np.sum(g*g) for g in grads))+1e-12))
            for i,g in enumerate(grads):
                g = g*scale
                m[i] = .9*m[i]+.1*g
                v[i] = .999*v[i]+.001*g*g
                self.p[i] -= lr*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
        return self

    def predict(self, x):
        z = self.forward(x/4)[2]
        mu = z[:,0]*64
        var = (np.logaddexp(0,z[:,1])+.0004)*64**2 if self.probabilistic else np.zeros(len(x))
        return mu,var

def mixture_predictions(models, x):
    mus, variances = map(np.array, zip(*(m.predict(x) for m in models)))
    mean = mus.mean(axis=0)
    var = np.maximum((variances+mus**2).mean(axis=0)-mean**2, 1e-8)
    return mean, var, mus, variances

def regression(out):
    rng = np.random.default_rng(42)
    x = rng.uniform(-4,4,(20,1))
    y = x**3+rng.normal(0,3,x.shape)
    mse = [Regressor(s,False).fit(x,y) for s in SEEDS]
    nll = [Regressor(s,True).fit(x,y) for s in SEEDS]
    methods = {"MSE ensemble (5)":mse, "Gaussian NLL single":nll[:1], "Gaussian NLL ensemble (5)":nll}
    grid = np.linspace(-6,6,401)[:,None]
    fig, axes = plt.subplots(1,3,figsize=(10.5,3.3),sharex=True,sharey=True)
    for ax,(name,models),color in zip(axes,methods.items(),COLORS):
        mu,var,*_ = mixture_predictions(models,grid)
        sd = np.sqrt(var)
        ax.axvspan(-4,4,color="#e7edf1",alpha=.55)
        ax.fill_between(grid[:,0],mu-1.96*sd,mu+1.96*sd,color=color,alpha=.21,label="Approx. 95% interval")
        ax.plot(grid[:,0],grid[:,0]**3,"--",color="#333333",lw=1.3,label="True cubic")
        ax.plot(grid[:,0],mu,color=color,lw=1.8,label="Predicted mean")
        ax.scatter(x[:,0],y[:,0],s=13,c="#bb3d45",zorder=3,label="Training points")
        ax.set(title=name,xlabel="Input x",xlim=(-6,6),ylim=(-250,250))
    axes[0].set_ylabel("Target y")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.12,1,1]); fig.savefig(out/"toy_predictions.png",bbox_inches="tight"); plt.close(fig)
    eval_rng = np.random.default_rng(777)
    groups = {"in_range":eval_rng.uniform(-4,4,(1000,1)),
              "out_of_range":np.concatenate([eval_rng.uniform(-6,-4,(500,1)),eval_rng.uniform(4,6,(500,1))])}
    metrics = {}
    for region,xr in groups.items():
        yr = xr[:,0]**3+eval_rng.normal(0,3,len(xr))
        metrics[region] = {}
        for name,models in methods.items():
            mean,var,mus,variances = mixture_predictions(models,xr)
            sd = np.sqrt(var)
            # MSE ensemble has no component density: no mixture NLL reported.
            exact_nll = None
            if models[0].probabilistic:
                ln = -.5*(np.log(2*np.pi*variances)+(yr-mus)**2/variances)
                exact_nll = float(-np.mean(logsumexp(ln,axis=0)-np.log(len(models))))
            metrics[region][name] = {"rmse":float(np.sqrt(np.mean((yr-mean)**2))),
                "mean_std":float(sd.mean()),"coverage_95":float(np.mean(np.abs(yr-mean)<=1.96*sd)),
                "mixture_nll":exact_nll}
    return metrics

FILES = ["train-images-idx3-ubyte.gz","train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz"]
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
def load_mnist(data):
    data.mkdir(parents=True,exist_ok=True)
    for f in FILES:
        if not (data/f).exists():
            urllib.request.urlretrieve(BASE+f,data/f)
    def images(f):
        with gzip.open(data/f,"rb") as stream:
            magic,n,h,w = struct.unpack(">IIII",stream.read(16))
            assert magic==2051 and (h,w)==(28,28)
            return np.frombuffer(stream.read(),np.uint8).reshape(n,784).astype(np.float32)/255
    def labels(f):
        with gzip.open(data/f,"rb") as stream:
            magic,n=struct.unpack(">II",stream.read(8))
            assert magic==2049
            return np.frombuffer(stream.read(),np.uint8).reshape(n)
    return images(FILES[0]),labels(FILES[1]),images(FILES[2]),labels(FILES[3])

def entropy(p):
    return -(p*np.log(np.clip(p,1e-12,1))).sum(axis=1)

def classification_metrics(p,y):
    conf = p.max(axis=1); correct = (p.argmax(axis=1)==y)
    brier = ((p-np.eye(10)[y])**2).sum(axis=1).mean()/10
    ece = 0.
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask = (conf>lo)&(conf<=hi)
        if mask.any():
            ece += mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
    return {"accuracy":float(correct.mean()),"nll":float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
            "brier":float(brier),"ece":float(ece),"entropy":float(entropy(p).mean()),"confidence":float(conf.mean())}

def classification(data,out):
    x,y,xt,yt = load_mnist(data)
    train_idx,_ = train_test_split(np.arange(len(y)),train_size=20000,stratify=y,random_state=42)
    x,y=x[train_idx],y[train_idx]
    # A fixed permutation destroys spatial structure while keeping pixel histograms.
    perm=np.random.default_rng(999).permutation(784)
    shifted=xt[:,perm]
    probs=[]; shifted_probs=[]; diagnostics=[]
    for seed in SEEDS:
        start=time.monotonic()
        model=MLPClassifier(hidden_layer_sizes=(128,64),activation="relu",solver="adam",
            alpha=0.,batch_size=128,learning_rate_init=.001,max_iter=12,shuffle=True,
            early_stopping=False,tol=0,n_iter_no_change=20,random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",ConvergenceWarning)
            model.fit(x,y)
        assert np.array_equal(model.classes_,np.arange(10))
        probs.append(model.predict_proba(xt)); shifted_probs.append(model.predict_proba(shifted))
        diagnostics.append({"seed":seed,"epochs":int(model.n_iter_),"loss":list(map(float,model.loss_curve_)),
                             "seconds":time.monotonic()-start})
        print("MNIST member",seed,classification_metrics(probs[-1],yt),flush=True)
    probs=np.array(probs); shifted_probs=np.array(shifted_probs)
    subsets={"Single (seed 42)":probs[0],"Ensemble (3)":probs[:3].mean(0),"Ensemble (5)":probs.mean(0)}
    results={name:classification_metrics(p,yt) for name,p in subsets.items()}
    members=[classification_metrics(p,yt) for p in probs]
    results["Mean of 5 individual metrics"]={k:float(np.mean([m[k] for m in members])) for k in members[0]}
    shift={}
    for name,pc,ps in [("Single",probs[0],shifted_probs[0]),("Ensemble (5)",probs.mean(0),shifted_probs.mean(0))]:
        shift[name]={"clean_entropy":float(entropy(pc).mean()),"shifted_entropy":float(entropy(ps).mean()),
                     "clean_confidence":float(pc.max(1).mean()),"shifted_confidence":float(ps.max(1).mean())}
    fig,axes=plt.subplots(1,3,figsize=(9.5,3.0))
    for ax,key,title in zip(axes,["accuracy","nll","brier"],["Test accuracy (%)","Negative log-likelihood","Brier score / class"]):
        vals=[results[n][key]*(100 if key=="accuracy" else 1) for n in subsets]
        bars=ax.bar(["Single","3 nets","5 nets"],vals,color=COLORS)
        ax.set_title(title,fontsize=10)
        ax.set_ylim(0,max(vals)*1.19)
        ax.bar_label(bars,labels=[f"{v:.2f}" if key=="accuracy" else f"{v:.4f}" for v in vals],padding=3,fontsize=8)
    fig.tight_layout(); fig.savefig(out/"mnist_metrics.png",bbox_inches="tight"); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    for name,p in [("Single",probs[0]),("Ensemble (5)",probs.mean(0))]:
        confidence=p.max(1); correct=p.argmax(1)==yt; xs=[];ys=[]
        for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
            mask=(confidence>lo)&(confidence<=hi)
            if mask.any(): xs.append(confidence[mask].mean());ys.append(correct[mask].mean())
        axes[0].plot(xs,ys,"o-",label=name,ms=3)
    axes[0].plot([0,1],[0,1],"--",color="#777",label="Ideal")
    axes[0].set(xlim=(0,1),ylim=(0,1),xlabel="Mean confidence",ylabel="Observed accuracy",title="Reliability (10 bins)")
    axes[0].legend(fontsize=8,frameon=False)
    bins=np.linspace(0,np.log(10),35)
    for name,p,color in [("Clean MNIST",probs.mean(0),COLORS[0]),("Pixel-shuffled MNIST",shifted_probs.mean(0),COLORS[1])]:
        axes[1].hist(entropy(p),bins=bins,density=True,histtype="step",lw=2,label=name,color=color)
    axes[1].set(xlabel="Predictive entropy (nats)",ylabel="Density",title="Ensemble under input shift")
    axes[1].legend(fontsize=8,frameon=False)
    fig.tight_layout();fig.savefig(out/"mnist_uncertainty.png",bbox_inches="tight");plt.close(fig)
    return {"metrics":results,"members":members,"shift":shift,"training":diagnostics}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("results"))
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with threadpool_limits(limits=2):
        toy=regression(args.output_dir)
        print("Toy regression:",json.dumps(toy,indent=2),flush=True)
        mnist=classification(args.data_dir,args.output_dir)
    result={"toy":toy,"mnist":mnist,"environment":{"python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"platform":platform.platform(),
        "total_seconds":time.monotonic()-start},"seeds":SEEDS}
    (args.output_dir/"metrics.json").write_text(json.dumps(result,indent=2))
    print("Finished in",round(time.monotonic()-start,1),"seconds.")
if __name__=="__main__": main()
