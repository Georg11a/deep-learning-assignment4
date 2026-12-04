import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .common import EMOTIONS


def metrics(prob,y):
    y=np.asarray(y);pred=prob.argmax(1);cm=confusion_matrix(y,pred,labels=range(6))
    count=cm.sum(1);rec=np.divide(cm.diagonal(),count,out=np.zeros(6,dtype=float),where=count>0)
    conf=prob.max(1);correct=(pred==y);ece=0.
    for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        m=(conf>=a)&(conf<b if b<1 else conf<=b)
        if m.any():ece+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    return dict(n=len(y),accuracy=float(correct.mean()),macro_f1=float(f1_score(y,pred,labels=range(6),average='macro',zero_division=0)),
                uar=float(rec.mean()),recall=dict(zip(EMOTIONS,rec.tolist())),confusion=cm.tolist(),
                ece_10_bins=float(ece),nll=float(-np.log(prob[np.arange(len(y)),y].clip(1e-9)).mean()),
                absent_classes=[EMOTIONS[i] for i in np.where(count==0)[0]])


def paired_actor_bootstrap(y,pred_a,pred_b,actors,n=2000):
    actors=np.asarray(actors);unique=np.unique(actors);rng=np.random.default_rng(123)
    # Equal-actor accuracy difference; bootstrap sampling unit is actor.
    delta=np.array([np.mean((pred_a[actors==s]==y[actors==s]).astype(float)-(pred_b[actors==s]==y[actors==s]).astype(float)) for s in unique])
    samples=delta[rng.integers(0,len(delta),size=(n,len(delta)))].mean(1)
    return dict(actor_equal_accuracy_difference=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),n_actors=len(unique))
