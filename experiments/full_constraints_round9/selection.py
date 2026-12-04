"""Identical R8 target/order rules; decompress each bank array only once."""
import hashlib
import numpy as np

def selection(bank_path,per_kind=10**9):
    with np.load(bank_path,allow_pickle=False) as z:b={k:z[k] for k in z.files}
    selected=[]
    for kind in [1,2]:
        ids=np.flatnonzero(b['kind']==kind).tolist()
        ids=sorted(ids,key=lambda i:hashlib.sha256(('round8-fixed-v1:'+str(b['names'][i])).encode()).hexdigest())[:per_kind]
        if not ids:raise ValueError('Need both preserve and rescue examples for this diagnosis')
        for i in ids:
            target=int(b['target_index'][i]);alt=target
            if kind==2:
                correct=np.flatnonzero(b['prob'][i].argmax(1)==b['y'][i]).tolist()
                alternatives=[j for j in correct if j!=target and not np.array_equal(b['actions'][i,j],b['actions'][i,target])]
                if alternatives:alt=sorted(alternatives,key=lambda j:(-float(b['prob'][i,j,int(b['y'][i])]),j))[0]
            selected.append(dict(index=i,name=str(b['names'][i]),actor=str(b['actors'][i]),y=int(b['y'][i]),kind=kind,
                target_index=target,alternate_index=alt,alternate_changed=alt!=target,
                actions=[b['actions'][i,target].tolist(),b['actions'][i,alt].tolist()]))
    return selected
