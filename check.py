"""Causal equivalence on CPU, intervention controls, paired schedules and labels."""
from evaluate import *
from model import init,layers,train_forward,kernel
from schedule import streams
from stories import B
@torch.inference_mode()
def run():
    torch.manual_seed(712)
    x=streams(8729,1)[0]
    for i in range(B):
        for k in range(3):
            stream=lambda a:a[(a[:,2]-R)//2==k]
            assert np.array_equal(stream(x[0,i]),stream(x[1,i]))
    x=torch.as_tensor(x,dtype=torch.long).repeat_interleave(3,dim=0)[:,:,:,:T]
    p=init(701,'cpu')
    w=layers(torch.randn(M,L,3))
    a=train_forward(p,x,w,kernel('cpu'))[0]
    r=None;errors=[]
    for j in range(S):
        pred=advance(p,x[:,:,j,:3],w,r,read=True)
        errors.append(float((pred-a[:,:,j,2]).abs().max()))
        r=advance(p,x[:,:,j],w,r)
    assert max(errors)<.0001
    print('max absolute logit difference',max(errors))
    for j in (0,35,95):
        y=x.clone();y[:,:,j:,3]=(y[:,:,j:,3]-23+1)%16+23
        alt=train_forward(p,y,w,kernel('cpu'))[0]
        assert torch.equal(a[:,:,:j],alt[:,:,:j]) and torch.equal(a[:,:,j,:3],alt[:,:,j,:3])
    for seed in SEEDS:
        h,y,q,s=sample(seed)
        assert np.array_equal(q[:,0,2],q[:,1,2])
        for world in range(2):
            for actor in range(2):
                typ=(q[:,actor,2]-R)//2
                sel=(h[world,:,:,1]==q[:,actor,None,1])&(((h[world,:,:,2]-R)//2)==typ[:,None])
                last=63-sel[:,::-1].argmax(1)
                assert (h[world,np.arange(len(sel)),last,3]==y[world,:,actor]).all()
    print('schedule order, future-token exclusion and independent last-record baseline verified')
run()
