# review.py WORKER OF [names]: one strip per machine: first round end, middle round, last round 4 moments, slow motion 2 moments
import sys,os,json,random,shutil,time;R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))+'/';sys.path.insert(0,R+'runner/studio3d')
import lab_goal as LG,lab_direct as LD,lab_make as LM,cv2,numpy as np
os.makedirs(R+'out/rev',exist_ok=True)
k,m=int(sys.argv[1]),int(sys.argv[2]);A=sys.argv[3:] or [n for n in sorted(LG.ALL) if n not in LD.WEAK]
for n in A[k::m]:
    out=f'{R}out/rev/{n}.jpg'
    if os.path.exists(out):continue
    t0=time.time();rng=random.Random(n);T=LD.theme(dict(videos=[],used=[]),rng);key=LD.dress(f'goal:{n}~{rng.randrange(200)}',{},[],None,rng,T);W=f'{R}out/rev/{n}_w';os.makedirs(W,exist_ok=True)
    try:
        K=LG.levels(key)[0];S=[f'{W}/r{i}' for i in range(len(K))];r=[LG.play(key,x,s) for x,s in zip(K,S)]
        for q in r:q['rub']=list(q['rub'])
        J=LD.judge(r,S,LG.ALL[n]['kind']);LD.frame(S);z=LD.replay(S[-1],W+'/z',r[-1],rng,view=LD.view_of(n,rng.choice(list(LD.ANGLES))))
        L=len(K)-1;Q=[(S[0],r[0],.98),(S[L//2],r[L//2],.5),(S[L//2],r[L//2],.98)]+[(S[L],r[L],q) for q in (.12,.35,.98)]
        if z:Q+=[(W+'/z',z,z['slow_until']/z['frames']*.7),(W+'/z',z,.98)]
        D={}
        for s,q,p in Q:D.setdefault(s,[]).append(int(p*(q['frames']-1)))
        P={}
        for s,F in D.items():
            LM.blender(dict(category='lab',scene=s+'.json',sim=s+'.npz',seed=1,fps=30,res=[640,360],engine='CYCLES',samples=14,motion_blur=False,look='AgX - Medium High Contrast',out=s+'_f',frame_list=sorted(set(F))),s+'_job.json')
            for f in F:P[s,f]=cv2.imread(f'{s}_f/f_{f:05d}.png')
        I=[P[s,int(p*(q['frames']-1))] for s,q,p in Q];I+=[np.zeros_like(I[0])]*(8-len(I));cv2.putText(I[0],n,(8,24),0,.8,(0,0,255),2)
        cv2.imwrite(out,np.vstack([np.hstack(I[:4]),np.hstack(I[4:])]));print(n,key.split('@')[0],'judge',J[0] or 'ok',J[1],round(J[2],1),'sec',[round(q['frames']/30,1) for q in r],'time',round(time.time()-t0),flush=True)
    except Exception as e:print(n,'ERR',repr(e)[:300],flush=True)
    shutil.rmtree(W,ignore_errors=True)
print('END',k)
