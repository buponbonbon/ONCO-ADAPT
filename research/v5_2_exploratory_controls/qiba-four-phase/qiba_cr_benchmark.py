"""QIBA v11 projective feature vs equal-information comparators (exploratory)."""
import hashlib,sys,io,zipfile,json
import numpy as np
import pydicom
HASH='a15c7a612f828fe89525171e6766656427d8d279220bf929836268c7c6cb7e8b'
T=np.array([200,500,2000,5000]); K=np.array([.01,.02,.05,.1,.2,.35]); VE=np.array([.01,.05,.1,.2,.5])
POS=np.array([(y,x) for y in (15,25,35,45,55,65) for x in (5,15,25,35,45)]).T
FR=(1,180,360,600)  # baseline, then approx 30/120/240 s post-bolus
def u(E,c):return (1-E)/(1-c*E)
def den_inv(h,c):return (1-h)/(1-c*h)
def cr_logit(x):
    a,b,c,d=x.T
    denom=(a-d)*(b-c); numer=(a-c)*(b-d)
    # signed bounded form using both projectively co-transforming products
    norm=np.abs(denom)+np.abs(numer)
    out=np.divide(numer,norm,out=np.zeros_like(numer),where=norm>0)
    return out[:,None]
def affine(x):
    d=x[:,1:]-x[:,[0]]
    return d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-8)
def ser(x):
    d=x[:,1:]-x[:,[0]]
    two=d[:,[0,2]]
    return two/np.maximum(np.linalg.norm(two,axis=1,keepdims=True),1e-8)
def ratio(x):return x[:,1:]/np.maximum(x[:,[0]],1e-8)-1
def load(p):
    with open(p,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    def frame(t,i):
        a=pydicom.dcmread(io.BytesIO(z.read(f'QIBA_v11_Tofts/QIBA_v11_Tofts_Siemens/T1_tissue_{t}/DICOM_dyn/QIBA_v11_Tofts_{i:04d}.dcm')))
        assert float(a.RepetitionTime)==5 and float(a.FlipAngle)==30
        return a.pixel_array[tuple(POS)].astype(float)
    with zipfile.ZipFile(p) as z:
        sig=np.asarray([[frame(t,i) for i in FR] for t in T]).transpose(0,2,1)
    return sig
def fit(X,y,test):
    # keep identical predetermined degree-2 feature expansion and ridge across methods
    def f(z):
        return np.column_stack([z,*[z[:,i]*z[:,j] for i in range(z.shape[1]) for j in range(i,z.shape[1])]])
    w=f(X); pred=f(test); m=w.mean(0); s=np.maximum(w.std(0),1e-8)
    w=(w-m)/s; pred=(pred-m)/s
    beta=np.linalg.solve(w.T@w+0.05*len(y)*np.eye(w.shape[1]),w.T@(y-y.mean()))
    return y.mean()+pred@beta
def run(p):
    raw_ref=load(p); c0=np.cos(np.deg2rad(30))
    tp=np.repeat(np.arange(4),30); gi=np.tile(np.arange(30),4); E0=np.exp(-5/T[tp])[:,None]
    C=den_inv(raw_ref.reshape(-1,4)/raw_ref.reshape(-1,4)[:,[0]]*u(E0,c0),c0)
    assert np.max(abs(C[:,0]-E0[:,0]))<1e-12 and np.all((C>0)&(C<=1))
    targets=np.tile(np.log(np.repeat(K,5)/np.tile(VE,6)),4)
    assert np.all(np.isfinite(targets))
    R=96; tp=np.repeat(tp,R); gi=np.repeat(gi,R); truth=np.repeat(targets,R); C=np.repeat(C,R,axis=0); E0=np.repeat(E0,R,axis=0)
    rng=np.random.default_rng(42605)
    beta=rng.uniform(.65,1.35,len(C)); g=rng.uniform(.75,1.25,len(C))
    ca=np.cos(np.deg2rad(30*beta))[:,None]
    nuisance=(g*np.sin(np.deg2rad(30*beta)))[:,None]
    y=nuisance*u(C,ca)
    exact=np.max(np.abs(cr_logit(y)-cr_logit(C)))
    assert exact<1e-8, exact
    recovered = cr_logit(np.column_stack((np.zeros(len(y)), affine(y))))
    redundancy = float(np.max(np.abs(recovered-cr_logit(y))))
    assert redundancy<1e-12
    z=rng.standard_normal(y.shape)
    results={}
    for noise,drift in [(0,0),(.005,0),(.01,0),(.02,0),(.01,.015)]:
        s=y*(1+noise*z)*(1+drift*np.linspace(0,1,4))
        # True calibration upper comparator, noisy baseline still used in inversion.
        Ehat=den_inv(s/s[:,[0]]*u(E0,ca),ca)
        A=affine(s)
        x0,x1,x2=A.T
        flex=np.column_stack([A,x0*x1*x2,x0**3,x1**3,x2**3,x0**2*x1,x0**2*x2,x1**2*x0,x1**2*x2,x2**2*x0,x2**2*x1])
        F={'Affine_flexible':flex,'SER_3phase':ser(s),'Affine_4phase':affine(s),'Raw_ratios_4phase':ratio(s),'CrossRatio_4phase':cr_logit(s),'Affine_plus_CrossRatio':np.column_stack((affine(s),cr_logit(s))),'Oracle_calibrated_shape':affine(Ehat)}
        def metrics(X):
            out=np.full(len(s),np.nan)
            for t in range(4):
                for g in range(30):
                    test=(tp==t)&(gi==g); train=(tp!=t)&(gi!=g)
                    out[test]=fit(X[train],truth[train],X[test])
            assert np.all(np.isfinite(out))
            errors=np.abs(out-truth)
            return {'mean_abs_log_kep':float(errors.mean()),'median_abs_log_kep':float(np.median(errors)),'mae_by_T1':[float(errors[tp==t].mean()) for t in range(4)]}
        # Coverage of simple fixed gate specified before executing this model run.
        scale=np.max(abs(s),axis=1)
        gate=np.minimum(abs(s[:,0]-s[:,3]),abs(s[:,1]-s[:,2]))>max(8*noise,1e-6)*scale
        results[str((noise,drift))]={'projective_max_check':float(exact),'fixed_gate_coverage':float(gate.mean()),'max_CR_from_affine_error':redundancy,'methods':{k:metrics(v) for k,v in F.items()}}
    return {'frames':FR,'phantom_templates':120,'kinetic_cells':30,'T1_groups':4,'sim_repeats_per_template':R,'methods_test':'excludes both test T1 group and kinetic cell from training; same folds and ridge penalty','results':results}
if __name__=='__main__': print(json.dumps(run(sys.argv[1]),indent=2))
