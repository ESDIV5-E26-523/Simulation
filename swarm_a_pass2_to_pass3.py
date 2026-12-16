"""Fit a TLE on pass 2 using Conscan, then predict pass 3 with zero scans or fitting."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicHermiteSpline

HPBW=3.2; K=4*np.log(2)/HPBW**2; MARGIN=2.; LIMIT=np.sqrt((MARGIN)*np.log(10)/(10*K)); RADIUS=LIMIT/2
DT=.01; PERIOD=1.0; N=round(PERIOD/DT)
LAT,LON=57.014474,9.986848
TLE=('1 39452U 13067B   26273.92221086  .00006516  00000-0  11141-3 0  9999','2 39452  87.3371  16.9644 0002825 101.9801 258.1777 15.51041789722639')

def geometry():
    p,l=np.radians([LAT,LON]); s,c=np.sin(p),np.cos(p); sl,cl=np.sin(l),np.cos(l)
    f=1/298.257223563; e2=f*(2-f); n=6378137/np.sqrt(1-e2*s*s)
    return np.array([n*c*cl,n*c*sl,n*(1-e2)*s]),np.array([[-sl,cl,0],[-s*cl,-s*sl,c],[c*cl,c*sl,s]])
def unit(q): return q/np.linalg.norm(q,axis=-1,keepdims=True)
def basis(q):
    az=np.arctan2(q[:,0],q[:,1]); el=np.arctan2(q[:,2],np.hypot(q[:,0],q[:,1]))
    return np.stack([np.stack([np.cos(az),-np.sin(az),np.zeros_like(az)],axis=1),np.stack([-np.sin(el)*np.sin(az),-np.sin(el)*np.cos(az),np.cos(el)],axis=1)],axis=1)
def offset(q,b,d):
    v=np.radians(d); r=np.linalg.norm(v,axis=-1); tangent=np.einsum('ni,nij->nj',v,b)
    return np.cos(r)[:,None]*q+np.sinc(r/np.pi)[:,None]*tangent
def angle(a,b): return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1)))
def azel(q): return np.degrees(np.arctan2(q[:,0],q[:,1]))%360,np.degrees(np.arctan2(q[:,2],np.hypot(q[:,0],q[:,1])))
def synchronize_revolution(power_t, power, phase_t, phase_deg):
    """Offline equivalent of C++ unwrapPhase, collectScanRevolution,
    synchronizeMeasurements and acceptableRevolution, for one scan."""
    power_t, power, phase_t, phase_deg = map(np.asarray, (power_t, power, phase_t, phase_deg))
    if len(phase_t)<3 or len(power_t)!=len(power) or len(phase_t)!=len(phase_deg):
        raise ValueError('Insufficient samples')
    if not np.all(np.isfinite(phase_t)) or not np.all(np.isfinite(phase_deg)):
        raise ValueError('Nonfinite phase measurement')
    if np.any((phase_deg<0)|(phase_deg>=360)) or np.any(np.diff(phase_t)<=0):
        raise ValueError('Invalid phase stream')
    phi=np.unwrap(np.radians(phase_deg))
    target=phi[0]+2*np.pi
    # Tiny tolerance only for floating-point roundoff at exactly 360 degrees.
    candidates=np.flatnonzero(phi>=target-1e-12)
    if not len(candidates): raise ValueError('Incomplete revolution')
    j=int(candidates[0]); dt=np.diff(phase_t[:j+1]); dp=np.diff(phi[:j+1])
    if np.any(dt>0.06+1e-12) or np.any(dp < -np.pi/180) or dp[-1]<=0:
        raise ValueError('Invalid revolution phase sequence')
    start=phase_t[0]; end=phase_t[j-1]+np.clip((target-phi[j-1])/dp[-1],0,1)*dt[-1]
    duration=end-start
    idx=np.searchsorted(phase_t,power_t,side='right')
    inside=(idx>0)&(idx<len(phase_t))&(power_t>=start)&(power_t<end-1e-12)&np.isfinite(power_t)&np.isfinite(power)
    k=np.flatnonzero(inside); right=idx[k]; left=right-1
    # 60 ms is a chosen interpolation limit; the C++ header default is unavailable.
    k=k[(phase_t[right]-phase_t[left])<=0.06+1e-12]
    t=power_t[k]; p=power[k]; ph=np.mod(np.interp(t,phase_t,phi),2*np.pi)
    if duration<1.0-1e-12 or duration>60 or len(p)<0.8*100*duration-1e-9:
        raise ValueError('Rejected revolution: duration or sample count')
    if np.any(np.diff(t)<=0) or np.any(np.diff(t)>0.15+1e-12):
        raise ValueError('Rejected revolution: power timestamps')
    if len(np.unique(np.minimum((8*ph/(2*np.pi)).astype(int),7)))!=8:
        raise ValueError('Rejected revolution: missing phase sectors')
    return t,p,ph,start,end

def estimate(power, phase, C):
    """Direct port of estimatePointingOffset; C uses linear power/degree."""
    N=len(power)
    if N<30 or len(phase)!=N or not np.isfinite(C) or C<=0 or not np.all(np.isfinite(power)) or not np.all(np.isfinite(phase)):
        raise ValueError('Invalid estimator input')
    mean=power.mean(); z=power-mean
    return 2*np.array([np.sum(z*np.cos(phase)),np.sum(z*np.sin(phase))])/(N*C)

def parked_reflector(beam):
    """Inverse of a fixed +cross-elevation feed squint (phase zero).
    Perfect motor motion and calibrated squint assumed."""
    az,el=map(np.radians,azel(beam)); r=np.radians(RADIUS)
    el_r=np.arcsin(np.clip(np.sin(el)/np.cos(r),-1,1))
    az_r=az-np.arctan2(np.sin(r),np.cos(r)*np.cos(el_r))
    return np.column_stack([np.cos(el_r)*np.sin(az_r),np.cos(el_r)*np.cos(az_r),np.sin(el_r)])


from scipy.optimize import least_squares

# Fit three mean elements initially; the other elements and BSTAR stay fixed.
# Scales are assumed prior standard deviations, not measured TLE uncertainties.
SCALES = np.radians([0.1, 0.1, 0.5])  # inclination, RAAN, mean anomaly

def fit_orbit(predict, observed, sigma_deg=0.03, prior_weight=1.0):
    """Regularized differential correction in dimensionless scaled parameters.
    predict(z) returns local unit directions at observation epochs only.
    """
    obs_basis = basis(observed)
    def data_residual(z):
        q = predict(z)
        # Tangent-plane angular residuals, avoiding azimuth wrapping.
        theta = np.radians(angle(observed, q))
        return (np.degrees(np.einsum('nij,nj->ni', obs_basis, q) /
                           np.sinc(theta[:,None]/np.pi))/sigma_deg).ravel()
    def residual(z):
        return np.r_[data_residual(z), np.sqrt(prior_weight)*z]
    result=least_squares(residual, np.zeros(3), jac='3-point', bounds=(-5.,5.),
                         x_scale=1., max_nfev=100, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    # Data-only Jacobian singular values indicate short-arc observability.
    sv=np.linalg.svd(result.jac[:2*len(observed)],compute_uv=False)
    return result, sv

def scans(q, truth, ideal, rho_pred, starts, phase_rate=50., range_comp=False, C_fixed=None):
    b=basis(q); d=np.zeros((len(q),2)); c=np.zeros(2); scanning=np.zeros(len(q),bool)
    phase=2*np.pi*np.arange(N)/N
    circle=RADIUS*np.column_stack([np.cos(phase),np.sin(phase)])
    phase_t=np.r_[0.,np.arange(0.5/phase_rate,PERIOD,1/phase_rate),PERIOD]
    rows=[]; dirs=[]; mids=[]
    for i in starts:
        j=i+N; scanning[i:j]=True
        d[i:j]=c+circle
        beam=offset(q[i:j],b[i:j],d[i:j])
        power=ideal[i:j]*np.exp(-K*angle(beam,truth[i:j])**2)
        if range_comp: power*= (rho_pred[i:j]/rho_pred[i:j].mean())**2
        _,sp,ph,_,_=synchronize_revolution(np.arange(N)*DT,power,phase_t,np.mod(360*phase_t,360))
        C=C_fixed if C_fixed is not None else 2*K*RADIUS*sp.mean()
        delta=estimate(sp,ph,C); c=c+delta; d[j:]=c
        mid=i+N//2
        obs=offset(q[mid:mid+1],b[mid:mid+1],c[None,:])[0]
        dirs.append(obs); mids.append(mid)
        rows.append(dict(scan_start_s=i*DT,elapsed_s=mid*DT,available_elapsed_s=j*DT,
                         delta_x_deg=delta[0],delta_y_deg=delta[1],correction_x_deg=c[0],correction_y_deg=c[1],scaling_C=C))
    return offset(q,b,d), np.array(mids,int), np.array(dirs), rows, scanning

def refine_pass2(a):
    from sgp4.api import Satrec, WGS72
    from astropy.time import Time
    from astropy.coordinates import TEME,ITRS,CartesianRepresentation
    from astropy import units as u
    from astropy.utils import iers
    iers.conf.auto_download=False; iers.conf.iers_degraded_accuracy='warn'
    df=pd.read_csv(a.pass2); utc=pd.to_datetime(df.utc,utc=True)
    ts=(utc-utc.iloc[0]).dt.total_seconds().to_numpy()
    t=np.arange(int(np.floor(ts[-1]/DT))+1)*DT
    dates=utc.iloc[0]+pd.to_timedelta(t,unit='s'); times=Time(dates.to_numpy(dtype='datetime64[ns]'),scale='utc')
    ref=CubicHermiteSpline(ts,df[['x_m','y_m','z_m']].to_numpy(),df[['vx_m_s','vy_m_s','vz_m_s']].to_numpy())(t)
    gs,R=geometry(); refenu=(ref-gs)@R.T; truth=unit(refenu); rho=np.linalg.norm(refenu,axis=1); ideal=(rho.min()/rho)**2
    original=Satrec.twoline2rv(*TLE)
    def make_sat(z):
        di,do,dm=z*SCALES
        s=Satrec(); s.sgp4init(WGS72,'i',original.satnum,
            (original.jdsatepoch-2433281.5)+original.jdsatepochF,
            original.bstar,original.ndot,original.nddot,original.ecco,
            original.argpo,original.inclo+di,(original.mo+dm)%(2*np.pi),
            original.no_kozai,(original.nodeo+do)%(2*np.pi))
        return s
    def propagate(s, ti):
        ec,pos,_=s.sgp4_array(ti.jd1,ti.jd2)
        if np.any(ec): raise RuntimeError(f'SGP4 errors {np.unique(ec)}')
        xyz=TEME(CartesianRepresentation(pos.T*u.km),obstime=ti).transform_to(ITRS(obstime=ti)).cartesian.xyz.to_value(u.m).T
        enu=(xyz-gs)@R.T
        return unit(enu),np.linalg.norm(enu,axis=1)
    q,rp=propagate(original,times)
    cutoff=round(a.fit_time/DT)
    if cutoff>=len(t): raise ValueError('Fit time must be inside pass 2')
    starts=[]
    for st in np.arange(a.scan_start,t[cutoff],a.scan_interval):
        i=round(st/DT)
        if i+N<len(t): starts.append(i)
    train=[i for i in starts if i+N<=cutoff]
    assert all(i+N<=cutoff for i in train)
    if len(train)<3: raise ValueError('Need at least three complete observation scans in pass 2')
    if any(y-x<N for x,y in zip(starts,starts[1:])): raise ValueError('Overlapping scans')
    # Only observations acquired by cutoff enter the fit.
    # Ideal beam steering: parked-feed compensation is assumed exact;
    # no mechanical reflector commands are modeled here.
    early,idx,obs,rows,mask=scans(q,truth,ideal,rp,train,a.phase_rate,a.range_compensation,a.C)
    result,sv=fit_orbit(lambda z:propagate(make_sat(z),times[idx])[0],obs,a.sigma_deg,a.prior_weight)
    if not result.success: raise RuntimeError('Orbit fit failed: '+result.message)
    refined=make_sat(result.x)
    # Preserve original metadata in TLE line 1 and revolution number in line 2;
    # epoch, drag and derivatives are unchanged. Recompute checksum.
    def checksum(line):
        body=line[:68].ljust(68)
        return body+str(sum(int(c) if c.isdigit() else int(c=='-') for c in body)%10)
    line2 = (TLE[1][:8]+f"{np.degrees(refined.inclo):8.4f}"+TLE[1][16:17]
             +f"{np.degrees(refined.nodeo)%360:8.4f}"+TLE[1][25:43]
             +f"{np.degrees(refined.mo)%360:8.4f}"+TLE[1][51:68])
    lines=(checksum(TLE[0]),checksum(line2))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'refined.tle').write_text('\n'.join(lines)+'\n')
    az,el=azel(obs)
    pd.DataFrame(rows).assign(utc=dates[idx],az_observed_deg=az,el_observed_deg=el).to_csv(a.out/'pass2_observations.csv',index=False)
    print('Pass 2 refined TLE:', *lines, sep='\n')
    print('Pass 2 scan count:', len(train))
    print('Orbital corrections [deg] (i, RAAN, M):', np.degrees(result.x*SCALES))
    return lines, dates[-1]


def evaluate_pass3(a, lines, pass2_end):
    from sgp4.api import Satrec
    from astropy.time import Time
    from astropy.coordinates import TEME,ITRS,CartesianRepresentation
    from astropy import units as u
    from astropy.utils import iers
    iers.conf.auto_download=False; iers.conf.iers_degraded_accuracy='warn'
    original=Satrec.twoline2rv(*TLE); refined=Satrec.twoline2rv(*lines)
    if original.satnum!=refined.satnum: raise ValueError('Satellite numbers do not match')
    df=pd.read_csv(a.pass3); utc=pd.to_datetime(df.utc,utc=True)
    if utc.iloc[0] <= pass2_end:
        raise ValueError('Pass 3 must start after the end of pass 2. Check the CSV timestamps.')
    ts=(utc-utc.iloc[0]).dt.total_seconds().to_numpy()
    t=np.arange(int(np.floor(ts[-1]/DT))+1)*DT
    dates=utc.iloc[0]+pd.to_timedelta(t,unit='s')
    times=Time(dates.to_numpy(dtype='datetime64[ns]'),scale='utc')
    ref=CubicHermiteSpline(ts,df[['x_m','y_m','z_m']].to_numpy(),df[['vx_m_s','vy_m_s','vz_m_s']].to_numpy())(t)
    gs,R=geometry(); enu=(ref-gs)@R.T; truth=unit(enu); rho=np.linalg.norm(enu,axis=1); ideal=(rho.min()/rho)**2
    def propagate(s):
        ec,pos,_=s.sgp4_array(times.jd1,times.jd2)
        if np.any(ec): raise RuntimeError(f'SGP4 errors {np.unique(ec)}')
        xyz=TEME(CartesianRepresentation(pos.T*u.km),obstime=times).transform_to(ITRS(obstime=times)).cartesian.xyz.to_value(u.m).T
        return unit((xyz-gs)@R.T)
    a.out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    summary=[]
    for name,label,sat,color in [('baseline','Original TLE + SGP4',original,'tab:blue'),('refined','Pass 2 refined TLE + SGP4',refined,'tab:green')]:
        beam=propagate(sat); err=angle(beam,truth); loss=10*K/np.log(10)*err**2; power=ideal*np.exp(-K*err**2)
        summary.append(dict(method=name,period='whole_pass',scans=0,rms_error_deg=np.sqrt(np.mean(err**2)),max_loss_db=loss.max(),range_weighted_power_pct=100*power.sum()/ideal.sum()))
        az,el=azel(beam)
        pd.DataFrame(dict(utc=dates,elapsed_s=t,az_beam_deg=az,el_beam_deg=el,pointing_error_deg=err,pointing_loss_db=loss,received_power=power,ideal_power=ideal)).to_csv(a.out/f'{name}.csv',index=False)
        axes[0].plot(t,loss,label=label,color=color); axes[1].plot(t,power,label=label,color=color)
    axes[0].axhline(MARGIN,color='k',ls=':',label='2 dB limit'); axes[1].plot(t,ideal,'k--',label='Perfect pointing')
    for ax,y in zip(axes,['Pointing loss [dB]','Normalized received power']):
        ax.set(xlabel='Elapsed time [s]',ylabel=y); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(a.out/'report_comparison.png',dpi=220)
    pd.DataFrame(summary).to_csv(a.out/'summary.csv',index=False)
    (a.out/'tle_used.txt').write_text('Original TLE:\n'+'\n'.join(TLE)+'\nRefined TLE:\n'+'\n'.join(lines)+'\n')
    print(pd.DataFrame(summary).to_string(index=False))
    if a.no_show: plt.close(fig)
    else: plt.show()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    p.add_argument('--pass2',type=Path,default=here/'swarm_a_pass2.csv')
    p.add_argument('--pass3',type=Path,default=here/'swarm_a_pass3.csv')
    p.add_argument('--out',type=Path,default=here/'results_pass3_transfer')
    p.add_argument('--scan-start',type=float,default=100.)
    p.add_argument('--fit-time',type=float,default=130.)
    p.add_argument('--scan-interval',type=float,default=10.)
    p.add_argument('--phase-rate',type=float,default=50.)
    p.add_argument('--C',type=float,default=None)
    p.add_argument('--range-compensation',action='store_true')
    p.add_argument('--sigma-deg',type=float,default=0.03)
    p.add_argument('--prior-weight',type=float,default=1.)
    p.add_argument('--no-show',action='store_true')
    a=p.parse_args()
    if not (0<=a.scan_start<a.fit_time and a.scan_interval>=PERIOD and a.phase_rate>0 and a.sigma_deg>0 and a.prior_weight>=0):
        p.error('Invalid schedule or fit parameters')
    for path in (a.pass2,a.pass3):
        if not path.is_file(): p.error(f'Missing reference CSV: {path}')
    lines,pass2_end=refine_pass2(a)
    evaluate_pass3(a,lines,pass2_end)

if __name__=='__main__': main()
