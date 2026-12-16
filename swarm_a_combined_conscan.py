"""Swarm-A S6: combined periodic and error-triggered conical scans versus conventional tracking.
Run with swarm_a_pass2.csv in the same folder. Ideal motors, Gaussian beam, explicit ideal parked-feed compensation.
C++-style phase synchronization, revolution validation and correlation.
Fixed C is optional; default adaptive C is provisional pending hardware calibration.
Direct pointing correction is a simulation policy, not verified C++ motor logic.
"""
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

def track_combined(t,q,b,truth,ideal,rho_pred,a):
    """Truth is used only by the simulated measurement plant and evaluation.
    Trigger uses a causal rolling mean of measured, range-compensated power.
    A new reference is acquired from the first full post-scan window.
    The periodic deadline is reset to the start time of every scan.
    Only one scan is scheduled when both conditions are satisfied.
    """
    from collections import deque
    n=len(t); first=round(a.scan_start/DT); W=max(1,round(a.average_window/DT))
    cooldown=int(np.ceil(a.cooldown/DT-1e-12))
    interval=int(np.ceil(a.scan_interval/DT-1e-12))
    noise=10**(np.random.default_rng(a.seed).normal(0,a.noise_db,n)/10)
    # Fixed scale uses predicted range only; cancels in reference ratio.
    comp=(rho_pred/rho_pred[0])**2
    phase=2*np.pi*np.arange(N)/N
    scan=RADIUS*np.column_stack([np.cos(phase),np.sin(phase)])
    phase_time=np.r_[0.,np.arange(0.5/a.phase_rate,PERIOD,1/a.phase_rate),PERIOD]
    phase_deg=np.mod(360*phase_time/PERIOD,360)
    d=np.zeros((n,2)); center=d.copy(); c=np.zeros(2)
    scanning=np.zeros(n,bool); measured=np.full(n,np.nan); monitor=measured.copy(); reference=measured.copy(); trigger_loss=measured.copy()
    obs=[]; samples=[]; history=deque(maxlen=W); pref=None; last_end=-1; last_start=-1
    i=0; pending=None
    while i<n:
        reason='initial' if i==first else (pending[2] if pending is not None and i==pending[0] else None)
        if reason is not None and i+N<n:
            j=i+N; before=c.copy(); center[i:j]=c; d[i:j]=c+scan; scanning[i:j]=True
            beam=offset(q[i:j],b[i:j],d[i:j])
            measured[i:j]=ideal[i:j]*np.exp(-K*angle(beam,truth[i:j])**2)*noise[i:j]
            ep=measured[i:j].copy()
            if a.range_compensation: ep*=(rho_pred[i:j]/rho_pred[i:j].mean())**2
            st,sp,sphi,_,_=synchronize_revolution(np.arange(N)*DT,ep,phase_time,phase_deg)
            C=a.C if a.C is not None else 2*K*RADIUS*sp.mean()
            delta=estimate(sp,sphi,C); c=c+delta
            obs.append(dict(scan_number=len(obs)+1,scan_start_s=t[i],scan_end_s=t[j],reason=reason,trigger_loss_db=np.nan if reason=='initial' else pending[1],reference_power=np.nan if pref is None else pref,scaling_C=C,synchronized_samples=len(sp),delta_x_deg=delta[0],delta_y_deg=delta[1],correction_x_deg=c[0],correction_y_deg=c[1],error_before_deg=angle(offset(q[j:j+1],b[j:j+1],before[None,:]),truth[j:j+1])[0],error_after_deg=angle(offset(q[j:j+1],b[j:j+1],c[None,:]),truth[j:j+1])[0]))
            samples.append(pd.DataFrame(dict(scan_number=len(obs),elapsed_s=t[i]+st,phase_deg=np.degrees(sphi),measured_power=measured[i+np.rint(st/DT).astype(int)],estimator_power=sp)))
            history.clear(); pref=None; last_end=j; last_start=i; pending=None; i=j; continue
        center[i]=c; d[i]=c
        desired=offset(q[i:i+1],b[i:i+1],c[None,:])
        reflector=parked_reflector(desired)
        beam=offset(reflector,basis(reflector),np.array([[RADIUS,0.]]))
        measured[i]=ideal[i]*np.exp(-K*angle(beam,truth[i:i+1])[0]**2)*noise[i]
        if last_end>=0:
            history.append(measured[i]*comp[i])
            if len(history)==W:
                avg=float(np.mean(history)); monitor[i]=avg
                if pref is None:
                    pref=avg
                    obs[-1]['post_scan_reference_power']=pref
                    obs[-1]['reference_ready_s']=t[i]
                reference[i]=pref
                loss=-10*np.log10(avg/pref); trigger_loss[i]=loss
            # The next sample is the earliest possible start of a new scan.
            # Periodic deadline is independent of power-reference availability.
            if i+1>=last_end+cooldown and i+1+N<n:
                periodic = i+1-last_start>=interval
                loss = trigger_loss[i]
                error = np.isfinite(loss) and loss>=a.trigger_db
                if periodic or error:
                    reason = 'both' if periodic and error else ('periodic' if periodic else 'power_drop')
                    pending=(i+1,loss,reason)
        i+=1
    beam=offset(q,b,d); off=~scanning
    reflector=parked_reflector(beam[off]); beam[off]=offset(reflector,basis(reflector),np.tile([RADIUS,0.],(off.sum(),1)))
    e=angle(beam,truth); rel=np.exp(-K*e**2)
    active=pd.DataFrame(dict(elapsed_s=t,pointing_error_deg=e,center_error_deg=angle(offset(q,b,center),truth),pointing_loss_db=-10*np.log10(rel),relative_power=rel,received_power=ideal*rel,ideal_power=ideal,measured_power=measured,compensated_power=measured*comp,averaged_compensated_power=monitor,reference_power=reference,trigger_loss_db=trigger_loss,correction_x_deg=center[:,0],correction_y_deg=center[:,1],scanning=scanning))
    return active,pd.DataFrame(obs),pd.concat(samples,ignore_index=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path(__file__).with_name('swarm_a_pass2.csv'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results_swarm_a_combined'))
    p.add_argument('--scan-start',type=float,default=100.,help='seconds after pass start for first scan')
    p.add_argument('--scan-interval',type=float,default=30.,help='maximum nominal start-to-start interval in seconds; reset by every scan')
    p.add_argument('--trigger-db',type=float,default=1.,help='relative compensated power drop triggering a scan')
    p.add_argument('--average-window',type=float,default=.2,help='power averaging window in seconds')
    p.add_argument('--cooldown',type=float,default=5.,help='minimum waiting time after scan completion in seconds')
    p.add_argument('--noise-db',type=float,default=0.,help='standard deviation of multiplicative power noise in dB')
    p.add_argument('--C',type=float,default=None,help='Fixed C in normalized linear power/degree; default uses scan mean (provisional)')
    p.add_argument('--phase-rate',type=float,default=50.,help='Simulated phase sensor Hz (assumed, not measured)')
    p.add_argument('--seed',type=int,default=1); p.add_argument('--range-compensation',action='store_true',help='compensate correlation estimator power with SGP4 predicted range'); p.add_argument('--no-show',action='store_true'); a=p.parse_args()
    from sgp4.api import Satrec
    from astropy.time import Time
    from astropy.coordinates import TEME,ITRS,CartesianRepresentation
    from astropy import units as u
    from astropy.utils import iers
    iers.conf.auto_download=False; iers.conf.iers_degraded_accuracy='warn'
    df=pd.read_csv(a.reference); utc=pd.to_datetime(df.utc,utc=True); ts=(utc-utc.iloc[0]).dt.total_seconds().to_numpy()
    t=np.arange(round(ts[-1]/DT)+1)*DT; dates=utc.iloc[0]+pd.to_timedelta(t,unit='s'); times=Time(dates.to_numpy(dtype='datetime64[ns]'),scale='utc')
    ref=CubicHermiteSpline(ts,df[['x_m','y_m','z_m']].to_numpy(),df[['vx_m_s','vy_m_s','vz_m_s']].to_numpy())(t)
    sat=Satrec.twoline2rv(*TLE); ec,pos,_=sat.sgp4_array(times.jd1,times.jd2)
    if np.any(ec): raise RuntimeError(f'SGP4 errors {np.unique(ec)}')
    pred=TEME(CartesianRepresentation(pos.T*u.km),obstime=times).transform_to(ITRS(obstime=times)).cartesian.xyz.to_value(u.m).T
    gs,R=geometry(); refenu=(ref-gs)@R.T; predenu=(pred-gs)@R.T; truth=unit(refenu); q=unit(predenu); b=basis(q)
    rho=np.linalg.norm(refenu,axis=1); rho_pred=np.linalg.norm(predenu,axis=1); ideal=(rho.min()/rho)**2
    for key in ('scan_start','scan_interval','trigger_db','average_window','cooldown','noise_db','phase_rate'):
        if not np.isfinite(getattr(a,key)): p.error(f'{key} must be finite')
    if a.scan_start<0 or a.trigger_db<=0 or a.average_window<DT or a.cooldown<0 or a.noise_db<0 or a.phase_rate<=0:
        p.error('Invalid trigger, timing, phase rate or noise settings')
    if a.scan_interval < PERIOD + np.ceil(a.cooldown/DT-1e-12)*DT:
        p.error('Scan interval must accommodate scan duration and cooldown')
    if a.C is not None and (not np.isfinite(a.C) or a.C<=0): p.error('C must be positive and finite')
    first=round(a.scan_start/DT)
    if first+N>=len(t): p.error('Require a full initial scan inside pass')
    active, observations, samples = track_combined(t,q,b,truth,ideal,rho_pred,a)
    a.out.mkdir(parents=True,exist_ok=True)
    base_error=angle(q,truth)
    base_rel=np.exp(-K*base_error**2)
    base=pd.DataFrame(dict(elapsed_s=t,pointing_error_deg=base_error,pointing_loss_db=-10*np.log10(base_rel),relative_power=base_rel,received_power=ideal*base_rel,ideal_power=ideal,scanning=False))
    base.insert(0,'utc',dates); active.insert(0,'utc',dates)
    base.to_csv(a.out/'baseline.csv',index=False)
    active.to_csv(a.out/'correlation.csv',index=False)
    observations.to_csv(a.out/'observations.csv',index=False)
    samples.to_csv(a.out/'scan_samples.csv',index=False)
    summary=[]
    for name,df in [('baseline',base),('combined',active)]:
        e=df.pointing_error_deg.to_numpy(); loss=df.pointing_loss_db.to_numpy(); off=~df.scanning.to_numpy()
        ratio=df.received_power.sum()/ideal.sum()
        summary.append(dict(method=name,scans=0 if name=='baseline' else len(observations),rms_error_deg=np.sqrt(np.mean(e**2)),max_error_deg=e.max(),max_loss_db=loss.max(),outside_scan_rms_deg=np.sqrt(np.mean(e[off]**2)),mean_relative_power_pct=100*df.relative_power.mean(),range_weighted_power_pct=100*ratio,range_weighted_loss_db=-10*np.log10(ratio),above_2dB_pct=100*np.mean(loss>MARGIN),scanning_pct=100*np.mean(~off)))
    s=pd.DataFrame(summary); s['gain_vs_baseline_db']=s.range_weighted_loss_db.iloc[0]-s.range_weighted_loss_db
    for reason in ('initial','periodic','power_drop','both'):
        s[reason+'_scans']=[0,int((observations.reason==reason).sum())]
    s['max_scan_gap_s']=[np.nan,observations.scan_start_s.diff().max()]
    s.to_csv(a.out/'summary.csv',index=False)
    pd.DataFrame([dict(trigger_db=a.trigger_db,scan_interval_s=a.scan_interval,cooldown_s=a.cooldown,average_window_s=a.average_window,scan_start_s=a.scan_start,noise_db=a.noise_db,seed=a.seed,phase_rate_hz=a.phase_rate,C=a.C,range_compensation=a.range_compensation)]).to_csv(a.out/'settings.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,key,label in zip(axes,['pointing_loss_db','received_power'],['Pointing loss [dB]','Normalized received power']):
        ax.plot(t,base[key],label='TLE + SGP4')
        ax.plot(t,active[key],label='TLE + SGP4 + combined Conscan')
        if key=='pointing_loss_db': ax.axhline(MARGIN,color='k',ls=':',label='2 dB limit')
        else: ax.plot(t,ideal,'k--',label='Perfect pointing')
        for row in observations.itertuples(): ax.axvspan(row.scan_start_s,row.scan_end_s,color='gray',alpha=.15)
        ax.set(xlabel='Elapsed time [s]',ylabel=label); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.savefig(a.out/'report_comparison.png',dpi=220)
    print(f'Trigger: {a.trigger_db:g} dB | Periodic interval: {a.scan_interval:g} s | Cooldown: {a.cooldown:g} s')
    print(observations[['scan_start_s','reason','trigger_loss_db','error_before_deg','error_after_deg']].to_string(index=False))
    print(s.to_string(index=False))
    if not a.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
