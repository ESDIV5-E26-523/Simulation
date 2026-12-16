"""Swarm-A S6: periodic conical scans versus conventional tracking.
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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path(__file__).with_name('swarm_a_pass2.csv'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results_swarm_a_periodic_scan'))
    p.add_argument('--scan-start',type=float,default=100.,help='seconds after pass start for first scan')
    p.add_argument('--scan-interval',type=float,default=30.,help='seconds between successive scan starts; at least one revolution')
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
    if not np.isfinite(a.scan_start) or a.scan_start<0:
        p.error('--scan-start must be nonnegative and finite')
    first=round(a.scan_start/DT)
    if first<0 or first+N>=len(t):
        raise ValueError('Require a full scan inside pass')
    if not np.isfinite(a.scan_interval) or a.scan_interval < PERIOD:
        p.error('--scan-interval must be at least one revolution (1 s)')
    if not np.isfinite(a.phase_rate) or a.phase_rate <= 0:
        p.error('--phase-rate must be positive and finite')
    # Schedule on the simulation grid without accumulating rounding drift.
    starts=[]
    m=0
    while True:
        i=round((a.scan_start+m*a.scan_interval)/DT)
        if i+N>=len(t): break
        if starts and i<starts[-1]+N:
            p.error('Scan windows overlap after time-grid rounding')
        starts.append(i)
        m+=1
    phase=2*np.pi*np.arange(N)/N
    scan=RADIUS*np.column_stack([np.cos(phase),np.sin(phase)])
    # Independent noise realizations for successive scan revolutions.
    noise=np.random.default_rng(a.seed).normal(0,a.noise_db,(len(starts),N))
    a.out.mkdir(parents=True,exist_ok=True)
    az_true,el_true=azel(truth); az_pred,el_pred=azel(q)
    theta=np.radians(angle(q,truth)); proj=np.einsum('nij,nj->ni',b,truth)
    actual=np.degrees(proj/np.sinc(theta[:,None]/np.pi))
    fig,ax=plt.subplots(3,2,figsize=(13,10),layout='constrained')
    fig2,bx=plt.subplots(3,1,figsize=(12,9),layout='constrained')
    ax[0,0].plot(t,np.degrees(np.unwrap(np.radians(az_true))), 'k',label='SP3 truth')
    ax[0,1].plot(t,el_true,'k',label='SP3 truth')
    bx[0].plot(t,actual[:,0],'k',label='True offset (evaluation only)')
    bx[1].plot(t,actual[:,1],'k',label='True offset (evaluation only)')
    summary=[]; observations=[]; samples=[]; phase_samples=[]; scanning=np.zeros(len(t),dtype=bool)
    for i in starts: scanning[i:i+N]=True
    for name in ['baseline','correlation']:
        d=np.zeros((len(t),2)); center=d.copy(); c=np.zeros(2)
        if name!='baseline':
            for m,i in enumerate(starts):
                j=i+N; before=c.copy()
                center[i:j]=c; d[i:j]=c+scan
                cmd=offset(q[i:j],b[i:j],d[i:j])
                ptrue=ideal[i:j]*np.exp(-K*angle(cmd,truth[i:j])**2)
                measured=ptrue*10**(noise[m]/10)
                ep=measured.copy()
                if a.range_compensation: ep*=(rho_pred[i:j]/rho_pred[i:j].mean())**2
                # Separate phase sensor stream; exact ideal revolution endpoints.
                if a.phase_rate<=0: raise ValueError('Phase rate must be positive')
                phase_time=np.r_[0.,np.arange(0.5/a.phase_rate,PERIOD,1/a.phase_rate),PERIOD]
                phase_deg=np.mod(360*phase_time/PERIOD,360)
                st,sp,sphi,scan_start,scan_end=synchronize_revolution(t[i:j]-t[i],ep,phase_time,phase_deg)
                C=a.C if a.C is not None else 2*K*RADIUS*sp.mean()
                delta=estimate(sp,sphi,C)
                print(f'Accepted revolution: duration={scan_end-scan_start:.6f} s, N={len(sp)}, C={C:.8g}, offsets={delta} deg')
                c=c+delta
                center[j:]=c; d[j:]=c
                # Reference truth is saved for evaluation, never fed to estimator.
                mid=i+N//2
                measured_obs=offset(q[mid:mid+1],b[mid:mid+1],c[None,:]); oa,oe=azel(measured_obs)
                obs=offset(q[j:j+1],b[j:j+1],c[None,:])
                observations.append(dict(method=name,scan_number=m+1,utc=dates[mid],elapsed_s=t[mid],available_utc=dates[j],available_elapsed_s=t[j],scaling_C=C,synchronized_samples=len(sp),az_observed_deg=oa[0],el_observed_deg=oe[0],delta_x_deg=delta[0],delta_y_deg=delta[1],correction_x_deg=c[0],correction_y_deg=c[1],true_x_deg=actual[j,0],true_y_deg=actual[j,1],error_before_deg=angle(offset(q[j:j+1],b[j:j+1],before[None,:]),truth[j:j+1])[0],error_after_deg=angle(obs,truth[j:j+1])[0]))
                samples.append(pd.DataFrame(dict(method=name,scan_number=m+1,utc=dates[i]+pd.to_timedelta(st,unit="s"),elapsed_s=t[i]+st,phase_deg=np.degrees(sphi),measured_power=measured[np.rint(st/DT).astype(int)],estimator_power=sp)))
                phase_samples.append(pd.DataFrame(dict(scan_number=m+1,elapsed_s=t[i]+phase_time,phase_deg=phase_deg)))
        cmd=offset(q,b,d)
        # Explicit parked-feed compensation for active system only. During scan
        # reflector follows scan centre; the offset feed produces the beam.
        reflector=cmd.copy()
        if name!='baseline':
            reflector[~scanning]=parked_reflector(cmd[~scanning])
            reflector[scanning]=offset(q[scanning],b[scanning],center[scanning])
            cmd[~scanning]=offset(reflector[~scanning],basis(reflector[~scanning]),np.tile([RADIUS,0.],((~scanning).sum(),1)))
        az,el=azel(cmd); raz,rel_el=azel(reflector); e=angle(cmd,truth); ce=angle(offset(q,b,center),truth)
        rel=np.exp(-K*e**2); power=ideal*rel; loss=-10*np.log10(rel)
        ratio=power.sum()/ideal.sum(); off=~scanning
        summary.append(dict(method=name,scans=0 if name=='baseline' else len(starts),rms_error_deg=np.sqrt(np.mean(e**2)),center_rms_deg=np.sqrt(np.mean(ce**2)),max_error_deg=e.max(),max_loss_db=loss.max(),outside_scan_rms_deg=np.sqrt(np.mean(e[off]**2)) if off.any() else np.nan,mean_relative_power_pct=100*rel.mean(),range_weighted_power_pct=100*ratio,range_weighted_loss_db=-10*np.log10(ratio),above_2dB_pct=100*np.mean(loss>MARGIN)))
        pd.DataFrame(dict(utc=dates,elapsed_s=t,az_true_deg=az_true,el_true_deg=el_true,az_sgp4_deg=az_pred,el_sgp4_deg=el_pred,az_cmd_deg=raz,el_cmd_deg=rel_el,az_beam_deg=az,el_beam_deg=el,position_error_m=np.linalg.norm(pred-ref,axis=1),range_km=rho/1000,pointing_error_deg=e,center_error_deg=ce,pointing_loss_db=loss,relative_power=rel,received_power=power,ideal_power=ideal,correction_x_deg=center[:,0],correction_y_deg=center[:,1],scanning=scanning if name!='baseline' else False)).to_csv(a.out/f'{name}.csv',index=False)
        for aa,y in zip(ax.flat,[np.degrees(np.unwrap(np.radians(az))),el,e,loss,100*rel,power]): aa.plot(t,y,label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name])
        bx[0].plot(t,center[:,0],label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name]); bx[1].plot(t,center[:,1],label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name]); bx[2].plot(t,ce,label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name])
    ax[2,1].plot(t,ideal,'k--',label='Perfect pointing'); ax[1,1].axhline(MARGIN,color='k',ls=':',label='2 dB limit')
    for aa,label in zip(ax.flat,['Azimuth [deg]','Elevation [deg]','Pointing error [deg]','Pointing loss [dB]','Relative power [%]','Power / ideal peak']):
        aa.set(xlabel='Elapsed time [s]',ylabel=label)
    for aa,label in zip(bx,['Required / applied cross-elevation [deg]','Required / applied elevation [deg]','Scan centre error [deg]']): aa.set(xlabel='Elapsed time [s]',ylabel=label)
    for aa in [*ax.flat,*bx]:
        for i in starts: aa.axvspan(t[i],t[i+N],color='gray',alpha=.15)
        aa.grid(alpha=.3); aa.legend(fontsize=8)
    fig.suptitle('Swarm-A S6 | Periodic conical scans'); fig.savefig(a.out/'comparison.png',dpi=180)
    fig2.suptitle('Swarm-A S6 | Estimated corrections versus SP3 reference'); fig2.savefig(a.out/'estimator_details.png',dpi=180)
    pd.DataFrame(observations).to_csv(a.out/'observations.csv',index=False)
    pd.concat(phase_samples,ignore_index=True).to_csv(a.out/'phase_sensor.csv',index=False)
    pd.concat(samples,ignore_index=True).to_csv(a.out/'scan_samples.csv',index=False)
    s=pd.DataFrame(summary); s['gain_vs_baseline_db']=s.range_weighted_loss_db.iloc[0]-s.range_weighted_loss_db; s.to_csv(a.out/'summary.csv',index=False)
    # Report-ready comparison: centre error, actual beam error, pointing loss, power.
    base=pd.read_csv(a.out/'baseline.csv'); active=pd.read_csv(a.out/'correlation.csv')
    fig3,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax3,key,ylabel in zip(axes.flat,['center_error_deg','pointing_error_deg','pointing_loss_db','relative_power'],['Scan centre error [deg]','Beam error [deg]','Pointing loss [dB]','Relative power [%]']):
        scale=100 if key=='relative_power' else 1
        ax3.plot(t,scale*base[key],label='TLE + SGP4')
        ax3.plot(t,scale*active[key],label='TLE + SGP4 + Conscan')
        if key=='center_error_deg': ax3.axhline(LIMIT,color='k',ls=':',label=f'{LIMIT:.3f} deg link-budget limit')
        ax3.set(xlabel='Elapsed time [s]',ylabel=ylabel); ax3.grid(alpha=.3); ax3.legend(fontsize=8)
    fig3.suptitle('Swarm-A S6 | Conventional versus periodic Conscan'); fig3.savefig(a.out/'report_comparison.png',dpi=220)
    fig4,axes4=plt.subplots(3,1,figsize=(10,7),layout='constrained',sharex=True)
    for ax4,key,ylabel in zip(axes4,['center_error_deg','pointing_error_deg','pointing_loss_db'],['Scan centre error [deg]','Beam error [deg]','Pointing loss [dB]']):
        ax4.plot(t,base[key],label='TLE + SGP4'); ax4.plot(t,active[key],label='Conscan')
        for i in starts: 
            ax4.axvspan(t[i],t[i+N],color='gray',alpha=.15)
        ax4.set(xlim=(max(0,t[first]-5),min(t[-1],t[first]+25)),ylabel=ylabel); ax4.grid(alpha=.3); ax4.legend(fontsize=8)
    axes4[-1].set_xlabel('Elapsed time [s]'); fig4.savefig(a.out/'initial_scan.png',dpi=220)
    # Separate report panels for direct inclusion in Typst.
    for key, ylabel, filename in [
        ('pointing_error_deg', 'Pointing error [deg]', 'pointing_error.png'),
        ('received_power', 'Normalized received power', 'received_power.png'),
        ('relative_power', 'Relative received power [%]', 'relative_power.png'),
        ('pointing_loss_db', 'Pointing loss [dB]', 'pointing_loss.png'),
    ]:
        f, aplot = plt.subplots(figsize=(8,4),layout='constrained')
        scale=100 if key=='relative_power' else 1
        aplot.plot(t,scale*base[key],label='TLE + SGP4')
        aplot.plot(t,scale*active[key],label='TLE + SGP4 + periodic Conscan')
        if key=='received_power':
            aplot.plot(t,ideal,'k--',label='Perfect pointing')
        if key=='pointing_loss_db':
            aplot.axhline(MARGIN,color='k',ls=':',label='2 dB limit')
        for i in starts:
            aplot.axvspan(t[i],t[i+N],color='gray',alpha=.15)
        aplot.set(xlabel='Elapsed time [s]',ylabel=ylabel)
        aplot.grid(alpha=.3); aplot.legend(fontsize=8)
        f.savefig(a.out/filename,dpi=220)
    f, aplot=plt.subplots(figsize=(8,4),layout='constrained')
    aplot.plot(t,base.received_power,label='TLE + SGP4')
    aplot.plot(t,active.received_power,label='Periodic Conscan')
    aplot.plot(t,ideal,'k--',label='Perfect pointing')
    for i in starts:
        aplot.axvspan(t[i],t[i+N],color='gray',alpha=.15)
    aplot.set(xlim=(max(0,t[first]-1),min(t[-1],t[first]+PERIOD+1)),xlabel='Elapsed time [s]',ylabel='Normalized received power')
    aplot.grid(alpha=.3); aplot.legend(fontsize=8)
    f.savefig(a.out/'scan_power.png',dpi=220)
    print('Scan starts [s]:',t[starts]); print(f'Radius: {RADIUS:.4f} deg; range compensation: {a.range_compensation}'); print(s.to_string(index=False))
    if not a.no_show: plt.show()
    else: plt.close('all')
if __name__=='__main__': main()