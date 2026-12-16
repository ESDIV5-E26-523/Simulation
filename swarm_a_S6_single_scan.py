"""Swarm-A S6: single conical scan versus conventional tracking.
Run with swarm_a_pass2.csv in the same folder. Ideal motors, Gaussian beam, ideal parked-feed compensation.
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
def estimate(power,r=RADIUS):
    """Same positive power samples, no true directions or true range."""
    phase=2*np.pi*np.arange(len(power))/len(power); cs=np.column_stack([np.cos(phase),np.sin(phase)])
    mean=power.mean(); z=power-mean
    # Report's linearized correlation, C approximated using measured scan mean.
    corr=2*(z@cs)/(len(power)*2*K*r*mean)
    return corr
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path(__file__).with_name('swarm_a_pass2.csv'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results_swarm_a_S6_single_scan'))
    p.add_argument('--scan-start',type=float,default=0.,help='seconds after pass start')
    p.add_argument('--noise-db',type=float,default=0.,help='standard deviation of multiplicative power noise in dB')
    p.add_argument('--seed',type=int,default=1); p.add_argument('--range-compensation',action='store_true',help='compensate both estimators with SGP4 predicted range'); p.add_argument('--no-show',action='store_true'); a=p.parse_args()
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
    first=round(a.scan_start/DT)
    if first<0 or first+N>=len(t):
        raise ValueError('Require a full scan inside pass')
    starts=[first]
    phase=2*np.pi*np.arange(N)/N
    scan=RADIUS*np.column_stack([np.cos(phase),np.sin(phase)])
    # Common noise realization; later scan powers differ because centers differ.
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
    summary=[]; observations=[]; samples=[]; scanning=np.zeros(len(t),dtype=bool)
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
                delta=estimate(ep)
                c=c+delta
                center[j:]=c; d[j:]=c
                # Reference truth is saved for evaluation, never fed to estimator.
                obs=offset(q[j:j+1],b[j:j+1],c[None,:]); oa,oe=azel(obs)
                observations.append(dict(method=name,scan_number=m+1,utc=dates[j],elapsed_s=t[j],az_observed_deg=oa[0],el_observed_deg=oe[0],delta_x_deg=delta[0],delta_y_deg=delta[1],correction_x_deg=c[0],correction_y_deg=c[1],true_x_deg=actual[j,0],true_y_deg=actual[j,1],error_before_deg=angle(offset(q[j:j+1],b[j:j+1],before[None,:]),truth[j:j+1])[0],error_after_deg=angle(obs,truth[j:j+1])[0]))
                samples.append(pd.DataFrame(dict(method=name,scan_number=m+1,utc=dates[i:j],elapsed_s=t[i:j],phase_deg=np.degrees(phase),measured_power=measured,estimator_power=ep)))
        cmd=offset(q,b,d); az,el=azel(cmd); e=angle(cmd,truth); ce=angle(offset(q,b,center),truth)
        rel=np.exp(-K*e**2); power=ideal*rel; loss=-10*np.log10(rel)
        ratio=power.sum()/ideal.sum(); off=~scanning
        summary.append(dict(method=name,scans=0 if name=='baseline' else len(starts),rms_error_deg=np.sqrt(np.mean(e**2)),center_rms_deg=np.sqrt(np.mean(ce**2)),max_error_deg=e.max(),max_loss_db=loss.max(),outside_scan_rms_deg=np.sqrt(np.mean(e[off]**2)) if off.any() else np.nan,mean_relative_power_pct=100*rel.mean(),range_weighted_power_pct=100*ratio,range_weighted_loss_db=-10*np.log10(ratio),above_2dB_pct=100*np.mean(loss>MARGIN)))
        pd.DataFrame(dict(utc=dates,elapsed_s=t,az_true_deg=az_true,el_true_deg=el_true,az_sgp4_deg=az_pred,el_sgp4_deg=el_pred,az_cmd_deg=az,el_cmd_deg=el,position_error_m=np.linalg.norm(pred-ref,axis=1),range_km=rho/1000,pointing_error_deg=e,center_error_deg=ce,pointing_loss_db=loss,relative_power=rel,received_power=power,ideal_power=ideal,correction_x_deg=center[:,0],correction_y_deg=center[:,1],scanning=scanning if name!='baseline' else False)).to_csv(a.out/f'{name}.csv',index=False)
        for aa,y in zip(ax.flat,[np.degrees(np.unwrap(np.radians(az))),el,e,loss,100*rel,power]): aa.plot(t,y,label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name])
        bx[0].plot(t,center[:,0],label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name]); bx[1].plot(t,center[:,1],label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name]); bx[2].plot(t,ce,label={'baseline':'TLE + SGP4','correlation':'TLE + SGP4 + Conscan'}[name])
    ax[2,1].plot(t,ideal,'k--',label='Perfect pointing'); ax[1,1].axhline(MARGIN,color='k',ls=':',label='2 dB limit')
    for aa,label in zip(ax.flat,['Azimuth [deg]','Elevation [deg]','Pointing error [deg]','Pointing loss [dB]','Relative power [%]','Power / ideal peak']):
        aa.set(xlabel='Elapsed time [s]',ylabel=label)
    for aa,label in zip(bx,['Cross-elevation correction [deg]','Elevation correction [deg]','Scan centre error [deg]']): aa.set(xlabel='Elapsed time [s]',ylabel=label)
    for aa in [*ax.flat,*bx]:
        for i in starts: aa.axvspan(t[i],t[i+N],color='gray',alpha=.15)
        aa.grid(alpha=.3); aa.legend(fontsize=8)
    fig.suptitle('Swarm-A S6 | Single conical scan'); fig.savefig(a.out/'comparison.png',dpi=180)
    fig2.suptitle('Swarm-A S6 | Estimated corrections versus SP3 reference'); fig2.savefig(a.out/'estimator_details.png',dpi=180)
    pd.DataFrame(observations).to_csv(a.out/'observations.csv',index=False)
    pd.concat(samples,ignore_index=True).to_csv(a.out/'scan_samples.csv',index=False)
    s=pd.DataFrame(summary); s['gain_vs_baseline_db']=s.range_weighted_loss_db.iloc[0]-s.range_weighted_loss_db; s.to_csv(a.out/'summary.csv',index=False)
    # Report-ready comparison: centre error, actual beam error, pointing loss, power.
    base=pd.read_csv(a.out/'baseline.csv'); active=pd.read_csv(a.out/'correlation.csv')
    fig3,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax3,key,ylabel in zip(axes.flat,['center_error_deg','pointing_error_deg','pointing_loss_db','relative_power'],['Scan centre error [deg]','Beam error [deg]','Pointing loss [dB]','Relative power [%]']):
        scale=100 if key=='relative_power' else 1
        ax3.plot(t,scale*base[key],label='TLE + SGP4')
        ax3.plot(t,scale*active[key],label='TLE + SGP4 + Conscan')
        if key=='center_error_deg': ax3.axhline(LIMIT,color='k',ls=':',label='1.304 deg link-budget limit')
        ax3.set(xlabel='Elapsed time [s]',ylabel=ylabel); ax3.grid(alpha=.3); ax3.legend(fontsize=8)
    fig3.suptitle('Swarm-A S6 | Conventional versus single Conscan'); fig3.savefig(a.out/'report_comparison.png',dpi=220)
    fig4,axes4=plt.subplots(3,1,figsize=(10,7),layout='constrained',sharex=True)
    for ax4,key,ylabel in zip(axes4,['center_error_deg','pointing_error_deg','pointing_loss_db'],['Scan centre error [deg]','Beam error [deg]','Pointing loss [dB]']):
        ax4.plot(t,base[key],label='TLE + SGP4'); ax4.plot(t,active[key],label='Conscan')
        for i in starts: 
            if t[i]<25: ax4.axvspan(t[i],t[i+N],color='gray',alpha=.15)
        ax4.set(xlim=(0,25),ylabel=ylabel); ax4.grid(alpha=.3); ax4.legend(fontsize=8)
    axes4[-1].set_xlabel('Elapsed time [s]'); fig4.savefig(a.out/'initial_scan.png',dpi=220)
    print('Scan starts [s]:',t[starts]); print(f'Radius: {RADIUS:.4f} deg; range compensation: {a.range_compensation}'); print(s.to_string(index=False))
    if not a.no_show: plt.show()
    else: plt.close('all')
if __name__=='__main__': main()
