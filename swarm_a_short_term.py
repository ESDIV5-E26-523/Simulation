"""Swarm-A Pass 2: fixed SP3 reference versus five short-term historical TLEs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sgp4.api import Satrec, SGP4_ERRORS
from sgp4.conveniences import sat_epoch_datetime
from astropy.time import Time
from astropy.coordinates import TEME, ITRS, CartesianRepresentation
from astropy import units as u
from astropy.utils import iers
iers.conf.auto_download = False
iers.conf.iers_degraded_accuracy = "warn"

TLES = [
('1 39452U 13067B   26280.24482849  .00007862  00000-0  13409-3 0  9992',
 '2 39452  87.3374  14.6183 0003009 100.1410 260.0191 15.51144218723619'),
('1 39452U 13067B   26279.92225707  .00008599  00000-0  14674-3 0  9996',
 '2 39452  87.3373  14.7380 0003004 100.1395 260.0205 15.51139376723564'),
('1 39452U 13067B   26279.59968454  .00008783  00000-0  14994-3 0  9992',
 '2 39452  87.3372  14.8577 0002995 100.2969 259.8630 15.51133571723512'),
('1 39452U 13067B   26279.27711080  .00009713  00000-0  16592-3 0  9998',
 '2 39452  87.3371  14.9772 0003000 100.2448 259.9152 15.51129221723460'),
('1 39452U 13067B   26277.92228722  .00010581  00000-0  18098-3 0  9992',
 '2 39452  87.3369  15.4803 0002975 101.2525 258.9070 15.51102380723257'),
('1 39452U 13067B   26273.92221086  .00006516  00000-0  11141-3 0  9999',
 '2 39452  87.3371  16.9644 0002825 101.9801 258.1777 15.51041789722639'),
('1 39452U 13067B   26266.30873347  .00008281  00000-0  14248-3 0  9998',
 '2 39452  87.3363  19.7877 0002611 102.4574 257.6980 15.50905821721459'),
('1 39452U 13067B   26263.92131085  .00007812  00000-0  13455-3 0  9997',
 '2 39452  87.3356  20.6736 0002541 101.9970 258.1576 15.50866497721083'),
]
LAT, LON, HEIGHT, HPBW, LIMIT = 57.014474, 9.986848, 0., 3.2, 0.32

def geometry():
    p,l = np.radians([LAT,LON]); s,c = np.sin(p),np.cos(p)
    sl,cl = np.sin(l),np.cos(l)
    f=1/298.257223563; e2=f*(2-f); n=6378137/np.sqrt(1-e2*s*s)
    gs=np.array([(n+HEIGHT)*c*cl,(n+HEIGHT)*c*sl,(n*(1-e2)+HEIGHT)*s])
    R=np.array([[-sl,cl,0],[-s*cl,-s*sl,c],[c*cl,c*sl,s]])
    return gs,R

def angles(q):
    e,n,up=q.T
    return np.degrees(np.arctan2(e,n))%360, np.degrees(np.arctan2(up,np.hypot(e,n)))

def rms(x):
    return np.sqrt(np.mean(x*x))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('swarm_a_pass2.csv'))
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('results_swarm_a_short_term'))
    parser.add_argument('--no-show',action='store_true')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.reference); utc=pd.to_datetime(df.utc,utc=True)
    if len(df)!=38 or utc.iloc[0]!=pd.Timestamp('2026-10-07T10:59:52Z') or utc.iloc[-1]!=pd.Timestamp('2026-10-07T11:06:02Z') or not (utc.diff().iloc[1:].dt.total_seconds()==10).all():
        raise ValueError('Expected the original 38 Pass 2 samples at 10 s spacing.')
    times=Time(utc.to_numpy(dtype='datetime64[ns]'),scale='utc')
    ref=df[['x_m','y_m','z_m']].to_numpy(float)
    gs,R=geometry(); ref_enu=(ref-gs)@R.T
    az_ref,el_ref=angles(ref_enu); rho=np.linalg.norm(ref_enu,axis=1)
    for key,val in [('az_deg',az_ref),('el_deg',el_ref),('range_km',rho/1000)]:
        if key in df and not np.allclose(df[key],val,atol=1e-6,rtol=0):
            raise ValueError(f'SP3 reference {key} inconsistent with GS coordinates')
    elapsed=(utc-utc.iloc[0]).dt.total_seconds().to_numpy()
    fig,ax=plt.subplots(3,2,figsize=(14,10),layout='constrained')
    # Unwrap azimuth for plotting only; align predictions with reference branch.
    az_plot=np.degrees(np.unwrap(np.radians(az_ref)))

    summary=[]
    for i,lines in enumerate(TLES[:7],1):
        sat=Satrec.twoline2rv(*lines)
        epoch=pd.Timestamp(sat_epoch_datetime(sat)); age=(utc.iloc[0]-epoch).total_seconds()/3600
        if age<0: raise ValueError('Future TLE is not allowed')
        err,r_km,_=sat.sgp4_array(times.jd1,times.jd2)
        if np.any(err): raise RuntimeError(f'S{i}: '+str([(int(j),SGP4_ERRORS.get(int(err[j]),'unknown')) for j in np.flatnonzero(err)]))
        pred=TEME(CartesianRepresentation(r_km.T*u.km),obstime=times).transform_to(ITRS(obstime=times)).cartesian.xyz.to_value(u.m).T
        q=(pred-gs)@R.T; az,el=angles(q)
        eps=np.degrees(np.arctan2(np.linalg.norm(np.cross(ref_enu,q),axis=1),np.sum(ref_enu*q,axis=1)))
        pos=np.linalg.norm(pred-ref,axis=1)/1000
        loss=40*np.log10(2)*(eps/HPBW)**2; ratio=10**(-loss/10)
        weights=(rho.min()/rho)**2
        result=pd.DataFrame(dict(utc=utc,elapsed_s=elapsed,az_ref_deg=az_ref,el_ref_deg=el_ref,az_pred_deg=az,el_pred_deg=el,x_pred_m=pred[:,0],y_pred_m=pred[:,1],z_pred_m=pred[:,2],range_ref_m=rho,position_error_km=pos,pointing_error_deg=eps,pointing_loss_db=loss,power_relative_to_ideal=ratio,power_relative_to_ideal_peak=weights*ratio))
        result.to_csv(args.out/f'S{i}.csv',index=False)
        summary.append(dict(scenario=f'S{i}',tle_epoch_utc=epoch,age_hours=age,age_days=age/24,rms_position_km=rms(pos),rms_position_m=1000*rms(pos),rms_pointing_deg=rms(eps),max_pointing_deg=eps.max(),mean_pointing_loss_db=loss.mean(),max_pointing_loss_db=loss.max(),mean_relative_power_pct=100*ratio.mean(),range_weighted_relative_power_pct=100*np.sum(weights*ratio)/np.sum(weights),loss_of_mean_ratio_db=-10*np.log10(ratio.mean()),samples_above_limit_pct=100*np.mean(eps>LIMIT)))
        label=f'S{i}: {age:.2f} h' if age<48 else f'S{i}: {age/24:.2f} d'
        azp=np.degrees(np.unwrap(np.radians(az))); azp+=360*round((az_plot[0]-azp[0])/360)
        for a,v in zip(ax.flat,[(az-az_ref+180)%360-180,el-el_ref,pos*1000,eps,loss,100*ratio]): a.plot(elapsed,v,label=label)
    ax[1,1].axhline(LIMIT,color='black',ls=':',label='0.32° limit')
    for a,y in zip(ax.flat,['Azimuth prediction error [deg]','Elevation prediction error [deg]','Position error [m]','Pointing error [deg]','Gaussian pointing loss [dB]','Relative power [%]']):
        a.set(xlabel='Elapsed time [s]',ylabel=y); a.grid(alpha=.3)
    ax[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle('Swarm-A Pass 2 | short-term TLE prediction errors')
    fig.savefig(args.out/'short_term_comparison.png',dpi=180)
    s=pd.DataFrame(summary); s.to_csv(args.out/'summary.csv',index=False)
    fig2,b=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    x=s.age_hours
    b[0,0].scatter(x,s.rms_position_m)
    b[0,1].scatter(x,s.rms_pointing_deg,label='RMS'); b[0,1].scatter(x,s.max_pointing_deg,label='Maximum'); b[0,1].axhline(LIMIT,color='black',ls=':',label='0.32° limit'); b[0,1].legend()
    b[1,0].scatter(x,s.mean_relative_power_pct,label='Mean normalized'); b[1,0].scatter(x,s.range_weighted_relative_power_pct,label='Range weighted'); b[1,0].legend()
    b[1,1].scatter(x,s.samples_above_limit_pct)
    for a,y in zip(b.flat,['RMS position error [m]','Pointing error [deg]','Relative received power [%]','Samples above 0.32° [%]']):
        a.set(xlabel='TLE age at pass start [hours]',ylabel=y); a.grid(alpha=.3,which='both')
    fig2.suptitle('Prediction accuracy vs TLE age | Swarm-A Pass 2')
    fig2.savefig(args.out/'accuracy_vs_age.png',dpi=180)
    print(s.to_string(index=False,float_format=lambda x:f'{x:.6g}'))
    print('\nGaussian main-beam model: large off-axis losses are extrapolations, not measured attenuation.')
    print('Results:',args.out)
    if not args.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
