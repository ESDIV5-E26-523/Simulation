"""Sentinel-1D baseline: historical GP/OMM + SGP4 versus POE."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sgp4.api import Satrec, SGP4_ERRORS
from sgp4 import omm
from astropy.time import Time
from astropy.coordinates import TEME, ITRS, CartesianRepresentation
from astropy import units as u

# Assumed standard CelesTrak GP column ordering; confirm against source.
ELEMENTS = dict(OBJECT_NAME='SENTINEL-1D', OBJECT_ID='2025-251A',
    EPOCH='2026-11-10T15:15:18.503712', MEAN_MOTION='14.59200317',
    ECCENTRICITY='0.00013014', INCLINATION='98.1817', RA_OF_ASC_NODE='319.9110',
    ARG_OF_PERICENTER='90.2632', MEAN_ANOMALY='269.8717', EPHEMERIS_TYPE='0',
    CLASSIFICATION_TYPE='U', NORAD_CAT_ID='66315', ELEMENT_SET_NO='999',
    REV_AT_EPOCH='5408', BSTAR='2.5076034E-05', MEAN_MOTION_DOT='7.2E-07',
    MEAN_MOTION_DDOT='0')
LAT, LON, HEIGHT, HPBW = 57.014474, 9.986848, 0., 3.2

def geometry():
    p,l = np.radians([LAT,LON]); s,c = np.sin(p),np.cos(p)
    sl,cl = np.sin(l),np.cos(l)
    f=1/298.257223563; e2=f*(2-f); n=6378137/np.sqrt(1-e2*s*s)
    gs=np.array([(n+HEIGHT)*c*cl,(n+HEIGHT)*c*sl,(n*(1-e2)+HEIGHT)*s])
    R=np.array([[-sl,cl,0],[-s*cl,-s*sl,c],[c*cl,c*sl,s]])
    return gs,R

def angles(q):
    e,n,u0=q.T
    return np.degrees(np.arctan2(e,n))%360, np.degrees(np.arctan2(u0,np.hypot(e,n)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('sentinel1d_pass1.csv'))
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    parser.add_argument('--no-show',action='store_true')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.reference); utc=pd.to_datetime(df.utc,utc=True)
    times=Time(utc.to_numpy(dtype='datetime64[ns]'),scale='utc')
    ref=df[['x_m','y_m','z_m']].to_numpy(float)
    gs,R=geometry(); ref_enu=(ref-gs)@R.T
    az_ref,el_ref=angles(ref_enu)
    for key,val in [('az_deg',az_ref),('el_deg',el_ref)]:
        if key in df and not np.allclose(df[key],val,atol=1e-6,rtol=0):
            raise ValueError(f'POE reference {key} inconsistent with GS coordinates')
    sat=Satrec(); omm.initialize(sat,ELEMENTS)
    err,r_km,_=sat.sgp4_array(times.jd1,times.jd2)
    if np.any(err):
        raise RuntimeError(str([(int(i),SGP4_ERRORS.get(int(err[i]),'unknown')) for i in np.flatnonzero(err)]))
    teme=TEME(CartesianRepresentation(r_km.T*u.km),obstime=times)
    pred=teme.transform_to(ITRS(obstime=times)).cartesian.xyz.to_value(u.m).T
    pred_enu=(pred-gs)@R.T; az_pred,el_pred=angles(pred_enu)
    # atan2 is numerically stable even for tiny angular separations.
    eps=np.degrees(np.arctan2(np.linalg.norm(np.cross(ref_enu,pred_enu),axis=1),np.sum(ref_enu*pred_enu,axis=1)))
    poserr=np.linalg.norm(pred-ref,axis=1)
    loss=40*np.log10(2)*(eps/HPBW)**2
    ratio=10**(-loss/10)
    rho=np.linalg.norm(ref_enu,axis=1)
    # Optional range-dependent received power, normalized to ideal peak power.
    power=(rho.min()/rho)**2*ratio
    elapsed=(utc-utc.iloc[0]).dt.total_seconds().to_numpy()
    result=pd.DataFrame(dict(utc=utc,elapsed_s=elapsed,az_ref_deg=az_ref,el_ref_deg=el_ref,
        az_pred_deg=az_pred,el_pred_deg=el_pred,x_pred_m=pred[:,0],y_pred_m=pred[:,1],z_pred_m=pred[:,2],
        range_ref_m=rho,position_error_m=poserr,pointing_error_deg=eps,pointing_loss_db=loss,
        power_relative_to_ideal=ratio,power_relative_to_ideal_peak=power))
    result.to_csv(args.out/'baseline.csv',index=False)
    print(f'Samples: {len(df)}; pointing RMS: {np.sqrt(np.mean(eps**2)):.6f} deg')
    print(f'Max pointing error: {eps.max():.6f} deg; position RMS: {np.sqrt(np.mean(poserr**2)):.3f} m')
    print(f'Mean relative power: {ratio.mean():.9f}; loss of mean ratio: {-10*np.log10(ratio.mean()):.6f} dB')
    fig,ax=plt.subplots(3,2,figsize=(11,9),layout='constrained')
    for a0,ref0,pred0,label in [(ax[0,0],az_ref,az_pred,'Azimuth [deg]'),(ax[0,1],el_ref,el_pred,'Elevation [deg]')]:
        a0.plot(elapsed,ref0,label='POE'); a0.plot(elapsed,pred0,'--',label='SGP4'); a0.set_ylabel(label); a0.legend()
    for a0,y,label in [(ax[1,0],poserr,'Position error [m]'),(ax[1,1],eps,'Pointing error [deg]'),(ax[2,0],loss,'Pointing loss [dB]'),(ax[2,1],ratio,'Power / ideal power')]:
        a0.plot(elapsed,y); a0.set_ylabel(label)
    for a0 in ax.flat: a0.set_xlabel('Elapsed time [s]'); a0.grid(alpha=.3)
    fig.savefig(args.out/'baseline.png',dpi=180)
    if not args.no_show: plt.show()

if __name__=='__main__': main()
