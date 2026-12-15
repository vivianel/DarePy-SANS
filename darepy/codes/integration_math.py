"""Shared geometry-fixed radial/sector bins and detector-pixel annuli."""
import re
import numpy as np


def pixel_ranges(value):
    if isinstance(value,(list,tuple)):
        if len(value)==2 and all(isinstance(v,(int,float)) for v in value):value=[value]
        if all(isinstance(v,(list,tuple)) and len(v)==2 for v in value):
            value=', '.join(f'{a}:{b}' for a,b in value)
        else:value=', '.join(map(str,value))
    parts=str(value).split(',')
    ranges=[]
    for part in parts:
        match=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*',part)
        if not match:raise ValueError('Use pixel-radius ranges such as 10:50, 60:90.')
        low,high=map(float,match.groups())
        if high<=low:raise ValueError('Each pixel range needs an increasing, non-negative radius.')
        ranges.append((low,high))
    if not ranges:raise ValueError('Provide at least one pixel-radius range.')
    return ranges


def settings(values):
    result=dict(values)
    for key,default,minimum in [('integration_points',100,2),('sectors_nr',2,1)]:
        value=float(result.get(key,default))
        if not np.isfinite(value) or value<minimum or int(value)!=value:
            raise ValueError(f'{key} must be a whole number ≥{minimum}.')
        result[key]=int(value)
    result['integration_spacing']=str(result.get('integration_spacing','linear')).lower()
    if result['integration_spacing'] not in ('linear','logarithmic'):
        raise ValueError('Integration spacing must be linear or logarithmic.')
    value = result.get('pixel_range_azim')
    if value is None or not str(value).strip():
        value = '10:50'
    result['pixel_range_azim'] = value
    result['ranges'] = pixel_ranges(value)
    result['save_format_2d']=result.get('save_format_2d','nist_ascii')
    if result['save_format_2d'] not in ('nist_ascii','array_2d'):
        raise ValueError('2D data format must be nist_ascii or array_2d.')
    return result


def radial_axis(ai,shape,permanent_mask,spacing):
    """Bounds depend only on geometry/mask, never on counts or exposure."""
    q=ai.qArray(shape=shape)/10.
    active=np.isfinite(q)&(q>0)&~np.asarray(permanent_mask,dtype=bool)
    if not active.any():raise ValueError('No unmasked detector pixels with positive q.')
    low,high=float(q[active].min()),float(q[active].max())
    if high<=low:raise ValueError('Detector geometry has no usable radial extent.')
    if spacing=='linear':return 'q_A^-1',(low,high),lambda values:np.asarray(values)
    from pyFAI import units
    name='darepy_logq_A^-1'
    if name not in units.RADIAL_UNITS:
        units.register_radial_unit(name,scale=1.,label='ln(q [Å⁻¹])',
            equation=lambda x,y,z,wavelength:np.log(np.maximum(.1*units.eq_q(x,y,z,wavelength),1e-300)))
    return name,(np.log(low),np.log(high)),np.exp


def radial(ai,image,mask,values,variance=None):
    config=settings(values)
    unit,bounds,inverse=radial_axis(ai,image.shape,mask,config['integration_spacing'])
    dynamic=np.asarray(mask,dtype=bool)|~np.isfinite(image)|(image<=0)
    if variance is not None:dynamic|=~np.isfinite(variance)|(variance<0)
    result=ai.integrate1d(image,npt=config['integration_points'],variance=variance,mask=dynamic,
        correctSolidAngle=True,unit=unit,radial_range=bounds,method='splitpixel',safe=True,
        error_model='azimuthal' if variance is None else None,flat=None,dark=None)
    return inverse(result[0]),np.asarray(result[1]),np.asarray(result[2])


def sectors(ai,image,mask,values,variance=None):
    config=settings(values)
    unit,bounds,inverse=radial_axis(ai,image.shape,mask,config['integration_spacing'])
    dynamic=np.asarray(mask,dtype=bool)|~np.isfinite(image)|(image<=0)
    if variance is not None:dynamic|=~np.isfinite(variance)|(variance<0)
    result=ai.integrate2d_ng(image,config['integration_points'],npt_azim=config['sectors_nr'],
        variance=variance,mask=dynamic,correctSolidAngle=True,unit=unit,radial_range=bounds,
        azimuth_range=(0.,360.),
        method=('full','csr','cython'),safe=True,error_model='azimuthal' if variance is None else None,flat=None,dark=None)
    return np.asarray(result[0]),inverse(result[1]),np.asarray(result[2]),np.asarray(result[3])


def azimuthal_profiles(ai,image,mask,values,center,variance=None):
    config=settings(values)
    yy,xx=np.indices(image.shape)
    radius=np.hypot(xx+.5-center[0],yy+.5-center[1])
    chi=np.rad2deg(ai.center_array(shape=image.shape,unit='chi_rad'))%360
    sector=np.minimum((chi/(360/config['sectors_nr'])).astype(int),config['sectors_nr']-1)
    angles=(np.arange(config['sectors_nr'])+.5)*360/config['sectors_nr']
    solid=ai.solidAngleArray(shape=image.shape)
    profiles=[]
    for low,high in config['ranges']:
        annular=np.asarray(mask,dtype=bool)|(radius<low)|(radius>=high)
        if not ((~annular)&np.isfinite(image)&(image>0)).any():
            raise ValueError(f'Pixel-radius range {low:g}:{high:g} contains no usable pixels.')
        usable=(~annular)&np.isfinite(image)&(image>0)&np.isfinite(solid)&(solid>0)
        if variance is not None:usable &= np.isfinite(variance)&(variance>=0)
        normalization=np.bincount(sector[usable],weights=solid[usable],minlength=len(angles))
        signal=np.bincount(sector[usable],weights=image[usable],minlength=len(angles))
        good=normalization>0
        mean=np.full(len(angles),np.nan);sigma=mean.copy()
        mean[good]=signal[good]/normalization[good]
        # Each original detector pixel contributes once. Pooling already-split
        # q bins would lose covariance and give a bin-count-dependent error.
        if variance is not None:
            summed_variance=np.bincount(sector[usable],weights=variance[usable],minlength=len(angles))
            sigma[good]=np.sqrt(summed_variance[good])/normalization[good]
        else:
            count=np.bincount(sector[usable],minlength=len(angles))
            residual=image[usable]/solid[usable]-mean[sector[usable]]
            scatter=np.bincount(sector[usable],weights=residual**2,minlength=len(angles))
            enough=count>1;sigma[enough]=np.sqrt(scatter[enough]/(count[enough]*(count[enough]-1)))
        profiles.append(dict(pixel_min=low,pixel_max=high,angles=angles,
            intensity=mean,error=sigma))
    return profiles
