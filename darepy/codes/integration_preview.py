"""Read-only quick integration of one raw scan using current geometry and mask."""
from pathlib import Path
import re
import numpy as np
from .integration_math import settings,radial,sectors,azimuthal_profiles


def preview(configuration,config_file,scan,frame=0,mode='Both'):
    import h5py
    import yaml
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    from .utils import parse_scan_list
    if int(scan) in parse_scan_list(configuration.get('pipeline_control',{}).get('exclude_files',[])):
        raise ValueError(f'Scan {scan} is excluded in the experiment configuration.')
    root=Path(configuration['analysis_paths']['raw_data'])
    if not root.is_absolute():root=Path(config_file).resolve().parent/root
    matches=[p for p in root.iterdir() if p.suffix.lower() in ('.hdf','.h5','.nxs')
             and (m:=re.search(r'(\d+)$',p.name.split('.')[0])) and int(m.group())==int(scan)]
    if len(matches)!=1:raise ValueError(f'Expected one raw file for scan {scan}; found {len(matches)}.')
    with (Path(config_file).resolve().parent/'instrument_registry.yaml').open(encoding='utf-8') as stream:
        registry=yaml.safe_load(stream)
    instrument=configuration['instrument_setup']['which_instrument'];hardware=registry[instrument]
    if instrument=='SANS-I':
        paths=('entry1/SANS/detector/counts','entry1/SANS/detector/x_position','entry1/SANS/Dornier-VS/lambda','entry1/sample/name')
    elif instrument=='SANS-LLB':
        paths=('entry0/central_data/data','entry0/SANS-LLB/central_detector/distance','entry0/SANS-LLB/velocity_selector/wavelength','entry0/sample/name')
    else:raise ValueError('Quick preview supports SANS-I and SANS-LLB.')
    with h5py.File(matches[0],'r') as hdf:
        counts=hdf[paths[0]]
        frames=counts.shape[0] if counts.ndim>2 else 1
        if int(frame)!=frame or not 0<=frame<frames:raise ValueError(f'Frame must be between 0 and {frames-1}.')
        image=np.squeeze(np.asarray(counts[frame] if counts.ndim>2 else counts[()],dtype=float))
        distance=round(float(np.asarray(hdf[paths[1]]).ravel()[0])/1000.,2)
        wl=float(np.asarray(hdf[paths[2]]).ravel()[0])*10
        sample=np.asarray(hdf[paths[3]]).ravel()[0]
        if isinstance(sample,bytes):sample=sample.decode('utf-8')
    if image.ndim!=2:raise ValueError('The selected frame must be a 2D detector image.')
    geometry=configuration['detector_geometry']
    def distance_value(mapping):
        return next((v for k,v in mapping.items() if abs(float(k)-distance)<.011),None)
    center=distance_value(geometry['beam_center_guess'])
    if center is None:raise ValueError(f'No beam center configured at {distance:g} m.')
    if isinstance(center,str):center=[float(v) for v in center.split(',')]
    center=list(map(float,center));pixel=float(hardware['pixel_size'])
    chosen_wl=configuration['pipeline_control'].get('wavelength','auto')
    if chosen_wl!='auto':wl=float(chosen_wl)
    ai=AzimuthalIntegrator(dist=distance,poni1=center[1]*pixel,poni2=center[0]*pixel,
                           pixel1=pixel,pixel2=pixel,wavelength=wl*1e-10)
    ai.setChiDiscAtZero()
    # Reuse the production mask builder, which only changes its supplied dict.
    import sys
    codes=str(Path(__file__).resolve().parent)
    if codes not in sys.path:sys.path.insert(0,codes)
    from setup_integrator import generate_beamstop_mask
    masks={float(k):v for k,v in geometry.get('beamstopper_coordinates',{}).items()}
    runtime=dict(instrument=dict(hardware,detector_size=image.shape[0]),
                 analysis=dict(beam_center_guess={distance:center},beamstopper_coordinates=masks))
    mask,_=generate_beamstop_mask(runtime,{},str(distance).replace('.','p'))
    config=settings(configuration['analysis_flags']);variance=np.maximum(image,0)
    output=dict(image=image,mask=mask,center=center,distance=distance,sample=str(sample),scan=int(scan),frame=int(frame),
                settings=config,radial=None,sectors=None,profiles=[])
    if mode in ('Radial','Both'):
        output['radial']=radial(ai,image,mask,config,variance)
    if mode in ('Azimuthal','Both'):
        output['sectors']=sectors(ai,image,mask,config,variance)
        output['profiles']=azimuthal_profiles(ai,image,mask,config,center,variance)
    return output
