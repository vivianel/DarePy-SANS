"""Read saved integration products and draw on-demand review figures."""
import json
from pathlib import Path
import re
import numpy as np
from .merging_review import discover as discover_radial,load_curve


def associated(radial):
    radial=Path(radial)
    tail=radial.name[len('radial_integ_'):]
    return dict(review=radial.with_name('review_data_'+Path(tail).stem+'.npz'),
        cake=radial.with_name('azim_integ_'+tail),nist=radial.with_name('nist2D_'+tail),
        image=radial.with_name('pattern2D_'+tail),
        figure=radial.parent.parent/'figures'/('radial_integ_plot_combined_'+Path(tail).stem+'.jpeg'),tail=tail)


def save_review_data(radial,config,result,image,variance,cake):
    """One compressed numeric snapshot, no pickles and no generated figures."""
    from .integration_math import azimuthal_profiles
    geometry=result['integration'];ai=geometry['ai']
    cx,cy=geometry['beam_center_x'],geometry['beam_center_y']
    def q_axis(size,center,pixel):
        return 4*np.pi/(ai.wavelength*1e10)*np.sin(.5*np.arctan((np.arange(size)+.5-center)*pixel/ai.dist))
    arrays=dict(version=np.asarray(1),image=np.asarray(image),mask=np.asarray(geometry['int_mask'],dtype=bool),
        qx=q_axis(image.shape[1],cx,ai.pixel2),qy=q_axis(image.shape[0],cy,ai.pixel1))
    if variance is not None:arrays['variance']=np.asarray(variance)
    if cake is not None:arrays['cake']=np.asarray(cake)
    values=dict(config['analysis'],integration_points=geometry['integration_points'],
                pixel_range_azim=geometry.get('pixel_range_azim','10:50'))
    metadata=dict(distance_m=float(ai.dist),wavelength_A=float(ai.wavelength*1e10),beam_center=[cx,cy],
        spacing=values.get('integration_spacing','linear'),profile_ranges=[])
    try:
        profiles=azimuthal_profiles(ai,image,geometry['int_mask'],values,(cx,cy),variance)
        for i,profile in enumerate(profiles):
            arrays[f'profile_{i}']=np.column_stack((profile['angles'],profile['intensity'],profile['error']))
            metadata['profile_ranges'].append([profile['pixel_min'],profile['pixel_max']])
    except ValueError as error:
        metadata['profile_notice']=str(error)
        print('[REVIEW DATA] '+str(error))
    arrays['metadata']=np.asarray(json.dumps(metadata))
    file=associated(radial)['review'];temporary=file.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(file)
    return file


def discover(analysis,excluded=()):
    rows=discover_radial(analysis,excluded)
    for row in rows:
        files=associated(Path(analysis)/row['file'])
        row['has_2d']=any(files[key].is_file() for key in ('review','nist','image'))
        row['has_azimuthal']=files['review'].is_file() or files['cake'].is_file()
        row['has_figure']=files['figure'].is_file()
    return rows


def load(analysis,row):
    analysis=Path(analysis).resolve();radial=(analysis/row['file']).resolve()
    if analysis not in radial.parents:raise ValueError('Integration files must remain inside the analysis folder.')
    data=load_curve(analysis,row)
    output=dict(row=row,radial=data,image=None,qx=None,qy=None,cake=None,cake_angles=None,profiles=[],notices=[])
    files=associated(radial)
    if files['review'].is_file():
        try:
            with np.load(files['review'],allow_pickle=False) as bundle:
                if int(bundle['version'])!=1:raise ValueError('Unsupported numerical review data version.')
                metadata=json.loads(str(bundle['metadata']))
                output.update(image=np.where(bundle['mask'],np.nan,bundle['image']),qx=bundle['qx'],qy=bundle['qy'])
                if 'cake' in bundle:output['cake']=bundle['cake']
                for i,radii in enumerate(metadata.get('profile_ranges',[])):
                    output['profiles'].append(dict(label=f'Pixels {radii[0]:g}:{radii[1]:g}',data=bundle[f'profile_{i}']))
                if metadata.get('profile_notice'):output['notices'].append(metadata['profile_notice'])
        except (ValueError,KeyError,OSError) as error:output['notices'].append('Could not load numerical review data: '+str(error))
    if output['image'] is None:
        try:
            if files['nist'].is_file():
                points=np.loadtxt(files['nist'],ndmin=2)
                qx=np.unique(points[:,0]);qy=np.unique(points[:,1])
                if len(qx)*len(qy)!=len(points):raise ValueError('2D file does not contain a full rectangular grid.')
                image=np.full((len(qy),len(qx)),np.nan)
                image[np.searchsorted(qy,points[:,1]),np.searchsorted(qx,points[:,0])]=points[:,2]
                output.update(image=image,qx=qx,qy=qy)
            elif files['image'].is_file():output['image']=np.loadtxt(files['image'],delimiter=',',ndmin=2)
        except (OSError,ValueError) as error:output['notices'].append('Could not load saved 2D data: '+str(error))
    if output['cake'] is None and files['cake'].is_file():
        try:
            output['cake']=np.loadtxt(files['cake'],delimiter=',',ndmin=2)
            header=' '.join(line.lstrip('# ').strip() for line in files['cake'].read_text().splitlines() if line.startswith('#'))
            angles=re.search(r'Angles\s*\[([^]]+)\]',header)
            if angles:output['cake_angles']=np.fromstring(angles.group(1).replace(',',' '),sep=' ')
        except (OSError,ValueError) as error:output['notices'].append('Could not load saved sector data: '+str(error))
    if not output['profiles']:
        for profile in sorted(radial.parent.glob('azim_profile_*_'+files['tail'])):
            try:
                values=np.loadtxt(profile,delimiter=',',ndmin=2)
                if values.shape[1]<2:raise ValueError('Profile needs angle and intensity.')
                label=profile.name.split('_'+files['tail'])[0].replace('azim_profile_','')
                output['profiles'].append(dict(label=label,data=values))
            except (OSError,ValueError) as error:output['notices'].append(profile.name+': '+str(error))
    output['sectors']=[]
    if output['cake'] is not None:
        cake=output['cake'];count=(cake.shape[1]-1)//2
        if count<1 or 1+2*count!=cake.shape[1]:
            output['notices'].append('Invalid saved sector-cake dimensions.');output['cake']=None
        else:
            angles=output['cake_angles']
            if angles is None or len(angles)!=count:angles=(np.arange(count)+.5)*360/count
            output['cake_angles']=angles
            for i in range(count):
                output['sectors'].append(dict(angle=float(angles[i]),data=np.column_stack((cake[:,0],cake[:,1+i],cake[:,1+count+i]))))
    if not output['sectors']:
        for sector in sorted(radial.parent.glob('sector_Iq_chi*_'+files['tail'])):
            try:
                angle=float(re.match(r'sector_Iq_chi(-?[\d.]+)_',sector.name).group(1))
                output['sectors'].append(dict(angle=angle,data=np.loadtxt(sector,delimiter=',',ndmin=2)))
            except (ValueError,AttributeError,OSError) as error:output['notices'].append(sector.name+': '+str(error))
    return output


def draw(figure,bundles,azimuthal=False):
    """Same four-/six-panel content, built from saved numbers without reduction."""
    from matplotlib.colors import LogNorm
    figure.clear();axes=figure.subplots(3 if azimuthal else 2,2);primary=bundles[0]
    row=primary['row'];image=primary['image']
    def missing(ax,title,message):
        ax.set_title(title);ax.text(.5,.5,message,ha='center',va='center',wrap=True,fontsize=8,transform=ax.transAxes);ax.set_axis_off()
    if image is None:
        for ax,title in [(axes[0,0],'Saved 2D detector (linear)'),(axes[1,0],'Saved 2D detector (log)')]:
            missing(ax,title,'No saved 2D numerical data.\nFor future reductions enable numerical review data.\nAn older saved figure can still be opened if available.')
    else:
        extent=None
        if primary['qx'] is not None:
            extent=[primary['qx'].min(),primary['qx'].max(),primary['qy'].min(),primary['qy'].max()]
        for ax,logarithmic in [(axes[0,0],False),(axes[1,0],True)]:
            values=np.ma.masked_invalid(image)
            if logarithmic:values=np.ma.masked_where(image<=0,values)
            if logarithmic and values.count()==0:
                missing(ax,'Saved 2D detector (log)','No positive 2D intensities.');continue
            artist=ax.imshow(values,origin='lower',aspect='equal',extent=extent,cmap='viridis',norm=LogNorm() if logarithmic else None)
            figure.colorbar(artist,ax=ax,orientation='horizontal',shrink=.75,pad=.15)
            ax.set(title=f"Saved 2D detector ({'log' if logarithmic else 'linear'}) — {row['distance_m']:g} m",
                   xlabel='qx [Å⁻¹]' if extent is not None else 'Pixel x',ylabel='qy [Å⁻¹]' if extent is not None else 'Pixel y')
    radial_ax=axes[0,1]
    for bundle in bundles:
        item=bundle['row'];data=bundle['radial']
        radial_ax.errorbar(data[:,0],data[:,1],yerr=np.abs(data[:,2]),fmt='.-',ms=2,lw=.6,
                          label=f"{item['distance_m']:g} m · {item['scan']} / {item['frame']}")
    radial_ax.set(xscale='log',yscale='symlog',xlabel='q [Å⁻¹]',ylabel='I(q) [saved units]',title='Saved radial integrations')
    finite=np.concatenate([b['radial'][:,1][np.isfinite(b['radial'][:,1])] for b in bundles])
    if len(finite) and np.all(finite>0):radial_ax.set_yscale('log')
    radial_ax.grid(alpha=.2);radial_ax.legend(fontsize=6,ncol=2 if len(bundles)>4 else 1)
    cake_ax=axes[1,1];cake=primary['cake']
    if cake is not None:
        count=(cake.shape[1]-1)//2;values=cake[:,1:1+count].T
        positive=np.ma.masked_where(~np.isfinite(values)|(values<=0),values)
        if positive.count():
            edges=np.r_[cake[0,0],(cake[:-1,0]+cake[1:,0])/2,cake[-1,0]]
            angles=primary['cake_angles']
            angle_edges=(np.r_[angles[0]-(angles[1]-angles[0])/2,(angles[:-1]+angles[1:])/2,
                               angles[-1]+(angles[-1]-angles[-2])/2] if count>1 else np.array([0,360]))
            artist=cake_ax.pcolormesh(edges,angle_edges,positive,norm=LogNorm(),cmap='viridis',shading='flat')
            figure.colorbar(artist,ax=cake_ax,orientation='horizontal',shrink=.75,pad=.15)
            cake_ax.set(title='Saved sector cake (log colour)',xlabel='q [Å⁻¹]',ylabel='Azimuth [degrees]')
        else:missing(cake_ax,'Saved sector cake','No positive saved sector intensities.')
    else:missing(cake_ax,'Saved sector cake','No saved sector data.\nEnable numerical review data or azimuthal data export for future reductions.')
    if azimuthal:
        sector_ax,profile_ax=axes[2]
        for bundle in bundles:
            item=bundle['row']
            for sector in bundle['sectors']:
                data=sector['data'];sector_ax.plot(data[:,0],data[:,1],'.-',ms=1,lw=.6,
                    label=f"{item['distance_m']:g} m · {sector['angle']:g}°")
            for profile in bundle['profiles']:
                data=profile['data'];profile_ax.errorbar(data[:,0],data[:,1],yerr=np.abs(data[:,2]) if data.shape[1]>2 else None,
                    fmt='.-',ms=2,lw=.7,label=f"{item['distance_m']:g} m · {profile['label']}")
        sector_ax.set(xscale='log',yscale='symlog',xlabel='q [Å⁻¹]',ylabel='I(q) [saved units]',title='Saved radial curves by sector')
        profile_ax.set(xlabel='Azimuth [degrees]',ylabel='Mean intensity [saved units]',title='Saved azimuthal profiles')
        if sector_ax.lines:sector_ax.legend(fontsize=5,ncol=2)
        else:missing(sector_ax,'Saved radial curves by sector','No saved sector curves.')
        if profile_ax.lines:profile_ax.legend(fontsize=6)
        else:missing(profile_ax,'Saved azimuthal profiles','No saved annulus profiles. Enable numerical review data or azimuthal export for future reductions.')
        sector_ax.grid(alpha=.2);profile_ax.grid(alpha=.2)
    sample=row['sample'] if all(b['row']['sample']==row['sample'] for b in bundles) else 'Selected measurements'
    figure.suptitle(f"{sample} — saved integration check; 2D panels: scan {row['scan']}, frame {row['frame']}",fontsize=10)
    return axes
