"""On-demand single-scan integration without writing analysis products."""
from concurrent.futures import ThreadPoolExecutor
import queue
import tkinter as tk
from tkinter import ttk
from .integration_math import settings


class IntegrationReview(ttk.Frame):
    def __init__(self,parent,initial,configuration,config_file,save,log):
        super().__init__(parent)
        self.configuration,self.config_file,self.log=configuration,config_file,log
        self.settings_entries={};self.canvas=None;self.closed=False;self.poll_id=None
        self.executor=ThreadPoolExecutor(max_workers=1);self.events=queue.Queue()
        controls=ttk.LabelFrame(self,text='Integration settings');controls.pack(fill='x',pady=4)
        fields=[('integration_points','Radial integration points',100,None),
                ('integration_spacing','q sampling','linear',('linear','logarithmic')),
                ('sectors_nr','Azimuthal sectors',2,None),
                ('pixel_range_azim','Detector pixel-radius ranges','10:50',None),
                ('save_format_2d','2D data format','nist_ascii',('nist_ascii','array_2d'))]
        for index,(key,label,default,choices) in enumerate(fields):
            ttk.Label(controls,text=label).grid(row=index,column=0,sticky='w',padx=5,pady=3)
            widget=ttk.Combobox(controls,values=choices,state='readonly') if choices else ttk.Entry(controls)
            if choices:widget.set(initial.get(key,default))
            else:widget.insert(0,str(initial.get(key,default)))
            widget.grid(row=index,column=1,sticky='ew',padx=5,pady=3);self.settings_entries[key]=widget
        controls.columnconfigure(1,weight=1)
        for index,(key,label) in enumerate([('save_data_azimuthal','Save azimuthal profiles and sector data during reduction'),
                                            ('save_2d_patterns','Save corrected 2D detector data during reduction')],start=len(fields)):
            var=tk.BooleanVar(master=self,value=bool(initial.get(key,False)))
            ttk.Checkbutton(controls,text=label,variable=var).grid(row=index,column=0,columnspan=2,sticky='w',padx=5,pady=3)
            self.settings_entries[key]=var
        ttk.Label(self,text='Pixel radii are measured from the beam centre, for example 10:30, 40:60. '
                  'Linear/logarithmic q bins use fixed geometry bounds so samples at the same geometry share q positions. '
                  'Quick preview uses raw counts with the configured geometry and mask; it is not an absolute reduction.',
                  wraplength=1050).pack(anchor='w',pady=4)
        actions=ttk.Frame(self);actions.pack(fill='x',pady=5)
        ttk.Label(actions,text='Scan number:').pack(side='left')
        self.scan=tk.StringVar(master=self)
        self.scan_box=ttk.Combobox(actions,textvariable=self.scan,width=11,postcommand=self.refresh_scans)
        self.scan_box.pack(side='left',padx=4)
        ttk.Label(actions,text='Frame (from 0):').pack(side='left')
        self.frame=tk.StringVar(master=self,value='0');ttk.Entry(actions,textvariable=self.frame,width=5).pack(side='left',padx=4)
        self.mode=tk.StringVar(master=self,value='Both')
        ttk.Combobox(actions,textvariable=self.mode,values=('Radial','Azimuthal','Both'),state='readonly',width=13).pack(side='left',padx=4)
        self.run_button=tk.Button(actions,text='PREVIEW SCAN',bg='#2196F3',fg='white',command=self.start)
        self.run_button.pack(side='left',padx=4)
        ttk.Button(actions,text='Save settings',command=save).pack(side='left',padx=4)
        self.status=tk.StringVar(master=self,value='Choose a scan and click Preview. No integration files, figures or caches are saved by preview.')
        ttk.Label(self,textvariable=self.status,wraplength=1050).pack(fill='x',pady=4)
        self.plot_panel=ttk.Frame(self);self.plot_panel.pack(fill='both',expand=True)

    def refresh_scans(self):
        import csv
        from pathlib import Path
        try:
            config=self.configuration();flags=config.get('analysis_flags',{})
            folder=Path(config['analysis_paths']['project_base'])/('analysis_'+str(flags['add_id']) if flags.get('add_id') else 'analysis')
            with (folder/'all_files.csv').open(encoding='utf-8-sig',newline='') as stream:
                scans=sorted({int(row['scan']) for row in csv.DictReader(stream)})
            self.scan_box.configure(values=[str(scan) for scan in scans])
        except (OSError,KeyError,ValueError):
            self.scan_box.configure(values=())

    def start(self):
        try:
            config=self.configuration()
            settings(config['analysis_flags'])
            scan=int(self.scan.get());frame=int(self.frame.get());mode=self.mode.get();file=self.config_file()
            if scan<0 or frame<0:raise ValueError('Scan and frame must be non-negative whole numbers.')
        except (ValueError,TypeError) as error:
            self.status.set(str(error));return
        if str(self.run_button['state'])=='disabled':return
        self.run_button.configure(state='disabled');self.status.set(f'Integrating scan {scan}, frame {frame}…')
        def work():
            from .integration_preview import preview
            return preview(config,file,scan,frame,mode)
        future=self.executor.submit(work)
        future.add_done_callback(lambda result:self.events.put(result))
        self.poll_id=self.after(100,self.poll)

    def poll(self):
        self.poll_id=None
        if self.closed:return
        try:future=self.events.get_nowait()
        except queue.Empty:
            self.poll_id=self.after(100,self.poll);return
        self.run_button.configure(state='normal')
        try:self.show(future.result())
        except Exception as error:
            self.status.set(f'Preview: {error}');self.log(f'Integration preview: {error}')

    def show(self,result):
        import numpy as np
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
        from matplotlib.colors import LogNorm
        from matplotlib.patches import Circle
        if self.canvas is None:
            self.figure=Figure(figsize=(10,6),dpi=90,layout='tight')
            self.canvas=FigureCanvasTkAgg(self.figure,master=self.plot_panel)
            self.toolbar=NavigationToolbar2Tk(self.canvas,self.plot_panel,pack_toolbar=False)
            self.toolbar.pack(side='bottom',fill='x');self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.figure.clear();axes=self.figure.subplots(2,2)
        image=np.ma.masked_where(result['mask']|~np.isfinite(result['image'])|(result['image']<=0),result['image'])
        axes[0,0].imshow(image,origin='lower',norm=LogNorm(),cmap='viridis',
                         extent=(0,image.shape[1],0,image.shape[0]))
        cx,cy=result['center'];axes[0,0].plot(cx,cy,'r+')
        for i,(low,high) in enumerate(result['settings']['ranges']):
            color=f'C{i%10}'
            for radius in (low,high):axes[0,0].add_patch(Circle((cx,cy),radius,fill=False,color=color,lw=.8))
        if result['settings']['sectors_nr']<=36:
            radius=max(result['image'].shape)
            for angle in np.linspace(0,2*np.pi,result['settings']['sectors_nr'],endpoint=False):
                axes[0,0].plot([cx,cx+radius*np.cos(angle)],[cy,cy+radius*np.sin(angle)],'w--',lw=.4,alpha=.5)
        axes[0,0].set(xlim=(0,result['image'].shape[1]),ylim=(0,result['image'].shape[0]),title='Detector: mask, annuli and sectors',xlabel='Pixel x',ylabel='Pixel y')
        if result['radial'] is not None:
            q,intensity,error=result['radial'];axes[0,1].errorbar(q,intensity,yerr=error,fmt='.-',ms=2,lw=.6)
            axes[0,1].set_xscale('log');axes[0,1].set_yscale('log')
        axes[0,1].set(title=f"Radial: {result['settings']['integration_spacing']} q bins",xlabel='q [Å⁻¹]',ylabel='Raw-count intensity')
        if result['sectors'] is not None:
            intensity,q,angles,error=result['sectors']
            for index,angle in enumerate(angles):axes[1,0].plot(q,intensity[index],'.-',ms=1,lw=.5,label=f'{angle:g}°')
            axes[1,0].set_xscale('log');axes[1,0].set_yscale('log')
            if len(angles)<=12:axes[1,0].legend(fontsize=6)
        axes[1,0].set(title='Radial curves by sector',xlabel='q [Å⁻¹]',ylabel='Raw-count intensity')
        for profile in result['profiles']:
            axes[1,1].errorbar(profile['angles'],profile['intensity'],yerr=profile['error'],fmt='.-',ms=2,lw=.7,
                label=f"Pixels {profile['pixel_min']:g}:{profile['pixel_max']:g}")
        axes[1,1].set(title='Azimuthal profiles in selected pixel annuli',xlabel='Azimuth [degrees]',ylabel='Mean raw-count intensity')
        if result['profiles']:axes[1,1].legend(fontsize=7)
        for ax in axes.flat:ax.grid(alpha=.15)
        self.figure.suptitle(f"Scan {result['scan']}, frame {result['frame']} — {result['sample']} — {result['distance']:g} m (raw preview)")
        self.toolbar.update();self.canvas.draw_idle()
        self.status.set('Preview updated. Try new binning, sectors or annuli, then save settings for full reduction. No files written.')

    def destroy(self):
        self.closed=True
        if self.poll_id is not None:self.after_cancel(self.poll_id)
        self.executor.shutdown(wait=False,cancel_futures=True)
        if self.canvas is not None:
            draw=getattr(self.canvas,'_idle_draw_id',None)
            if draw:self.canvas.get_tk_widget().after_cancel(draw)
        super().destroy()
