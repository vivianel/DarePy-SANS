"""Browse saved reductions by sample and detector distance; never reduce raw data."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import tkinter as tk
from tkinter import ttk
from . import integration_check as check


class IntegrationCheck(ttk.Frame):
    def __init__(self,parent,directory,exclusions,log):
        super().__init__(parent)
        self.directory,self.exclusions,self.log=directory,exclusions,log
        self.rows=[];self.lookup={};self.analysis=None;self.active_rows=[];self.bundles=[]
        self.canvas=None;self.loading=False;self.closed=False;self.request=0;self.poll_id=None
        self.pending=False
        self.showing_saved=False
        self.executor=ThreadPoolExecutor(max_workers=1);self.events=queue.Queue()
        actions=ttk.Frame(self);actions.pack(fill='x',pady=4)
        ttk.Button(actions,text='Refresh saved integrations',command=self.refresh).pack(side='left',padx=3)
        ttk.Label(actions,text='Find sample / scan:').pack(side='left',padx=4)
        self.search=tk.StringVar(master=self);self.search.trace_add('write',lambda *_:self.populate())
        ttk.Entry(actions,textvariable=self.search,width=23).pack(side='left',padx=4)
        self.mode=tk.StringVar(master=self,value='Radial')
        choice=ttk.Combobox(actions,textvariable=self.mode,values=('Radial','Radial + azimuthal'),state='readonly',width=22)
        choice.pack(side='left',padx=4);choice.bind('<<ComboboxSelected>>',lambda _:self.render())
        more=ttk.Frame(self);more.pack(fill='x',pady=3)
        ttk.Button(more,text='Show existing saved figure',command=self.show_saved_figure).pack(side='left',padx=3)
        ttk.Button(more,text='Redraw from saved data',command=self.render).pack(side='left',padx=3)
        ttk.Label(self,text='Select a sample to overlay its detector distances; expand it to inspect a scan/frame. '
                  'Plots are created only on selection. The toolbar can zoom, pan or save the displayed figure. '
                  'Missing numerical exports are reported; raw reduction is never rerun here.',wraplength=1100).pack(anchor='w',pady=4)
        panes=ttk.Panedwindow(self,orient='horizontal');panes.pack(fill='both',expand=True)
        left,self.plot_panel=ttk.Frame(panes),ttk.Frame(panes);panes.add(left,weight=1);panes.add(self.plot_panel,weight=2)
        self.tree=ttk.Treeview(left,columns=('distance','scan','frame','image','azim','figure'),height=18,selectmode='browse')
        for key,title,width in [('#0','Sample / measurement',200),('distance','Distance [m]',85),('scan','Scan',70),
                                ('frame','Frame',50),('image','2D data',65),('azim','Azimuthal',80),('figure','Saved figure',85)]:
            self.tree.heading(key,text=title);self.tree.column(key,width=width,minwidth=45)
        sy=ttk.Scrollbar(left,orient='vertical',command=self.tree.yview);sx=ttk.Scrollbar(left,orient='horizontal',command=self.tree.xview)
        self.tree.configure(yscrollcommand=sy.set,xscrollcommand=sx.set)
        self.tree.grid(row=0,column=0,sticky='nsew');sy.grid(row=0,column=1,sticky='ns');sx.grid(row=1,column=0,sticky='ew')
        left.rowconfigure(0,weight=1);left.columnconfigure(0,weight=1)
        self.tree.tag_configure('excluded',foreground='#888888')
        self.tree.bind('<<TreeviewSelect>>',self.selected)
        self.status=tk.StringVar(master=self,value='Refresh the saved integrations to start. No figures are saved automatically by this review.')
        ttk.Label(self,textvariable=self.status,wraplength=1100).pack(fill='x',pady=4)
        ttk.Label(self.plot_panel,text='Select a sample or scan to view its saved integration.').pack(pady=30)

    def refresh(self):
        try:
            self.request+=1;self.pending=False;self.bundles=[];self.active_rows=[]
            self.analysis=Path(self.directory()).resolve()
            self.rows=check.discover(self.analysis,self.exclusions());self.populate()
            self.status.set(f'{len(self.rows)} saved measurements, {len({r["sample"] for r in self.rows})} samples. '
                            'Select a row; unavailable 2D/azimuthal data are not reconstructed from raw counts.')
        except Exception as error:self.status.set(str(error));self.log(f'Check integration: {error}')

    def populate(self):
        self.loading=True;self.tree.delete(*self.tree.get_children());self.lookup={}
        groups=defaultdict(list);term=self.search.get().casefold().strip()
        for row in self.rows:
            if not term or term in row['sample'].casefold() or term in str(row['scan']):groups[row['sample']].append(row)
        for i,(name,rows) in enumerate(sorted(groups.items())):
            rows=sorted(rows,key=lambda r:(r['distance_m'],r['scan'],r['frame']))
            key=f'g{i}';self.lookup[key]=rows
            distances=', '.join(f'{d:g}' for d in sorted({r['distance_m'] for r in rows}))
            self.tree.insert('','end',iid=key,text=name,values=(distances,f'{len(rows)} runs','',
                f"{sum(r['has_2d'] for r in rows)}/{len(rows)}",f"{sum(r['has_azimuthal'] for r in rows)}/{len(rows)}",
                f"{sum(r['has_figure'] for r in rows)}/{len(rows)}"))
            for j,row in enumerate(rows):
                child=f'{key}:{j}';self.lookup[child]=[row]
                self.tree.insert(key,'end',iid=child,text=f"{row['distance_m']:g} m · scan {row['scan']}"+(' (excluded)' if row['blocked'] else ''),
                    values=(f"{row['distance_m']:g}",row['scan'],row['frame'],
                        'Yes' if row['has_2d'] else 'No','Yes' if row['has_azimuthal'] else 'No','Yes' if row['has_figure'] else 'No'),
                    tags=('excluded',) if row['blocked'] else ())
        self.loading=False

    def selected(self,event=None):
        if self.loading or not self.tree.selection():return
        rows=self.lookup.get(self.tree.selection()[0],[])
        self.active_rows=[r for r in rows if not r['blocked']];self.bundles=[];self.request+=1
        self.pending=False;self.showing_saved=False
        if self.canvas is not None:
            self.figure.clear();ax=self.figure.add_subplot(111);ax.set_axis_off()
            ax.text(.5,.5,'Loading saved data…' if self.active_rows else 'Excluded measurements',ha='center',va='center',transform=ax.transAxes)
            self.canvas.draw_idle()
        if not self.active_rows:
            self.status.set('These measurements are excluded in the experiment configuration.');return
        request=self.request;analysis=self.analysis;rows=list(self.active_rows)
        self.pending=True
        self.status.set('Loading saved integration data…')
        def read():
            bundles=[];notices=[]
            for row in rows:
                try:bundles.append(check.load(analysis,row))
                except (ValueError,OSError) as error:notices.append(f"Scan {row['scan']}: {error}")
            return request,bundles,notices
        future=self.executor.submit(read);future.add_done_callback(lambda f:self.events.put(f))
        if self.poll_id is None:self.poll_id=self.after(100,self.poll)

    def poll(self):
        self.poll_id=None
        if self.closed:return
        while True:
            try:future=self.events.get_nowait()
            except queue.Empty:break
            try:
                request,bundles,notices=future.result()
                if request!=self.request:continue
                self.pending=False
                self.bundles=bundles
                if not self.showing_saved:self.render()
                if notices:
                    self.status.set(' | '.join(notices))
                    for notice in notices:self.log(notice)
            except Exception as error:self.status.set(f'Integration check: {error}')
        if self.pending:self.poll_id=self.after(100,self.poll)

    def ensure_canvas(self):
        if self.canvas is not None:return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
        for widget in self.plot_panel.winfo_children():widget.destroy()
        self.figure=Figure(figsize=(10,8),dpi=90,layout='tight')
        self.canvas=FigureCanvasTkAgg(self.figure,master=self.plot_panel)
        self.toolbar=NavigationToolbar2Tk(self.canvas,self.plot_panel,pack_toolbar=False);self.toolbar.pack(side='bottom',fill='x')
        self.canvas.get_tk_widget().pack(fill='both',expand=True)

    def render(self):
        self.showing_saved=False
        if not self.bundles:return
        self.ensure_canvas()
        try:
            check.draw(self.figure,self.bundles,self.mode.get()=='Radial + azimuthal')
            self.toolbar.update();self.canvas.draw_idle()
            missing=[]
            if self.bundles[0]['image'] is None:missing.append('2D numerical data unavailable for the primary scan')
            if self.mode.get()=='Radial + azimuthal' and not any(b['profiles'] for b in self.bundles):missing.append('saved annulus profiles unavailable')
            notices=[n for b in self.bundles for n in b['notices']]
            self.status.set(f'{len(self.bundles)} measurement(s) shown from saved data. '
                +('; '.join(missing)+'. ' if missing else '')+'No reduction or automatic figure saving performed. '+'; '.join(notices))
        except Exception as error:self.status.set(f'Integration display: {error}')

    def show_saved_figure(self):
        if not self.active_rows:
            self.status.set('Select a sample or measurement first.');return
        file=next((check.associated(self.analysis/row['file'])['figure'] for row in self.active_rows
                   if check.associated(self.analysis/row['file'])['figure'].is_file()),None)
        if file is None:
            self.status.set('No existing saved figure for this measurement. Use the saved numerical-data view.');return
        from matplotlib.image import imread
        self.showing_saved=True
        self.ensure_canvas();self.figure.clear();ax=self.figure.add_subplot(111)
        ax.imshow(imread(file));ax.set_axis_off();self.toolbar.update();self.canvas.draw_idle()
        self.status.set('Showing the existing figure as originally saved: '+file.name)

    def destroy(self):
        self.closed=True
        if self.poll_id is not None:self.after_cancel(self.poll_id)
        self.executor.shutdown(wait=False,cancel_futures=True)
        if self.canvas is not None:
            draw=getattr(self.canvas,'_idle_draw_id',None)
            if draw:self.canvas.get_tk_widget().after_cancel(draw)
        super().destroy()
