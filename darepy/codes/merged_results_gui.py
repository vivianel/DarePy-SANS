"""Browse actual saved merged curves and their recorded clipping/scaling."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
from .merged_results import read_merged, audit_text


class MergedResults(ttk.Frame):
    def __init__(self, parent, directory, log):
        super().__init__(parent)
        self.directory, self.log = directory, log
        self.files, self.lookup = [], {}
        self.preview = None
        actions = ttk.Frame(self); actions.pack(fill='x', pady=5)
        ttk.Button(actions, text='Refresh merged results', command=self.refresh).pack(side='left', padx=3)
        ttk.Button(actions, text='Save displayed figure…', command=self.save_figure).pack(side='left', padx=3)
        ttk.Label(actions, text='Find:').pack(side='left', padx=(12, 3))
        self.search = tk.StringVar()
        self.search.trace_add('write', lambda *_: self.populate())
        ttk.Entry(actions, textvariable=self.search, width=25).pack(side='left')
        ttk.Label(self, text='Plots are read from saved merged data; selecting a sample never saves a figure. '
                  'Details below show the decisions recorded during that merge.', wraplength=950).pack(anchor='w')
        panes = ttk.Panedwindow(self, orient='horizontal'); panes.pack(fill='both', expand=True, pady=5)
        left, self.plot_panel = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1); panes.add(self.plot_panel, weight=2)
        self.tree = ttk.Treeview(left, show='tree', height=14, selectmode='browse')
        self.tree.heading('#0', text='Merged sample'); self.tree.column('#0', width=240)
        self.tree.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(left, orient='vertical', command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky='ns'); self.tree.configure(yscrollcommand=scroll.set)
        left.columnconfigure(0, weight=1); left.rowconfigure(0, weight=1)
        self.tree.bind('<<TreeviewSelect>>', lambda _: self.show())
        self.details = ttk.Notebook(self); self.details.pack(fill='both', expand=True)
        self.texts = []
        for name in ('Skipped points', 'Scaling regions', 'File header'):
            panel = ttk.Frame(self.details); self.details.add(panel, text=name)
            text = tk.Text(panel, height=9, wrap='none', state='disabled')
            sy = ttk.Scrollbar(panel, orient='vertical', command=text.yview)
            sx = ttk.Scrollbar(panel, orient='horizontal', command=text.xview)
            text.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
            text.grid(row=0, column=0, sticky='nsew'); sy.grid(row=0, column=1, sticky='ns'); sx.grid(row=1, column=0, sticky='ew')
            panel.columnconfigure(0, weight=1); panel.rowconfigure(0, weight=1)
            self.texts.append(text)
        self.status = tk.StringVar(value='No merged results loaded.')
        ttk.Label(self, textvariable=self.status, wraplength=950).pack(fill='x', pady=4)
        self.refresh()

    def refresh(self):
        self.files = sorted((Path(self.directory())/'merged'/'data_merged').glob('*_merged.dat'))
        self.populate()

    def populate(self):
        selected = self.tree.selection()
        previous = self.lookup.get(selected[0]) if selected else None
        self.tree.delete(*self.tree.get_children()); self.lookup = {}
        needle = self.search.get().casefold()
        for index, filename in enumerate(self.files):
            if needle not in filename.stem.casefold():
                continue
            item = str(index); self.lookup[item] = filename
            self.tree.insert('', 'end', iid=item, text=filename.stem.removesuffix('_merged'))
        children = self.tree.get_children()
        if children:
            item = next((key for key, value in self.lookup.items() if value == previous), children[0])
            self.tree.selection_set(item); self.tree.see(item); self.show()
        else:
            self.status.set('No saved merged curves found.' if not self.files else 'No samples match the search.')
            if self.preview is not None:
                self.figure.clear(); self.preview.draw_idle()
            self.set_details(['', '', ''])

    def set_details(self, values):
        for text, value in zip(self.texts, values):
            text.configure(state='normal'); text.delete('1.0', 'end'); text.insert('1.0', value); text.configure(state='disabled')

    def show(self):
        selected = self.tree.selection()
        if not selected or selected[0] not in self.lookup:
            return
        try:
            result = read_merged(self.lookup[selected[0]])
            skipped, scaling = audit_text(result)
            self.set_details([skipped, scaling, '\n'.join(result['headers'])])
            if self.preview is None:
                from matplotlib.figure import Figure
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
                self.figure = Figure(figsize=(5, 3.8), dpi=90, layout='tight')
                self.preview = FigureCanvasTkAgg(self.figure, master=self.plot_panel)
                self.toolbar = NavigationToolbar2Tk(self.preview, self.plot_panel, pack_toolbar=False)
                self.toolbar.pack(side='bottom', fill='x')
                self.preview.get_tk_widget().pack(fill='both', expand=True)
            self.figure.clear(); ax = self.figure.add_subplot(111)
            data = result['data']; q, intensity, error = data[:, :3].T
            visible = np.isfinite(data[:, :3]).all(axis=1) & (q > 0) & (intensity > 0)
            ax.errorbar(q[visible], intensity[visible], yerr=np.abs(error[visible]), fmt='.', ms=3, lw=.5, label='Merged data')
            for record in (result['audit'] or {}).get('scaling', []):
                if record.get('qmin') is not None:
                    ax.axvspan(record['qmin'], record['qmax'], alpha=.12,
                               label=f"Fit {record['detector_m']:g} → {record['reference_m']:g} m")
            ax.set(xscale='log', yscale='log', xlabel='q [Å⁻¹]', ylabel='I(q) [cm⁻¹]', title=result['sample'])
            ax.grid(alpha=.2); ax.legend(fontsize=7)
            self.toolbar.update(); self.preview.draw_idle()
            self.status.set(f"{result['file'].name} · {visible.sum()}/{len(q)} finite positive points shown; "
                            'NaN/nonpositive values remain in the saved data. Shaded regions were used for scaling.')
        except Exception as error:
            self.set_details(['Could not read this saved result.', '', str(error)])
            if self.preview is not None:
                self.figure.clear(); self.preview.draw_idle()
            self.status.set(f'Could not display result: {error}')
            self.log(f'Merged results: {error}')

    def save_figure(self):
        if self.preview is None or not self.figure.axes:
            return
        filename = filedialog.asksaveasfilename(parent=self, defaultextension='.png',
                    filetypes=[('PNG figure', '*.png'), ('JPEG figure', '*.jpeg'), ('PDF figure', '*.pdf')])
        if filename:
            self.figure.savefig(filename, dpi=150)
            self.log(f'Saved displayed merged figure: {filename}')
