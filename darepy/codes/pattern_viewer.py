"""Interactive raw detector preview and fixed-scale series export."""
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk, messagebox

import h5py
import numpy as np
import yaml
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image


PATHS = {
    'SANS-I': ('entry1/SANS/detector/counts', 'entry1/SANS/detector/x_position',
               'entry1/SANS/Dornier-VS/lambda', 'entry1/sample/name'),
    'SANS-LLB': ('entry0/central_data/data', 'entry0/SANS-LLB/central_detector/distance',
                 'entry0/SANS-LLB/velocity_selector/wavelength', 'entry0/sample/name'),
}


def q_edges(shape, center, pixel, distance, wavelength):
    cx, cy = center
    if not np.isfinite([cx, cy, pixel, distance, wavelength]).all() or min(
            pixel, distance, wavelength) <= 0 or (cx == cy == 0):
        raise ValueError('Check beam centre, pixel size, distance and wavelength for q axes.')
    y, x = np.indices((shape[0]+1, shape[1]+1), dtype=float)
    x -= cx
    y -= cy
    radius = np.hypot(x, y)
    q = 4*np.pi/wavelength * np.sin(np.arctan2(radius*pixel, distance)/2)
    scale = np.divide(q, radius, out=np.zeros_like(q), where=radius > 0)
    return x*scale, y*scale


def limits(images, log, low, high):
    lo, hi = np.inf, -np.inf
    if not low or not high:
        for image in images:
            valid = image[np.isfinite(image) & (image > 0 if log else True)]
            if valid.size:
                lo, hi = min(lo, valid.min()), max(hi, valid.max())
        if lo == hi and not low and not high:
            lo, hi = (lo/2, hi*2) if log else (lo-1, hi+1)
    lo, hi = float(low or lo), float(high or hi)
    if not np.isfinite([lo, hi]).all() or lo >= hi or (log and lo <= 0):
        raise ValueError('Choose increasing limits in counts. Log scale needs positive values.')
    return (LogNorm if log else Normalize)(lo, hi)


def preview_counts(image):
    """Fill nonpositive pixels from original positive neighbours in one pass."""
    replace = image <= 0
    if not replace.any():
        return image
    valid = np.isfinite(image) & (image > 0)
    padded = np.pad(np.where(valid, image, 0.0), 1)
    total = np.zeros_like(image, dtype=float)
    count = np.zeros_like(image, dtype=np.uint8)
    rows, cols = image.shape
    for dy in range(3):
        for dx in range(3):
            if dy == dx == 1:
                continue
            neighbour = padded[dy:dy+rows, dx:dx+cols]
            total += neighbour
            count += neighbour > 0
    return np.divide(total, count, out=image.astype(float), where=replace & (count > 0))


class Patterns:
    def __init__(self, config, filename):
        self.config = config
        self.base = Path(filename).resolve().parent
        self.instrument = config['instrument_setup']['which_instrument']
        self.paths = PATHS[self.instrument]
        root = self.base / config['analysis_paths']['raw_data']
        self.files = sorted((int(m.group()), p) for p in root.iterdir()
                            if p.suffix.lower() in ('.hdf', '.h5', '.nxs')
                            and (m := re.search(r'([0-9]+)$', p.name.split('.')[0])))
        if not self.files:
            raise ValueError(f'No numbered detector files in {root}')
        self.bg = None
        opts = config['plot_2d']
        if opts.get('enable_bg_subtraction'):
            matches = [p for n, p in self.files if n == int(opts['background_scan_nr'])]
            if len(matches) != 1:
                raise ValueError('Select a unique background scan or disable subtraction.')
            self.bg = self.read(matches[0], 0)[0]

    def count(self, path):
        with h5py.File(path) as f:
            data = f[self.paths[0]]
            return data.shape[0] if data.ndim > 2 else 1

    def read(self, path, index, use_q=False):
        counts, det, wl, sample = self.paths
        with h5py.File(path) as f:
            data = f[counts]
            image = np.asarray(data[index] if data.ndim > 2 else data[()], float).squeeze()
            if image.ndim != 2:
                raise ValueError(f'Expected a 2D frame in {path.name}')
            if self.bg is not None:
                if image.shape != self.bg.shape:
                    raise ValueError('Background and detector sizes differ.')
                image -= self.bg
            name = np.asarray(f[sample]).ravel()[0] if sample in f else ''
            if isinstance(name, bytes):
                name = name.decode(errors='replace')
            edges = None
            if use_q:
                d = round(float(np.asarray(f[det]).ravel()[0])/1000, 2)
                w = self.config.get('pipeline_control', {}).get('wavelength', 'auto')
                if w == 'auto':
                    w = float(np.asarray(f[wl]).ravel()[0])*10
                centers = self.config['detector_geometry']['beam_center_guess']
                center = next((v for k,v in centers.items() if abs(float(k)-d)<.011), None)
                if center is None:
                    raise ValueError(f'Configure a beam centre at {d:g} m for q axes.')
                if isinstance(center, str):
                    center = center.split(',')
                with (self.base/'instrument_registry.yaml').open(encoding='utf8') as stream:
                    pixel = yaml.safe_load(stream)[self.instrument]['pixel_size']
                edges = q_edges(image.shape, list(map(float, center)), float(pixel), d, float(w))
            return image, edges, name

    def display_frame(self, path, index, use_q=False):
        image, edges, name = self.read(path, index, use_q)
        return preview_counts(image), edges, name

    def draw(self, fig, path, index, use_q, norm, *, frame=None):
        image, edges, name = self.display_frame(path, index, use_q) if frame is None else frame
        fig.clear()
        ax = fig.subplots()
        # LogNorm masks remaining nonpositive clusters. Draw these and
        # nonfinite pixels at the colour floor without changing the counts.
        from matplotlib import colormaps
        cmap = colormaps['jet']
        style = dict(cmap=cmap.with_extremes(bad=cmap(0.0)), norm=norm)
        if edges is None:
            plot = ax.imshow(image, origin='lower', interpolation='nearest', **style)
            ax.set(xlabel='X (pixels)', ylabel='Y (pixels)')
        else:
            plot = ax.pcolormesh(*edges, image, shading='flat', **style)
            ax.set(xlabel='qₓ (Å⁻¹)', ylabel='qᵧ (Å⁻¹)', aspect='equal')
        ax.set_title(f'{path.stem}  ·  Frame {index}\n{str(name)[:54]}', fontsize=10)
        fig.colorbar(plot, ax=ax, label='Counts' if self.bg is None else 'Counts − background')


def render_frames(source, jobs, use_q, norm):
    fig = Figure(figsize=(7, 6), dpi=120, constrained_layout=True)
    canvas = FigureCanvasAgg(fig)
    for path, index in jobs:
        source.draw(fig, path, index, use_q, norm)
        canvas.draw()
        yield Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB')


class Viewer(ttk.Frame):
    def __init__(self, parent, source):
        super().__init__(parent)
        self.source = source
        opts = source.config['plot_2d']
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill='x')
        self.axes = tk.StringVar(self, 'Pixels')
        self.scale = tk.StringVar(self, 'Log' if opts.get('plot_scale') == 'log' else 'Linear')
        self.low, self.high = tk.StringVar(self), tk.StringVar(self)
        self.fps = tk.StringVar(self, str(opts.get('gif_fps', 4)))
        for label, var, values in [('Axes', self.axes, ('Pixels','q')),
                                   ('Colour', self.scale, ('Linear','Log')),
                                   ('Min', self.low, None), ('Max', self.high, None),
                                   ('GIF fps', self.fps, None)]:
            ttk.Label(bar, text=label).pack(side='left', padx=4)
            if values:
                field = ttk.Combobox(bar, values=values, state='readonly', width=8, textvariable=var)
                field.bind('<<ComboboxSelected>>', self.preview)
            else:
                field = ttk.Entry(bar, textvariable=var, width=8)
                field.bind('<Return>', self.preview)
            field.pack(side='left')
        ttk.Button(bar, text='Apply', command=self.preview).pack(side='left', padx=5)
        ttk.Button(bar, text='Auto limits', command=self.auto).pack(side='left')
        self.status = tk.StringVar(self)
        ttk.Label(self, textvariable=self.status, wraplength=900).pack(side='bottom', fill='x', padx=10)
        side = ttk.Frame(self, padding=8)
        side.pack(side='left', fill='y')
        ttk.Label(side, text='Scans  ·  Shift / Ctrl for series').pack()
        box = ttk.Frame(side)
        box.pack(fill='both', expand=True)
        self.listing = tk.Listbox(box, selectmode='extended', exportselection=False, width=32)
        scroll = ttk.Scrollbar(box, command=self.listing.yview)
        scroll.pack(side='right', fill='y')
        self.listing.configure(yscrollcommand=scroll.set)
        self.listing.pack(fill='both', expand=True)
        for n,p in source.files:
            self.listing.insert('end', f'{n}   {p.name}')
        self.listing.bind('<<ListboxSelect>>', self.select)
        self.frame = tk.StringVar(self, '0')
        self.spin = ttk.Spinbox(side, from_=0, to=0, textvariable=self.frame, command=self.preview)
        self.spin.bind('<Return>', self.preview)
        self.caption = ttk.Label(side)
        self.caption.pack()
        self.spin.pack(fill='x')
        self.scope = tk.StringVar(self, 'All frames of selected scans')
        ttk.Label(side, text='Export range').pack(pady=(10,2))
        ttk.Combobox(side, textvariable=self.scope, state='readonly',
                     values=(self.scope.get(), 'Displayed frame only')).pack(fill='x')
        for kind in ('PNG','GIF'):
            ttk.Button(side, text=f'Save {kind} to extra_results', command=lambda k=kind:self.export(k)).pack(fill='x', pady=3)
        self.canvas = FigureCanvasTkAgg(Figure(constrained_layout=True), master=self)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.listing.selection_set(0)
        self.select()

    def select(self, event=None):
        self.frame.set('0')
        self.preview()

    def auto(self):
        self.low.set('')
        self.high.set('')
        self.preview()

    def selected(self):
        return [self.source.files[i][1] for i in self.listing.curselection()]

    def norm(self, jobs):
        return limits((self.source.display_frame(p,i)[0] for p,i in jobs), self.scale.get()=='Log',
                      self.low.get().strip(), self.high.get().strip())

    def preview(self, event=None):
        try:
            paths = self.selected()
            if not paths:
                raise ValueError('Select a scan.')
            path = paths[0]
            last = self.source.count(path)-1
            self.caption.configure(text=f'Preview first scan · Frame 0–{last}')
            self.spin.configure(to=last)
            i = int(self.frame.get())
            if not 0 <= i <= last:
                raise ValueError(f'Choose a frame from 0 to {last}.')
            use_q = self.axes.get() == 'q'
            display, edges, name = self.source.display_frame(path, i, use_q)
            norm = limits([display], self.scale.get() == 'Log',
                          self.low.get().strip(), self.high.get().strip())
            self.source.draw(self.canvas.figure, path, i, use_q, norm,
                             frame=(display, edges, name))
            self.canvas.draw_idle()
            self.status.set(f'{len(paths)} selected   ·   Blank limits use the preview frame here and the full export range when saving.')
        except Exception as exc:
            self.canvas.figure.clear()
            self.canvas.draw_idle()
            self.status.set(str(exc))

    def export(self, kind):
        try:
            paths = self.selected()
            if not paths:
                raise ValueError('Select a scan.')
            if self.scope.get() == 'Displayed frame only':
                jobs = [(paths[0], int(self.frame.get()))]
                if not 0 <= jobs[0][1] < self.source.count(paths[0]):
                    raise ValueError('Invalid frame number.')
            else:
                jobs = [(p,i) for p in paths for i in range(self.source.count(p))]
            if kind == 'GIF':
                fps = float(self.fps.get())
                if not 0 < fps <= 100:
                    raise ValueError('Choose a GIF rate above 0 and up to 100 fps.')
            project = self.source.config['analysis_paths']['project_base']
            folder = self.source.base / project / 'extra_results'
            scans = {path: number for number, path in self.source.files}
            first, last = scans[jobs[0][0]], scans[jobs[-1][0]]
            series = jobs[0][0] != jobs[-1][0]
            stem = f'scans_{first}-{last}' if series else f'scan_{first}'
            single_frame = self.scope.get() == 'Displayed frame only'
            if single_frame and self.source.count(paths[0]) > 1:
                stem += f'_frame_{jobs[0][1]:05d}'
            if kind == 'GIF':
                target = folder / f'{stem}.gif'
                files = [target]
            else:
                target = folder / stem if series else folder
                multi = {path for path in paths if not single_frame and self.source.count(path) > 1}
                files = []
                for path, i in jobs:
                    name = f'scan_{scans[path]}' if series else stem
                    if path in multi:
                        name += f'_frame_{i:05d}'
                    files.append(target / f'{name}.png')
                if len(set(files)) != len(files):
                    raise ValueError('Duplicate scan numbers. Select one file per scan.')
            files[0].parent.mkdir(parents=True, exist_ok=True)
            if any(file.exists() for file in files) and not messagebox.askyesno(
                    'Replace files?', f'Replace matching {kind} files in {files[0].parent}?', parent=self):
                self.status.set('Export cancelled.')
                return
            self.configure(cursor='watch')
            self.status.set(f'Saving {len(jobs)} frames…')
            self.update_idletasks()
            frames = render_frames(self.source, jobs, self.axes.get()=='q', self.norm(jobs))
            if kind == 'GIF':
                loop = {} if self.source.config['plot_2d'].get('play_once') else {'loop':0}
                next(frames).save(target, format='GIF', save_all=True, append_images=frames,
                                  duration=10*round(100/fps), **loop)
            else:
                for file, image in zip(files, frames):
                    image.save(file)
            self.status.set(f'Saved {len(jobs)} frames to {target}')
        except Exception as exc:
            self.status.set('Export stopped.')
            messagebox.showerror('Export stopped', str(exc), parent=self)
        finally:
            self.configure(cursor='')
