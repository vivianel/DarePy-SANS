"""Live intensity controls for the mask and beam-centre selection windows."""
import numpy as np
from matplotlib.colors import Normalize, LogNorm
from matplotlib.widgets import RadioButtons, TextBox, Button


def intensity_norm(image, limits, scale):
    """Use raw-count limits in both display modes; log masks nonpositive data."""
    values = np.asarray(image, dtype=float)
    values = values[np.isfinite(values)]
    if limits is None:
        if scale == 'log':
            values = values[values > 0]
        limits = np.percentile(values, [1, 99.5]) if values.size else ([.01, 1] if scale == 'log' else [0, 1])
        if limits[0] == limits[1]:
            delta = max(abs(float(limits[0]))*.01, .01)
            limits = [limits[0]-delta, limits[1]+delta]
    low, high = map(float, limits)
    if not np.all(np.isfinite([low, high])) or low >= high:
        raise ValueError('Minimum and maximum must be finite, with minimum < maximum.')
    if scale == 'log':
        if high <= 0:
            raise ValueError('Log display needs a positive maximum.')
        if low <= 0:
            positive = values[values > 0]
            low = min(float(positive.min()), high/1000) if positive.size else high/1000
        return LogNorm(low, high)
    return Normalize(low, high)


class ImageDisplayControls:
    """Update the current image artist, leaving selections and zoom intact."""
    def __init__(self, owner, data_source, colorbar_name):
        self.owner, self.data_source, self.colorbar_name = owner, data_source, colorbar_name
        self.fig = owner.fig
        self.axes, self.widgets = [], []
        self.updating = False
        # Runs before TextBox's own handler so Enter used for a value cannot
        # also advance a selection stage or save a beam centre.
        self.key_cid = self.fig.canvas.mpl_connect('key_press_event', self.guard_keys)
        self.close_cid = self.fig.canvas.mpl_connect('close_event', self.release_input)
        self.radio = RadioButtons(self.add_axes([.28, .045, .12, .09]), ['Linear', 'Log'],
                                  active=1 if owner.scale_mode == 'log' else 0)
        norm = intensity_norm(data_source(), owner.clim, owner.scale_mode)
        self.minimum = TextBox(self.add_axes([.49, .065, .12, .045]), 'Min ', initial=f'{norm.vmin:g}')
        self.maximum = TextBox(self.add_axes([.69, .065, .12, .045]), 'Max ', initial=f'{norm.vmax:g}')
        self.auto = Button(self.add_axes([.84, .065, .13, .045]), 'Auto limits')
        self.widgets = [self.radio, self.minimum, self.maximum, self.auto]
        self.label = self.fig.text(.44, .14, 'Intensity limits [raw counts]', fontsize=9)
        self.status = self.fig.text(.28, .02, 'Edit limits and press Enter. Auto: 1–99.5% of visible pixels.', fontsize=8)
        self.minimum.on_submit(self.apply)
        self.maximum.on_submit(self.apply)
        self.radio.on_clicked(self.apply)
        self.auto.on_clicked(self.auto_limits)
        self.apply()

    def add_axes(self, bounds):
        ax = self.fig.add_axes(bounds)
        self.axes.append(ax)
        return ax

    def guard_keys(self, event):
        if event.inaxes in self.axes or any(getattr(widget, 'capturekeystrokes', False) for widget in self.widgets):
            event._darepy_display_key = True

    def apply(self, event=None):
        if self.updating:
            return
        scale = 'log' if self.radio.value_selected == 'Log' else 'lin'
        try:
            norm = intensity_norm(self.data_source(), [float(self.minimum.text), float(self.maximum.text)], scale)
        except (TypeError, ValueError) as error:
            self.status.set_text(str(error)); self.status.set_color('firebrick')
            self.fig.canvas.draw_idle()
            return
        self.owner.clim = [norm.vmin, norm.vmax]
        self.owner.scale_mode = scale
        self.owner.im.set_norm(norm)
        self.owner.im.set_data(self.data_source())
        getattr(self.owner, self.colorbar_name).update_normal(self.owner.im)
        self.updating = True
        try:
            self.minimum.set_val(f'{norm.vmin:g}')
            self.maximum.set_val(f'{norm.vmax:g}')
        finally:
            self.updating = False
        self.status.set_text(f'{self.radio.value_selected}: {norm.vmin:g} to {norm.vmax:g} counts. Selections retained.')
        self.status.set_color('black')
        self.fig.canvas.draw_idle()

    def auto_limits(self, event=None):
        """Estimate contrast in the zoomed view, ignoring masked/invalid pixels."""
        image = np.asarray(self.data_source(), dtype=float)
        ax = self.owner.ax
        xmin, xmax = sorted(ax.get_xlim()); ymin, ymax = sorted(ax.get_ylim())
        yy, xx = np.indices(image.shape)
        valid = np.isfinite(image) & (xx >= xmin) & (xx <= xmax) & (yy >= ymin) & (yy <= ymax)
        if self.radio.value_selected == 'Log':
            valid &= image > 0
        values = image[valid]
        if not values.size:
            self.status.set_text('No valid pixels in this view for automatic limits.')
            self.status.set_color('firebrick'); self.fig.canvas.draw_idle()
            return
        low, high = np.percentile(values, [1, 99.5])
        if low == high:
            delta = max(abs(float(low))*.01, .01)
            low, high = low-delta, high+delta
        self.updating = True
        try:
            self.minimum.set_val(f'{low:.12g}'); self.maximum.set_val(f'{high:.12g}')
        finally:
            self.updating = False
        self.apply()

    def release_input(self, event=None):
        """Restore Matplotlib shortcuts if a window closes during text editing."""
        self.updating = True
        for widget in self.widgets:
            if getattr(widget, 'capturekeystrokes', False):
                widget.stop_typing()

    def close(self):
        self.release_input()
        self.fig.canvas.mpl_disconnect(self.key_cid)
        self.fig.canvas.mpl_disconnect(self.close_cid)
        for widget in self.widgets:
            widget.disconnect_events()
        for ax in self.axes:
            ax.remove()
        self.label.remove(); self.status.remove()
