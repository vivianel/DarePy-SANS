"""Small Matplotlib shape palette used by the existing masking windows."""
import numpy as np
from matplotlib.widgets import RadioButtons, Button, RectangleSelector, EllipseSelector, PolygonSelector, LassoSelector


class ShapePalette:
    """Keep widget references alive and disconnect selectors when changing tools."""
    def __init__(self, fig, ax, onselect, onreset, onundo=None, onadd=None, onfinish=None, initial='4 corners'):
        self.fig, self.ax, self.onselect = fig, ax, onselect
        self.onreset = onreset
        self.selector = None
        self.axes, self.widgets = [], []
        self.tool = initial
        fig.subplots_adjust(left=.26, right=.84)
        choices = ['4 corners', 'Rectangle', 'Circle', 'Ellipse', 'Polygon', 'Freehand', 'Navigate']
        self.radio = RadioButtons(self._axes([.015, .45, .20, .40]), choices, active=choices.index(initial))
        self.radio.on_clicked(self.choose)
        self.widgets.append(self.radio)
        actions = [('Reset current', onreset), ('Undo last', onundo), ('Add mask [m]', onadd), ('Finish [Enter]', onfinish)]
        for i, (label, callback) in enumerate(actions):
            if callback is not None:
                button = Button(self._axes([.025, .36 - i*.065, .18, .045]), label)
                button.on_clicked(callback)
                self.widgets.append(button)
        self.help = fig.text(.025, .025, 'Drag: box / ellipse / circle\nPolygon: click vertices,\nclick first point to finish.\nFreehand: draw and release.\nNavigate: toolbar pan/zoom.', fontsize=8)
        self.choose(initial)

    def _axes(self, bounds):
        ax = self.fig.add_axes(bounds)
        self.axes.append(ax)
        return ax

    def choose(self, tool):
        self.detach_selector()
        self.onreset(None)
        self.tool = tool
        if tool in ('Rectangle', 'Circle', 'Ellipse'):
            selector = RectangleSelector if tool == 'Rectangle' else EllipseSelector
            self.selector = selector(self.ax, self._box, button=[1], interactive=True,
                                     minspanx=.5, minspany=.5, useblit=False)
        elif tool == 'Polygon':
            self.selector = PolygonSelector(self.ax, self._polygon, useblit=False)
        elif tool == 'Freehand':
            self.selector = LassoSelector(self.ax, self._polygon, button=[1], useblit=False)
        self.fig.canvas.draw_idle()

    def _box(self, start, end):
        x0, x1, y0, y1 = map(float, self.selector.extents)
        if self.tool == 'Rectangle':
            region = [int(np.floor(y0)), int(np.ceil(y1)), int(np.floor(x0)), int(np.ceil(x1))]
        else:
            cx, cy = (x0+x1)/2, (y0+y1)/2
            rx, ry = (x1-x0)/2, (y1-y0)/2
            if self.tool == 'Circle':
                # Constrain both the displayed selector and saved selection.
                radius = min(rx, ry)
                self.selector.extents = (cx-radius, cx+radius, cy-radius, cy+radius)
                region = dict(shape='circle', center=[cx, cy], radius=radius)
            else:
                region = dict(shape='ellipse', center=[cx, cy], radii=[rx, ry],
                              angle=float(getattr(self.selector, 'rotation', 0)))
        self.onselect(region)

    def _polygon(self, vertices):
        if len(vertices) >= 3:
            self.onselect(dict(shape='polygon', vertices=[[float(x), float(y)] for x, y in vertices]))

    def detach_selector(self):
        if self.selector is not None:
            self.selector.set_active(False)
            self.selector.set_visible(False)
            self.selector.disconnect_events()
            self.selector = None

    def close(self):
        self.detach_selector()
        for widget in self.widgets:
            widget.disconnect_events()
        for ax in self.axes:
            ax.remove()
        self.help.remove()
