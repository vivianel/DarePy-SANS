"""Additional selection methods for the draggable beam-centre window."""
import numpy as np
from matplotlib.widgets import Button, RadioButtons, RectangleSelector, EllipseSelector, PolygonSelector, LassoSelector
from mask_geometry import fit_ring_center, intensity_center, region_mask


class CenterSelectionTools:
    def build_center_tools(self):
        self.center_mode = 'Manual circle'
        self.roi_selector = None
        self.center_region = None
        self.mode_radio = RadioButtons(self.fig.add_axes([.01, .51, .19, .32]),
                                      ['Manual circle', 'Ring points', 'Centroid box',
                                       'Centroid ellipse', 'Centroid polygon', 'Centroid freehand'])
        self.mode_radio.on_clicked(self.change_mode)
        self.action_buttons = []
        for i, (label, callback) in enumerate([
                ('Reset selection', self.clear_clicks), ('Calculate centre', self.calculate_center),
                ('Undo ring point', self.undo_point),
                ('Accept [Enter]', lambda e: self.on_key(type('Key', (), {'key': 'enter'})()))]):
            button = Button(self.fig.add_axes([.02, .43-i*.065, .17, .045]), label)
            button.on_clicked(callback)
            self.action_buttons.append(button)
        self.fig.text(.02, .025, 'Manual: centre then radius;\ndrag circle to refine.\nRing: 3+ points around\nthe same scattering ring.\nCentroid: select direct beam,\nthen Calculate centre.\nArrow keys: nudge 1 pixel\nShift+arrow: 0.1 pixel', fontsize=8)

    def change_mode(self, mode):
        self.detach_roi()
        self.center_mode = mode
        self.clear_clicks(None)

    def detach_roi(self):
        if self.roi_selector is not None:
            self.roi_selector.disconnect_events()
            self.roi_selector.set_visible(False)
            self.roi_selector = None

    def reset_center_tools(self):
        self.detach_roi()
        self.center_region = None
        self._is_dragging = self._is_resizing = False
        if self.center_mode.startswith('Centroid'):
            if self.center_mode in ('Centroid box', 'Centroid ellipse'):
                cls = RectangleSelector if self.center_mode == 'Centroid box' else EllipseSelector
                self.roi_selector = cls(self.ax, self.select_center_box, interactive=True,
                                        button=[1], minspanx=1, minspany=1, useblit=False)
            elif self.center_mode == 'Centroid polygon':
                self.roi_selector = PolygonSelector(self.ax, self.select_center_polygon, useblit=False)
            else:
                self.roi_selector = LassoSelector(self.ax, self.select_center_polygon, button=[1], useblit=False)

    def select_center_box(self, start, end):
        x0, x1, y0, y1 = map(float, self.roi_selector.extents)
        if self.center_mode == 'Centroid box':
            self.center_region = [int(np.floor(y0)), int(np.ceil(y1)), int(np.floor(x0)), int(np.ceil(x1))]
        else:
            self.center_region = dict(shape='ellipse', center=[(x0+x1)/2, (y0+y1)/2],
                                      radii=[(x1-x0)/2, (y1-y0)/2], angle=float(getattr(self.roi_selector, 'rotation', 0)))
        print('[SELECTED] Direct-beam region. Press Calculate centre to preview.')

    def select_center_polygon(self, vertices):
        if len(vertices) >= 3:
            self.center_region = dict(shape='polygon', vertices=[[float(x), float(y)] for x, y in vertices])
            print('[SELECTED] Direct-beam region. Press Calculate centre to preview.')

    def calculate_center(self, event=None):
        try:
            if self.center_mode == 'Ring points':
                self.center_x, self.center_y, self.circle_radius = fit_ring_center(self.clicks)
            elif self.center_mode.startswith('Centroid'):
                if self.center_region is None:
                    raise ValueError('Select a direct-beam region first.')
                cx, cy = intensity_center(self.raw_img, self.center_region)
                selected = region_mask(self.raw_img.shape, self.center_region)
                self.center_x, self.center_y = cx, cy
                self.circle_radius = max(1., np.sqrt(selected.sum()/np.pi))
                self.detach_roi()
            else:
                print('[INFO] Manual mode: click centre and radius, then drag to refine.')
                return
        except ValueError as error:
            print(f'[WARNING] {error}')
            return
        self.redraw_axes()
        print(f'[PREVIEW] {self.center_mode}: X={self.center_x:.3f}, Y={self.center_y:.3f}. Enter to review and save.')

    def undo_point(self, event=None):
        if self.center_mode == 'Ring points' and self.clicks:
            self.clicks.pop()
            self.center_x = self.center_y = self.circle_radius = None
            self.redraw_axes()

    def center_selection_press(self, event):
        if event.button != 1 or getattr(self.fig.canvas.toolbar, 'mode', ''):
            return True
        if self.center_mode.startswith('Centroid') and self.roi_selector is not None:
            return True
        if self.center_mode == 'Ring points' and self.circle_radius is None:
            self.clicks.append([event.xdata, event.ydata])
            self.redraw_axes()
            print(f'[RING] {len(self.clicks)} points. Press Calculate centre when ready.')
            return True
        return False

    def nudge_center(self, key):
        key = key or ''
        direction = key.replace('shift+', '')
        if direction not in ('left', 'right', 'up', 'down') or self.center_x is None:
            return False
        step = .1 if key.startswith('shift+') else 1.
        self.center_x += step * {'left': -1, 'right': 1}.get(direction, 0)
        self.center_y += step * {'down': -1, 'up': 1}.get(direction, 0)
        self.redraw_axes()
        return True
