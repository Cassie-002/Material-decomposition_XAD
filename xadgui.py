import base64
import datetime
import json
import os
import re
import sys
import uuid
from itertools import cycle

# xad_models.py loads data via a path relative to the working directory.
# Force the cwd to this script's folder so it always finds its files.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pydicom as dcm
from PyQt5.QtCore import (
    QByteArray,
    QBuffer,
    QIODevice,
    QLineF,
    QPointF,
    QRectF,
    QSizeF,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QImage,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAction,
    QActionGroup,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import gaussian_filter

import xad_models as XM


def get_HUpecs(keVHUhi, keVHUlo, keVref, scaling="Water"):
    khi, hhi = keVHUhi
    klo, hlo = keVHUlo
    try:
        muhi = XM.MU("Water", khi) * (hhi / 1000.0 + 1.0)
        mulo = XM.MU("Water", klo) * (hlo / 1000.0 + 1.0)
    except KeyError:
        raise RuntimeError(
            "xad_models could not find material 'Water'.\n\n"
            "xad_models.py likely loads its data from the NIST/ folder and "
            "cannot find it. Make sure xad_models.py and the NIST/ folder are "
            "in the same directory, and launch the app from that directory:\n\n"
            "    cd /path/to/your/app\n"
            "    python xadgui.py"
        )
    if isinstance(scaling, (float, int)):
        g_pe = [np.power(float(k) / keVref, scaling) for k in [khi, klo]]
        g_cs = [XM.kleinNishina(k) / XM.kleinNishina(keVref) for k in [khi, klo]]
    else:
        g_pe = [
            (XM.dPE(scaling, k) + XM.dRA(scaling, k))
            / (XM.dPE(scaling, keVref) + XM.dRA(scaling, keVref))
            for k in [khi, klo]
        ]
        g_cs = [XM.dCS(scaling, k) / XM.dCS(scaling, keVref) for k in [khi, klo]]
    cs = (
        (muhi - mulo * g_pe[0] / g_pe[1])
        / g_cs[0]
        / (1.0 - g_cs[1] / g_cs[0] * g_pe[0] / g_pe[1])
    )
    pe = (mulo - cs * g_cs[1]) / g_pe[1]
    return (
        1000
        * (pe - (XM.dPE("Water", keVref) + XM.dRA("Water", keVref)))
        / XM.MU("Water", keVref),
        1000 * (cs - XM.dCS("Water", keVref)) / XM.MU("Water", keVref),
    )


def _read_pixel_array(ds):
    try:
        return ds.pixel_array.astype(np.float32)
    except Exception as e0:
        for pkg in ("pylibjpeg", "gdcm"):
            try:
                __import__(pkg)
                return ds.pixel_array.astype(np.float32)
            except ImportError:
                pass
        raise RuntimeError(
            f"Cannot decode DICOM pixels.\n"
            f"Run: pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg\n{e0}"
        ) from e0


class DicomVolume:
    """Holds a 3-D voxel volume plus the spatial metadata needed for display."""

    def __init__(self, vol, z_locs, ps, ss):
        self.vol = vol  # shape (H, W, N)  float32, HU values
        self.z_locs = z_locs
        self.ps = ps  # pixel spacing [row_mm, col_mm]
        self.ss = ss  # slice spacing / thickness in mm
        self.ax_aspect = float(ps[0]) / float(ps[1])
        self.cor_aspect = float(ss) / float(ps[1])
        self.sag_aspect = float(ss) / float(ps[0])

    @property
    def shape_hwn(self):
        return self.vol.shape


def read_dicom_path(path):
    """Return a list of .dcm file paths given either a folder or a single file."""
    if os.path.isfile(path):
        if not path.lower().endswith(".dcm"):
            raise ValueError(f"Not a .dcm file: {path}")
        files = [path]
    else:
        files = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if f.lower().endswith(".dcm")
        ]
        if not files:
            raise FileNotFoundError(f"No DICOM files in {path}")
    return files


def read_dicom_folder(folder):
    files = read_dicom_path(folder)
    headers = [(dcm.dcmread(fp, stop_before_pixels=True), fp) for fp in files]

    def _z(ds_fp):
        ds, fp = ds_fp
        try:
            return float(ds.SliceLocation)
        except:
            pass
        try:
            return float(ds.ImagePositionPatient[2])
        except:
            pass
        return None

    headers = [(ds, fp) for ds, fp in headers if _z((ds, fp)) is not None]
    headers.sort(key=lambda p: _z(p))
    slices, z_locs = [], []
    for ds, fp in headers:
        full = dcm.dcmread(fp)
        arr = _read_pixel_array(full)
        if arr.ndim == 3:
            arr = arr[..., 0]
        slices.append(full.RescaleIntercept + full.RescaleSlope * arr)
        z_locs.append(_z((ds, fp)))
    vol_hwn = np.moveaxis(np.stack(slices, axis=0), 0, -1)
    z_arr = np.array(z_locs, dtype=np.float64)
    ds0 = headers[0][0]
    try:
        ps = [float(x) for x in ds0.PixelSpacing]
    except:
        ps = [1.0, 1.0]
    try:
        ss = float(ds0.SliceThickness)
    except:
        ss = abs(z_arr[1] - z_arr[0]) if len(z_arr) > 1 else 1.0
    return DicomVolume(vol_hwn, z_arr, ps, ss)


def _is_nifti(path: str) -> bool:
    lo = path.lower()
    return lo.endswith(".nii") or lo.endswith(".nii.gz")


def read_nifti_volume(path: str) -> DicomVolume:
    try:
        import nibabel as nib
    except ImportError:
        raise RuntimeError(
            "nibabel is required to load NIfTI files.\nRun:  pip install nibabel"
        )

    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)

    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D NIfTI volume, got shape {data.shape}")

    vol_hwn = np.transpose(data, (1, 0, 2))

    hdr = img.header
    zooms = hdr.get_zooms()
    ps = [float(zooms[1]), float(zooms[0])]
    ss = float(zooms[2]) if len(zooms) > 2 else 1.0

    n_slices = vol_hwn.shape[2]
    aff = img.affine
    k_indices = np.arange(n_slices, dtype=np.float64)
    z_locs = aff[2, 0] * 0 + aff[2, 1] * 0 + aff[2, 2] * k_indices + aff[2, 3]
    z_locs = z_locs.astype(np.float64)

    return DicomVolume(vol_hwn, z_locs, ps, ss)


def read_volume(path: str) -> DicomVolume:
    if _is_nifti(path):
        return read_nifti_volume(path)
    return read_dicom_folder(path)


def z_match_volumes(dv_hi, dv_lo):
    z_hi, z_lo = dv_hi.z_locs, dv_lo.z_locs
    z_ref = z_lo
    tol = np.mean(np.abs(np.diff(z_ref))) * 0.6

    def _resample(vol, z_src, z_dst):
        idxs = np.argmin(np.abs(z_src[:, None] - z_dst[None, :]), axis=0)
        good = np.abs(z_src[idxs] - z_dst) < tol
        return vol[:, :, idxs], good

    vol_hi_rs, good = _resample(dv_hi.vol, z_hi, z_ref)
    vol_hi_out = vol_hi_rs[:, :, good]
    vol_lo_out = dv_lo.vol[:, :, good]
    z_out = z_ref[good]
    if vol_hi_out.shape[2] == 0:
        raise RuntimeError(
            "Z-matching: no overlapping slices.\n"
            f"Hi z: {z_hi[0]:.1f}--{z_hi[-1]:.1f} mm\n"
            f"Lo z: {z_lo[0]:.1f}--{z_lo[-1]:.1f} mm"
        )
    return vol_hi_out, vol_lo_out, z_out


# ── Material loading ─────────────────────────────────────────────────────────
class Material:
    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.rho = 1.0
        self._kev = np.array([])
        self._ra = np.array([])
        self._cs = np.array([])
        self._pe = np.array([])
        self._load(path)

    def _load(self, path):
        with open(path, "r") as f:
            lines = f.read().splitlines()
        for line in lines:
            parts = [p.strip() for p in line.split("\t")]
            if parts[0].lower() == "material" and len(parts) >= 2:
                self.name = parts[1]
            elif parts[0].lower() == "rho" and len(parts) >= 2:
                try:
                    self.rho = float(parts[1])
                except:
                    pass
        kevs, ras, css, pes = [], [], [], []
        for line in lines:
            parts = [p.strip() for p in line.split("\t")]
            try:
                kevs.append(float(parts[0]))
                ras.append(float(parts[1]))
                css.append(float(parts[2]))
                pes.append(float(parts[3]))
            except:
                pass
        self._kev = np.array(kevs)
        self._ra = np.array(ras)
        self._cs = np.array(css)
        self._pe = np.array(pes)

    def mu(self, keV):
        ra = np.interp(keV, self._kev, self._ra)
        cs = np.interp(keV, self._kev, self._cs)
        pe = np.interp(keV, self._kev, self._pe)
        return self.rho * (ra + cs + pe)

    def HU(self, keV):
        return 1000.0 * (self.mu(keV) / XM.MU("Water", keV) - 1.0)

    def xad_point(self, kh, kl, kr):
        result = get_HUpecs((kh, self.HU(kh)), (kl, self.HU(kl)), kr)
        return float(result[0]), float(result[1])

    def raw_point(self, kh, kl):
        """Return (HU_hi, HU_lo) for this material."""
        return float(self.HU(kh)), float(self.HU(kl))


def load_materials_from_folder(folder):
    mats = []
    if not os.path.isdir(folder):
        return mats
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(".tsv"):
            try:
                mats.append(Material(os.path.join(folder, fn)))
            except Exception as e:
                print(f"Could not load {fn}: {e}")
    return mats


# ── constants ─────────────────────────────────────────────────────────────────
ROI_POLYGON = "polygon"
ROI_ELLIPSE = "ellipse"
ROI_RECTANGLE = "rectangle"
ROI_PIXEL = "pixel"
ROI_EXCLUDE = "exclude"
VIEW_AX = "Ax"
VIEW_CO = "Cor"
VIEW_SA = "Sag"
ALL_VIEWS = (VIEW_AX, VIEW_CO, VIEW_SA)

# Scatter-plot space identifiers
SPACE_XAD = "xad"  # HUpe (y) vs HUcs (x)  — derived decomposition
# FIX #1: Raw space now has HU_hi on X axis, HU_lo on Y axis
SPACE_RAW = "raw"  # HUhi (x) vs HUlo (y)  — raw scanner HU values

PHILIPS_ROWS = 0
SCATTER_R = 1

DEFAULT_COLORS = [
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#bfef45",
    "#fabed4",
    "#469990",
]
WW_PRESETS = {
    "Soft tissue": (40, 400),
    "Lung": (-600, 1500),
    "Bone": (400, 1800),
    "Brain": (40, 80),
    "Liver": (60, 160),
}
XAD_CS_LIM = (-1000, 500)
XAD_PE_LIM = (-200, 500)
# Raw HU limits — will be recomputed from data; these are sensible defaults
RAW_HI_LIM = (-1000, 2000)
RAW_LO_LIM = (-1000, 2000)

TICK_COLOR = QColor(180, 180, 180)
TICK_FONT = QFont("Monospace", 8)
TICK_LEN = 5


def _vline():
    f = QFrame()
    f.setFrameShape(QFrame.VLine)
    f.setFrameShadow(QFrame.Sunken)
    return f


def _nice_ticks(lo, hi, n=6):
    span = hi - lo
    if span == 0:
        return [lo]
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = mag * min([1, 2, 5, 10], key=lambda s: abs(s * mag - raw))
    first = np.ceil(lo / step) * step
    ticks = []
    v = first
    while v <= hi + 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


def hu_to_uint8(arr2d, wc, ww):
    lo, hi = wc - ww / 2, wc + ww / 2
    return np.clip((arr2d - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def gray_u8_to_qimage(arr):
    h, w = arr.shape
    arr_c = np.ascontiguousarray(arr)
    return QImage(arr_c.data, w, h, w, QImage.Format_Grayscale8).copy()


def rgba_to_qimage(arr):
    h, w = arr.shape[:2]
    arr_c = np.ascontiguousarray(arr)
    return QImage(arr_c.data, w, h, w * 4, QImage.Format_RGBA8888).copy()


def colormap_magma(t):
    t = np.clip(t, 0, 1)
    r2 = np.where(t < 0.5, t * 2 * 0.9, 0.9 + (t - 0.5) * 2 * 0.1)
    g2 = np.where(
        t < 0.33,
        t * 3 * 0.05,
        np.where(t < 0.67, 0.05 + (t - 0.33) * 3 * 0.4, 0.45 + (t - 0.67) * 3 * 0.55),
    )
    b2 = np.where(
        t < 0.25,
        t * 4 * 0.5,
        np.where(
            t < 0.5,
            0.5 - (t - 0.25) * 4 * 0.35,
            np.where(
                t < 0.75, 0.15 - (t - 0.5) * 4 * 0.1, 0.05 + (t - 0.75) * 4 * 0.05
            ),
        ),
    )
    out = np.zeros((*t.shape, 4), dtype=np.uint8)
    out[..., 0] = (np.clip(r2, 0, 1) * 255).astype(np.uint8)
    out[..., 1] = (np.clip(g2, 0, 1) * 255).astype(np.uint8)
    out[..., 2] = (np.clip(b2, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def colormap_viridis(t):
    t = np.clip(t, 0, 1)
    r2 = np.where(t < 0.5, 0.267 + t * 2 * 0.27, 0.267 + 0.27 + (t - 0.5) * 2 * 0.462)
    g2 = np.where(t < 0.5, 0.004 + t * 2 * 0.424, 0.432 + (t - 0.5) * 2 * 0.437)
    b2 = np.where(
        t < 0.33,
        0.329 + t * 3 * 0.267,
        np.where(
            t < 0.67, 0.596 - (t - 0.33) * 3 * 0.305, 0.291 - (t - 0.67) * 3 * 0.259
        ),
    )
    out = np.zeros((*t.shape, 4), dtype=np.uint8)
    out[..., 0] = (np.clip(r2, 0, 1) * 255).astype(np.uint8)
    out[..., 1] = (np.clip(g2, 0, 1) * 255).astype(np.uint8)
    out[..., 2] = (np.clip(b2, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def colormap_inferno(t):
    t = np.clip(t, 0, 1)
    r2 = np.where(t < 0.5, t * 2 * 0.8, 0.8 + (t - 0.5) * 2 * 0.2)
    g2 = np.where(
        t < 0.4,
        t * 2.5 * 0.05,
        np.where(
            t < 0.8, 0.125 + (t - 0.4) * 2.5 * 0.55, 0.675 + (t - 0.8) * 5 * 0.275
        ),
    )
    b2 = np.where(
        t < 0.2,
        0.015 + t * 5 * 0.485,
        np.where(
            t < 0.5,
            0.5 - (t - 0.2) * 3.33 * 0.45,
            np.where(
                t < 0.8, 0.05 - (t - 0.5) * 3.33 * 0.04, 0.01 + (t - 0.8) * 5 * 0.04
            ),
        ),
    )
    out = np.zeros((*t.shape, 4), dtype=np.uint8)
    out[..., 0] = (np.clip(r2, 0, 1) * 255).astype(np.uint8)
    out[..., 1] = (np.clip(g2, 0, 1) * 255).astype(np.uint8)
    out[..., 2] = (np.clip(b2, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def colormap_grey(t):
    t = np.clip(t, 0, 1)
    v = (t * 255).astype(np.uint8)
    out = np.zeros((*t.shape, 4), dtype=np.uint8)
    out[..., 0] = v
    out[..., 1] = v
    out[..., 2] = v
    out[..., 3] = 255
    return out


COLORMAPS = {
    "Magma": colormap_magma,
    "Viridis": colormap_viridis,
    "Inferno": colormap_inferno,
    "Grey": colormap_grey,
}


def apply_aspect_to_pixmap(arr2d_u8, aspect_h_over_w: float) -> QPixmap:
    qi = gray_u8_to_qimage(arr2d_u8)
    pm = QPixmap.fromImage(qi)
    rows, cols = arr2d_u8.shape
    new_h = max(1, int(round(rows * aspect_h_over_w)))
    if new_h == rows:
        return pm
    return pm.scaled(cols, new_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


# ── XAD histogram (shared base for both spaces) ──────────────────────────────
class ScatterHistogram:
    """Generic 2-D histogram for any (x_data, y_data) pair."""

    def __init__(self):
        self.qimg = None
        self.x_lim = (-1000, 500)
        self.y_lim = (-200, 500)
        self.bins = 512
        self._colormap_fn = colormap_magma

    def x_to_px(self, x, img_w):
        xl, xh = self.x_lim
        return (x - xl) / (xh - xl) * img_w

    def y_to_py(self, y, img_h):
        yl, yh = self.y_lim
        return (1.0 - (y - yl) / (yh - yl)) * img_h

    def px_to_x(self, px, img_w):
        xl, xh = self.x_lim
        return xl + px / img_w * (xh - xl)

    def py_to_y(self, py, img_h):
        yl, yh = self.y_lim
        return yl + (1.0 - py / img_h) * (yh - yl)

    def cs_to_px(self, cs, img_w):
        return self.x_to_px(cs, img_w)

    def pe_to_py(self, pe, img_h):
        return self.y_to_py(pe, img_h)

    def px_to_cs(self, px, img_w):
        return self.px_to_x(px, img_w)

    def py_to_pe(self, py, img_h):
        return self.py_to_y(py, img_h)

    def build(
        self, x_data, y_data, gauss, sl=None, excl_rois=None, x_lim=None, y_lim=None
    ):
        H, W, N = x_data.shape
        rows = slice(PHILIPS_ROWS, None) if H > PHILIPS_ROWS else slice(None)
        xf = (
            x_data[rows, :, sl].reshape(-1)
            if sl is not None
            else x_data[rows].reshape(-1)
        )
        yf = (
            y_data[rows, :, sl].reshape(-1)
            if sl is not None
            else y_data[rows].reshape(-1)
        )
        ok = np.isfinite(xf) & np.isfinite(yf)
        xf = xf[ok].copy()
        yf = yf[ok].copy()
        if len(xf) == 0:
            return

        if x_lim is not None:
            self.x_lim = x_lim
        if y_lim is not None:
            self.y_lim = y_lim
        xl, xh = self.x_lim
        yl, yh = self.y_lim

        if excl_rois:
            pts = np.column_stack([xf, yf])
            excl_mask = np.zeros(len(pts), dtype=bool)
            for verts in excl_rois:
                hit = _fast_mask(verts, pts)
                excl_mask[hit] = True
            keep = ~excl_mask
            xf = xf[keep].copy()
            yf = yf[keep].copy()
        if len(xf) == 0:
            return

        h, _, _ = np.histogram2d(xf, yf, bins=self.bins, range=[[xl, xh], [yl, yh]])
        if gauss:
            h = gaussian_filter(h, sigma=1.5)
        h = h.T
        log_h = np.log10(1 + h)
        mx = log_h.max()
        t = log_h / mx if mx > 0 else log_h
        rgba = self._colormap_fn(t[::-1, :])
        self.qimg = rgba_to_qimage(rgba)

    def set_colormap(self, name: str):
        self._colormap_fn = COLORMAPS.get(name, colormap_magma)


class XADHistogram(ScatterHistogram):
    def __init__(self):
        super().__init__()
        self.x_lim = XAD_CS_LIM
        self.y_lim = XAD_PE_LIM

    def build(self, HUpe, HUcs, gauss, sl=None, excl_rois=None):
        super().build(
            HUcs,
            HUpe,
            gauss,
            sl=sl,
            excl_rois=excl_rois,
            x_lim=XAD_CS_LIM,
            y_lim=XAD_PE_LIM,
        )


class RawHistogram(ScatterHistogram):
    """
    FIX #1: HU_hi on X axis, HU_lo on Y axis.
    build(HUhi, HUlo, ...) -> x=HUhi, y=HUlo
    """

    def __init__(self):
        super().__init__()
        self.x_lim = list(RAW_HI_LIM)  # x = HU_hi
        self.y_lim = list(RAW_LO_LIM)  # y = HU_lo

    def build(self, HUhi, HUlo, gauss, sl=None, excl_rois=None):
        """x=HUhi (high energy), y=HUlo (low energy)."""
        H, W, N = HUhi.shape
        rows = slice(PHILIPS_ROWS, None) if H > PHILIPS_ROWS else slice(None)
        xf = HUhi[rows].reshape(-1) if sl is None else HUhi[rows, :, sl].reshape(-1)
        yf = HUlo[rows].reshape(-1) if sl is None else HUlo[rows, :, sl].reshape(-1)
        ok = np.isfinite(xf) & np.isfinite(yf)
        xf = xf[ok]
        yf = yf[ok]
        if len(xf):
            x_lim = (float(np.percentile(xf, 0.1)), float(np.percentile(xf, 99.9)))
            y_lim = (float(np.percentile(yf, 0.1)), float(np.percentile(yf, 99.9)))
        else:
            x_lim = tuple(RAW_HI_LIM)
            y_lim = tuple(RAW_LO_LIM)
        # x=HUhi, y=HUlo
        super().build(
            HUhi, HUlo, gauss, sl=sl, excl_rois=excl_rois, x_lim=x_lim, y_lim=y_lim
        )


def _fast_mask(poly_xy, pts):
    from matplotlib.path import Path as MPath

    p = MPath(poly_xy)
    ext = p.get_extents()
    inbox = (
        (pts[:, 0] >= ext.x0)
        & (pts[:, 0] <= ext.x1)
        & (pts[:, 1] >= ext.y0)
        & (pts[:, 1] <= ext.y1)
    )
    idx = np.where(inbox)[0]
    if len(idx) == 0:
        return idx
    return idx[p.contains_points(pts[idx])]


# ── CT Histogram Colorbar ─────────────────────────────────────────────────────
class CTColorBar(QWidget):
    window_changed = pyqtSignal(float, float)

    _CBAR_W = 18
    _HIST_W = 70
    _HANDLE_H = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(self._CBAR_W + self._HIST_W + 4)
        self.setMinimumHeight(200)
        self._wc = 40.0
        self._ww = 400.0
        self._hist_counts = np.zeros(200, dtype=np.float32)
        self._hist_edges = np.linspace(-1000, 2000, 201)
        self._drag = None

    def set_data(self, arr2d):
        flat = arr2d[np.isfinite(arr2d)].ravel()
        if len(flat) == 0:
            return
        if len(flat) > 20000:
            flat = flat[:: len(flat) // 20000]
        lo, hi = np.percentile(flat, [0.1, 99.9])
        counts, edges = np.histogram(flat, bins=200, range=(lo, hi))
        self._hist_counts = counts.astype(np.float32)
        self._hist_edges = edges
        self.update()

    def set_window(self, wc, ww):
        self._wc = wc
        self._ww = ww
        self.update()

    def _data_range(self):
        return float(self._hist_edges[0]), float(self._hist_edges[-1])

    def _hu_to_y(self, hu):
        lo, hi = self._data_range()
        h = self.height()
        return int(h - (hu - lo) / max(hi - lo, 1) * h)

    def _y_to_hu(self, y):
        lo, hi = self._data_range()
        h = self.height()
        return lo + (h - y) / h * (hi - lo)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w = self.width()
        h = self.height()
        cbar_x = w - self._CBAR_W

        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(255, 255, 255))
        grad.setColorAt(1.0, QColor(0, 0, 0))
        p.fillRect(cbar_x, 0, self._CBAR_W, h, grad)

        lo_d, hi_d = self._data_range()
        span = max(hi_d - lo_d, 1)
        mx = self._hist_counts.max()
        if mx > 0:
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(74, 127, 165, 180)))
            n = len(self._hist_counts)
            for i, cnt in enumerate(self._hist_counts):
                bin_lo = self._hist_edges[i]
                bin_hi = self._hist_edges[i + 1]
                y1 = h - int((bin_hi - lo_d) / span * h)
                y2 = h - int((bin_lo - lo_d) / span * h)
                bh = max(1, y2 - y1)
                bw = int(cnt / mx * self._HIST_W)
                p.drawRect(0, y1, bw, bh)

        wlo = self._wc - self._ww / 2
        whi = self._wc + self._ww / 2
        y_hi = self._hu_to_y(whi)
        y_lo = self._hu_to_y(wlo)
        p.fillRect(0, y_hi, w, y_lo - y_hi, QColor(255, 255, 255, 30))

        pen = QPen(QColor("#2a82da"), 2)
        p.setPen(pen)
        p.drawLine(0, y_hi, w, y_hi)
        p.drawLine(0, y_lo, w, y_lo)

        p.setPen(QColor(200, 200, 200))
        p.setFont(QFont("Monospace", 8))
        p.drawText(2, h - 24, f"WL {int(self._wc)}")
        p.drawText(2, h - 10, f"WW {int(self._ww)}")
        p.end()

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        y = ev.pos().y()
        wlo = self._wc - self._ww / 2
        whi = self._wc + self._ww / 2
        y_hi = self._hu_to_y(whi)
        y_lo = self._hu_to_y(wlo)
        if abs(y - y_hi) < 8:
            self._drag = "hi"
        elif abs(y - y_lo) < 8:
            self._drag = "lo"
        else:
            self._drag = "mid"
            self._drag_y0 = y
            self._drag_wc0 = self._wc

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        hu = self._y_to_hu(ev.pos().y())
        wlo = self._wc - self._ww / 2
        whi = self._wc + self._ww / 2
        if self._drag == "hi":
            whi = hu
            wlo_new = min(wlo, whi - 1)
            self._ww = whi - wlo_new
            self._wc = (whi + wlo_new) / 2
        elif self._drag == "lo":
            wlo = hu
            whi_new = max(whi, wlo + 1)
            self._ww = whi_new - wlo
            self._wc = (whi_new + wlo) / 2
        elif self._drag == "mid":
            dy = ev.pos().y() - self._drag_y0
            lo_d, hi_d = self._data_range()
            span = max(hi_d - lo_d, 1)
            self._wc = self._drag_wc0 - dy / self.height() * span
        self.update()
        self.window_changed.emit(self._wc, self._ww)

    def mouseReleaseEvent(self, ev):
        self._drag = None


# ── compute worker ────────────────────────────────────────────────────────────
class LoadWorker(QThread):
    """Generic threaded volume loader for showing a progress dialog during I/O."""
    done = pyqtSignal(object)   # emits the DicomVolume on success
    error = pyqtSignal(str)

    def __init__(self, path: str):
        super().__init__()
        self._path = path

    def run(self):
        try:
            vol = read_volume(self._path)
            self.done.emit(vol)
        except Exception as exc:
            self.error.emit(str(exc))


class ComputeWorker(QThread):
    done = pyqtSignal(object, object, object, object, object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)   # (current, total)

    def __init__(self, dv_hi, dv_lo, kh, kl, kr, sl_range=None):
        super().__init__()
        self.dv_hi = dv_hi
        self.dv_lo = dv_lo
        self.kh = kh
        self.kl = kl
        self.kr = kr
        self.sl_range = sl_range  # (start, end) inclusive after z-matching, or None

    def run(self):
        try:
            vh, vl, z_common = z_match_volumes(self.dv_hi, self.dv_lo)
            # Apply slice restriction after z-matching
            if self.sl_range is not None:
                s, e = self.sl_range
                e = min(e, vl.shape[2] - 1)
                s = max(s, 0)
                vh = vh[:, :, s : e + 1]
                vl = vl[:, :, s : e + 1]
                z_common = z_common[s : e + 1]
            H, W, N = vl.shape
            pe = np.empty((H, W, N), dtype=np.float32)
            cs = np.empty_like(pe)
            for i in range(N):
                pe[:, :, i], cs[:, :, i] = get_HUpecs(
                    (self.kh, vh[:, :, i]), (self.kl, vl[:, :, i]), self.kr
                )
                self.progress.emit(i + 1, N)
            self.done.emit(pe, cs, vl, z_common, self.dv_lo)
        except Exception as exc:
            self.error.emit(str(exc))


# ── ROI ───────────────────────────────────────────────────────────────────────
class ROI:
    _counter = 1

    def __init__(self, source, kind, color, view):
        self.id = str(uuid.uuid4())
        self.source = source
        self.kind = kind
        self.color = color
        self.view = view
        self.label = f"ROI {ROI._counter}"
        ROI._counter += 1
        self.verts = None
        self.pixels = None
        self._cache = {}

    def clear_cache(self):
        self._cache.clear()

    def to_dict(self):
        out = {
            "id": self.id,
            "label": self.label,
            "source": self.source,
            "kind": self.kind,
            "color": self.color,
            "view": self.view,
        }
        if self.verts is not None:
            out["verts"] = [[float(x), float(y)] for x, y in self.verts]
        if self.pixels is not None:
            out["pixels"] = [[int(x), int(y)] for x, y in self.pixels]
        return out

    @classmethod
    def from_dict(cls, data):
        roi = ROI(data["source"], data["kind"], data["color"], data["view"])
        roi.id = data.get("id", roi.id)
        roi.label = data.get("label", roi.label)
        if "verts" in data:
            roi.verts = np.array(data["verts"], dtype=np.float32)
        if "pixels" in data:
            roi.pixels = np.array(data["pixels"], dtype=np.int32)
        return roi


# ── Graphics items ────────────────────────────────────────────────────────────
class PixelOverlayItem(QGraphicsItem):
    def __init__(self, xi, yi, color, opacity=0.6):
        super().__init__()
        self._xi = xi.astype(np.int32)
        self._yi = yi.astype(np.int32)
        self._color = QColor(color)
        if len(xi):
            self._rect = QRectF(
                float(xi.min()),
                float(yi.min()),
                float(xi.max() - xi.min() + 1),
                float(yi.max() - yi.min() + 1),
            )
        else:
            self._rect = QRectF()
        self.setZValue(10)
        self.setOpacity(opacity)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(self._color))
        path = QPainterPath()
        for x, y in zip(self._xi, self._yi):
            path.addRect(QRectF(float(x), float(y), 1.0, 1.0))
        painter.drawPath(path)

    def update_color(self, color):
        self._color = QColor(color)
        self.update()

    def update_opacity(self, opacity):
        self.setOpacity(opacity)
        self.update()


class ScatterItem(QGraphicsItem):
    def __init__(self, xs, ys, color, radius=SCATTER_R):
        super().__init__()
        self._pts = list(zip(xs.tolist(), ys.tolist()))
        self._pen = QPen(Qt.NoPen)
        self._brush = QBrush(QColor(color))
        self._r = radius
        if self._pts:
            ax = [p[0] for p in self._pts]
            ay = [p[1] for p in self._pts]
            self._rect = QRectF(
                min(ax) - radius,
                min(ay) - radius,
                max(ax) - min(ax) + 2 * radius,
                max(ay) - min(ay) + 2 * radius,
            )
        else:
            self._rect = QRectF()
        self.setZValue(10)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        painter.setPen(self._pen)
        painter.setBrush(self._brush)
        r = self._r
        for x, y in self._pts:
            painter.drawEllipse(QRectF(x - r, y - r, 2 * r, 2 * r))

    def update_color(self, color):
        self._brush = QBrush(QColor(color))
        self.update()

    def update_opacity(self, opacity):
        self.setOpacity(opacity)
        self.update()


class _LineLabel(QGraphicsItem):
    """Two-line horizontal label: title row + stats row, with dark background."""

    _FONT_TITLE = QFont("Monospace", 8, QFont.Bold)
    _FONT_STATS = QFont("Monospace", 8)

    def __init__(self, title: str, stats: str, px: float, py: float, color: str):
        super().__init__()
        self._title = title
        self._stats = stats
        self._px = float(px)
        self._py = float(py)  # top-left y of the box
        self._color = QColor(color)
        fm_t = QFontMetrics(self._FONT_TITLE)
        fm_s = QFontMetrics(self._FONT_STATS)
        self._tw = max(fm_t.horizontalAdvance(title), fm_s.horizontalAdvance(stats)) + 8
        self._lh = fm_t.height()  # line height (same for both fonts)
        self._asc = fm_t.ascent()
        total_h = self._lh * 2 + 4
        self._rect = QRectF(px - 2, py - 1, self._tw, total_h)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        # background
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(20, 20, 20, 200))
        painter.drawRect(self._rect)
        # title line
        painter.setFont(self._FONT_TITLE)
        painter.setPen(QPen(self._color, 1))
        painter.drawText(QPointF(self._px + 2, self._py + self._asc), self._title)
        # stats line
        painter.setFont(self._FONT_STATS)
        painter.setPen(QPen(QColor("#cccccc"), 1))
        painter.drawText(
            QPointF(self._px + 2, self._py + self._asc + self._lh + 2), self._stats
        )


class MaterialPointItem(QGraphicsItem):
    _R = 6.0
    _PEN_W = 2.0

    def __init__(self, px, py, name, color="#ffffff"):
        super().__init__()
        self._px = float(px)
        self._py = float(py)
        self._name = name
        self._color = QColor(color)
        r = self._R + self._PEN_W
        self._rect = QRectF(px - r, py - r, 2 * r, 2 * r)
        self.setZValue(20)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        r = self._R
        pen = QPen(self._color, self._PEN_W)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QRectF(self._px - r, self._py - r, 2 * r, 2 * r))


class MaterialLegendItem(QGraphicsItem):
    """Top-right corner legend showing all visible materials with colored circles."""
    _FONT = QFont("Monospace", 8)
    _R = 5.0
    _PAD = 6
    _ROW_H = 18
    _MARGIN = 8   # margin from top-right corner of the image

    def __init__(self, entries: list, img_w: float, img_h: float):
        """entries: list of (name, color_str)"""
        super().__init__()
        self._entries = list(entries)
        self._img_w = float(img_w)
        self._img_h = float(img_h)
        self._update_rect()
        self.setZValue(25)

    def _update_rect(self):
        fm = QFontMetrics(self._FONT)
        if not self._entries:
            self._rect = QRectF(0, 0, 0, 0)
            return
        max_tw = max(fm.horizontalAdvance(n) for n, _ in self._entries)
        w = self._PAD * 2 + self._R * 2 + 6 + max_tw
        h = self._PAD * 2 + len(self._entries) * self._ROW_H
        x = self._img_w - w - self._MARGIN
        y = self._MARGIN
        self._rect = QRectF(x, y, w, h)

    def boundingRect(self):
        return self._rect

    def set_entries(self, entries: list, img_w: float, img_h: float):
        self._entries = list(entries)
        self._img_w = float(img_w)
        self._img_h = float(img_h)
        self.prepareGeometryChange()
        self._update_rect()
        self.update()

    def paint(self, painter, option, widget=None):
        if not self._entries:
            return
        r = self._rect
        # semi-transparent dark background
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(20, 20, 20, 200))
        painter.drawRoundedRect(r, 4, 4)
        fm = QFontMetrics(self._FONT)
        painter.setFont(self._FONT)
        for i, (name, color_str) in enumerate(self._entries):
            qc = QColor(color_str)
            cx = r.x() + self._PAD + self._R
            cy = r.y() + self._PAD + i * self._ROW_H + self._ROW_H / 2
            pen = QPen(qc, 2.0)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), self._R, self._R)
            painter.setPen(QPen(QColor("#dddddd"), 1))
            tx = cx + self._R + 6
            ty = cy + fm.ascent() / 2
            painter.drawText(QPointF(tx, ty), name)


class MixtureLineItem(QGraphicsItem):
    _FONT = QFont("Monospace", 8)

    def __init__(self, px0, py0, px1, py1, name, color="#ffd166"):
        super().__init__()
        self._p0 = QPointF(float(px0), float(py0))
        self._p1 = QPointF(float(px1), float(py1))
        self._name = name
        self._color = QColor(color)
        fm = QFontMetrics(self._FONT)
        x0 = min(self._p0.x(), self._p1.x())
        x1 = max(self._p0.x(), self._p1.x())
        y0 = min(self._p0.y(), self._p1.y())
        y1 = max(self._p0.y(), self._p1.y())
        self._rect = QRectF(
            x0 - 12,
            y0 - 12,
            (x1 - x0) + fm.horizontalAdvance(name) + 24,
            (y1 - y0) + fm.height() + 24,
        )
        self.setZValue(18)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        pen = QPen(self._color, 2.0, Qt.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawLine(self._p0, self._p1)
        painter.setPen(QPen(self._color, 1.2))
        painter.setBrush(QBrush(self._color))
        r = 3.0
        painter.drawEllipse(self._p0, r, r)
        painter.drawEllipse(self._p1, r, r)
        painter.setFont(self._FONT)
        fm = QFontMetrics(self._FONT)
        mx = 0.5 * (self._p0.x() + self._p1.x())
        my = 0.5 * (self._p0.y() + self._p1.y())
        tx = mx + 6
        ty = my - 6
        bg = QRectF(
            tx - 2,
            ty - fm.ascent() - 1,
            fm.horizontalAdvance(self._name) + 4,
            fm.height() + 2,
        )
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(20, 20, 20, 180))
        painter.drawRect(bg)
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.drawText(QPointF(tx, ty), self._name)


class ROIOutlineItem(QGraphicsPathItem):
    def __init__(self, verts, color):
        super().__init__()
        path = QPainterPath()
        path.moveTo(verts[0, 0], verts[0, 1])
        for v in verts[1:]:
            path.lineTo(v[0], v[1])
        path.closeSubpath()
        self.setPath(path)
        pen = QPen(QColor(color), 1.5)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QBrush(Qt.NoBrush))
        self.setZValue(9)

    def update_color(self, color):
        pen = QPen(QColor(color), 1.5)
        pen.setCosmetic(True)
        self.setPen(pen)

    def update_opacity(self, opacity):
        pass


# ── ImageView (zoom-persistent) ───────────────────────────────────────────────
class ImageView(QGraphicsView):
    roi_finished = pyqtSignal(np.ndarray)
    pixels_finished = pyqtSignal(np.ndarray)

    def __init__(self, mode="ct", parent=None):
        super().__init__(parent)
        self._mode = mode
        self._histo = None
        self._x_label = "HUcs"
        self._y_label = "HUpe"
        self._wc = 40.0
        self._ww = 400.0
        self._img_w = 1
        self._img_h = 1

        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor("#111111")))
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._bg_item = QGraphicsPixmapItem()
        self._bg_item.setZValue(0)
        self.scene().addItem(self._bg_item)

        self._tool = ROI_POLYGON
        self._drawing = False
        self._poly_pts = []
        self._pixel_pts = set()
        self._last_pixel = None
        self._rubber = None
        self._pan_start = None
        self._overlays = []
        self._fitted = False

    def set_axis_labels(self, x_label: str, y_label: str):
        self._x_label = x_label
        self._y_label = y_label
        self.viewport().update()

    def set_pixmap(self, pm):
        self._bg_item.setPixmap(pm)
        self._img_w = pm.width()
        self._img_h = pm.height()
        self.scene().setSceneRect(QRectF(0, 0, self._img_w, self._img_h))
        if not self._fitted:
            self.fitInView(self._bg_item, Qt.KeepAspectRatio)
            self._fitted = True
        self.viewport().update()

    def reset_zoom(self):
        self._fitted = False
        self.fitInView(self._bg_item, Qt.KeepAspectRatio)
        self._fitted = True

    def set_ct_window(self, wc, ww):
        self._wc = wc
        self._ww = ww
        self.viewport().update()

    def add_overlay(self, item):
        self.scene().addItem(item)
        self._overlays.append(item)

    def remove_overlay(self, item):
        try:
            self.scene().removeItem(item)
            self._overlays.remove(item)
        except:
            pass

    def clear_overlays(self):
        for item in list(self._overlays):
            try:
                self.scene().removeItem(item)
            except:
                pass
        self._overlays.clear()

    def wheelEvent(self, ev):
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
        self.viewport().update()

    def set_tool(self, t):
        self._tool = t
        self._cancel_drawing()

    def mousePressEvent(self, ev):
        if ev.button() in (Qt.MiddleButton,) or (
            ev.button() == Qt.RightButton and not self._drawing
        ):
            self._pan_start = ev.pos()
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            return

        if ev.button() == Qt.LeftButton:
            sp = self.mapToScene(ev.pos())
            if self._tool == ROI_PIXEL:
                self._drawing = True
                self._pixel_pts = set()
                self._last_pixel = None
                self._add_pixel_point(sp)
            elif self._tool in (ROI_POLYGON, ROI_EXCLUDE):
                self._poly_pts.append(sp)
                self._update_rubber()
            elif self._tool in (ROI_ELLIPSE, ROI_RECTANGLE):
                self._poly_pts = [sp]
                self._drawing = True
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan_start is not None:
            d = ev.pos() - self._pan_start
            self._pan_start = ev.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - d.x()
            )
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        sp = self.mapToScene(ev.pos())
        if self._tool == ROI_PIXEL and self._drawing:
            self._add_pixel_point(sp)
        elif self._tool in (ROI_POLYGON, ROI_EXCLUDE) and self._poly_pts:
            self._update_rubber(sp)
        elif self._drawing and self._poly_pts:
            self._update_rubber(sp)
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._pan_start is not None and ev.button() in (
            Qt.MiddleButton,
            Qt.RightButton,
        ):
            self._pan_start = None
            self.setCursor(QCursor(Qt.ArrowCursor))
            return
        if ev.button() == Qt.LeftButton:
            if self._tool == ROI_PIXEL and self._drawing:
                self._add_pixel_point(self.mapToScene(ev.pos()))
                self._finish_pixels()
            elif self._tool in (ROI_ELLIPSE, ROI_RECTANGLE) and self._drawing:
                self._poly_pts.append(self.mapToScene(ev.pos()))
                self._finish_shape()
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.LeftButton and self._tool in (ROI_POLYGON, ROI_EXCLUDE):
            if len(self._poly_pts) >= 3:
                self._finish_shape()
                return
        super().mouseDoubleClickEvent(ev)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self._cancel_drawing()
        super().keyPressEvent(ev)

    def _update_rubber(self, cursor=None):
        if self._rubber:
            try:
                self.scene().removeItem(self._rubber)
            except:
                pass
            self._rubber = None
        pen = QPen(QColor("#ffffff"), 1.0, Qt.DashLine)
        pen.setCosmetic(True)
        path = QPainterPath()
        if self._tool in (ROI_POLYGON, ROI_EXCLUDE):
            pts = self._poly_pts + ([cursor] if cursor else [])
            if len(pts) < 2:
                return
            path.moveTo(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            if cursor and len(self._poly_pts) >= 2:
                path.lineTo(self._poly_pts[0])
        elif self._tool == ROI_RECTANGLE and len(self._poly_pts) == 1 and cursor:
            path.addRect(QRectF(self._poly_pts[0], cursor).normalized())
        elif self._tool == ROI_ELLIPSE and len(self._poly_pts) == 1 and cursor:
            path.addEllipse(QRectF(self._poly_pts[0], cursor).normalized())
        item = self.scene().addPath(path, pen)
        item.setZValue(100)
        self._rubber = item

    def _scene_pixel(self, sp):
        x = int(np.floor(sp.x()))
        y = int(np.floor(sp.y()))
        if 0 <= x < self._img_w and 0 <= y < self._img_h:
            return x, y
        return None

    def _add_pixel_point(self, sp):
        pix = self._scene_pixel(sp)
        if pix is None:
            return
        if self._last_pixel is None:
            self._pixel_pts.add(pix)
        else:
            x0, y0 = self._last_pixel
            x1, y1 = pix
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for i in range(steps + 1):
                t = i / steps
                x = int(round(x0 + (x1 - x0) * t))
                y = int(round(y0 + (y1 - y0) * t))
                if 0 <= x < self._img_w and 0 <= y < self._img_h:
                    self._pixel_pts.add((x, y))
        self._last_pixel = pix
        self._update_pixel_rubber()

    def _update_pixel_rubber(self):
        if self._rubber:
            try:
                self.scene().removeItem(self._rubber)
            except:
                pass
            self._rubber = None
        if not self._pixel_pts:
            return
        pts = np.array(sorted(self._pixel_pts), dtype=np.int32)
        item = PixelOverlayItem(pts[:, 0], pts[:, 1], "#ffffff", 0.75)
        item.setZValue(100)
        self.scene().addItem(item)
        self._rubber = item

    def _finish_pixels(self):
        if self._rubber:
            try:
                self.scene().removeItem(self._rubber)
            except:
                pass
            self._rubber = None
        pts = np.array(sorted(self._pixel_pts), dtype=np.int32)
        self._pixel_pts = set()
        self._last_pixel = None
        self._drawing = False
        if len(pts):
            self.pixels_finished.emit(pts)

    def _finish_shape(self):
        if self._rubber:
            try:
                self.scene().removeItem(self._rubber)
            except:
                pass
            self._rubber = None
        pts = self._poly_pts
        if self._tool in (ROI_POLYGON, ROI_EXCLUDE):
            verts = np.array([[p.x(), p.y()] for p in pts], dtype=np.float32)
        elif self._tool == ROI_RECTANGLE and len(pts) == 2:
            x0, y0 = pts[0].x(), pts[0].y()
            x1, y1 = pts[1].x(), pts[1].y()
            verts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        elif self._tool == ROI_ELLIPSE and len(pts) == 2:
            x0, y0 = pts[0].x(), pts[0].y()
            x1, y1 = pts[1].x(), pts[1].y()
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            rx, ry = abs(x1 - x0) / 2, abs(y1 - y0) / 2
            t = np.linspace(0, 2 * np.pi, 120)
            verts = np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)]).astype(
                np.float32
            )
        else:
            self._cancel_drawing()
            return
        self._poly_pts = []
        self._drawing = False
        self.roi_finished.emit(verts)

    def _cancel_drawing(self):
        self._poly_pts = []
        self._pixel_pts = set()
        self._last_pixel = None
        self._drawing = False
        if self._rubber:
            try:
                self.scene().removeItem(self._rubber)
            except:
                pass
            self._rubber = None

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._bg_item.pixmap() is None or self._bg_item.pixmap().isNull():
            return

        painter = QPainter(self.viewport())
        painter.setFont(TICK_FONT)
        painter.setPen(QPen(TICK_COLOR, 1))
        fm = QFontMetrics(TICK_FONT)

        vp_h = self.viewport().height()
        tl = self.mapFromScene(QPointF(0, 0))
        br = self.mapFromScene(QPointF(self._img_w, self._img_h))
        ix0 = tl.x()
        iy0 = tl.y()
        ix1 = br.x()
        iy1 = br.y()
        iw = ix1 - ix0
        ih = iy1 - iy0
        if iw < 2 or ih < 2:
            painter.end()
            return

        if self._mode == "ct":
            x_lo, x_hi = 0, self._img_w
            y_lo, y_hi = self._wc - self._ww / 2, self._wc + self._ww / 2
        else:
            h = self._histo
            x_lo, x_hi = h.x_lim if h else (XAD_CS_LIM[0], XAD_CS_LIM[1])
            y_lo, y_hi = h.y_lim if h else (XAD_PE_LIM[0], XAD_PE_LIM[1])

        y_base = min(vp_h - 2, iy1 + 2)

        for v in _nice_ticks(x_lo, x_hi, n=7):
            frac = (v - x_lo) / (x_hi - x_lo) if x_hi != x_lo else 0
            px = ix0 + frac * iw
            if px < ix0 - 2 or px > ix1 + 2:
                continue
            painter.drawLine(int(px), int(iy1), int(px), int(iy1) + TICK_LEN)
            label = f"{int(v)}" if abs(v) < 1e4 else f"{v:.1e}"
            lw = fm.horizontalAdvance(label)
            painter.drawText(
                int(px - lw / 2), int(y_base + TICK_LEN + fm.ascent()), label
            )

        x_base = max(0, ix0 - 2)

        for v in _nice_ticks(y_lo, y_hi, n=6):
            if self._mode == "ct":
                frac = (y_hi - v) / (y_hi - y_lo) if y_hi != y_lo else 0
            else:
                frac = 1 - (v - y_lo) / (y_hi - y_lo) if y_hi != y_lo else 0
            py = iy0 + frac * ih
            if py < iy0 - 2 or py > iy1 + 2:
                continue
            painter.drawLine(int(ix0) - TICK_LEN, int(py), int(ix0), int(py))
            label = f"{int(v)}" if abs(v) < 1e4 else f"{v:.1e}"
            lw = fm.horizontalAdvance(label)
            painter.drawText(
                int(x_base - lw - TICK_LEN - 1), int(py + fm.ascent() / 2), label
            )

        painter.setPen(QPen(QColor(200, 200, 200), 1))
        bold = QFont(TICK_FONT)
        bold.setBold(True)
        painter.setFont(bold)
        fm2 = QFontMetrics(bold)

        xl = "voxels" if self._mode == "ct" else self._x_label
        yl = "voxels" if self._mode == "ct" else self._y_label

        lw = fm2.horizontalAdvance(xl)
        painter.drawText(
            int(ix0 + iw / 2 - lw / 2),
            int(y_base + TICK_LEN + fm.ascent() + fm2.height() + 2),
            xl,
        )

        painter.save()
        painter.translate(max(2, ix0 - TICK_LEN - fm.maxWidth() - 4), iy0 + ih / 2)
        painter.rotate(-90)
        lw2 = fm2.horizontalAdvance(yl)
        painter.drawText(int(-lw2 / 2), int(fm2.ascent() / 2), yl)
        painter.restore()

        painter.setFont(TICK_FONT)
        painter.end()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)


# ── XADViewer ─────────────────────────────────────────────────────────────────
class XADViewer(QWidget):
    roi_added = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._HUpe = self._HUcs = self._HUlo = self._HUhi = None
        self._z_locs = None
        self._dv_lo = None
        self._dv_ct = None
        self._histo_xad = XADHistogram()
        self._histo_raw = RawHistogram()
        self._space = SPACE_XAD
        self._sl = 0
        self._view = VIEW_AX
        self._wc = 40.0
        self._ww = 400.0
        self._gauss = True
        self._per_slice = False
        self._tool = ROI_POLYGON
        self._overlay_opacity = 0.6
        self._color_cycle = cycle(DEFAULT_COLORS)
        self._next_color = next(self._color_cycle)
        self._rois = []
        self._roi_ct_outlines = {}
        self._roi_scat_outlines = {}
        self._roi_ct_pixels = {}
        self._roi_scat_scatter = {}
        self._mat_items: dict[str, MaterialPointItem] = {}
        self._mat_colors: dict[str, str] = {}   # name -> color string for legend
        self._mat_legend: MaterialLegendItem | None = None
        self._fit_lines: dict = {}
        self._mixture_lines: dict = {}
        self._fit_line_labels: dict = {}  # label -> QGraphicsItem text label
        self._mixture_line_labels: dict = {}  # name  -> QGraphicsItem text label
        self._active_pixel_rois: dict[tuple[str, str], ROI] = {}
        self._label_slots: list[float] = []  # placed label py positions (px)
        self._kh = 100
        self._kl = 80
        self._kr = 80
        self._excl_rois = []
        self._excl_outlines = []
        self._label_hi = "HUhi"
        self._label_lo = "HUlo"
        self._build_ui()

    def _xad_x_label(self):
        return "HUcs"

    def _xad_y_label(self):
        return "HUpe"

    # FIX #1: hi on x, lo on y
    def _raw_x_label(self):
        return f"HU_hi ({self._label_hi})"

    def _raw_y_label(self):
        return f"HU_lo ({self._label_lo})"

    def _current_histo(self) -> ScatterHistogram:
        return self._histo_xad if self._space == SPACE_XAD else self._histo_raw

    def _apply_axis_labels(self):
        if self._space == SPACE_XAD:
            self.scat_view.set_axis_labels(self._xad_x_label(), self._xad_y_label())
        else:
            self.scat_view.set_axis_labels(self._raw_x_label(), self._raw_y_label())

    # ── line label placement ──────────────────────────────────────────────────
    _LABEL_LINE_H = 28  # px — height of a two-line label box (gap between labels)

    def _place_label_py(self, preferred_py: float) -> float:
        """Return a py (top of label box, pixel-space) that doesn't overlap placed labels."""
        py = preferred_py
        lh = self._LABEL_LINE_H
        changed = True
        while changed:
            changed = False
            for used in self._label_slots:
                if abs(py - used) < lh:
                    py = used + lh
                    changed = True
        self._label_slots.append(py)
        return py

    def _make_line_label(
        self, title: str, stats: str, px: float, py: float, color: str
    ):
        """Create a two-line text overlay item (title + stats)."""
        fm = QFontMetrics(QFont("Monospace", 8))
        tw = max(fm.horizontalAdvance(title), fm.horizontalAdvance(stats)) + 8
        # Clamp x so label stays inside histogram image
        if self._current_histo().qimg is not None:
            bw = self._histo_px_w()
        else:
            bw = 400
        px = min(float(px), bw - tw - 4)
        px = max(float(px), 4.0)
        # Clamp py inside image vertically
        if self._current_histo().qimg is not None:
            bh = self._histo_px_h()
            py = max(2.0, min(float(py), bh - self._LABEL_LINE_H - 2))
        item = _LineLabel(title, stats, px, py, color)
        item.setZValue(22)
        return item

    def _midpoint_label_pos(self, px0, py0, px1, py1):
        """Return (px, py) for label: midpoint of line segment, clamped inside image."""
        mx = (px0 + px1) / 2.0
        my = (py0 + py1) / 2.0
        # Shift right of the line midpoint by a small offset
        return mx + 6, my

    def _remove_line_label(self, store: dict, key: str):
        item = store.pop(key, None)
        if item:
            self.scat_view.remove_overlay(item)
            py = getattr(item, "_py", None)
            if py is not None and py in self._label_slots:
                self._label_slots.remove(py)

    def _build_ui(self):
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.ct_view = ImageView(mode="ct")
        self.scat_view = ImageView(mode="scatter")
        self.scat_view._histo = self._histo_xad
        self.ct_view.roi_finished.connect(self._on_ct_roi)
        self.ct_view.pixels_finished.connect(self._on_ct_pixels)
        self.scat_view.roi_finished.connect(self._on_scat_roi)
        self.scat_view.pixels_finished.connect(self._on_scat_pixels)

        self.colorbar = CTColorBar()
        self.colorbar.window_changed.connect(self._on_colorbar_window)

        ct_panel = QWidget()
        ct_lay = QHBoxLayout(ct_panel)
        ct_lay.setContentsMargins(0, 0, 0, 0)
        ct_lay.setSpacing(2)
        ct_lay.addWidget(self.ct_view, stretch=1)
        ct_lay.addWidget(self.colorbar)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._wrap(ct_panel, "CT"))
        splitter.addWidget(self._wrap(self.scat_view, "Scatter Space"))
        splitter.setSizes([600, 600])
        lay.addWidget(splitter)

        self._apply_axis_labels()

    def _on_colorbar_window(self, wc, ww):
        self._wc = wc
        self._ww = ww
        self.ct_view.set_ct_window(wc, ww)
        self._refresh_ct_image_only()

    def _wrap(self, view, title):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(1)
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color:#aaa;font-size:11px;")
        v.addWidget(lbl)
        v.addWidget(view, stretch=1)
        return w

    def _active_dv(self):
        return self._dv_ct if self._dv_ct else self._dv_lo

    def _aspect_for_view(self):
        dv = self._active_dv()
        if dv is None:
            return 1.0
        return {VIEW_AX: dv.ax_aspect, VIEW_CO: dv.cor_aspect, VIEW_SA: dv.sag_aspect}[
            self._view
        ]

    def load_data(
        self,
        HUpe,
        HUcs,
        HUlo,
        HUhi,
        z_locs,
        dv_lo,
        dv_ct=None,
        kh=100,
        kl=80,
        kr=80,
        label_hi="HUhi",
        label_lo="HUlo",
    ):
        self.clear_rois()
        self.clear_mixture_lines()
        self._excl_rois.clear()
        self._HUpe = HUpe
        self._HUcs = HUcs
        self._HUlo = HUlo
        self._HUhi = HUhi
        self._z_locs = z_locs
        self._dv_lo = dv_lo
        self._dv_ct = dv_ct
        self._kh = kh
        self._kl = kl
        self._kr = kr
        self._label_hi = label_hi
        self._label_lo = label_lo
        self._sl = 0
        self._view = VIEW_AX
        self._rebuild_scatter_bg()
        self._refresh_ct()
        self.ct_view.reset_zoom()
        self.scat_view.reset_zoom()
        self._apply_axis_labels()

    def set_space(self, space: str):
        if space == self._space:
            return
        # Remove all fit line graphics and their labels — computed in the old space
        for item in list(self._fit_lines.values()):
            self.scat_view.remove_overlay(item)
        self._fit_lines.clear()
        for item in list(self._fit_line_labels.values()):
            self.scat_view.remove_overlay(item)
        self._fit_line_labels.clear()
        self._label_slots.clear()
        self._space = space
        self.scat_view._histo = self._current_histo()
        self._rebuild_scatter_bg()
        self._apply_axis_labels()
        for roi in self._rois:
            roi.clear_cache()
        self._refresh_roi_scatter()

    def set_tool(self, t):
        self._tool = t
        self.ct_view.set_tool(t)
        self.scat_view.set_tool(t)

    def set_next_color(self, c):
        self._next_color = c

    def set_window(self, wc, ww):
        self._wc = wc
        self._ww = ww
        self.ct_view.set_ct_window(wc, ww)
        self.colorbar.set_window(wc, ww)
        self._refresh_ct_image_only()

    def set_slice(self, idx):
        if self._HUlo is None:
            return
        idx = int(np.clip(idx, 0, self.n_slices() - 1))
        if idx == self._sl:
            return
        self._sl = idx
        if self._per_slice:
            self._rebuild_scatter_bg()
        self._refresh_ct_image_only()
        self._refresh_roi_scatter()

    def set_view(self, v):
        if v == self._view:
            return
        self._view = v
        self._sl = self.n_slices() // 2
        self._refresh_ct()
        self._refresh_roi_overlays_for_view()
        self.ct_view.reset_zoom()

    def toggle_gauss(self, on):
        if on == self._gauss:
            return
        self._gauss = on
        if self._HUpe is not None:
            self._rebuild_scatter_bg()

    def set_per_slice(self, on):
        if on == self._per_slice:
            return
        self._per_slice = on
        if self._HUpe is not None:
            self._rebuild_scatter_bg()

    def set_overlay_opacity(self, opacity):
        self._overlay_opacity = opacity
        for d in (self._roi_ct_pixels, self._roi_scat_scatter):
            for item in d.values():
                item.update_opacity(opacity)

    def n_slices(self):
        if self._HUlo is None:
            return 0
        H, W, N = self._HUlo.shape
        return {VIEW_AX: N, VIEW_SA: W, VIEW_CO: H}[self._view]

    def _histo_px_w(self):
        return self._current_histo().qimg.width()

    def _histo_px_h(self):
        return self._current_histo().qimg.height()

    def _data_to_px(self, xv, yv):
        h = self._current_histo()
        bw = self._histo_px_w()
        bh = self._histo_px_h()
        return h.x_to_px(xv, bw), h.y_to_py(yv, bh)

    def _mat_scatter_xy(self, mat: "Material"):
        if self._space == SPACE_XAD:
            hu_pe, hu_cs = mat.xad_point(self._kh, self._kl, self._kr)
            return hu_cs, hu_pe  # (x, y)
        else:
            # FIX #1: x=HU_hi, y=HU_lo
            hu_hi, hu_lo = mat.raw_point(self._kh, self._kl)
            return hu_hi, hu_lo  # (x=hi, y=lo)

    def show_mixture_line(self, name, mat1, mat2, color="#ffd166"):
        self.hide_mixture_line(name)
        if self._current_histo().qimg is None:
            return
        try:
            x1, y1 = self._mat_scatter_xy(mat1)
            x2, y2 = self._mat_scatter_xy(mat2)
        except Exception as e:
            print(f"Mixture line error ({name}): {e}")
            return
        px0, py0 = self._data_to_px(x1, y1)
        px1, py1 = self._data_to_px(x2, y2)
        item = MixtureLineItem(px0, py0, px1, py1, name, color=color)
        self.scat_view.add_overlay(item)
        self._mixture_lines[name] = item

    def hide_mixture_line(self, name):
        item = self._mixture_lines.pop(name, None)
        if item:
            self.scat_view.remove_overlay(item)
        self._remove_line_label(self._mixture_line_labels, name)

    def clear_mixture_lines(self):
        for name in list(self._mixture_lines.keys()):
            self.hide_mixture_line(name)

    def draw_fit_line(self, label, slope, intercept, x_lo, x_hi, color="#ffffff"):
        old = self._fit_lines.pop(label, None)
        if old:
            self.scat_view.remove_overlay(old)
        self._remove_line_label(self._fit_line_labels, label)
        if self._current_histo().qimg is None:
            return
        bw = self._histo_px_w()
        bh = self._histo_px_h()
        h = self._current_histo()
        margin = (x_hi - x_lo) * 0.1
        x0 = x_lo - margin
        x1 = x_hi + margin
        y0 = slope * x0 + intercept
        y1 = slope * x1 + intercept
        px0, py0 = h.x_to_px(x0, bw), h.y_to_py(y0, bh)
        px1, py1 = h.x_to_px(x1, bw), h.y_to_py(y1, bh)
        path = QPainterPath()
        path.moveTo(px0, py0)
        path.lineTo(px1, py1)
        item = QGraphicsPathItem(path)
        pen = QPen(QColor(color), 1.5, Qt.DotLine)
        pen.setCosmetic(True)
        item.setPen(pen)
        item.setZValue(15)
        self.scat_view.add_overlay(item)
        self._fit_lines[label] = item

    def remove_fit_line(self, label):
        old = self._fit_lines.pop(label, None)
        if old:
            self.scat_view.remove_overlay(old)
        self._remove_line_label(self._fit_line_labels, label)

    def show_material(self, mat: "Material"):
        self._remove_mat_item(mat.name)
        if self._current_histo().qimg is None:
            return
        try:
            xv, yv = self._mat_scatter_xy(mat)
        except Exception as e:
            print(f"Material point error ({mat.name}): {e}")
            return
        px, py = self._data_to_px(xv, yv)
        # Assign a stable color per material name
        if mat.name not in self._mat_colors:
            # Pick from DEFAULT_COLORS cycling by current count
            idx = len(self._mat_colors)
            self._mat_colors[mat.name] = DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]
        color = self._mat_colors[mat.name]
        item = MaterialPointItem(px, py, mat.name, color=color)
        self.scat_view.add_overlay(item)
        self._mat_items[mat.name] = item
        self._update_mat_legend()

    def hide_material(self, name):
        self._remove_mat_item(name)

    def _remove_mat_item(self, name):
        item = self._mat_items.pop(name, None)
        if item:
            self.scat_view.remove_overlay(item)
        self._mat_colors.pop(name, None)
        self._update_mat_legend()

    def _update_mat_legend(self):
        """Rebuild the top-right legend for all currently visible materials."""
        # Remove old legend
        if self._mat_legend is not None:
            self.scat_view.remove_overlay(self._mat_legend)
            self._mat_legend = None
        if not self._mat_items:
            return
        h = self._current_histo()
        if h.qimg is None:
            return
        entries = [(name, self._mat_colors[name]) for name in self._mat_items
                   if name in self._mat_colors]
        if not entries:
            return
        legend = MaterialLegendItem(entries, h.qimg.width(), h.qimg.height())
        self.scat_view.add_overlay(legend)
        self._mat_legend = legend

    def remove_roi(self, roi):
        for d, view in (
            (self._roi_ct_outlines, self.ct_view),
            (self._roi_scat_outlines, self.scat_view),
            (self._roi_ct_pixels, self.ct_view),
            (self._roi_scat_scatter, self.scat_view),
        ):
            item = d.pop(roi, None)
            if item:
                view.remove_overlay(item)
        roi.clear_cache()
        if roi in self._rois:
            self._rois.remove(roi)
        if roi.kind == ROI_PIXEL:
            self._active_pixel_rois = {
                k: v for k, v in self._active_pixel_rois.items() if v is not roi
            }

    def update_roi_color(self, roi, c):
        roi.color = c
        for d in (
            self._roi_ct_outlines,
            self._roi_scat_outlines,
            self._roi_ct_pixels,
            self._roi_scat_scatter,
        ):
            item = d.get(roi)
            if item:
                item.update_color(c)

    def clear_rois(self):
        for roi in list(self._rois):
            self.remove_roi(roi)
        self._rois.clear()
        self._active_pixel_rois.clear()
        self._fit_lines.clear()
        for item in list(self._fit_line_labels.values()):
            self.scat_view.remove_overlay(item)
        self._fit_line_labels.clear()
        self._label_slots.clear()
        ROI._counter = 1

    def _grab_widget_png_base64(self, widget):
        pix = widget.grab()
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.WriteOnly)
        pix.save(buf, "PNG")
        return base64.b64encode(bytes(ba)).decode("ascii")

    def grab_state_images(self):
        return {
            "ct": self._grab_widget_png_base64(self.ct_view),
            "scatter": self._grab_widget_png_base64(self.scat_view),
        }

    def save_figure(self, path, scale: int = 2):
        pm_ct = self.ct_view.grab()
        pm_scat = self.scat_view.grab()
        w = (pm_ct.width() + pm_scat.width()) * scale
        h = max(pm_ct.height(), pm_scat.height()) * scale
        out = QPixmap(w, h)
        out.fill(QColor("#1e1e1e"))
        p = QPainter(out)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawPixmap(
            QRectF(0, 0, pm_ct.width() * scale, pm_ct.height() * scale),
            pm_ct,
            QRectF(pm_ct.rect()),
        )
        p.drawPixmap(
            QRectF(
                pm_ct.width() * scale,
                0,
                pm_scat.width() * scale,
                pm_scat.height() * scale,
            ),
            pm_scat,
            QRectF(pm_scat.rect()),
        )
        p.end()
        img = out.toImage()
        dpm = int(96 * scale * 39.3701)
        img.setDotsPerMeterX(dpm)
        img.setDotsPerMeterY(dpm)
        img.save(path)

    def _scatter_slice_idx(self):
        if self._HUlo is None:
            return None
        return self._sl if self._view == VIEW_AX else None

    def _excl_data_coords(self):
        h = self._current_histo()
        if not self._excl_rois or h.qimg is None:
            return []
        bw, bh = h.qimg.width(), h.qimg.height()
        out = []
        for verts in self._excl_rois:
            dc = np.column_stack(
                [h.px_to_x(verts[:, 0], bw), h.py_to_y(verts[:, 1], bh)]
            )
            out.append(dc)
        return out

    def _rebuild_scatter_bg(self):
        sl = self._scatter_slice_idx() if self._per_slice else None
        excl = self._excl_data_coords()

        if self._space == SPACE_XAD:
            if self._HUpe is None:
                return
            self._histo_xad.build(
                self._HUpe,
                self._HUcs,
                self._gauss,
                sl=sl,
                excl_rois=excl if excl else None,
            )
            h = self._histo_xad
        else:
            # FIX #1: pass HUhi as first arg (→ x), HUlo as second (→ y)
            if self._HUhi is None or self._HUlo is None:
                return
            self._histo_raw.build(
                self._HUhi,
                self._HUlo,
                self._gauss,
                sl=sl,
                excl_rois=excl if excl else None,
            )
            h = self._histo_raw

        self.scat_view._histo = h
        pm = QPixmap.fromImage(h.qimg)
        self.scat_view.set_pixmap(pm)
        for roi in self._rois:
            if roi.source == "scatter":
                roi.clear_cache()
        self._update_mat_legend()

    def _get_ct_arr(self, sl=None):
        sl = self._sl if sl is None else sl
        vol = self._dv_ct.vol if self._dv_ct else self._HUlo
        if vol is None:
            return np.zeros((512, 512), dtype=np.float32)
        H, W, N = vol.shape
        if self._view == VIEW_AX:
            arr = vol[:, :, np.clip(sl, 0, N - 1)].copy()
            if H > PHILIPS_ROWS:
                arr[:PHILIPS_ROWS, :] = -2000
        elif self._view == VIEW_CO:
            arr = vol[np.clip(sl, 0, H - 1), :, :].T
        else:
            arr = vol[:, np.clip(sl, 0, W - 1), :].T
        return arr

    def _refresh_ct(self):
        arr = self._get_ct_arr()
        u8 = hu_to_uint8(arr, self._wc, self._ww)
        pm = apply_aspect_to_pixmap(u8, self._aspect_for_view())
        self.ct_view.set_pixmap(pm)
        self.colorbar.set_data(arr)
        self.colorbar.set_window(self._wc, self._ww)

    def _refresh_ct_image_only(self):
        arr = self._get_ct_arr()
        u8 = hu_to_uint8(arr, self._wc, self._ww)
        pm = apply_aspect_to_pixmap(u8, self._aspect_for_view())
        self.ct_view.set_pixmap(pm)
        self.colorbar.set_data(arr)

    def _slice_xyd(self, sl):
        """Return (x_flat, y_flat) for the current scatter space at axial slice sl."""
        H, W, N = self._HUcs.shape
        if self._space == SPACE_XAD:
            cs = self._HUcs[:, :, sl].copy().flatten()
            pe = self._HUpe[:, :, sl].copy().flatten()
            if H > PHILIPS_ROWS:
                cs[: PHILIPS_ROWS * W] = np.nan
                pe[: PHILIPS_ROWS * W] = np.nan
            return cs, pe
        else:
            # FIX #1: x=HU_hi, y=HU_lo
            hi = self._HUhi[:, :, sl].copy().flatten()
            lo = self._HUlo[:, :, sl].copy().flatten()
            if H > PHILIPS_ROWS:
                hi[: PHILIPS_ROWS * W] = np.nan
                lo[: PHILIPS_ROWS * W] = np.nan
            return hi, lo

    def _vol_x_at(self, row, col, a_sl):
        if self._space == SPACE_XAD:
            return float(self._HUcs[row, col, a_sl])
        return float(self._HUhi[row, col, a_sl])  # FIX #1: x=hi

    def _vol_y_at(self, row, col, a_sl):
        if self._space == SPACE_XAD:
            return float(self._HUpe[row, col, a_sl])
        return float(self._HUlo[row, col, a_sl])  # FIX #1: y=lo

    def _refresh_roi_overlays_for_view(self):
        for roi in self._rois:
            for d, view in (
                (self._roi_scat_scatter, self.scat_view),
                (self._roi_ct_pixels, self.ct_view),
            ):
                item = d.pop(roi, None)
                if item:
                    view.remove_overlay(item)
        for roi in self._rois:
            vis = roi.view == self._view
            for d in (self._roi_ct_outlines, self._roi_scat_outlines):
                item = d.get(roi)
                if item:
                    item.setVisible(vis)
            if roi.kind == ROI_PIXEL:
                roi.clear_cache()
        self._refresh_roi_scatter()

    def _refresh_roi_scatter(self):
        sl = self._sl
        for roi in self._rois:
            for d, view in (
                (self._roi_scat_scatter, self.scat_view),
                (self._roi_ct_pixels, self.ct_view),
            ):
                item = d.pop(roi, None)
                if item:
                    view.remove_overlay(item)
            if roi.view != self._view:
                continue
            if roi.kind == ROI_PIXEL:
                self._refresh_pixel_roi_overlays(roi)
                continue
            if roi.source == "ct":
                xs, ys = self._ct_roi_to_scat_pts(roi, sl)
                if len(xs):
                    item = self._make_scat_scatter(xs, ys, roi.color)
                    self.scat_view.add_overlay(item)
                    self._roi_scat_scatter[roi] = item
            else:
                xi, yi = self._scat_roi_to_ct_pts(roi, sl)
                if len(xi):
                    item = self._make_ct_pixels(xi, yi, roi.color)
                    self.ct_view.add_overlay(item)
                    self._roi_ct_pixels[roi] = item

    def _pm_to_vol_coords_co(self, v):
        dv = self._active_dv()
        asp = dv.cor_aspect if dv else 1.0
        return np.column_stack([v[:, 0], v[:, 1] / asp])

    def _pm_to_vol_coords_sa(self, v):
        dv = self._active_dv()
        asp = dv.sag_aspect if dv else 1.0
        return np.column_stack([v[:, 0], v[:, 1] / asp])

    def _ct_pixels_to_volume_indices(self, pixels, sl):
        H, W, N = self._HUcs.shape
        p = np.asarray(pixels, dtype=np.int32)
        if p.size == 0:
            empty = np.array([], dtype=np.int32)
            return empty, empty, empty
        x = p[:, 0]
        y = p[:, 1]
        dv = self._active_dv()
        if self._view == VIEW_AX:
            asp = dv.ax_aspect if dv else 1.0
            rows = np.rint(y / asp).astype(np.int32)
            cols = x.astype(np.int32)
            slices = np.full(len(p), int(sl), dtype=np.int32)
        elif self._view == VIEW_CO:
            asp = dv.cor_aspect if dv else 1.0
            rows = np.full(len(p), int(sl), dtype=np.int32)
            cols = x.astype(np.int32)
            slices = np.rint(y / asp).astype(np.int32)
        else:
            asp = dv.sag_aspect if dv else 1.0
            rows = x.astype(np.int32)
            cols = np.full(len(p), int(sl), dtype=np.int32)
            slices = np.rint(y / asp).astype(np.int32)
        ok = (
            (rows >= 0)
            & (rows < H)
            & (cols >= 0)
            & (cols < W)
            & (slices >= 0)
            & (slices < N)
        )
        return rows[ok], cols[ok], slices[ok]

    def _ct_pixel_roi_to_scat_pts(self, roi, sl):
        rows, cols, slices = self._ct_pixels_to_volume_indices(roi.pixels, sl)
        xs_l, ys_l = [], []
        for row, col, a_sl in zip(rows, cols, slices):
            xv = self._vol_x_at(int(row), int(col), int(a_sl))
            yv = self._vol_y_at(int(row), int(col), int(a_sl))
            if np.isfinite(xv) and np.isfinite(yv):
                xs_l.append(xv)
                ys_l.append(yv)
        return np.array(xs_l, dtype=np.float32), np.array(ys_l, dtype=np.float32)

    def _hist_pixel_set(self, pixels):
        p = np.asarray(pixels, dtype=np.int32)
        return set(map(tuple, p.tolist()))

    def _data_arrays_to_hist_pixels(self, xs, ys):
        h = self._current_histo()
        bw = self._histo_px_w()
        bh = self._histo_px_h()
        px = np.round(np.array([h.x_to_px(v, bw) for v in xs])).astype(np.int32)
        py = np.round(np.array([h.y_to_py(v, bh) for v in ys])).astype(np.int32)
        return px, py

    def _scat_pixel_roi_to_ct_pts(self, roi, sl):
        target = self._hist_pixel_set(roi.pixels)
        if not target:
            return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
        H, W, N = self._HUcs.shape
        xi_l, yi_l = [], []
        if self._view == VIEW_AX:
            dv = self._active_dv()
            asp = dv.ax_aspect if dv else 1.0
            xf, yf = self._slice_xyd(sl)
            px, py = self._data_arrays_to_hist_pixels(xf, yf)
            finite = np.isfinite(xf) & np.isfinite(yf)
            for idx in np.nonzero(finite)[0]:
                if (int(px[idx]), int(py[idx])) in target:
                    xi_l.append(int(idx % W))
                    yi_l.append(int(round((idx // W) * asp)))
        elif self._view == VIEW_CO:
            dv = self._active_dv()
            asp = dv.cor_aspect if dv else 1.0
            for a_sl in range(N):
                xf = np.array([self._vol_x_at(sl, c, a_sl) for c in range(W)])
                yf = np.array([self._vol_y_at(sl, c, a_sl) for c in range(W)])
                px, py = self._data_arrays_to_hist_pixels(xf, yf)
                finite = np.isfinite(xf) & np.isfinite(yf)
                for col in np.nonzero(finite)[0]:
                    if (int(px[col]), int(py[col])) in target:
                        xi_l.append(int(col))
                        yi_l.append(int(round(a_sl * asp)))
        else:
            dv = self._active_dv()
            asp = dv.sag_aspect if dv else 1.0
            for a_sl in range(N):
                xf = np.array([self._vol_x_at(r, sl, a_sl) for r in range(H)])
                yf = np.array([self._vol_y_at(r, sl, a_sl) for r in range(H)])
                px, py = self._data_arrays_to_hist_pixels(xf, yf)
                finite = np.isfinite(xf) & np.isfinite(yf)
                for row in np.nonzero(finite)[0]:
                    if (int(px[row]), int(py[row])) in target:
                        xi_l.append(int(row))
                        yi_l.append(int(round(a_sl * asp)))
        return np.array(xi_l, dtype=np.int32), np.array(yi_l, dtype=np.int32)

    def _ct_roi_to_scat_pts(self, roi, sl):
        ck = (sl, self._view, self._space)
        if ck in roi._cache:
            return roi._cache[ck]
        H, W, N = self._HUcs.shape
        if roi.kind == ROI_PIXEL:
            xs, ys = self._ct_pixel_roi_to_scat_pts(roi, sl)
            roi._cache[ck] = (xs, ys)
            return xs, ys
        if self._view == VIEW_AX:
            dv = self._active_dv()
            asp = dv.ax_aspect if dv else 1.0
            # roi.verts are in displayed (aspect-scaled) pixel coords;
            # undo the y-scaling to get raw voxel row coords before masking
            verts_vol = roi.verts.copy()
            if asp != 1.0:
                verts_vol = np.column_stack([verts_vol[:, 0], verts_vol[:, 1] / asp])
            px, py = np.meshgrid(np.arange(W), np.arange(H))
            pc = np.vstack((px.flatten(), py.flatten())).T
            xf, yf = self._slice_xyd(sl)
            ind = _fast_mask(verts_vol, pc)
            v = np.isfinite(xf[ind]) & np.isfinite(yf[ind])
            xs, ys = xf[ind][v], yf[ind][v]
        elif self._view == VIEW_CO:
            vc = self._pm_to_vol_coords_co(roi.verts)
            cc, aa = np.meshgrid(np.arange(W), np.arange(N))
            pts = np.vstack((cc.flatten(), aa.flatten())).T
            ind = _fast_mask(vc, pts)
            if len(ind) == 0:
                roi._cache[ck] = (np.array([]), np.array([]))
                return np.array([]), np.array([])
            xl, yl = [], []
            for fi in ind:
                a_sl = int(pts[fi, 1])
                col = int(pts[fi, 0])
                xv = self._vol_x_at(sl, col, a_sl)
                yv = self._vol_y_at(sl, col, a_sl)
                if np.isfinite(xv) and np.isfinite(yv):
                    xl.append(xv)
                    yl.append(yv)
            xs = np.array(xl, dtype=np.float32)
            ys = np.array(yl, dtype=np.float32)
        else:
            vs = self._pm_to_vol_coords_sa(roi.verts)
            rr, aa = np.meshgrid(np.arange(H), np.arange(N))
            pts = np.vstack((rr.flatten(), aa.flatten())).T
            ind = _fast_mask(vs, pts)
            if len(ind) == 0:
                roi._cache[ck] = (np.array([]), np.array([]))
                return np.array([]), np.array([])
            xl, yl = [], []
            for fi in ind:
                a_sl = int(pts[fi, 1])
                row = int(pts[fi, 0])
                xv = self._vol_x_at(row, sl, a_sl)
                yv = self._vol_y_at(row, sl, a_sl)
                if np.isfinite(xv) and np.isfinite(yv):
                    xl.append(xv)
                    yl.append(yv)
            xs = np.array(xl, dtype=np.float32)
            ys = np.array(yl, dtype=np.float32)
        roi._cache[ck] = (xs, ys)
        return xs, ys

    def _scat_roi_to_ct_pts(self, roi, sl):
        ck = (sl, self._view, self._space)
        if ck in roi._cache:
            return roi._cache[ck]
        H, W, N = self._HUcs.shape
        if roi.kind == ROI_PIXEL:
            xi, yi = self._scat_pixel_roi_to_ct_pts(roi, sl)
            roi._cache[ck] = (xi, yi)
            return xi, yi
        h = self._current_histo()
        bw = h.qimg.width()
        bh = h.qimg.height()
        vdp = np.column_stack(
            [h.px_to_x(roi.verts[:, 0], bw), h.py_to_y(roi.verts[:, 1], bh)]
        )
        if self._view == VIEW_AX:
            xf, yf = self._slice_xyd(sl)
            xc = np.vstack((xf, yf)).T
            ind = _fast_mask(vdp, xc)
            ok = np.isfinite(xf[ind]) & np.isfinite(yf[ind])
            ind = ind[ok]
            dv = self._active_dv()
            asp = dv.ax_aspect if dv else 1.0
            xi = ind % W
            yi = np.rint((ind // W) * asp).astype(np.int32)
        elif self._view == VIEW_CO:
            dv = self._active_dv()
            asp = dv.cor_aspect if dv else 1.0
            xi_l, yi_l = [], []
            for a_sl in range(N):
                xf = np.array([self._vol_x_at(sl, c, a_sl) for c in range(W)])
                yf = np.array([self._vol_y_at(sl, c, a_sl) for c in range(W)])
                pts = np.vstack((xf, yf)).T
                ind = _fast_mask(vdp, pts)
                ok = np.isfinite(xf[ind]) & np.isfinite(yf[ind])
                for col in ind[ok]:
                    xi_l.append(int(col))
                    yi_l.append(int(round(a_sl * asp)))
            xi = np.array(xi_l, dtype=np.int32)
            yi = np.array(yi_l, dtype=np.int32)
        else:
            dv = self._active_dv()
            asp = dv.sag_aspect if dv else 1.0
            xi_l, yi_l = [], []
            for a_sl in range(N):
                xf = np.array([self._vol_x_at(r, sl, a_sl) for r in range(H)])
                yf = np.array([self._vol_y_at(r, sl, a_sl) for r in range(H)])
                pts = np.vstack((xf, yf)).T
                ind = _fast_mask(vdp, pts)
                ok = np.isfinite(xf[ind]) & np.isfinite(yf[ind])
                for row in ind[ok]:
                    xi_l.append(int(row))
                    yi_l.append(int(round(a_sl * asp)))
            xi = np.array(xi_l, dtype=np.int32)
            yi = np.array(yi_l, dtype=np.int32)
        roi._cache[ck] = (xi, yi)
        return xi, yi

    def _ct_roi_to_xad_pts(self, roi, sl):
        return self._ct_roi_to_scat_pts(roi, sl)

    def _make_scat_scatter(self, xs, ys, color):
        """Convert scatter-space data coords to histogram pixel coords and render as solid pixels."""
        h = self._current_histo()
        bw = h.qimg.width()
        bh = h.qimg.height()
        px = np.round(np.array([h.x_to_px(v, bw) for v in xs])).astype(np.int32)
        py = np.round(np.array([h.y_to_py(v, bh) for v in ys])).astype(np.int32)
        # Clamp to image bounds
        valid = (px >= 0) & (px < bw) & (py >= 0) & (py < bh)
        px = px[valid]
        py = py[valid]
        item = PixelOverlayItem(px, py, color, self._overlay_opacity)
        return item

    def _make_ct_pixels(self, xi, yi, color):
        return PixelOverlayItem(xi, yi, color, self._overlay_opacity)

    def _merged_pixels(self, old_pixels, new_pixels):
        if old_pixels is None or len(old_pixels) == 0:
            return np.asarray(new_pixels, dtype=np.int32)
        merged = np.vstack(
            [np.asarray(old_pixels, dtype=np.int32), np.asarray(new_pixels, dtype=np.int32)]
        )
        return np.unique(merged, axis=0).astype(np.int32)

    def _upsert_pixel_roi(self, source, pixels, roi=None):
        if roi is None:
            key = (source, self._view)
            roi = self._active_pixel_rois.get(key)
            created = roi is None or roi not in self._rois
            if created:
                roi = ROI(source, ROI_PIXEL, self._new_color(), self._view)
                roi.pixels = np.asarray(pixels, dtype=np.int32)
                self._rois.append(roi)
                self._active_pixel_rois[key] = roi
            else:
                roi.pixels = self._merged_pixels(roi.pixels, pixels)
                roi.clear_cache()
        else:
            created = roi not in self._rois
            roi.pixels = np.asarray(pixels, dtype=np.int32)
            self._active_pixel_rois[(source, self._view)] = roi
            if created:
                self._rois.append(roi)
        self._refresh_pixel_roi_overlays(roi)
        if created:
            self.roi_added.emit(roi)

    def add_roi(self, roi):
        if self._HUlo is None:
            return
        if roi.kind == ROI_PIXEL:
            self._upsert_pixel_roi(roi.source, roi.pixels, roi=roi)
            return
        if roi in self._rois:
            return
        self._rois.append(roi)
        if roi.source == "ct":
            outline = ROIOutlineItem(roi.verts, roi.color)
            self.ct_view.add_overlay(outline)
            self._roi_ct_outlines[roi] = outline
            xs, ys = self._ct_roi_to_scat_pts(roi, self._sl)
            if len(xs):
                item = self._make_scat_scatter(xs, ys, roi.color)
                self.scat_view.add_overlay(item)
                self._roi_scat_scatter[roi] = item
        else:
            outline = ROIOutlineItem(roi.verts, roi.color)
            self.scat_view.add_overlay(outline)
            self._roi_scat_outlines[roi] = outline
            xi, yi = self._scat_roi_to_ct_pts(roi, self._sl)
            if len(xi):
                item = self._make_ct_pixels(xi, yi, roi.color)
                self.ct_view.add_overlay(item)
                self._roi_ct_pixels[roi] = item
        self.roi_added.emit(roi)

    def _refresh_pixel_roi_overlays(self, roi):
        for d, view in (
            (self._roi_ct_outlines, self.ct_view),
            (self._roi_scat_outlines, self.scat_view),
            (self._roi_ct_pixels, self.ct_view),
            (self._roi_scat_scatter, self.scat_view),
        ):
            item = d.pop(roi, None)
            if item:
                view.remove_overlay(item)
        if roi.source == "ct":
            item = self._make_ct_pixels(roi.pixels[:, 0], roi.pixels[:, 1], roi.color)
            self.ct_view.add_overlay(item)
            self._roi_ct_outlines[roi] = item
            xs, ys = self._ct_roi_to_scat_pts(roi, self._sl)
            if len(xs):
                scat_item = self._make_scat_scatter(xs, ys, roi.color)
                self.scat_view.add_overlay(scat_item)
                self._roi_scat_scatter[roi] = scat_item
        else:
            item = PixelOverlayItem(
                roi.pixels[:, 0], roi.pixels[:, 1], roi.color, self._overlay_opacity
            )
            self.scat_view.add_overlay(item)
            self._roi_scat_outlines[roi] = item
            xi, yi = self._scat_roi_to_ct_pts(roi, self._sl)
            if len(xi):
                ct_item = self._make_ct_pixels(xi, yi, roi.color)
                self.ct_view.add_overlay(ct_item)
                self._roi_ct_pixels[roi] = ct_item

    def _new_color(self):
        c = self._next_color
        self._next_color = next(self._color_cycle)
        return c

    def _on_ct_roi(self, verts):
        if self._HUlo is None:
            return
        color = self._new_color()
        roi = ROI("ct", self._tool, color, self._view)
        roi.verts = verts
        self._rois.append(roi)
        outline = ROIOutlineItem(verts, color)
        self.ct_view.add_overlay(outline)
        self._roi_ct_outlines[roi] = outline
        xs, ys = self._ct_roi_to_scat_pts(roi, self._sl)
        if len(xs):
            item = self._make_scat_scatter(xs, ys, color)
            self.scat_view.add_overlay(item)
            self._roi_scat_scatter[roi] = item
        self.roi_added.emit(roi)

    def _on_ct_pixels(self, pixels):
        if self._HUlo is None:
            return
        self._upsert_pixel_roi("ct", pixels)

    def _on_scat_roi(self, verts):
        if self._HUlo is None:
            return
        if self._tool == ROI_EXCLUDE:
            self._excl_rois.append(verts)
            outline = ROIOutlineItem(verts, "#ff4444")
            pen = QPen(QColor("#ff4444"), 1.5, Qt.DashLine)
            pen.setCosmetic(True)
            outline.setPen(pen)
            self.scat_view.add_overlay(outline)
            self._excl_outlines.append(outline)
            self._rebuild_scatter_bg()
            mw = self.window()
            if hasattr(mw, "btn_excl"):
                mw.btn_excl.setChecked(False)
                self.set_tool(getattr(mw, "_prev_tool", ROI_POLYGON))
            return
        color = self._new_color()
        roi = ROI("scatter", self._tool, color, self._view)
        roi.verts = verts
        self._rois.append(roi)
        outline = ROIOutlineItem(verts, color)
        self.scat_view.add_overlay(outline)
        self._roi_scat_outlines[roi] = outline
        xi, yi = self._scat_roi_to_ct_pts(roi, self._sl)
        if len(xi):
            item = self._make_ct_pixels(xi, yi, color)
            self.ct_view.add_overlay(item)
            self._roi_ct_pixels[roi] = item
        self.roi_added.emit(roi)

    def _on_scat_pixels(self, pixels):
        if self._HUlo is None:
            return
        self._upsert_pixel_roi("scatter", pixels)

    def undo_exclusion(self):
        if self._excl_rois:
            self._excl_rois.pop()
            if self._excl_outlines:
                item = self._excl_outlines.pop()
                self.scat_view.remove_overlay(item)
            if self._HUpe is not None:
                self._rebuild_scatter_bg()

    def clear_exclusions(self):
        self._excl_rois.clear()
        for item in self._excl_outlines:
            self.scat_view.remove_overlay(item)
        self._excl_outlines.clear()
        if self._HUpe is not None:
            self._rebuild_scatter_bg()

    def set_colormap(self, name: str):
        self._histo_xad.set_colormap(name)
        self._histo_raw.set_colormap(name)
        if self._HUpe is not None:
            self._rebuild_scatter_bg()

    def get_scat_pts_for_rois(self, rois):
        """Collect (x, y) scatter-space points from a list of ROIs.

        Returns (xs_combined, ys_combined, xs_per_roi, ys_per_roi).
        xs_per_roi/ys_per_roi are lists of arrays, one per ROI.
        """
        all_x, all_y = [], []
        per_x, per_y = [], []
        for roi in rois:
            if roi.source == "ct":
                xs, ys = self._ct_roi_to_scat_pts(roi, self._sl)
            else:
                xi, yi = self._scat_roi_to_ct_pts(roi, self._sl)
                xs_l, ys_l = [], []
                rows, cols, slices = self._ct_pixels_to_volume_indices(
                    np.column_stack([xi, yi]), self._sl
                )
                for row, col, a_sl in zip(rows, cols, slices):
                    xv = self._vol_x_at(int(row), int(col), int(a_sl))
                    yv = self._vol_y_at(int(row), int(col), int(a_sl))
                    if np.isfinite(xv) and np.isfinite(yv):
                        xs_l.append(xv)
                        ys_l.append(yv)
                xs = np.array(xs_l, dtype=np.float32)
                ys = np.array(ys_l, dtype=np.float32)
            all_x.append(xs)
            all_y.append(ys)
            per_x.append(xs)
            per_y.append(ys)
        if all_x:
            return np.concatenate(all_x), np.concatenate(all_y), per_x, per_y
        return np.array([]), np.array([]), [], []


# ── FIT #4: Multi-ROI fit results panel ──────────────────────────────────────
class FitResultsPanel(QWidget):
    fit_computed = pyqtSignal(
        str, float, float, float, float, str
    )  # label,slope,intercept,x_lo,x_hi,color
    fit_removed = pyqtSignal(str)  # fit label

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(QLabel("Linear Fits"))
        top.addStretch()
        self.btn_clear = QPushButton("Clear All")
        self.btn_clear.setFixedWidth(60)
        self.btn_clear.clicked.connect(self._clear_all)
        top.addWidget(self.btn_clear)
        lay.addLayout(top)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["ROIs", "Slope", "Intercept", "R²", "N", ""]
        )
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.Fixed)
        self.table.setColumnWidth(5, 30)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        lay.addWidget(self.table)
        # fit_label -> row index
        self._rows: dict[str, int] = {}

    def update_fit(
        self,
        fit_label: str,
        rois: list,
        xs_combined,
        ys_combined,
        color="#ffffff",
        xs_per_roi=None,
        ys_per_roi=None,
    ):
        """Compute and display a pooled within-group fit.

        If xs_per_roi/ys_per_roi are provided (list of arrays, one per ROI),
        the slope is estimated by pooled within-group regression: each ROI's
        centroid is subtracted before pooling, so between-cluster spread does
        not bias the slope.  The intercept is then the grand mean intercept.
        Falls back to ordinary OLS when only one ROI is selected.
        """
        if len(xs_combined) < 2:
            self.remove_fit(fit_label)
            return

        x_all = np.array(xs_combined, dtype=np.float64)
        y_all = np.array(ys_combined, dtype=np.float64)

        if xs_per_roi is not None and len(xs_per_roi) > 1:
            # Fit through the centroid of each ROI cluster
            nonempty = [
                (xr, yr)
                for xr, yr in zip(xs_per_roi, ys_per_roi)
                if len(xr) > 0 and len(yr) > 0
            ]
            cx = np.array([np.mean(xr) for xr, _ in nonempty], dtype=np.float64)
            cy = np.array([np.mean(yr) for _, yr in nonempty], dtype=np.float64)
            if len(cx) >= 2:
                cxm, cym = cx.mean(), cy.mean()
                ssxx = ((cx - cxm) ** 2).sum()
                slope = ((cx - cxm) * (cy - cym)).sum() / ssxx if ssxx > 0 else 0.0
                intercept = cym - slope * cxm
            else:
                # Fallback to ordinary OLS on all points
                xm, ym = x_all.mean(), y_all.mean()
                ssxx = ((x_all - xm) ** 2).sum()
                slope = ((x_all - xm) * (y_all - ym)).sum() / ssxx if ssxx > 0 else 0.0
                intercept = ym - slope * xm
        else:
            xm, ym = x_all.mean(), y_all.mean()
            ssxx = ((x_all - xm) ** 2).sum()
            slope = ((x_all - xm) * (y_all - ym)).sum() / ssxx if ssxx > 0 else 0.0
            intercept = ym - slope * xm

        y_pred = slope * x_all + intercept
        sst = ((y_all - y_all.mean()) ** 2).sum()
        sse = ((y_all - y_pred) ** 2).sum()
        r2 = 1 - sse / sst if sst > 0 else 1.0
        n = len(x_all)

        roi_names = " + ".join(r.label for r in rois)
        if fit_label in self._rows:
            r = self._rows[fit_label]
        else:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self._rows[fit_label] = r

        qc = QColor(color)

        def _item(txt):
            it = QTableWidgetItem(txt)
            it.setForeground(qc)
            return it

        self.table.setItem(r, 0, _item(roi_names))
        self.table.setItem(r, 1, _item(f"{slope:.4f}"))
        self.table.setItem(r, 2, _item(f"{intercept:.1f}"))
        self.table.setItem(r, 3, _item(f"{r2:.4f}"))
        self.table.setItem(r, 4, _item(str(n)))
        btn_x = QPushButton("✕")
        btn_x.setFixedSize(22, 18)
        btn_x.setToolTip(f"Remove fit: {fit_label}")
        btn_x.clicked.connect(lambda _, fl=fit_label: self.fit_removed.emit(fl))
        self.table.setCellWidget(r, 5, btn_x)
        self.fit_computed.emit(
            fit_label, slope, intercept, float(x_all.min()), float(x_all.max()), color
        )

    def remove_fit(self, fit_label: str):
        r = self._rows.pop(fit_label, None)
        if r is None:
            return
        self.table.removeRow(r)
        self._rows = {k: (v - 1 if v > r else v) for k, v in self._rows.items()}

    def _clear_all(self):
        for fl in list(self._rows.keys()):
            self.fit_removed.emit(fl)
        self.table.setRowCount(0)
        self._rows.clear()


# ── ROI widgets ───────────────────────────────────────────────────────────────
RCOL_CHECK, RCOL_COLOR, RCOL_LABEL, RCOL_SOURCE, RCOL_KIND, RCOL_DEL = 0, 1, 2, 3, 4, 5


class ROITable(QWidget):
    color_changed = pyqtSignal(object, str)
    label_changed = pyqtSignal(object, str)
    delete_clicked = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rois = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["✓", "", "Label", "Src", "Kind", ""])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(RCOL_CHECK, QHeaderView.Fixed)
        self.table.setColumnWidth(RCOL_CHECK, 24)
        hh.setSectionResizeMode(RCOL_COLOR, QHeaderView.Fixed)
        self.table.setColumnWidth(RCOL_COLOR, 30)
        hh.setSectionResizeMode(RCOL_LABEL, QHeaderView.Stretch)
        hh.setSectionResizeMode(RCOL_SOURCE, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(RCOL_KIND, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(RCOL_DEL, QHeaderView.Fixed)
        self.table.setColumnWidth(RCOL_DEL, 30)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        lay.addWidget(self.table)
        self.table.itemChanged.connect(self._on_item_changed)

    def add_roi(self, roi):
        self._rois.append(roi)
        r = self.table.rowCount()
        self.table.insertRow(r)

        chk = QTableWidgetItem()
        chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
        chk.setCheckState(Qt.Unchecked)
        self.table.setItem(r, RCOL_CHECK, chk)

        btn_c = QPushButton()
        btn_c.setFixedSize(22, 18)
        btn_c.setStyleSheet(f"background:{roi.color};border:1px solid #666;")
        btn_c.clicked.connect(lambda _, ro=roi: self._pick(ro))
        self.table.setCellWidget(r, RCOL_COLOR, btn_c)

        self.table.setItem(r, RCOL_LABEL, QTableWidgetItem(roi.label))
        self.table.setItem(r, RCOL_SOURCE, QTableWidgetItem(roi.source))
        self.table.setItem(r, RCOL_KIND, QTableWidgetItem(roi.kind))

        btn_d = QPushButton("✕")
        btn_d.setFixedSize(22, 18)
        btn_d.clicked.connect(lambda _, ro=roi: self._del(ro))
        self.table.setCellWidget(r, RCOL_DEL, btn_d)

    def get_checked_rois(self):
        """Return list of ROI objects whose checkbox is ticked."""
        out = []
        for r, roi in enumerate(self._rois):
            it = self.table.item(r, RCOL_CHECK)
            if it and it.checkState() == Qt.Checked:
                out.append(roi)
        return out

    def _id_row(self, roi):
        for i, r in enumerate(self._rois):
            if r is roi:
                return i
        return -1

    def _on_item_changed(self, item):
        if item.column() == RCOL_LABEL:
            r = item.row()
            if 0 <= r < len(self._rois):
                roi = self._rois[r]
                roi.label = item.text()
                self.label_changed.emit(roi, item.text())

    def _pick(self, roi):
        col = QColorDialog.getColor(QColor(roi.color), self, "ROI colour")
        if not col.isValid():
            return
        h = col.name()
        roi.color = h
        r = self._id_row(roi)
        if r >= 0:
            w = self.table.cellWidget(r, RCOL_COLOR)
            if w:
                w.setStyleSheet(f"background:{h};border:1px solid #666;")
        self.color_changed.emit(roi, h)

    def _del(self, roi):
        r = self._id_row(roi)
        if r < 0:
            return
        self.table.removeRow(r)
        self._rois.pop(r)
        self.delete_clicked.emit(roi)

    def clear(self):
        self.table.setRowCount(0)
        self._rois.clear()


class ROIPanel(QWidget):
    color_changed = pyqtSignal(object, str)
    label_changed = pyqtSignal(object, str)
    delete_clicked = pyqtSignal(object)
    # FIX #4: multi-ROI fit signal
    fit_requested = pyqtSignal(list)  # list of ROI objects

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("ROIs"))
        hdr.addStretch()
        self.btn_fit = QPushButton("Fit Checked ROIs")
        self.btn_fit.setToolTip(
            "Tick two or more ROIs with the ✓ checkbox, then click here\n"
            "to fit a line through the selected ROI data."
        )
        self.btn_fit.clicked.connect(self._on_fit_clicked)
        hdr.addWidget(self.btn_fit)
        lay.addLayout(hdr)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self._tables: dict[str, ROITable] = {}
        for v in ALL_VIEWS:
            tbl = ROITable()
            tbl.color_changed.connect(self.color_changed)
            tbl.label_changed.connect(self.label_changed)
            tbl.delete_clicked.connect(self.delete_clicked)
            self._tables[v] = tbl
            self.tabs.addTab(tbl, v)
        lay.addWidget(self.tabs, stretch=1)

    def set_active_view(self, view):
        idx = {v: i for i, v in enumerate(ALL_VIEWS)}.get(view, 0)
        self.tabs.setCurrentIndex(idx)

    def add_roi(self, roi):
        self._tables[roi.view].add_roi(roi)

    def get_checked_rois(self):
        """Return checked ROIs from the currently visible tab."""
        current_view = ALL_VIEWS[self.tabs.currentIndex()]
        return self._tables[current_view].get_checked_rois()

    def _on_fit_clicked(self):
        rois = self.get_checked_rois()
        if len(rois) < 1:
            QMessageBox.information(
                self,
                "ROI fit",
                "Check at least two ROIs using the ✓ column, then click Fit.",
            )
            return
        self.fit_requested.emit(rois)

    def clear(self):
        for tbl in self._tables.values():
            tbl.clear()


class MaterialsTab(QWidget):
    show_material = pyqtSignal(object)
    hide_material = pyqtSignal(str)
    materials_changed = pyqtSignal(dict)

    # ── Category map: maps each TSV stem → category name ─────────────────────
    # Materials not listed here fall into "Other"
    _CATEGORIES = {
        # Metals
        "Stainless_Steel_(316L)":      "Metals",
        "Titanium":                    "Metals",
        "Gadolinium":                  "Metals",
        "Calcium":                     "Metals",
        "Iodine":                      "Contrast Agents",
        "Iodine_solution_(5_mg-mL)":   "Contrast Agents",
        "Barium_Sulfate":              "Contrast Agents",
        # Biological — ICRU-44 tissues
        "Adipose_Tissue_(ICRU-44)":    "Tissues (ICRU-44)",
        "Blood_(ICRU-44)":             "Tissues (ICRU-44)",
        "Brain_(ICRU-44)":             "Tissues (ICRU-44)",
        "Breast_Tissue_(ICRU-44)":     "Tissues (ICRU-44)",
        "Cartilage_(ICRU-44)":         "Tissues (ICRU-44)",
        "Connective_Tissue_(ICRU-44)": "Tissues (ICRU-44)",
        "Cortical_Bone_(ICRU-44)":     "Tissues (ICRU-44)",
        "Eye_Lens_(ICRU-44)":          "Tissues (ICRU-44)",
        "Gall_Bladder_Bile_(ICRU-44)": "Tissues (ICRU-44)",
        "GI_Tract_(ICRU-44)":          "Tissues (ICRU-44)",
        "Heart_(ICRU-44)":             "Tissues (ICRU-44)",
        "Kidney_(ICRU-44)":            "Tissues (ICRU-44)",
        "Liver_(ICRU-44)":             "Tissues (ICRU-44)",
        "Lung_(Deflated,_ICRU-44)":    "Tissues (ICRU-44)",
        "Lung_(Inflated,_ICRU-44)":    "Tissues (ICRU-44)",
        "Muscle_Cardiac_(ICRU-44)":    "Tissues (ICRU-44)",
        "Muscle_Skeletal_(ICRU-44)":   "Tissues (ICRU-44)",
        "Ovary_(ICRU-44)":             "Tissues (ICRU-44)",
        "Pancreas_(ICRU-44)":          "Tissues (ICRU-44)",
        "Prostate_(ICRU-44)":          "Tissues (ICRU-44)",
        "Red_Marrow_(ICRU-44)":        "Tissues (ICRU-44)",
        "Skin_(ICRU-44)":              "Tissues (ICRU-44)",
        "Soft_Tissue_(ICRU-44)":       "Tissues (ICRU-44)",
        "Spleen_(ICRU-44)":            "Tissues (ICRU-44)",
        "Spongiosa_(ICRU-44)":         "Tissues (ICRU-44)",
        "Testis_(ICRU-44)":            "Tissues (ICRU-44)",
        "Thyroid_(ICRU-44)":           "Tissues (ICRU-44)",
        "Trabecular_Bone_(ICRU-44)":   "Tissues (ICRU-44)",
        "Yellow_Marrow_(ICRU-44)":     "Tissues (ICRU-44)",
        # Generic / reference tissues
        "Soft Tissue":                 "Tissues (Generic)",
        "Soft_Tissue":                 "Tissues (Generic)",
        "Water":                       "Tissues (Generic)",
        "Blood":                       "Tissues (Generic)",
        # Fluids & solutions
        "Saline_(0.9%)":               "Fluids & Solutions",
        "Glycerol":                    "Fluids & Solutions",
        "Ethanol":                     "Fluids & Solutions",
        "Acetic_Acid":                 "Fluids & Solutions",
        "Oleic_Acid":                  "Fluids & Solutions",
        "Triglyceride_(average)":      "Fluids & Solutions",
        "Urine_(ICRU-44)":             "Fluids & Solutions",
        # Minerals & Salts / Kidney stones
        "Hydroxyapatite":              "Minerals & Salts",
        "Calcium_Carbonate":           "Minerals & Salts",
        "Calcium_Chloride":            "Minerals & Salts",
        "Calcium_Oxalate":             "Kidney Stones",
        "Calcium_Phosphate":           "Kidney Stones",
        "Cystine":                     "Kidney Stones",
        "Uric_Acid":                   "Kidney Stones",
        "Struvite":                    "Kidney Stones",
        # Phantoms & Plastics
        "PMMA":                        "Phantoms & Plastics",
        "PMMA_(Acrylic)":              "Phantoms & Plastics",
        "Polyethylene":                "Phantoms & Plastics",
        "Polystyrene":                 "Phantoms & Plastics",
        "Nylon_(type_6-6)":            "Phantoms & Plastics",
        "Lexan_Polycarbonate":         "Phantoms & Plastics",
        "PTFE_(Teflon)":               "Phantoms & Plastics",
        "Teflon":                      "Phantoms & Plastics",
        "Silicone_rubber":             "Phantoms & Plastics",
        # Gases / cryogenic
        "Air_(dry)":                   "Gases",
        "Ice":                         "Gases",
    }

    # ── preferred display order for category headers ──────────────────────────
    _CATEGORY_ORDER = [
        "Tissues (ICRU-44)",
        "Tissues (Generic)",
        "Fluids & Solutions",
        "Contrast Agents",
        "Minerals & Salts",
        "Kidney Stones",
        "Metals",
        "Phantoms & Plastics",
        "Gases",
        "Other",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._materials: dict[str, Material] = {}
        self._build_ui()
        self._auto_load_nist()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # Status bar showing where materials were loaded from
        self.lbl_status = QLabel("Loading NIST materials…")
        self.lbl_status.setStyleSheet("color:#888; font-size:11px;")
        lay.addWidget(self.lbl_status)

        # Search box
        search_row = QHBoxLayout()
        search_row.addWidget(QLabel("Search:"))
        self._search = QLineEdit()
        self._search.setPlaceholderText("Filter materials…")
        self._search.textChanged.connect(self._on_search)
        search_row.addWidget(self._search, stretch=1)
        lay.addLayout(search_row)

        # Tree widget
        self._tree = QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._tree.setIndentation(16)
        self._tree.itemChanged.connect(self._on_item_changed)
        self._tree.setStyleSheet(
            "QTreeWidget { background:#2d2d2d; border:1px solid #444; }"
            "QTreeWidget::item { padding:2px 4px; color:#ddd; }"
            "QTreeWidget::item:selected { background:#2a82da; }"
            "QTreeWidget::item:hover { background:#3a3a3a; }"
            "QTreeWidget::branch { background:#2d2d2d; }"
        )
        lay.addWidget(self._tree, stretch=1)

        note = QLabel(
            "Materials are loaded automatically from the NIST subfolder.\n"
            "Check a material to display its theoretical point on the scatter plot."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#666; font-size:11px;")
        lay.addWidget(note)

    def _auto_load_nist(self):
        """Load all .tsv files from the NIST/ folder next to this script."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        nist_folder = os.path.join(script_dir, "NIST")
        if not os.path.isdir(nist_folder):
            self.lbl_status.setText(f"NIST folder not found: {nist_folder}")
            return
        self._load_folder(nist_folder)

    def _load_folder(self, folder):
        """Load all .tsv files from *folder* and populate the tree."""
        self._materials.clear()
        for m in load_materials_from_folder(folder):
            self._materials[m.name] = m
        n = len(self._materials)
        self.lbl_status.setText(
            f"Loaded {n} material{'s' if n != 1 else ''} from …/{os.path.basename(folder)}/"
        )
        self._rebuild_tree()
        self.materials_changed.emit(self._materials)

    def _category_for(self, mat_name: str) -> str:
        """Return the category string for a given material name."""
        # Try exact match first (the name as stored in the Material object)
        cat = self._CATEGORIES.get(mat_name)
        if cat:
            return cat
        # Try matching by replacing spaces with underscores and vice-versa
        alt = mat_name.replace(" ", "_")
        cat = self._CATEGORIES.get(alt)
        if cat:
            return cat
        alt2 = mat_name.replace("_", " ")
        cat = self._CATEGORIES.get(alt2)
        if cat:
            return cat
        return "Other"

    def _rebuild_tree(self, filter_text=""):
        self._tree.blockSignals(True)
        self._tree.clear()

        # Group materials by category
        buckets: dict[str, list[Material]] = {}
        for m in self._materials.values():
            cat = self._category_for(m.name)
            buckets.setdefault(cat, [])
            buckets[cat].append(m)

        ft = filter_text.lower().strip()

        for cat in self._CATEGORY_ORDER + sorted(
            k for k in buckets if k not in self._CATEGORY_ORDER
        ):
            mats = buckets.get(cat)
            if not mats:
                continue
            # Filter
            if ft:
                mats = [m for m in mats if ft in m.name.lower()]
            if not mats:
                continue
            mats = sorted(mats, key=lambda m: m.name.lower())

            parent = QTreeWidgetItem(self._tree, [cat])
            parent.setFlags(parent.flags() & ~Qt.ItemIsUserCheckable)
            font = parent.font(0)
            font.setBold(True)
            parent.setFont(0, font)
            parent.setForeground(0, QColor("#aaaaaa"))
            parent.setExpanded(True)

            for m in mats:
                child = QTreeWidgetItem(parent, [m.name])
                child.setFlags(child.flags() | Qt.ItemIsUserCheckable)
                child.setCheckState(0, Qt.Unchecked)
                child.setData(0, Qt.UserRole, m.name)

        self._tree.blockSignals(False)

    def _on_search(self, text):
        self._rebuild_tree(filter_text=text)

    @property
    def materials(self):
        return self._materials

    def _on_item_changed(self, item, _col=0):
        name = item.data(0, Qt.UserRole)
        if name is None:
            return
        if item.checkState(0) == Qt.Checked:
            mat = self._materials.get(name)
            if mat:
                self.show_material.emit(mat)
        else:
            self.hide_material.emit(name)

    def recheck_all_visible(self):
        it = QTreeWidgetItemIterator(self._tree)
        while it.value():
            item = it.value()
            name = item.data(0, Qt.UserRole)
            if name and item.checkState(0) == Qt.Checked:
                mat = self._materials.get(name)
                if mat:
                    self.show_material.emit(mat)
            it += 1

    def checked_materials(self):
        names = []
        it = QTreeWidgetItemIterator(self._tree)
        while it.value():
            item = it.value()
            name = item.data(0, Qt.UserRole)
            if name and item.checkState(0) == Qt.Checked:
                names.append(name)
            it += 1
        return names

    def set_checked_materials(self, names):
        self._tree.blockSignals(True)
        it = QTreeWidgetItemIterator(self._tree)
        while it.value():
            item = it.value()
            name = item.data(0, Qt.UserRole)
            if name:
                item.setCheckState(0, Qt.Checked if name in names else Qt.Unchecked)
            it += 1
        self._tree.blockSignals(False)

    def uncheck(self, name):
        it = QTreeWidgetItemIterator(self._tree)
        while it.value():
            item = it.value()
            if item.data(0, Qt.UserRole) == name:
                self._tree.blockSignals(True)
                item.setCheckState(0, Qt.Unchecked)
                self._tree.blockSignals(False)
                return
            it += 1


class MixturesTab(QWidget):
    show_mixture = pyqtSignal(str, str, str)
    hide_mixture = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._materials = {}
        self._default_pairs = [
            ("Soft Tissue — Iodine", "Soft Tissue", "Iodine"),
            ("Water — Iodine", "Water", "Iodine"),
        ]
        self._pairs = []
        self._auto_check_pair = None
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        add_row = QHBoxLayout()
        self._ed_name = QLineEdit()
        self._ed_name.setPlaceholderText("Line name")
        self._cbo_m1 = QComboBox()
        self._cbo_m1.setMinimumWidth(80)
        self._cbo_m1.setEditable(True)
        self._cbo_m1.setInsertPolicy(QComboBox.NoInsert)
        self._cbo_m2 = QComboBox()
        self._cbo_m2.setMinimumWidth(80)
        self._cbo_m2.setEditable(True)
        self._cbo_m2.setInsertPolicy(QComboBox.NoInsert)
        btn_add = QPushButton("Add")
        btn_add.setFixedWidth(44)
        btn_add.clicked.connect(self._on_add_pair)
        add_row.addWidget(QLabel("Name:"))
        add_row.addWidget(self._ed_name, stretch=1)
        add_row.addWidget(QLabel("M1:"))
        add_row.addWidget(self._cbo_m1)
        add_row.addWidget(QLabel("M2:"))
        add_row.addWidget(self._cbo_m2)
        add_row.addWidget(btn_add)
        lay.addLayout(add_row)
        self._list = QListWidget()
        self._list.itemChanged.connect(self._on_item_changed)
        lay.addWidget(self._list, stretch=1)
        self._rebuild()

    def set_materials(self, materials_dict):
        self._materials = dict(materials_dict)
        names = sorted(self._materials.keys())
        for cbo in (self._cbo_m1, self._cbo_m2):
            cur = cbo.currentText()
            cbo.blockSignals(True)
            cbo.clear()
            cbo.addItems(names)
            idx = cbo.findText(cur)
            cbo.setCurrentIndex(idx if idx >= 0 else 0)
            cbo.blockSignals(False)
        self._rebuild()

    def _resolve_material_name(self, text):
        text = text.strip()
        if text in self._materials:
            return text
        folded = text.lower().replace(" ", "_")
        for name in self._materials:
            n_folded = name.lower().replace(" ", "_")
            if name.lower() == text.lower() or n_folded == folded:
                return name
        return text

    def _on_add_pair(self):
        name = self._ed_name.text().strip()
        m1 = self._resolve_material_name(self._cbo_m1.currentText())
        m2 = self._resolve_material_name(self._cbo_m2.currentText())
        if not name or not m1 or not m2 or m1 == m2:
            return
        if any(n == name for n, _, _ in self._pairs):
            return
        self._pairs.append((name, m1, m2))
        self._auto_check_pair = name
        self._ed_name.clear()
        self._rebuild()

    def _rebuild(self):
        checked = {}
        for i in range(self._list.count()):
            it = self._list.item(i)
            data = it.data(Qt.UserRole)
            checked[data[0] if data else it.text()] = it.checkState() == Qt.Checked
        self._list.blockSignals(True)
        self._list.clear()
        for disp_name, m1, m2 in self._default_pairs + self._pairs:
            available = m1 in self._materials and m2 in self._materials
            label = disp_name if available else f"{disp_name}  ⚠ load {m1} + {m2}"
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            should_check = checked.get(disp_name, False) or disp_name == self._auto_check_pair
            item.setCheckState(Qt.Checked if should_check else Qt.Unchecked)
            item.setData(Qt.UserRole, (disp_name, m1, m2))
            if not available:
                item.setForeground(QColor("#666666"))
            self._list.addItem(item)
        self._list.blockSignals(False)
        if self._auto_check_pair is not None:
            name = self._auto_check_pair
            self._auto_check_pair = None
            for i in range(self._list.count()):
                item = self._list.item(i)
                canonical_name, m1, m2 = item.data(Qt.UserRole)
                if canonical_name == name and item.checkState() == Qt.Checked:
                    if m1 in self._materials and m2 in self._materials:
                        self.show_mixture.emit(canonical_name, m1, m2)
                    break

    def _on_item_changed(self, item):
        if not (item.flags() & Qt.ItemIsUserCheckable):
            return
        data = item.data(Qt.UserRole)
        if data is None:
            return
        canonical_name, m1, m2 = data
        if m1 not in self._materials or m2 not in self._materials:
            return
        if item.checkState() == Qt.Checked:
            self.show_mixture.emit(canonical_name, m1, m2)
        else:
            self.hide_mixture.emit(canonical_name)

    def recheck_all_visible(self):
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.Checked:
                data = item.data(Qt.UserRole)
                if data is None:
                    continue
                canonical_name, m1, m2 = data
                if m1 in self._materials and m2 in self._materials:
                    self.show_mixture.emit(canonical_name, m1, m2)

    def checked_pairs(self):
        out = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.Checked:
                data = item.data(Qt.UserRole)
                if data is not None:
                    out.append(data)
        return out

    def set_checked_pairs(self, pairs):
        normalized = {tuple(pair) for pair in pairs}
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            item = self._list.item(i)
            data = item.data(Qt.UserRole)
            if data is None:
                continue
            item.setCheckState(Qt.Checked if tuple(data) in normalized else Qt.Unchecked)
        self._list.blockSignals(False)


# ── FIX #2: Metadata tab — robust DICOM tag parsing ──────────────────────────
class MetadataTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_entry = None
        self._metadata_dict = {}
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Dataset:"))
        self.cbo_dataset = QComboBox()
        self.cbo_dataset.currentIndexChanged.connect(self._on_dataset_changed)
        ctrl_row.addWidget(self.cbo_dataset, stretch=1)
        ctrl_row.addWidget(_vline())
        ctrl_row.addWidget(QLabel("Search:"))
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Filter by tag name or code…")
        self.ed_search.textChanged.connect(self._on_search_changed)
        ctrl_row.addWidget(self.ed_search, stretch=1)
        lay.addLayout(ctrl_row)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Tag", "Name", "Value", "VR"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        lay.addWidget(self.table, stretch=1)
        btn_row = QHBoxLayout()
        self.lbl_status = QLabel("No dataset selected.")
        self.lbl_status.setStyleSheet("color:#888;")
        btn_row.addWidget(self.lbl_status, stretch=1)
        self.btn_export = QPushButton("Export to .txt")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)
        btn_row.addWidget(self.btn_export)
        lay.addLayout(btn_row)

    def set_entries(self, entries):
        self.cbo_dataset.blockSignals(True)
        self.cbo_dataset.clear()
        for entry in entries:
            self.cbo_dataset.addItem(entry.name, userData=entry)
        self.cbo_dataset.blockSignals(False)
        self._current_entry = None
        self._metadata_dict = {}
        self._update_table([])
        self.lbl_status.setText("No dataset selected.")
        self.btn_export.setEnabled(False)
        # Auto-select first entry if available
        if entries:
            self.cbo_dataset.setCurrentIndex(0)
            self._on_dataset_changed()

    def _on_dataset_changed(self, _idx=None):
        idx = self.cbo_dataset.currentIndex()
        if idx < 0:
            self._current_entry = None
            self._metadata_dict = {}
            self._update_table([])
            self.lbl_status.setText("No dataset selected.")
            self.btn_export.setEnabled(False)
            return
        entry = self.cbo_dataset.itemData(idx)
        self._current_entry = entry
        if _is_nifti(entry.folder):
            self._metadata_dict = {}
            self._update_table([])
            self.lbl_status.setText("NIfTI files do not contain DICOM metadata.")
            self.btn_export.setEnabled(False)
            return
        try:
            self._load_metadata(entry)
            self.lbl_status.setText(f"Loaded metadata from {entry.name}")
            self.btn_export.setEnabled(True)
            self._on_search_changed()
        except Exception as e:
            self._metadata_dict = {}
            self._update_table([])
            self.lbl_status.setText(f"Error loading metadata: {str(e)}")
            self.btn_export.setEnabled(False)

    def _load_metadata(self, entry):
        dcm_files = read_dicom_path(entry.folder)
        if not dcm_files:
            raise ValueError("No DICOM files found.")
        # FIX #2: use force=True + specific_tags=None to tolerate malformed tags,
        # then iterate with try/except per element to skip broken ones.
        # pydicom 3.x: demote tag-parsing errors to warnings for the duration of this read
        try:
            from pydicom.config import settings as _dcm_settings
            from pydicom.validation import DicomValidationMode as _DVM

            _prev_mode = _dcm_settings.reading_validation_mode
            _dcm_settings.reading_validation_mode = _DVM.WARN
        except Exception:
            _prev_mode = None
            _dcm_settings = None
            import pydicom

            _prev_wrong = pydicom.config.convert_wrong_values_to_UN
            pydicom.config.convert_wrong_values_to_UN = True

        try:
            ds = dcm.dcmread(dcm_files[0], stop_before_pixels=True, force=True)
        finally:
            pydicom.config.convert_wrong_values_to_UN = _prev_wrong  # restore
            if _dcm_settings is not None and _prev_mode is not None:
                _dcm_settings.reading_validation_mode = _prev_mode
        self._metadata_dict = {}
        for elem in ds:
            try:
                tag = elem.tag
                tag_str = f"{tag.group:04X},{tag.elem:04X}"
                name = (
                    elem.keyword
                    if hasattr(elem, "keyword") and elem.keyword
                    else str(elem.tag)
                )
                vr = elem.VR if hasattr(elem, "VR") else "—"
                # Safely convert value to string — catches struct.unpack errors
                try:
                    val = elem.value
                    if isinstance(val, bytes):
                        val_str = val.decode("latin-1", errors="replace")
                    else:
                        val_str = str(val)
                except Exception:
                    val_str = "<unreadable>"
                val_str = val_str[:300] if len(val_str) > 300 else val_str
                self._metadata_dict[tag_str] = {
                    "tag": tag_str,
                    "name": name,
                    "value": val_str,
                    "vr": vr,
                }
            except Exception:
                # Skip any element that cannot be parsed at all
                continue

    def _on_search_changed(self):
        query = self.ed_search.text().lower().strip()
        if not self._metadata_dict:
            self._update_table([])
            return
        filtered = [
            d
            for ts, d in self._metadata_dict.items()
            if not query
            or query in ts.lower()
            or query in d["name"].lower()
            or query in d["value"].lower()
        ]
        self._update_table(filtered)

    def _update_table(self, filtered_data):
        self.table.setRowCount(0)
        for data in filtered_data:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(data["tag"]))
            self.table.setItem(r, 1, QTableWidgetItem(data["name"]))
            vi = QTableWidgetItem(data["value"])
            vi.setToolTip(data["value"])
            self.table.setItem(r, 2, vi)
            self.table.setItem(r, 3, QTableWidgetItem(data["vr"]))

    def _on_export(self):
        if not self._metadata_dict or not self._current_entry:
            QMessageBox.warning(self, "Export", "No metadata to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Metadata",
            f"{self._current_entry.name}_metadata.txt",
            "Text files (*.txt)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"DICOM Metadata Export\nSource: {self._current_entry.name}\n")
                f.write(f"File: {self._current_entry.folder}\n{'=' * 80}\n\n")
                for tag_str in sorted(self._metadata_dict.keys()):
                    d = self._metadata_dict[tag_str]
                    f.write(
                        f"({d['tag']}) {d['name']}\n  VR: {d['vr']}\n  Value: {d['value']}\n\n"
                    )
            QMessageBox.information(self, "Export", f"Metadata exported to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export: {e}")


# ── FIX #3: FolderEntry with editable name ───────────────────────────────────
class FolderEntry:
    def __init__(self, name, folder):
        self.name = name
        self.folder = folder
        self.role = "—"
        self._dv = None
        self.slice_range = None  # None = all slices; (start, end) inclusive indices

    def load(self):
        if self._dv is None:
            self._dv = read_volume(self.folder)
        return self._dv

    @property
    def n_slices(self):
        return self._dv.shape_hwn[2] if self._dv else "?"


COL_NAME, COL_FOLDER, COL_ROLE, COL_SLICES, COL_RANGE = 0, 1, 2, 3, 4
_DICOM_FILTER = "DICOM (*.dcm)"
_NIFTI_FILTER = "NIfTI (*.nii *.nii.gz)"
_ALL_FILTER = "All supported (*.dcm *.nii *.nii.gz)"






class SliceRangeDialog(QDialog):
    """Small dialog for picking a contiguous slice range to use for XAD computation."""

    def __init__(self, n_slices, start, end, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Slice Range")
        self.setModal(True)
        self.setMinimumWidth(340)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        info = QLabel(
            f"Volume has <b>{n_slices}</b> slices (indices 0 – {n_slices - 1}).<br>"
            "Only slices in this range will be used for XAD computation.<br>"
            "<span style='color:#888;'>Tip: exclude slices with strong artefacts "
            "(e.g. near the scan edges or implants).</span>"
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        grid = QHBoxLayout()
        grid.addWidget(QLabel("From slice:"))
        self.spin_start = QSpinBox()
        self.spin_start.setRange(0, n_slices - 1)
        self.spin_start.setValue(start)
        grid.addWidget(self.spin_start)
        grid.addSpacing(12)
        grid.addWidget(QLabel("To slice:"))
        self.spin_end = QSpinBox()
        self.spin_end.setRange(0, n_slices - 1)
        self.spin_end.setValue(end)
        grid.addWidget(self.spin_end)
        grid.addStretch()
        lay.addLayout(grid)

        # Keep start <= end automatically
        self.spin_start.valueChanged.connect(
            lambda v: self.spin_end.setValue(max(self.spin_end.value(), v))
        )
        self.spin_end.valueChanged.connect(
            lambda v: self.spin_start.setValue(min(self.spin_start.value(), v))
        )

        btn_row = QHBoxLayout()
        btn_all = QPushButton("Use All")
        btn_all.setToolTip("Reset to the full slice range")
        btn_all.clicked.connect(
            lambda: (
                self.spin_start.setValue(0),
                self.spin_end.setValue(n_slices - 1),
            )
        )
        btn_ok = QPushButton("OK")
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self.accept)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_all)
        btn_row.addStretch()
        btn_row.addWidget(btn_ok)
        btn_row.addWidget(btn_cancel)
        lay.addLayout(btn_row)

    def get_range(self):
        return self.spin_start.value(), self.spin_end.value()


class DataTab(QWidget):
    roles_changed = pyqtSignal()
    ct_loaded = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries = []
        self._dv_ct = None
        self.ct_path = None
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        row = QHBoxLayout()
        b1 = QPushButton("Add Folder…")
        b1.clicked.connect(self._on_add)
        row.addWidget(b1)
        b1f = QPushButton("Add File…")
        b1f.clicked.connect(self._on_add_file)
        row.addWidget(b1f)
        b2 = QPushButton("Remove Selected")
        b2.clicked.connect(self._on_remove)
        row.addWidget(b2)
        row.addStretch()
        b3 = QPushButton("Load Conv. CT…")
        b3.clicked.connect(self._on_load_ct)
        row.addWidget(b3)
        self.lbl_ct = QLabel("Conv. CT: —")
        self.lbl_ct.setStyleSheet("color:#888;")
        row.addWidget(self.lbl_ct)
        lay.addLayout(row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Folder / File", "Role", "Slices", "Slice Range"]
        )
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(COL_NAME, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_FOLDER, QHeaderView.Stretch)
        hh.setSectionResizeMode(COL_ROLE, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_SLICES, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_RANGE, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        # FIX #3: allow double-click editing of the Name column
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._on_name_changed)
        lay.addWidget(self.table)

        kev_row = QHBoxLayout()
        kev_row.addWidget(QLabel("High keV:"))
        self.spin_kh = QSpinBox()
        self.spin_kh.setRange(10, 500)
        self.spin_kh.setValue(200)
        kev_row.addWidget(self.spin_kh)
        kev_row.addWidget(QLabel("Low keV:"))
        self.spin_kl = QSpinBox()
        self.spin_kl.setRange(10, 500)
        self.spin_kl.setValue(50)
        kev_row.addWidget(self.spin_kl)
        kev_row.addStretch()
        lay.addLayout(kev_row)
        note = QLabel(
            "Add the two dual-energy sources. Tag one as high kv and one as low keV.\n"
            "Accepted are: DICOM folder, single .dcm file, or nifty (.nii / .nii.gz).\n"
            "Slices are z-matched automatically. Optionally load a conventional image(s).\n"
            "You can rename the images to your liking."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#888;")
        lay.addWidget(note)

    def _on_name_changed(self, item):
        if item.column() != COL_NAME:
            return
        r = item.row()
        if 0 <= r < len(self.entries):
            self.entries[r].name = item.text()
            self.roles_changed.emit()  # propagate to metadata tab etc.

    def _on_add(self):
        folder = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
        if folder:
            self._add_path(folder)

    def _on_add_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select image file",
            "",
            f"{_ALL_FILTER};;{_DICOM_FILTER};;{_NIFTI_FILTER};;All files (*)",
        )
        if path:
            self._add_path(path)

    def _add_path(self, path, role="—", slice_range=None, name=None):
        if not name:
            if os.path.isfile(path):
                name = os.path.basename(os.path.dirname(path))
            else:
                name = os.path.basename(path)
        entry = FolderEntry(name, path)
        entry.role = role
        entry.slice_range = slice_range

        # Show indeterminate progress while loading in background
        prog = QProgressDialog(f"Loading {name}…", None, 0, 0, self)
        prog.setWindowTitle("Loading")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setAutoClose(True)
        prog.setValue(0)

        worker = LoadWorker(path)
        _result = [None]
        _error = [None]

        def _on_done(vol):
            entry._dv = vol
            prog.close()

        def _on_err(msg):
            _error[0] = msg
            prog.close()

        worker.done.connect(_on_done)
        worker.error.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

        # Block until worker finishes (event loop keeps running so UI stays responsive)
        while worker.isRunning():
            QApplication.processEvents()

        if _error[0]:
            QMessageBox.critical(self, "Load error", _error[0])
            return

        self.entries.append(entry)
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.blockSignals(True)
        name_item = QTableWidgetItem(name)
        name_item.setFlags(name_item.flags() | Qt.ItemIsEditable)
        self.table.setItem(r, COL_NAME, name_item)
        folder_item = QTableWidgetItem(path)
        folder_item.setFlags(folder_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, COL_FOLDER, folder_item)
        slices_item = QTableWidgetItem(str(entry.n_slices))
        slices_item.setFlags(slices_item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, COL_SLICES, slices_item)
        self.table.blockSignals(False)
        cb = QComboBox()
        cb.addItems(["—", "High", "Low"])
        cb.currentTextChanged.connect(lambda txt, e=entry: self._on_role(e, txt))
        self.table.setCellWidget(r, COL_ROLE, cb)
        if role in ("High", "Low"):
            cb.setCurrentText(role)
        self._refresh_range_widget(r, entry)

    def _refresh_range_widget(self, row, entry):
        n = entry.n_slices
        if not isinstance(n, int):
            return
        sl_start, sl_end = entry.slice_range if entry.slice_range else (0, n - 1)
        lbl = QLabel(f"{sl_start}–{sl_end}")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color:#aaa; font-size:11px;")
        btn = QPushButton("…")
        btn.setFixedWidth(24)
        btn.setToolTip("Set slice range for XAD computation")

        def _open_picker(checked=False, e=entry, r=row, _lbl=lbl):
            n2 = e.n_slices
            if not isinstance(n2, int):
                return
            cur = e.slice_range if e.slice_range else (0, n2 - 1)
            dlg = SliceRangeDialog(n2, cur[0], cur[1], parent=self)
            if dlg.exec_():
                s, end = dlg.get_range()
                e.slice_range = (s, end) if (s > 0 or end < n2 - 1) else None
                _lbl.setText(f"{s}–{end}")
                _lbl.setStyleSheet(
                    "color:#f0c040; font-size:11px;"
                    if e.slice_range
                    else "color:#aaa; font-size:11px;"
                )

        btn.clicked.connect(_open_picker)
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(2, 0, 2, 0)
        h.setSpacing(2)
        h.addWidget(lbl, stretch=1)
        h.addWidget(btn)
        self.table.setCellWidget(row, COL_RANGE, w)

    def get_slice_range(self):
        """Return (start, end) slice indices from the High entry, or None for all slices."""
        hi, _ = self.get_hi_lo()
        if hi and hi.slice_range:
            return hi.slice_range
        return None

    def _on_load_ct(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select conventional CT file",
            "",
            f"{_ALL_FILTER};;{_DICOM_FILTER};;{_NIFTI_FILTER};;All files (*)",
        )
        if not path:
            path = QFileDialog.getExistingDirectory(self, "Or select a DICOM folder")
        if not path:
            return

        name = os.path.basename(path)
        prog = QProgressDialog(f"Loading Conv. CT: {name}…", None, 0, 0, self)
        prog.setWindowTitle("Loading")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setAutoClose(True)
        prog.setValue(0)

        worker = LoadWorker(path)
        _error = [None]

        def _on_done(vol):
            self._dv_ct = vol
            self.ct_path = path
            self.lbl_ct.setText(f"Conv. CT: {name}")
            self.ct_loaded.emit(vol)
            prog.close()

        def _on_err(msg):
            _error[0] = msg
            prog.close()

        worker.done.connect(_on_done)
        worker.error.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

        while worker.isRunning():
            QApplication.processEvents()

        if _error[0]:
            QMessageBox.critical(self, "Load error", _error[0])

    def _on_remove(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
            self.entries.pop(r)
        self.roles_changed.emit()

    def _on_role(self, entry, text):
        if text in ("High", "Low"):
            for r, other in enumerate(self.entries):
                if other is not entry and other.role == text:
                    other.role = "—"
                    w = self.table.cellWidget(r, COL_ROLE)
                    if w:
                        w.blockSignals(True)
                        w.setCurrentText("—")
                        w.blockSignals(False)
        entry.role = text
        self.roles_changed.emit()

    def get_hi_lo(self):
        hi = next((e for e in self.entries if e.role == "High"), None)
        lo = next((e for e in self.entries if e.role == "Low"), None)
        return hi, lo

    def clear(self):
        self.table.setRowCount(0)
        self.entries.clear()
        self._dv_ct = None
        self.ct_path = None
        self.lbl_ct.setText("Conv. CT: —")
        self.roles_changed.emit()

    def load_state(self, entries, ct_path=None):
        self.clear()
        for spec in entries:
            self._add_path(
                spec["folder"],
                role=spec.get("role", "—"),
                slice_range=spec.get("slice_range"),
                name=spec.get("name"),
            )
        if ct_path:
            self._load_ct_path(ct_path)

    def _load_ct_path(self, path):
        if not path:
            return
        if not os.path.exists(path):
            QMessageBox.warning(self, "Load state", f"Conventional CT path not found: {path}")
            return
        name = os.path.basename(path)
        prog = QProgressDialog(f"Loading Conv. CT: {name}…", None, 0, 0, self)
        prog.setWindowTitle("Loading")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setAutoClose(True)
        prog.setValue(0)

        worker = LoadWorker(path)
        _error = [None]

        def _on_done(vol):
            self._dv_ct = vol
            self.ct_path = path
            self.lbl_ct.setText(f"Conv. CT: {name}")
            self.ct_loaded.emit(vol)
            prog.close()

        def _on_err(msg):
            _error[0] = msg
            prog.close()

        worker.done.connect(_on_done)
        worker.error.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

        while worker.isRunning():
            QApplication.processEvents()

        if _error[0]:
            QMessageBox.critical(self, "Load error", _error[0])


class StateTab(QWidget):
    save_state = pyqtSignal(str)
    load_state = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        lay.addWidget(QLabel("Save and reopen named application states."))

        form = QHBoxLayout()
        form.addWidget(QLabel("State name:"))
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Enter state name")
        form.addWidget(self.ed_name)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.btn_save = QPushButton("Save State…")
        self.btn_save.clicked.connect(self._on_save)
        self.btn_load = QPushButton("Load State…")
        self.btn_load.clicked.connect(lambda: self.load_state.emit())
        row.addWidget(self.btn_save)
        row.addWidget(self.btn_load)
        lay.addLayout(row)

        self.lbl_status = QLabel("Use Save State to write a JSON .xadstate file.")
        self.lbl_status.setStyleSheet("color:#888;")
        lay.addWidget(self.lbl_status)

    def _on_save(self):
        self.save_state.emit(self.ed_name.text().strip())

    def set_status(self, text):
        self.lbl_status.setText(text)


# ── dark palette ──────────────────────────────────────────────────────────────
def _make_dark_palette():
    pal = QPalette()
    dark = QColor(45, 45, 45)
    darker = QColor(30, 30, 30)
    darkest = QColor(18, 18, 18)
    mid = QColor(60, 60, 60)
    light = QColor(80, 80, 80)
    bright = QColor(200, 200, 200)
    text = QColor(220, 220, 220)
    accent = QColor(42, 130, 218)
    acc_txt = QColor(255, 255, 255)
    roles = [
        (QPalette.Window, dark),
        (QPalette.WindowText, text),
        (QPalette.Base, darker),
        (QPalette.AlternateBase, darkest),
        (QPalette.ToolTipBase, dark),
        (QPalette.ToolTipText, text),
        (QPalette.Text, text),
        (QPalette.Button, mid),
        (QPalette.ButtonText, text),
        (QPalette.BrightText, bright),
        (QPalette.Link, accent),
        (QPalette.Highlight, accent),
        (QPalette.HighlightedText, acc_txt),
        (QPalette.Light, light),
        (QPalette.Midlight, mid),
        (QPalette.Dark, darkest),
        (QPalette.Mid, mid),
        (QPalette.Shadow, darkest),
    ]
    for role, color in roles:
        pal.setColor(QPalette.Active, role, color)
        pal.setColor(QPalette.Inactive, role, color)
    for role, color in roles:
        pal.setColor(
            QPalette.Disabled,
            role,
            QColor(
                max(color.red() - 40, 0),
                max(color.green() - 40, 0),
                max(color.blue() - 40, 0),
            ),
        )
    return pal


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("XAD van Cas")
        self._worker = None
        self._prev_tool = ROI_POLYGON
        self._fit_counter = 0  # incremented per multi-ROI fit
        self._active_fits: dict = {}  # fit_label -> (rois, color)
        self._build_ui()
        self._build_menu()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.showMaximized()

    def changeEvent(self, ev):
        """Prevent the window from leaving maximized state."""
        super().changeEvent(ev)
        from PyQt5.QtCore import QEvent
        if ev.type() == QEvent.WindowStateChange:
            if not (self.windowState() & Qt.WindowMaximized):
                # Re-maximize on next event loop tick to avoid recursion
                QTimer.singleShot(0, self.showMaximized)

    def _build_menu(self):
        from PyQt5.QtWidgets import QWidgetAction
        mb = self.menuBar()
        fm = mb.addMenu("File")
        a1 = QAction("Save Figure…", self, shortcut="Ctrl+S")
        a1.triggered.connect(self._save)
        fm.addAction(a1)
        a2 = QAction("Save State…", self, shortcut="Ctrl+Shift+S")
        a2.triggered.connect(self._on_save_state_action)
        fm.addAction(a2)
        a3 = QAction("Open State…", self)
        a3.triggered.connect(self._on_load_state)
        fm.addAction(a3)
        fm.addSeparator()

        # ── View menu: Space / WL / WW / Preset as inline widget actions ────
        vm = mb.addMenu("View")

        def _wa(widget):
            wa = QWidgetAction(vm)
            wa.setDefaultWidget(widget)
            return wa

        space_w = QWidget()
        space_lay = QHBoxLayout(space_w)
        space_lay.setContentsMargins(6, 2, 6, 2)
        space_lay.setSpacing(4)
        space_lay.addWidget(QLabel("Space:"))
        space_lay.addWidget(self.btn_space_xad)
        space_lay.addWidget(self.btn_space_raw)
        vm.addAction(_wa(space_w))
        vm.addSeparator()

        wnd_w = QWidget()
        wnd_lay = QHBoxLayout(wnd_w)
        wnd_lay.setContentsMargins(6, 2, 6, 2)
        wnd_lay.setSpacing(4)
        wnd_lay.addWidget(QLabel("WL:"))
        wnd_lay.addWidget(self.spin_wc)
        wnd_lay.addWidget(QLabel("WW:"))
        wnd_lay.addWidget(self.spin_ww)
        wnd_lay.addWidget(self.cbo_preset)
        vm.addAction(_wa(wnd_w))

        mb.setCornerWidget(self._make_dpi_widget(), Qt.TopRightCorner)

    def _make_dpi_widget(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(4, 0, 8, 0)
        lay.setSpacing(4)
        lay.addWidget(QLabel(":"))
        self.spin_dpi_scale = QSpinBox()
        self.spin_dpi_scale.setRange(1, 8)
        self.spin_dpi_scale.setValue(2)
        self.spin_dpi_scale.setSuffix("×  (50 DPI base)")
        self.spin_dpi_scale.setToolTip("1× = 50 DPI,  2× = 100 DPI,  4× = 200 DPI")
        lay.addWidget(self.spin_dpi_scale)
        return w

    def _build_ui(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        root = QHBoxLayout(cw)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs, stretch=1)

        vw = QWidget()
        vl = QVBoxLayout(vw)
        vl.setContentsMargins(4, 4, 4, 4)
        vl.setSpacing(4)
        self.tabs.addTab(vw, "XAD")

        # Space toggle buttons — created early; used in View menu (_build_menu)
        self._space_bg = QButtonGroup(self)
        self._space_bg.setExclusive(True)
        self.btn_space_xad = QPushButton("XAD")
        self.btn_space_xad.setCheckable(True)
        self.btn_space_xad.setChecked(True)
        self.btn_space_xad.setFixedWidth(44)
        self.btn_space_xad.setToolTip("HUpe (y) vs HUcs (x)  — XAD decomposition space")
        self.btn_space_raw = QPushButton("Raw HU")
        self.btn_space_raw.setCheckable(True)
        self.btn_space_raw.setFixedWidth(60)
        self.btn_space_raw.setToolTip("HU_hi (x) vs HU_lo (y)  — raw scanner values")
        self._space_bg.addButton(self.btn_space_xad)
        self._space_bg.addButton(self.btn_space_raw)
        self.btn_space_xad.clicked.connect(lambda: self._on_space(SPACE_XAD))
        self.btn_space_raw.clicked.connect(lambda: self._on_space(SPACE_RAW))

        # WL / WW / Preset — created here, moved to View menu by _build_menu
        self.spin_wc = QDoubleSpinBox()
        self.spin_wc.setRange(-1000, 2000)
        self.spin_wc.setValue(150)
        self.spin_wc.setFixedWidth(70)
        self.spin_ww = QDoubleSpinBox()
        self.spin_ww.setRange(1, 1500)
        self.spin_ww.setValue(600)
        self.spin_ww.setFixedWidth(70)
        self.spin_wc.valueChanged.connect(self._on_wnd)
        self.spin_ww.valueChanged.connect(self._on_wnd)
        self.cbo_preset = QComboBox()
        self.cbo_preset.addItem("Preset…")
        for n in WW_PRESETS:
            self.cbo_preset.addItem(n)
        self.cbo_preset.currentTextChanged.connect(self._on_preset)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.btn_compute = QPushButton("Compute")
        self.btn_compute.clicked.connect(self._on_compute)
        top.addWidget(self.btn_compute)
        top.addWidget(_vline())
        top.addWidget(QLabel("Ref keV:"))
        self.spin_ref = QSpinBox()
        self.spin_ref.setRange(10, 500)
        self.spin_ref.setValue(80)
        top.addWidget(self.spin_ref)
        top.addWidget(_vline())
        top.addWidget(QLabel("View:"))
        self._vbg = QButtonGroup(self)
        self._vbg.setExclusive(True)
        for v in ALL_VIEWS:
            btn = QPushButton(v)
            btn.setCheckable(True)
            btn.setFixedWidth(38)
            if v == VIEW_AX:
                btn.setChecked(True)
            self._vbg.addButton(btn)
            btn.clicked.connect(lambda chk, vv=v: self._on_view(vv))
            top.addWidget(btn)
        top.addWidget(_vline())
        top.addWidget(QLabel("Blur:"))
        self.chk_gauss = QCheckBox("On")
        self.chk_gauss.setChecked(True)
        self.chk_gauss.stateChanged.connect(self._on_gauss)
        top.addWidget(self.chk_gauss)
        top.addWidget(_vline())
        top.addWidget(QLabel("XAD:"))
        self.chk_per_slice = QCheckBox("Per-slice")
        self.chk_per_slice.setChecked(False)
        self.chk_per_slice.stateChanged.connect(self._on_per_slice)
        top.addWidget(self.chk_per_slice)
        top.addWidget(_vline())
        top.addWidget(QLabel("Overlay:"))
        self.slider_opacity = QSlider(Qt.Horizontal)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(100)
        self.slider_opacity.setFixedWidth(90)
        self.lbl_opacity = QLabel("100%")
        self.lbl_opacity.setFixedWidth(36)
        self.slider_opacity.valueChanged.connect(self._on_opacity)
        top.addWidget(self.slider_opacity)
        top.addWidget(self.lbl_opacity)
        top.addWidget(_vline())
        top.addWidget(QLabel("Next colour:"))
        self.btn_nc = QPushButton()
        self.btn_nc.setFixedSize(28, 22)
        self._set_nc_btn(DEFAULT_COLORS[0])
        self.btn_nc.clicked.connect(self._on_pick_nc)
        top.addWidget(self.btn_nc)
        top.addWidget(_vline())
        top.addWidget(QLabel("Colormap:"))
        self.cbo_cmap = QComboBox()
        self.cbo_cmap.addItems(list(COLORMAPS.keys()))
        self.cbo_cmap.setCurrentText("Magma")
        self.cbo_cmap.currentTextChanged.connect(self._on_colormap)
        top.addWidget(self.cbo_cmap)
        top.addStretch()
        self.lbl_status = QLabel("No data.")
        self.lbl_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(self.lbl_status)
        vl.addLayout(top)

        self.viewer = XADViewer()
        self.viewer.roi_added.connect(self._on_roi_added)
        vl.addWidget(self.viewer, stretch=1)

        bot = QHBoxLayout()
        bot.setSpacing(8)
        bot.addWidget(QLabel("Slice:"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.setMinimumWidth(300)
        bot.addWidget(self.slider)
        self.spin_sl = QSpinBox()
        self.spin_sl.setMinimum(0)
        self.spin_sl.setMaximum(0)
        bot.addWidget(self.spin_sl)
        bot.addStretch()
        vl.addLayout(bot)
        self._st = QTimer()
        self._st.setSingleShot(True)
        self._st.setInterval(60)
        self._st.timeout.connect(self._apply_slice)
        self.slider.valueChanged.connect(self._on_slider)
        self.spin_sl.valueChanged.connect(self._on_spin)

        self.state_tab = StateTab()
        self.state_tab.save_state.connect(self._on_save_state)
        self.state_tab.load_state.connect(self._on_load_state)
        self.tabs.addTab(self.state_tab, "State")

        self.data_tab = DataTab()
        self.data_tab.roles_changed.connect(self._on_roles_changed)
        self.data_tab.ct_loaded.connect(lambda dv: None)
        self.tabs.addTab(self.data_tab, "Data")

        self.mat_tab = MaterialsTab()
        self.mat_tab.show_material.connect(self._on_show_mat)
        self.mat_tab.hide_material.connect(self._on_hide_mat)
        self.tabs.addTab(self.mat_tab, "Materials")

        self.mix_tab = MixturesTab()
        self.mat_tab.materials_changed.connect(self.mix_tab.set_materials)
        self.mix_tab.set_materials(self.mat_tab.materials)
        self.mix_tab.show_mixture.connect(self._on_show_mixture)
        self.mix_tab.hide_mixture.connect(self._on_hide_mixture)
        self.tabs.addTab(self.mix_tab, "Lines/Mixtures")

        self.meta_tab = MetadataTab()
        self.tabs.addTab(self.meta_tab, "Metadata")

        # ── right panel ───────────────────────────────────────────────────
        rp = QWidget()
        rp.setFixedWidth(300)
        rl = QVBoxLayout(rp)
        rl.setContentsMargins(4, 4, 4, 4)
        rl.setSpacing(6)

        grp = QGroupBox("Draw tool")
        gl = QHBoxLayout(grp)
        gl.setSpacing(4)
        self._tbg = QButtonGroup(self)
        self._tbg.setExclusive(True)
        for lbl, kind in [
            ("Polygon", ROI_POLYGON),
            ("Ellipse", ROI_ELLIPSE),
            ("Rectangle", ROI_RECTANGLE),
            ("Pixel", ROI_PIXEL),
        ]:
            rb = QRadioButton(lbl)
            if kind == ROI_POLYGON:
                rb.setChecked(True)
            rb.clicked.connect(lambda chk, k=kind: self._on_tool(k))
            self._tbg.addButton(rb)
            gl.addWidget(rb)
        rl.addWidget(grp)

        excl_grp = QGroupBox("Scatter Exclusions")
        excl_lay = QVBoxLayout(excl_grp)
        excl_lay.setSpacing(4)
        self.btn_excl = QPushButton("Draw Exclusion ROI")
        self.btn_excl.setCheckable(True)
        self.btn_excl.setChecked(False)
        self.btn_excl.setToolTip(
            "Draw a polygon on the scatter plot — points inside are excluded from the histogram."
        )
        self.btn_excl.clicked.connect(self._on_excl_mode)
        excl_btn_row = QHBoxLayout()
        self.btn_undo_excl = QPushButton("Undo Last")
        self.btn_undo_excl.clicked.connect(self._on_undo_excl)
        self.btn_clear_excl = QPushButton("Clear All")
        self.btn_clear_excl.clicked.connect(self._on_clear_excl)
        excl_btn_row.addWidget(self.btn_undo_excl)
        excl_btn_row.addWidget(self.btn_clear_excl)
        excl_lay.addWidget(self.btn_excl)
        excl_lay.addLayout(excl_btn_row)
        rl.addWidget(excl_grp)

        self.roi_panel = ROIPanel()
        self.roi_panel.color_changed.connect(
            lambda roi, c: self.viewer.update_roi_color(roi, c)
        )
        self.roi_panel.delete_clicked.connect(self._on_roi_deleted)
        self.roi_panel.fit_requested.connect(self._on_multi_fit_requested)
        self.roi_panel.label_changed.connect(self._on_roi_label_changed)
        rl.addWidget(self.roi_panel, stretch=1)

        self.fit_panel = FitResultsPanel()
        self.fit_panel.fit_computed.connect(self._on_fit_computed)
        self.fit_panel.fit_removed.connect(self._on_fit_removed)
        rl.addWidget(self.fit_panel)

        btn_ca = QPushButton("Delete All")
        btn_ca.clicked.connect(self._on_clear)
        rl.addWidget(btn_ca)
        root.addWidget(rp)

    # ── slots ─────────────────────────────────────────────────────────────
    def _on_space(self, space: str):
        if space != self.viewer._space:
            self.fit_panel._clear_all()
            self._fit_counter = 0
            self._active_fits.clear()
        self.viewer.set_space(space)
        self.mat_tab.recheck_all_visible()
        self.mix_tab.recheck_all_visible()

    def _on_colormap(self, name: str):
        self.viewer.set_colormap(name)

    def _on_tool(self, k):
        self.viewer.set_tool(k)
        self._prev_tool = k

    def _on_excl_mode(self, checked):
        if checked:
            self._prev_tool = self.viewer._tool
            self.viewer.set_tool(ROI_EXCLUDE)
        else:
            self.viewer.set_tool(getattr(self, "_prev_tool", ROI_POLYGON))

    def _on_undo_excl(self):
        self.viewer.undo_exclusion()

    def _on_clear_excl(self):
        self.viewer.clear_exclusions()

    def _on_view(self, v):
        self.viewer.set_view(v)
        self.roi_panel.set_active_view(v)
        n = self.viewer.n_slices()
        for w in (self.slider, self.spin_sl):
            w.blockSignals(True)
            w.setMaximum(max(0, n - 1))
            w.setValue(self.viewer._sl)
            w.blockSignals(False)

    def _on_wnd(self):
        self.viewer.set_window(self.spin_wc.value(), self.spin_ww.value())

    def _on_gauss(self):
        self.viewer.toggle_gauss(self.chk_gauss.isChecked())

    def _on_per_slice(self):
        self.viewer.set_per_slice(self.chk_per_slice.isChecked())

    def _on_opacity(self, val):
        self.lbl_opacity.setText(f"{val}%")
        self.viewer.set_overlay_opacity(val / 100.0)

    def _on_preset(self, text):
        if text not in WW_PRESETS:
            return
        wc, ww = WW_PRESETS[text]
        for w, v in ((self.spin_wc, wc), (self.spin_ww, ww)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.viewer.set_window(wc, ww)
        self.cbo_preset.blockSignals(True)
        self.cbo_preset.setCurrentIndex(0)
        self.cbo_preset.blockSignals(False)

    def _on_pick_nc(self):
        col = QColorDialog.getColor(
            QColor(self.viewer._next_color), self, "Next ROI colour"
        )
        if not col.isValid():
            return
        h = col.name()
        self.viewer.set_next_color(h)
        self._set_nc_btn(h)

    def _set_nc_btn(self, h):
        self.btn_nc.setStyleSheet(f"background:{h};border:1px solid #666;")

    def _on_roi_added(self, roi):
        self.roi_panel.add_roi(roi)
        self._set_nc_btn(self.viewer._next_color)

    def _on_roi_deleted(self, roi):
        self.viewer.remove_roi(roi)
        # Remove any fits that involve this roi
        # (fits are keyed by label string; we just leave existing ones — they'll still display)

    def _on_roi_label_changed(self, roi, label):
        pass  # fit labels are independent strings now

    # FIX #4: multi-ROI fit
    def _on_multi_fit_requested(self, rois: list):
        xs, ys, per_x, per_y = self.viewer.get_scat_pts_for_rois(rois)
        if len(xs) < 2:
            QMessageBox.information(
                self, "Fit", "Not enough points in the selected ROIs."
            )
            return
        self._fit_counter += 1
        fit_label = f"Fit {self._fit_counter} ({'+'.join(r.label for r in rois)})"
        color = rois[0].color if len(rois) == 1 else "#ffffff"
        # Store for per-slice recomputation
        self._active_fits[fit_label] = (rois, color)
        self.fit_panel.update_fit(
            fit_label, rois, xs, ys, color=color, xs_per_roi=per_x, ys_per_roi=per_y
        )

    def _on_fit_computed(self, fit_label, slope, intercept, x_lo, x_hi, color):
        self.viewer.draw_fit_line(fit_label, slope, intercept, x_lo, x_hi, color=color)

    def _on_fit_removed(self, fit_label):
        self.viewer.remove_fit_line(fit_label)
        self.fit_panel.remove_fit(fit_label)
        self._active_fits.pop(fit_label, None)

    def _on_clear(self):
        self.viewer.clear_rois()
        self.roi_panel.clear()
        self.fit_panel._clear_all()
        self._fit_counter = 0
        self._active_fits.clear()

    def _on_show_mat(self, mat):
        if self.viewer._current_histo().qimg is None:
            QMessageBox.information(
                self, "No XAD data", "Please compute XAD first, then select materials."
            )
            self.mat_tab.uncheck(mat.name)
            return
        self.viewer.show_material(mat)

    def _on_hide_mat(self, name):
        self.viewer.hide_material(name)

    def _on_show_mixture(self, name, m1_name, m2_name):
        if self.viewer._current_histo().qimg is None:
            QMessageBox.information(self, "No XAD data", "Please compute XAD first.")
            return
        mats = self.mat_tab.materials
        m1 = mats.get(m1_name)
        m2 = mats.get(m2_name)
        if m1 is None or m2 is None:
            QMessageBox.information(
                self,
                "Missing materials",
                f"Could not find: {m1_name}, {m2_name}\nLoad them in the Materials tab first.",
            )
            return
        # Distinct color per line by index across all pairs
        _mix_colors = [
            "#6ec6ff",
            "#ffd166",
            "#a8e6a3",
            "#ff9f7f",
            "#c9b1ff",
            "#f9a8d4",
            "#86efac",
            "#fde68a",
        ]
        all_pairs = self.mix_tab._default_pairs + self.mix_tab._pairs
        idx = next((i for i, (n, _, _) in enumerate(all_pairs) if n == name), 0)
        color = _mix_colors[idx % len(_mix_colors)]
        self.viewer.show_mixture_line(name, m1, m2, color=color)

    def _on_hide_mixture(self, name):
        self.viewer.hide_mixture_line(name)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", "", "PNG (*.png);;TIFF (*.tiff);;BMP (*.bmp)"
        )
        if not path:
            return
        scale = self.spin_dpi_scale.value()
        self.viewer.save_figure(path, scale=scale)
        self.lbl_status.setText(
            f"Saved: {os.path.basename(path)}  ({50 * scale} DPI, {scale}× scale)"
        )

    def _on_roles_changed(self):
        hi, lo = self.data_tab.get_hi_lo()
        self.lbl_status.setText(
            f"Ready — High: {hi.name}  Low: {lo.name}"
            if hi and lo
            else "Assign High/Low roles in data tab."
        )
        self.meta_tab.set_entries(self.data_tab.entries)

    def _on_save_state_action(self):
        state_name = self.state_tab.ed_name.text().strip()
        if not state_name:
            QMessageBox.information(self, "Save state", "Enter a state name first.")
            return
        self._on_save_state(state_name)

    def _on_save_state(self, state_name: str):
        if not state_name:
            QMessageBox.information(self, "Save state", "Enter a state name first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save application state",
            "",
            "XAD State (*.xadstate);;JSON (*.json)",
        )
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".xadstate"
        try:
            self._save_state(path, state_name)
            self.state_tab.set_status(f"Saved state: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Save state", f"Failed to save state: {exc}")

    def _on_load_state(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open application state",
            "",
            "XAD State (*.xadstate *.json);;JSON (*.json)",
        )
        if not path:
            return
        try:
            self._load_state(path)
            self.state_tab.set_status(f"Loaded state: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Load state", f"Failed to load state: {exc}")

    def _save_state(self, path, state_name: str):
        state = {
            "version": 1,
            "name": state_name,
            "created": datetime.datetime.utcnow().isoformat() + "Z",
            "data_entries": [
                {
                    "name": entry.name,
                    "folder": entry.folder,
                    "role": entry.role,
                    "slice_range": entry.slice_range,
                }
                for entry in self.data_tab.entries
            ],
            "conv_ct_path": self.data_tab.ct_path,
            "window": {"wc": self.spin_wc.value(), "ww": self.spin_ww.value()},
            "space": self.viewer._space,
            "view": self.viewer._view,
            "slice": self.viewer._sl,
            "gauss": self.viewer._gauss,
            "per_slice": self.viewer._per_slice,
            "overlay_opacity": self.viewer._overlay_opacity,
            "colormap": self.cbo_cmap.currentText(),
            "ref_keV": self.spin_ref.value(),
            "kh": self.data_tab.spin_kh.value(),
            "kl": self.data_tab.spin_kl.value(),
            "rois": [roi.to_dict() for roi in self.viewer._rois],
            "active_fits": [
                {
                    "label": label,
                    "roi_ids": [roi.id for roi in rois],
                    "color": color,
                }
                for label, (rois, color) in self._active_fits.items()
            ],
            "materials": self.mat_tab.checked_materials(),
            "mixtures": self.mix_tab.checked_pairs(),
            "images": self.viewer.grab_state_images(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def _load_state(self, path):
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self._restore_state(state)

    def _restore_state(self, state):
        self.viewer.clear_rois()
        self.roi_panel.clear()
        self.fit_panel._clear_all()
        self._fit_counter = 0
        self._active_fits.clear()

        self.data_tab.load_state(state.get("data_entries", []), state.get("conv_ct_path"))
        hi, lo = self.data_tab.get_hi_lo()
        self._on_roles_changed()

        self.spin_ref.blockSignals(True)
        self.spin_ref.setValue(state.get("ref_keV", self.spin_ref.value()))
        self.spin_ref.blockSignals(False)

        wc = state.get("window", {}).get("wc", self.spin_wc.value())
        ww = state.get("window", {}).get("ww", self.spin_ww.value())
        self.spin_wc.blockSignals(True)
        self.spin_ww.blockSignals(True)
        self.spin_wc.setValue(wc)
        self.spin_ww.setValue(ww)
        self.spin_wc.blockSignals(False)
        self.spin_ww.blockSignals(False)
        self.viewer.set_window(wc, ww)

        space = state.get("space", self.viewer._space)
        if space in (SPACE_XAD, SPACE_RAW):
            self.btn_space_xad.setChecked(space == SPACE_XAD)
            self.btn_space_raw.setChecked(space == SPACE_RAW)
            self._on_space(space)

        view = state.get("view", self.viewer._view)
        if view in ALL_VIEWS:
            self._on_view(view)

        self.chk_gauss.blockSignals(True)
        self.chk_per_slice.blockSignals(True)
        self.chk_gauss.setChecked(state.get("gauss", self.chk_gauss.isChecked()))
        self.chk_per_slice.setChecked(state.get("per_slice", self.chk_per_slice.isChecked()))
        self.chk_gauss.blockSignals(False)
        self.chk_per_slice.blockSignals(False)
        self.viewer.toggle_gauss(self.chk_gauss.isChecked())
        self.viewer.set_per_slice(self.chk_per_slice.isChecked())

        self.slider.blockSignals(True)
        self.spin_sl.blockSignals(True)
        self.slider.setMaximum(max(0, self.viewer.n_slices() - 1))
        self.spin_sl.setMaximum(max(0, self.viewer.n_slices() - 1))
        slice_index = int(state.get("slice", self.viewer._sl))
        self.slider.setValue(slice_index)
        self.spin_sl.setValue(slice_index)
        self.slider.blockSignals(False)
        self.spin_sl.blockSignals(False)
        self.viewer.set_slice(slice_index)

        self.cbo_cmap.blockSignals(True)
        cmap = state.get("colormap", self.cbo_cmap.currentText())
        if cmap in list(COLORMAPS.keys()):
            self.cbo_cmap.setCurrentText(cmap)
            self.viewer.set_colormap(cmap)
        self.cbo_cmap.blockSignals(False)

        self.mat_tab.set_checked_materials(state.get("materials", []))
        self.mat_tab.recheck_all_visible()
        self.mix_tab.set_checked_pairs(state.get("mixtures", []))
        self.mix_tab.recheck_all_visible()

        kh = state.get("kh", self.data_tab.spin_kh.value())
        kl = state.get("kl", self.data_tab.spin_kl.value())
        self.data_tab.spin_kh.blockSignals(True)
        self.data_tab.spin_kl.blockSignals(True)
        self.data_tab.spin_kh.setValue(kh)
        self.data_tab.spin_kl.setValue(kl)
        self.data_tab.spin_kh.blockSignals(False)
        self.data_tab.spin_kl.blockSignals(False)

        if hi and lo:
            self._on_compute()
            while hasattr(self, "_worker") and self._worker.isRunning():
                QApplication.processEvents()

        self.state_tab.ed_name.setText(state.get("name", self.state_tab.ed_name.text()))

        roi_map = {}
        for roi_spec in state.get("rois", []):
            roi = ROI.from_dict(roi_spec)
            self.viewer.add_roi(roi)
            roi_map[roi.id] = roi

        for fit_spec in state.get("active_fits", []):
            roi_ids = fit_spec.get("roi_ids", [])
            rois = [roi_map.get(rid) for rid in roi_ids if rid in roi_map]
            if len(rois) < 2:
                continue
            color = fit_spec.get("color", "#ffffff")
            label = fit_spec.get("label", f"Fit {self._fit_counter + 1}")
            self._fit_counter += 1
            self._active_fits[label] = (rois, color)
            xs, ys, per_x, per_y = self.viewer.get_scat_pts_for_rois(rois)
            self.fit_panel.update_fit(
                label,
                rois,
                xs,
                ys,
                color=color,
                xs_per_roi=per_x,
                ys_per_roi=per_y,
            )

        self._on_roles_changed()
        hi, lo = self.data_tab.get_hi_lo()
        self.lbl_status.setText(
            f"Ready — High: {hi.name}  Low: {lo.name}"
            if hi and lo
            else "Assign High/Low roles in data tab."
        )
        self.meta_tab.set_entries(self.data_tab.entries)

    def _on_compute(self):
        hi, lo = self.data_tab.get_hi_lo()
        if not hi or not lo:
            QMessageBox.information(
                self, "Roles not set", "Tag one folder as high and one as low."
            )
            return
        kh = self.data_tab.spin_kh.value()
        kl = self.data_tab.spin_kl.value()
        kr = self.spin_ref.value()
        sl_range = self.data_tab.get_slice_range()
        self.btn_compute.setEnabled(False)
        self.lbl_status.setText("Computing XAD…")

        self._prog = QProgressDialog("Computing XAD decomposition…", None, 0, 100, self)
        self._prog.setWindowTitle("XAD Compute")
        self._prog.setWindowModality(Qt.WindowModal)
        self._prog.setMinimumDuration(0)
        self._prog.setAutoClose(True)
        self._prog.setValue(0)

        self._worker = ComputeWorker(
            hi.load(), lo.load(), kh, kl, kr, sl_range=sl_range
        )
        self._worker.progress.connect(
            lambda cur, tot: self._prog.setValue(int(cur / tot * 100))
        )
        self._worker.done.connect(
            lambda *a, kh=kh, kl=kl, kr=kr, hi_name=hi.name, lo_name=lo.name: (
                self._prog.close(),
                self._on_done(*a, kh=kh, kl=kl, kr=kr, hi_name=hi_name, lo_name=lo_name)
            )
        )
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_done(self, pe, cs, lo_vol, z_locs, dv_lo, kh, kl, kr, hi_name, lo_name):
        self.btn_compute.setEnabled(True)
        H, W, N = lo_vol.shape
        self.lbl_status.setText(f"Ready — {N} slices  {H}×{W} px")
        for w in (self.slider, self.spin_sl):
            w.blockSignals(True)
            w.setMaximum(N - 1)
            w.setValue(0)
            w.blockSignals(False)
        dv_hi = next(e.load() for e in self.data_tab.entries if e.role == "High")
        dv_lo_obj = next(e.load() for e in self.data_tab.entries if e.role == "Low")
        try:
            hi_vol, _, _ = z_match_volumes(dv_hi, dv_lo_obj)
        except Exception:
            hi_vol = lo_vol.copy()
        dv_ct = self.data_tab._dv_ct

        def _strip(n):
            return os.path.splitext(n)[0]

        self.viewer.load_data(
            pe,
            cs,
            lo_vol,
            hi_vol,
            z_locs,
            dv_lo,
            dv_ct,
            kh=kh,
            kl=kl,
            kr=kr,
            label_hi=_strip(hi_name),
            label_lo=_strip(lo_name),
        )
        self.roi_panel.clear()
        self._fit_counter = 0
        self._active_fits.clear()
        self.mat_tab.recheck_all_visible()
        self.mix_tab.recheck_all_visible()

    def _on_error(self, msg):
        self.btn_compute.setEnabled(True)
        self.lbl_status.setText("Error.")
        QMessageBox.critical(self, "Error", msg)

    def _on_slider(self, v):
        self.spin_sl.blockSignals(True)
        self.spin_sl.setValue(v)
        self.spin_sl.blockSignals(False)
        self._st.start()

    def _on_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self._st.start()

    def _apply_slice(self):
        self.viewer.set_slice(self.slider.value())
        self._recompute_fits()

    def _recompute_fits(self):
        """Recompute all active fits for the current slice."""
        for fit_label, (rois, color) in list(self._active_fits.items()):
            xs, ys, per_x, per_y = self.viewer.get_scat_pts_for_rois(rois)
            if len(xs) < 2:
                continue
            self.fit_panel.update_fit(
                fit_label, rois, xs, ys, color=color, xs_per_roi=per_x, ys_per_roi=per_y
            )


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle("Windows")
    app.setPalette(_make_dark_palette())
    app.setStyleSheet("""
        QMainWindow, QWidget { font-size: 13px; }
        QPushButton { padding:3px 7px; background:#3c3c3c; border:1px solid #555; border-radius:3px; color:#ddd; }
        QPushButton:hover { background:#505050; }
        QPushButton:pressed { background:#282828; }
        QPushButton:checked { background:#2a82da; border:1px solid #1a6ab8; color:#fff; }
        QPushButton:disabled { background:#2a2a2a; color:#666; border:1px solid #3a3a3a; }
        QComboBox, QSpinBox, QDoubleSpinBox { min-height:22px; background:#2d2d2d;
            border:1px solid #555; border-radius:3px; color:#ddd; }
        QComboBox::drop-down { border:none; }
        QComboBox QAbstractItemView { background:#2d2d2d; color:#ddd; selection-background-color:#2a82da; }
        QTabBar::tab { padding:5px 12px; background:#333; color:#aaa; border:1px solid #444; border-bottom:none; }
        QTabBar::tab:selected { background:#1e1e1e; color:#eee; }
        QTabBar::tab:hover { background:#3d3d3d; }
        QTableWidget { gridline-color:#3a3a3a; }
        QHeaderView::section { background:#3a3a3a; color:#ccc; border:1px solid #555; padding:3px; }
        QListWidget { background:#2d2d2d; border:1px solid #444; }
        QListWidget::item { padding:3px 4px; color:#ddd; }
        QListWidget::item:selected { background:#2a82da; }
        QListWidget::item:hover { background:#3a3a3a; }
        QScrollBar:vertical { background:#2d2d2d; width:10px; }
        QScrollBar::handle:vertical { background:#555; border-radius:4px; }
        QScrollBar:horizontal { background:#2d2d2d; height:10px; }
        QScrollBar::handle:horizontal { background:#555; border-radius:4px; }
        QSlider::groove:horizontal { height:4px; background:#444; border-radius:2px; }
        QSlider::handle:horizontal { background:#2a82da; width:14px; height:14px; margin:-5px 0; border-radius:7px; }
        QGroupBox { color:#aaa; border:1px solid #444; border-radius:4px; margin-top:6px; }
        QGroupBox::title { subcontrol-origin:margin; subcontrol-position:top left; padding:0 4px; left:8px; }
        QRadioButton { spacing:4px; color:#ddd; }
        QCheckBox { spacing:4px; color:#ddd; }
        QLabel { color:#ccc; }
        QToolTip { background:#3c3c3c; color:#eee; border:1px solid #666; }
        QMenuBar { background:#2d2d2d; color:#ccc; }
        QMenuBar::item:selected { background:#2a82da; }
        QMenu { background:#2d2d2d; color:#ccc; border:1px solid #555; }
        QMenu::item:selected { background:#2a82da; }
        QMessageBox { background:#2d2d2d; }
        QFrame[frameShape="5"] { color:#555; }
    """)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
