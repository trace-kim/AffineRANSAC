"""MaskReg: the minimal mask registration analyzer released to users (docs/SPEC.md D77).
Start it with:  python -m affine_ransac.release.app [folder]   (or maskreg [folder]; packaged: MaskReg.exe [folder])

- File > Browse FTP server: connect to an FTP server (pre-set in maskreg.ini, config.py), walk through its folders
  and download one to analyse it: kept at <download folder>/<host>/<remote path>; only new or changed files are
  fetched, then the folder is opened as above (analysed again if anything new arrived).
- File > Folders: the folder of maskreg.ini and the download folder (folders_dialog.py).
- File > Open folder: a folder of contour CSVs or of SEM images. If it holds a saved analysis (cache.py), that is
  shown at once; otherwise the folder is analysed (release/analysis.py) with the current parameters and the
  result saved there. File > Open recent: the last folders whose result was shown, opened the same way.
- File > Open run file (D227): one saved run (.npz) by itself, wherever it lies: one the agent command wrote (agent.py),
  or a backup. The title and the status bar name the file. The folder's own saved run is left as it is: areas drawn are
  saved into the opened file, the folder is not added to Open recent, and a restart is a test run (below) of the
  file's images, not saved; Analysis > Analyse the whole folder runs every image and saves as usual.
- Analysis > Restart analysis: analyse the open folder again (current parameters) and save the new result; the old
  one is kept as a backup (the last 5, cache.py). Every image run keeps each image's extraction in a store beside the
  run file (store.py, D193): a restart extracts only the images whose extraction would change, and if only the
  calibration's parameters changed, only the calibration of the run shown is redone. Analysis > Restart from the
  images extracts every image again and stores it anew.
- Analysis > Test run on part of the folder (D194; image folders): the open folder, or with none open the folder asked
  for, whose image list alone is read; a window of every image's outline (part_dialog.py), over which a rectangle
  chooses the images whose centre lies in it; OK analyses only those, as a run of their own marked "Test run: 84 of
  2000 images" in the title, the status bar and the log. A test run is never saved: the folder's saved run stays as it
  was (areas and contact sizes of a test run are not saved either), and the folder is not added to Open recent. While
  one is shown (or one failed), the restarts repeat it on the same images, the calibration-only one included; Analysis
  > Analyse the whole folder runs every image and saves as usual; opening a folder ends it. The rectangle drawn last is
  shown again until MaskReg closes.
- A run that stops after the stitching (too few measured contacts, release.analysis.AnalysisFailed) shows what it
  found on the Stitching tab alone: the tiles, their centres, the SEM images and design on request, and the tiles
  not measured with the reason. Nothing is saved; change the parameters and restart.
- The tabs' choosers (D195): Method on the Stitching tab (the stitching method; a failed run's too) and Calibration on
  the Registration tab (moving window or RANSAC affine). A choice is kept as the current parameter and restarts the
  analysis at once, as a parameter change whose restart was accepted: from the stitching, or the calibration alone.
- Areas on the Registration tab (D190, D228): an area ticked there has the calibration chosen fitted on its contacts
  alone, in the background (Cancel leaves it unticked); shown, not saved.
- SEM images (D198): Load SEM images on the Stitching, Registration and Contact size (L/S CD) tabs reads them once
  for every tab; they show in the tab that asked, behind the maps in the last two, and the other tabs' box is enabled.
- Alignment by hand (D196; image folders of contacts): Stitching tab, one image selected, Align by hand... opens a
  window (align_dialog.py) where the image is moved onto its neighbours; OK keeps a pin (pins.py) and restarts the
  analysis from the stitching, which starts the image from there. Pins... lists them (pins_dialog.py); removing one
  restarts from the stitching. The pins are kept with the run and by every restart of the same folder, as the areas.
- Analysis > Parameters: the parameters (hidden from the main window); after a change, offers a restart. Sets of
  parameters can be saved under a name and loaded again (parameters_dialog.py).
- Analysis > Contour diagnosis: load one SEM image, try the contour settings and retrieve contours on request
  (contour_dialog.py). Apply to parameters keeps the settings for the next run.
- Analysis > High-performance mode (off by default; remembered; a warning when turned on): the worker processes that
  load the tiles are started at the first run and kept for the next runs and Load contours, until MaskReg closes or
  the mode is turned off, instead of started for every run (D151). Kept workers that stopped working are replaced at
  the next run.
- View: the log (steps on a grey band, problems in red, numbers bold: log_view.py), GPU drawing (OpenGL; checked at
  start whether it works here, else drawn on the CPU), and the Contact size tab (hidden unless turned on;
  remembered): area, xCD and yCD of every contact, measured on request on the tiles of the run, which an image run
  keeps in memory only while the tab is on. Detailed tile-loading log (off by default; remembered): an image run logs
  every tile, worker and wait of its tile loading, with the machine's CPU and memory, to find why it is slow (D149).
- Status bar: the step being done, a progress bar with its percentage, the time so far, and Cancel (D152): the job
  stops once the tiles or file in hand are done; nothing of it is shown or saved.
- Updates (installed MaskReg only, update.py): at start a newer version is looked for in the background; if one is
  found the user is asked, and Yes installs it and restarts MaskReg. Help > Check for updates does the same on request.
"""

import configparser
import html
import json
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import traceback
import warnings
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, fields, replace
from pathlib import Path

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from affine_ransac import __version__
from affine_ransac.analysis import Settings, current_names, helper_pool, worker_count
from affine_ransac.app import folder_kind, image_records
from affine_ransac.contour_compute import gpu_names
from affine_ransac.release import ftp as remote
from affine_ransac.release import style
from affine_ransac.release.align_dialog import AlignDialog
from affine_ransac.release.analysis import (ANALYSIS, DEFAULTS, PARAMETERS, AnalysisFailed, analyse_folder,
                                           calibrated_areas, calibration_only, measure_contact_sizes, read_contours,
                                           read_design_images, read_display_images, recalibrated)
from affine_ransac.release.areas_dialog import AreasDialog
from affine_ransac.release.cache import FORMAT, load_cache, load_run_file, made_by, save_cache
from affine_ransac.release.config import config_path, download_root, read_ftp_config
from affine_ransac.release.contour_dialog import ContourDialog
from affine_ransac.release.folders_dialog import FoldersDialog
from affine_ransac.release.ftp_dialog import FtpDialog
from affine_ransac.release.log_view import LogView
from affine_ransac.release.parameters_dialog import USER_PARAMETERS, ParametersDialog
from affine_ransac.release.part_dialog import PartDialog
from affine_ransac.release.pins import with_pin
from affine_ransac.release.pins_dialog import PinsDialog
from affine_ransac.release.store import store_for
from affine_ransac.release.update import UPDATE_INI, download_setup, find_update, installed_source, run_setup
from affine_ransac.release.views import ContactSizeTab, RegistrationView, StitchingView

APP = "MaskReg"
TITLE = "MaskReg - Mask Registration Analyzer"
RECENT = 10  # folders in File > Open recent
HIGH_PERFORMANCE_WARNING = (  # shown when Analysis > High-performance mode is turned on (D151)
    "Keeps {workers} worker processes running between runs, so later runs start faster.\n"
    "They use memory until you turn this off or close MaskReg.")


def opengl_works() -> bool:
    """Whether an OpenGL context can be made here with a real (not the Windows 1.1 fallback) renderer. Without
    one, OpenGL plots stay black, so the figures are drawn on the CPU instead."""
    try:
        context, surface = QtGui.QOpenGLContext(), QtGui.QOffscreenSurface()
        surface.create()
        if not context.create() or not context.makeCurrent(surface):
            return False
        renderer = str(context.functions().glGetString(0x1F01) or "")  # GL_RENDERER
        context.doneCurrent()
        return bool(renderer) and "GDI Generic" not in renderer
    except Exception:
        return False


class Cancelled(BaseException):
    """Raised in a job's thread at its next progress report once Cancel was pressed (D152). A BaseException, like
    KeyboardInterrupt, so that no `except Exception` on its way out catches it."""


class Job(QtCore.QObject):
    """Runs work(log, progress) in a background thread. Log lines (and the library's warnings) arrive as
    `message`, progress(fraction, stage) as `progress`, the return value as `done`, an error as `failed` (its
    traceback and the exception), all in the GUI thread. cancel(): the work's next progress report raises
    Cancelled (the tile or file in hand is finished first), and `cancelled` arrives instead."""
    message = QtCore.Signal(str)
    progress = QtCore.Signal(float, str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str, object)
    cancelled = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.stop = threading.Event()

    def start(self, work):
        self.stop.clear()
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def cancel(self):
        self.stop.set()

    def _progress(self, fraction: float, stage: str):
        if self.stop.is_set():
            raise Cancelled
        self.progress.emit(fraction, stage)

    def _run(self, work):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.showwarning = lambda message, *_: self.message.emit(f"Warning: {message}")
                result = work(self.message.emit, self._progress)
        except Cancelled:
            self.cancelled.emit()
        except Exception as error:
            self.failed.emit(traceback.format_exc(), error)
        else:
            self.done.emit(result)


class UpdateCheck(QtCore.QObject):
    """find_update in a background thread, beside any analysis (a Job would share its warnings handling); the answer
    arrives in the GUI thread as `done` (None, or version, setup file and size) or `failed` (the error)."""
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def start(self, source: dict):
        threading.Thread(target=self._run, args=(source,), daemon=True).start()

    def _run(self, source):
        try:
            found = find_update(source, __version__)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.done.emit(found)


class StatusBar(QtWidgets.QStatusBar):
    """What is being done (step, progress bar with percentage, time so far, a Cancel button), or when idle what is
    shown."""

    def __init__(self):
        super().__init__()
        self.stage = QtWidgets.QLabel()
        self.bar = QtWidgets.QProgressBar(minimumWidth=260, maximumWidth=360, textVisible=True)
        self.bar.setRange(0, 1000)
        self.bar.setFormat("%p%")
        self.clock = QtWidgets.QLabel()
        self.cancel_button = QtWidgets.QPushButton("Cancel", toolTip="Stop it. The tiles or file in hand finish first.")
        self.idle = QtWidgets.QLabel()
        for label in (self.stage, self.idle):  # names from files and folders: never read as formatted text
            label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.addWidget(self.idle, 1)
        self.addWidget(self.stage, 1)
        self.addPermanentWidget(self.bar)
        self.addPermanentWidget(self.clock)
        self.addPermanentWidget(self.cancel_button)
        self.started = 0.0
        self.timer = QtCore.QTimer(self, interval=500)
        self.timer.timeout.connect(self._tick)
        self.set_idle("Open a data folder: File > Open folder (Ctrl+O)")

    def begin(self, title: str):
        self.started = time.time()
        self.title = title
        self.idle.hide()
        for widget in (self.stage, self.bar, self.clock, self.cancel_button):
            widget.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("Cancel")
        self.update_progress(0.0, "Starting")
        self.timer.start()

    def cancelling(self):
        """Cancel pressed: shown until the job has stopped (the clock keeps running)."""
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Cancelling...")

    def update_progress(self, fraction: float, stage: str):
        self.bar.setValue(round(1000 * min(max(fraction, 0.0), 1.0)))
        self.stage.setText(f"{self.title}  -  {stage}")
        self._tick()

    def _tick(self):
        seconds = int(time.time() - self.started)
        self.clock.setText(f"  {seconds // 60}:{seconds % 60:02d}  ")

    def set_idle(self, text: str):
        self.timer.stop()
        for widget in (self.stage, self.bar, self.clock, self.cancel_button):
            widget.hide()
        self.idle.setText(text)
        self.idle.show()


class MaskRegWindow(QtWidgets.QMainWindow):
    def __init__(self, preferences: QtCore.QSettings | None = None, cache_dir: str | None = None,
                 update_source: dict | None = None):
        """preferences: where the parameters, the last folder and the drawing choice are kept (default: the
        user's MaskReg settings); cache_dir: the user's cache folder (used when a data folder is read-only);
        update_source: the server of newer versions (update.py; None: no updates, e.g. not the installed MaskReg)."""
        super().__init__()
        self.preferences = preferences or QtCore.QSettings(APP, APP)
        self.cache_dir = cache_dir or QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.StandardLocation.CacheLocation)
        self.update_source = update_source
        self.update_found = None  # (version, setup file, size) of a newer MaskReg, until the user is asked
        self.folder = None   # the open folder
        self.selection = None  # the images a restart analyses, not saved: a test run's (D194), images_of; None: all, saved
        self.test_rectangle = None  # the rectangle drawn last in the Test run window (an Area), for the session
        self.result = None   # its ReleaseResult
        self.failure = None  # the AnalysisFailed whose partial result is shown (None: a complete result)
        self.images = None   # its SEM images, once loaded (kept when the tabs are rebuilt)
        self.design = None   # its design pattern masks, once loaded (the same)
        self.contours = None  # its contours from the detection and refined (TileContours), once loaded (the same)
        self.size_tab = None  # the Contact size tab, when shown
        self.helpers = None  # the worker processes kept for every run in high-performance mode, once made
        self.busy = False
        self.setWindowTitle(TITLE)
        self.welcome()

        self.log_view = LogView()
        self.log_dock = QtWidgets.QDockWidget("Log")
        self.log_dock.setObjectName("log")
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        self.status = StatusBar()
        self.setStatusBar(self.status)

        self.actions = {}
        file_menu = self.menuBar().addMenu("&File")
        self._action(file_menu, "open", "&Open folder...", "Ctrl+O", self.choose_folder)
        self.recent_menu = file_menu.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self.fill_recent_menu)
        self._action(file_menu, "open_run", "Open r&un file (.npz)...", "", self.choose_run_file)  # D227
        self._action(file_menu, "ftp", "Browse &FTP server...", "Ctrl+Shift+O", self.browse_ftp)
        file_menu.addSeparator()
        file_menu.addAction("Fol&ders...", lambda: FoldersDialog(self.preferences, self).exec())
        file_menu.addSeparator()
        file_menu.addAction("&Quit", self.close)
        analysis_menu = self.menuBar().addMenu("&Analysis")
        self._action(analysis_menu, "restart", "&Restart analysis", "F5", lambda: self.restart())
        # the store ignored and overwritten: every image extracted again (D193)
        self._action(analysis_menu, "restart_images", "Restart from the &images", "",
                     lambda: self.restart(from_images=True))
        # a run on the images chosen in a rectangle, never saved; then the whole folder, saved (D194)
        self._action(analysis_menu, "test_run", "&Test run on part of the folder...", "", self.choose_test_images)
        self._action(analysis_menu, "whole_folder", "Analyse the &whole folder", "", self.analyse_whole_folder)
        analysis_menu.addSeparator()
        self._action(analysis_menu, "parameters", "&Parameters...", "Ctrl+P", self.edit_parameters)
        self._action(analysis_menu, "contours", "&Contour diagnosis...", "Ctrl+D", self.diagnose_contours)
        analysis_menu.addSeparator()
        self.speed_action = analysis_menu.addAction("&High-performance mode")  # keep the worker processes (D151)
        self.speed_action.setCheckable(True)
        self.speed_action.setChecked(self.preferences.value("high_performance", "") == "true")  # off by default
        self.speed_action.toggled.connect(self.set_high_performance)
        # how many GPUs do the searches of the stitching by contours (D214): this PC's choice, the CPU at first
        self.stitch_gpus = int(self.preferences.value("stitch_gpus", 0) or 0)
        self.gpu_menu = analysis_menu.addMenu("Contour stitching &on")
        self.gpu_menu.aboutToShow.connect(self.fill_gpu_menu)
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.log_dock.toggleViewAction())
        self.gpu_action = view_menu.addAction("Draw with the &GPU (OpenGL)")
        self.gpu_action.setCheckable(True)
        saved = self.preferences.value("use_opengl", "")
        self.gpu_action.setChecked(saved == "true" if saved else opengl_works())
        self.gpu_action.toggled.connect(self.set_gpu)
        self.size_action = view_menu.addAction("&Contact size tab")
        self.size_action.setCheckable(True)
        self.size_action.setChecked(self.preferences.value("contact_size_tab", "") == "true")  # hidden by default
        self.size_action.toggled.connect(self.set_size_tab)
        self.detail_action = view_menu.addAction("&Detailed tile-loading log")  # every tile, worker and wait (D149)
        self.detail_action.setCheckable(True)
        self.detail_action.setChecked(self.preferences.value("detailed_loading_log", "") == "true")  # off by default
        self.detail_action.toggled.connect(
            lambda on: self.preferences.setValue("detailed_loading_log", "true" if on else "false"))
        # the Registration and Contact size maps one above the other (D197): the user's choice, never the data's
        self.stack_action = view_menu.addAction("&Maps one above the other")
        self.stack_action.setCheckable(True)
        self.stack_action.setChecked(self.preferences.value("maps_stacked", "") == "true")  # side by side by default
        self.stack_action.toggled.connect(self.set_stacked)
        help_menu = self.menuBar().addMenu("&Help")
        self.update_action = help_menu.addAction("Check for &updates...", lambda: self.check_for_update(quiet=False))
        self.update_action.setEnabled(update_source is not None)
        help_menu.addAction("&About MaskReg", self.about)

        self.job = Job()
        self.job.message.connect(self.log)
        self.job.progress.connect(self.status.update_progress)
        self.job.done.connect(self._job_done)
        self.job.failed.connect(self._job_failed)
        self.job.cancelled.connect(self._job_cancelled)
        self.status.cancel_button.clicked.connect(self.cancel_job)
        self.update_check = UpdateCheck()
        self.update_check.done.connect(self._update_checked)
        self.update_check.failed.connect(self._update_check_failed)
        self.update_actions()
        self.resize(1600, 1050)

    def _action(self, menu, name, text, shortcut, slot):
        action = menu.addAction(text)
        action.setShortcut(QtGui.QKeySequence(shortcut))
        action.triggered.connect(slot)
        self.actions[name] = action

    def welcome(self):
        label = QtWidgets.QLabel("<h2>MaskReg</h2><p>Open a data folder with <b>File &gt; Open folder</b> (Ctrl+O), "
                                 "or one opened before with <b>File &gt; Open recent</b>.</p>"
                                 "<p>A folder analysed before opens its saved result at once.</p>",
                                 alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(f"color: {style.MUTED}")
        self.setCentralWidget(label)

    # --- menu actions ---------------------------------------------------------------------------
    def choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder", self.preferences.value("last_folder", ""))
        if folder:
            self.preferences.setValue("last_folder", folder)
            self.open_folder(folder)

    def recent_folders(self) -> list[str]:
        try:
            return json.loads(self.preferences.value("recent_folders", "") or "[]")
        except ValueError:
            return []

    def remember_folder(self, folder: str):
        """Put the folder at the top of File > Open recent (once; at most RECENT folders)."""
        folder = str(Path(folder))
        same = lambda other: os.path.normcase(other) == os.path.normcase(folder)
        recent = [folder] + [f for f in self.recent_folders() if not same(f)]
        self.preferences.setValue("recent_folders", json.dumps(recent[:RECENT]))

    def fill_recent_menu(self):
        """File > Open recent: the folders shown last, newest first; a folder gone from the disk is greyed."""
        self.recent_menu.clear()
        recent = self.recent_folders()
        for folder in recent:
            found = Path(folder).is_dir()
            action = self.recent_menu.addAction(f"{Path(folder).name}   ({folder}){'' if found else '  - not found'}")
            action.setEnabled(found)
            action.triggered.connect(lambda checked=False, f=folder: self.open_recent(f))
        if not recent:
            self.recent_menu.addAction("No folders opened yet").setEnabled(False)
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear list", lambda: self.preferences.setValue("recent_folders", "[]"))

    def open_recent(self, folder: str):
        self.preferences.setValue("last_folder", folder)
        self.open_folder(folder)

    def browse_ftp(self):
        path = config_path(self.preferences.value("config_folder", ""))
        try:
            config = read_ftp_config(path)
        except configparser.Error as error:
            QtWidgets.QMessageBox.warning(self, TITLE, f"{path} could not be read, so it is ignored:\n{error}")
            config = {}
        root = download_root(self.preferences.value("download_folder", ""), config)
        dialog = FtpDialog(self.preferences, config, root, self)
        if dialog.exec() and dialog.chosen:
            self.download_and_open(dialog.login(), dialog.chosen, root)

    def download_and_open(self, login, remote_path: str, root: str):
        """Download the remote folder (new or changed files only), then open it; analyse it again if anything new
        arrived, since a saved analysis would not hold it."""
        host, port, user, password = login
        folder = remote.local_folder(root, host, remote_path)
        self.log(f"=== Downloading ftp://{host}{remote_path} to {folder}")

        def work(log, progress):
            ftp = remote.connect(host, port, user, password)
            try:
                return remote.download_folder(ftp, remote_path, folder, log, progress)
            finally:
                ftp.close()

        def downloaded(count):
            self.preferences.setValue("last_folder", str(folder))
            if count:
                self.folder, self.selection = str(folder), None
                self.restart(files_changed=True)
            else:
                self.open_folder(str(folder))
        self.run(f"Downloading {remote_path}", work, downloaded)

    def open_folder(self, folder: str):
        """Show the folder's saved analysis, or analyse it (and save) if there is none. Ends a test run (D194)."""
        self.log(f"=== Opening {folder}")
        settings, cache_dir, keep_tiles = self.settings(), self.cache_dir, self.size_action.isChecked()
        detailed, pool = self.detail_action.isChecked(), self.kept_helpers()
        self._release_tiles()

        def work(log, progress):
            progress(0.0, "Looking for a saved analysis")
            cached = load_cache(folder, cache_dir, log)
            if cached is not None:
                result, saved = cached
                log(f"Saved analysis of {saved} opened, made by {made_by(result.version)} (Analysis > Restart "
                    f"analysis runs it again)")
                return result
            log("No saved analysis to show: analysing the folder")
            return self._analyse_and_save(folder, settings, keep_tiles, log, progress, detailed, pool)
        self.folder, self.selection = folder, None
        self.run(f"Opening {Path(folder).name}", work, self.show_opened)

    def show_opened(self, result):
        """Show the folder's result. A saved run of an older analysis is flagged, and the user asked whether to
        analyse the folder again."""
        self.show_new_result(result)
        if result.analysis < ANALYSIS and QtWidgets.QMessageBox.question(
                self, TITLE, f"This analysis was made by {message_text(made_by(result.version))}. MaskReg {__version__} analyses "
                f"differently, so its numbers may differ.\n\nAnalyse the folder again now? The saved analysis is "
                f"kept as a backup.") == QtWidgets.QMessageBox.StandardButton.Yes:
            self.restart()

    def choose_run_file(self):
        start = self.preferences.value("last_run_folder", "") or self.preferences.value("last_folder", "")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Run file", start, "MaskReg run files (*.npz)")
        if path:
            self.preferences.setValue("last_run_folder", str(Path(path).parent))
            self.open_run_file(path)

    def open_run_file(self, path: str):
        """Show the run saved in this file by itself (D227). A file that cannot be read leaves the run shown as it was."""
        self.log(f"=== Opening the run file {path}")

        def work(log, progress):
            progress(0.0, "Reading the run file")
            result, saved = load_run_file(path, log)
            log(f"Run of {saved} opened, made by {made_by(result.version)}: {len(result.tile_ids)} tiles of "
                f"{result.folder}")
            return result
        self.run(f"Opening {Path(path).name}", work, self.show_run_file)

    def show_run_file(self, result):
        """Show a run opened from its file; a restart then analyses its images again (images_of), as a test run."""
        self.folder, self.selection = result.folder, images_of(result)
        self.show_new_result(result)

    def restart(self, from_images: bool = False, files_changed: bool = False, pins: list | None = None):
        """Analyse the open folder again with the current parameters (D193): if only the calibration's differ from
        those of the run shown, only its calibration is redone; else the images are read from the store where stored
        (from_images: Analysis > Restart from the images, every image extracted again and stored anew). files_changed:
        files were added or changed (a download), so the run shown is not reused. With a test run's images chosen
        (self.selection, D194), only those are analysed again, and nothing is saved. pins: the pins changed by hand
        (D196): the run takes them and always goes from the stitching, never the calibration alone; None: the pins of
        the run shown, kept as its areas are."""
        folder, selection, settings = self.folder, self.selection, self.settings()
        keep_tiles, detailed, pool = self.size_action.isChecked(), self.detail_action.isChecked(), self.kept_helpers()
        same_folder = self.result is not None and self.result.folder == str(folder)
        # reused only if it analysed what this run analyses: the whole folder, or the same test run's images
        shown = self.result if same_folder and images_of(self.result) == selection else None
        if (pins is None and not from_images and not files_changed and shown is not None and self.failure is None
                and calibration_only(shown, settings)):
            self.log(f"=== Redoing the calibration of {folder}")
            self.run(f"Calibrating {Path(folder).name}",
                     lambda log, progress: self._recalibrate_and_save(shown, settings, log, progress),
                     self.show_recalibrated)
            return
        # the areas drawn (D190) and the pins (D196) are the user's: the new run of the same folder keeps them
        areas = self.result.areas if same_folder else []
        changed, pins = pins is not None, (self.result.pins if same_folder else []) if pins is None else list(pins)
        started = (f"Test run on {len(selection)} images of {folder}" if selection
                   else f"Restarting the analysis of {folder}")
        self.log(f"=== {started}" + (" from the images" if from_images else "")
                 + (f" from the stitching, the pins changed ({len(pins)} now)" if changed else ""))
        self._release_tiles()
        self.run(f"{'Test run on' if selection else 'Analysing'} {Path(folder).name}",
                 lambda log, progress: self._analyse_and_save(folder, settings, keep_tiles, log, progress, detailed,
                                                              pool, areas, from_images, selection, pins),
                 self.show_new_result)

    def align_by_hand(self, tile: int):
        """The Align by hand window (align_dialog.py, D196) on this image of the run shown; OK keeps its pin (replacing
        one of the same image) and restarts the analysis from the stitching, the images read from the store."""
        dialog = AlignDialog(self.result, tile, self.images, self)
        if dialog.exec():
            self.restart(pins=with_pin(self.result.pins, dialog.pin()))
        dialog.deleteLater()

    def edit_pins(self):
        """The Pins window (pins_dialog.py, D196): OK with pins removed restarts the analysis from the stitching."""
        dialog = PinsDialog(self.result, self)
        if dialog.exec() and dialog.pins() != self.result.pins:
            self.restart(pins=dialog.pins())
        dialog.deleteLater()

    def choose_test_images(self):
        """Analysis > Test run on part of the folder (D194): the open folder, or with none open the folder asked for
        (as File > Open folder); its image list is read in the background (nothing analysed), then the Test run
        window chooses the images (choose_images)."""
        folder = self.folder
        if folder is None:
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder",
                                                                self.preferences.value("last_folder", ""))
            if not folder:
                return
            self.preferences.setValue("last_folder", folder)
        if folder_kind(Path(folder)) != "images":
            QtWidgets.QMessageBox.information(self, TITLE, "A test run needs a folder of SEM images.")
            return

        def work(log, progress):
            records = image_records(folder)
            if not records:
                raise ValueError("No images in the folder")
            return records
        self.log(f"=== Reading the image list of {folder}")
        self.run(f"Reading the image list of {Path(folder).name}", work,
                 lambda records: self.choose_images(folder, records))

    def choose_images(self, folder: str, records: list):
        """The Test run window over the folder's images (part_dialog.py), showing the rectangle drawn last; OK runs
        the images chosen as a test run, Cancel leaves everything as it was."""
        self.status.set_idle(self.status.idle.text())  # what it said before the image list was read
        dialog = PartDialog(records, self.test_rectangle, self)
        if dialog.exec():
            self.test_rectangle = dialog.rectangle
            self.folder, self.selection = folder, dialog.chosen()
            self.restart()
        dialog.deleteLater()

    def analyse_whole_folder(self):
        """Analysis > Analyse the whole folder (D194): after a test run, every image of its folder with the current
        parameters, saved as usual (the areas of the test run kept, as a restart keeps them)."""
        self.selection = None
        self.restart()

    def _recalibrate_and_save(self, shown, settings, log, progress):
        """The run shown calibrated again with the new calibration parameters (release.analysis.recalibrated; in the
        background thread), saved as a new run (the run it replaces kept as a backup); a failed save is only logged.
        A test run stays one (part_of) and is not saved (D194); nor is one made from an opened run file (D227), so that
        the file keeps the run it held and the folder its own."""
        if shown.run_file:
            shown = replace(shown, run_file="", unsaved=True)
        result = recalibrated(shown, settings, log, progress)
        if result.unsaved:
            log(f"{run_mark(result)}, {NOT_SAVED}")
            return result
        progress(1.0, "Saving the result")
        try:
            log(f"Result saved: {save_cache(result, self.cache_dir, log=log)}")
        except OSError as error:
            log(f"!! {error}")
        return result

    def show_recalibrated(self, result):
        """Show a run whose calibration alone was redone: the SEM images, design and contours loaded stay, being those
        of the same tiles and stitching; so do the areas ticked, calibrated on their own the new way (D228)."""
        ticked = self.registration_view.areas.selected()
        self.show_result(result)
        if not result.unsaved:  # Open recent opens the folder's saved run, which a test run is not (D194)
            self.remember_folder(result.folder)
        if ticked:
            self.registration_view.areas.set_selected(ticked)

    def _release_tiles(self):
        """Let go of the tiles the shown result keeps before another run loads its own: both at once could exhaust
        the memory."""
        if self.result is not None:
            self.result.tiles = None

    def _analyse_and_save(self, folder, settings, keep_tiles, log, progress, detailed=False, pool=None, areas=(),
                          from_images=False, selection=None, pins=()):
        """Analyse the folder (in the background thread) and save the result; a failed save is only logged.
        keep_tiles: an image folder's result keeps its tiles, to measure the contact sizes on; detailed: the tile
        loading logs every tile, worker and wait (View > Detailed tile-loading log); pool: the kept worker processes
        (high-performance mode), None: the run starts its own; areas: those of the run it replaces (D190); pins: the
        images aligned by hand (D196), applied by analyse_folder and kept in its result (a failed one's too). An image
        folder's run uses the store of its extractions (D193; from_images: not read, every image stored anew), whose
        place and size are logged last. selection: a test run's image files (D194): only those of the image list are
        analysed, and the result (a failed run's too) is marked as a test run (part_of) and not saved (unsaved); empty:
        the whole folder, not saved (a contour CSV run opened from its file, D227)."""
        if not Path(folder).is_dir():  # e.g. a run file (D227) whose data folder is not on this PC
            raise ValueError(f"The data folder {folder} is not there.")
        kind = folder_kind(Path(folder))
        log(f"Analysing a {kind} folder with MaskReg {__version__} (analysis {ANALYSIS})")
        records = image_records(folder) if kind == "images" else None
        part_of, unsaved = 0, selection is not None
        if selection:
            part_of, records = len(records), chosen_records(records, selection)
            log(part_text(len(records), part_of))
        store = store_for(folder, self.cache_dir, log, read=not from_images) if kind == "images" else None
        try:
            result = analyse_folder(folder, kind, settings, records, log, progress, keep_tiles, detailed, pool, store,
                                    pins, gpus=self.stitch_gpus)
        except AnalysisFailed as failed:  # what it found is shown (_job_failed): a test run's marked as one
            failed.result.part_of, failed.result.unsaved = part_of, unsaved
            raise
        finally:  # a run cancelled or failed has stored what it finished
            if store is not None:
                log(store.summary())
        result.areas, result.part_of, result.unsaved = list(areas), part_of, unsaved
        if unsaved:
            log(f"{run_mark(result)}, {NOT_SAVED}")
            return result
        progress(1.0, "Saving the result")
        try:
            log(f"Result saved: {save_cache(result, self.cache_dir, log=log)}")
        except OSError as error:
            log(f"!! {error}")
        return result

    def edit_parameters(self):
        names = PARAMETERS[self.result.kind] if self.result is not None else USER_PARAMETERS
        dialog = ParametersDialog(self.settings(), names, self.preferences, self)
        if dialog.exec():
            self.apply_parameters(dialog.values())

    def diagnose_contours(self):
        """The contour diagnosis window (contour_dialog.py): try the contour settings on one SEM image; Apply to
        parameters keeps them for the next run."""
        folder = self.folder or self.preferences.value("last_folder", "")
        dialog = ContourDialog(self.settings(), folder, self.gpu_action.isChecked(), self)
        if dialog.exec():
            self.apply_parameters(dialog.values())
        dialog.deleteLater()

    def apply_parameters(self, settings: Settings):
        """Keep the parameters for the next run; if they differ from those of the analysis shown, offer a restart."""
        self.preferences.setValue("settings", json.dumps(asdict(settings)))
        if self.result is not None and settings != self.result.settings and QtWidgets.QMessageBox.question(
                self, TITLE, "The parameters differ from those of the analysis shown. Restart the analysis now?") == \
                QtWidgets.QMessageBox.StandardButton.Yes:
            self.restart()

    def choose(self, name: str, value):
        """A choice in a tab's chooser (D195): the Stitching tab's Method (stitch_method; pattern contours:
        contour_stitching, D220) or the Registration tab's Calibration (calibration). Kept as the current parameter, so
        that the Parameters window shows it, and the analysis restarted at once, without asking, as when a parameter is
        changed and the restart accepted: from the stitching (an image folder's images read from the store), or for the
        calibration alone only the calibration redone (restart decides); a test run's images again, nothing saved
        (D194)."""
        self.preferences.setValue("settings", json.dumps(asdict(replace(self.settings(), **{name: value}))))
        self.restart()

    def load_images(self):
        """The Stitching tab's Load SEM images."""
        self.read_images(self.stitching_view)

    def read_images(self, tab):
        """Read the SEM images in the background, once for every tab (D198); shown in the tab whose Load SEM images
        asked for them, the others' SEM images box enabled, not ticked."""
        paths = self.result.image_paths
        self.log(f"=== Loading {len(paths)} SEM images")
        self.run("Loading SEM images", lambda log, progress: read_display_images(paths, progress),
                 lambda images: self.show_images(images, tab))

    def load_design(self):
        result = self.result
        self.log(f"=== Loading the design of {len(result.oas_paths)} tiles")
        self.run("Loading the design", lambda log, progress: read_design_images(result, progress), self.show_design)

    def load_contours(self):
        """The contours of the run shown: from the store where stored with the run's key (D193), else detected again."""
        result, cache_dir = self.result, self.cache_dir
        self.log(f"=== Loading the contours of {len(result.image_paths)} SEM images")
        pool = self.kept_helpers()
        self.run("Loading contours",
                 lambda log, progress: read_contours(result, progress, log, pool,
                                                     store_for(result.folder, cache_dir, log)),
                 self.show_contours)

    def show_contours(self, contours):
        self.contours = contours
        self.stitching_view.set_contours(contours)
        what = "L/S regions" if self.result.horizontal_ls else (
            "contours" if self.result.settings.pattern == "contours" else "contacts")
        self.status.set_idle(f"Contours of {len(contours.tile)} {what} loaded (Stitching tab: Detected and Refined "
                             f"contours" + (")" if what == "contours" else " and centres)"))

    def show_design(self, masks):
        self.design = masks
        self.stitching_view.set_design(masks)
        self.status.set_idle(f"Design of {sum(m is not None for m in masks)} tiles loaded (Stitching tab, "
                             f"Design pattern)")

    def measure_sizes(self, roi_width_nm: float):
        """Measure the contact sizes on the run's tiles in the background, then show them and save them with the
        result (a reopened folder shows them); a test run's are not saved (D194)."""
        result, cache_dir = self.result, self.cache_dir
        self.log(f"=== Measuring the contact sizes (ROI width {roi_width_nm:g} nm)")

        def work(log, progress):
            sizes = measure_contact_sizes(result, roi_width_nm,
                                          lambda done, total: progress(done / total, f"Measuring tile {done} of {total}"))
            log(f"Contact sizes of {len(sizes.sem)} contacts measured")
            if result.unsaved:
                return sizes
            progress(1.0, "Saving the result")
            try:
                saved = save_cache(replace(result, contact_sizes=sizes), cache_dir, backup=False)  # the same run
                log(f"Result saved with them: {saved}")
            except OSError as error:
                log(f"!! {error}")
            return sizes
        self.run("Measuring contact sizes", work, self.show_sizes)

    def edit_areas(self):
        """The Areas window (areas_dialog.py, D190). OK: the Registration tab shows the new areas, and they are saved
        with the run in the background (a reopened folder has them); a test run's are not saved (D194). A ticked area
        whose rectangle changed is calibrated again, after the saving (one job at a time). The SEM images the window
        read to the last are kept for the tabs, their boxes not ticked, and for the window opened again (D229)."""
        dialog = AreasDialog(self.result, self, self.images)
        accepted = dialog.exec()
        if self.images is None and dialog.sem.all_images() is not None:
            self.show_images(dialog.sem.all_images())
        if accepted:
            areas, cache_dir = dialog.areas(), self.cache_dir
            result = replace(self.result, areas=areas)  # the run to save, before the tab takes the areas
            said = f"{len(areas)} area(s) (Registration tab, Areas)"

            def work(log, progress):
                progress(0.0, "Saving the areas with the run")
                try:
                    log(f"{len(areas)} area(s) saved with the run: {save_cache(result, cache_dir, backup=False)}")
                except OSError as error:
                    log(f"!! {error}")
            if result.unsaved:
                self.status.set_idle(said)
            else:
                self.run("Saving the areas", work, lambda _: self.status.set_idle(said))
            self.registration_view.set_areas(areas)  # the run's areas too
        dialog.deleteLater()

    def fit_areas(self, areas: list):
        """Areas ticked in the Registration tab: the run's kind of calibration fitted on the contacts of each alone
        (release.analysis.calibrated_areas, D228), in the background; then shown there. Nothing is saved: the run's own
        calibration stays, and the areas are calibrated again when ticked in the run opened again."""
        result, view, names = self.result, self.registration_view, ", ".join(area.name for area in areas)
        self.log(f"=== Calibrating on their own the contacts of {names}")

        def show(fits):
            if view is self.registration_view:  # not drawn again meanwhile (GPU switched): the new tab has none ticked
                view.set_area_fits(areas, fits)
            self.status.set_idle(self.status.idle.text())  # the run's line, as before; the tab's summary has the result
        self.run("Calibrating the areas", lambda log, progress: calibrated_areas(result, areas, log, progress), show)

    def show_sizes(self, sizes):
        self.result.contact_sizes = sizes
        self.size_tab.show_sizes(sizes)
        self.status.set_idle(f"Contact sizes of {len(sizes.sem)} contacts measured (Contact size tab)")

    def set_size_tab(self, on: bool):
        """Show or hide the Contact size tab (remembered). Hidden, the shown result's tiles are let go (memory)."""
        self.preferences.setValue("contact_size_tab", "true" if on else "false")
        if self.result is None or self.failure is not None:  # a failed run measured no contact
            return
        if self.result.settings.pattern == "contours":  # it measures contacts; a contour run has patterns (D209)
            return
        if on:
            self._add_size_tab(self.result, self.gpu_action.isChecked())
            self.tabs.setCurrentWidget(self.size_tab)
        else:
            self.tabs.removeTab(self.tabs.indexOf(self.size_tab))
            self.size_tab.deleteLater()
            self.size_tab = None
            self._release_tiles()
        self.update_actions()

    def _add_size_tab(self, result, use_opengl: bool):
        self.size_tab = ContactSizeTab(result, use_opengl, self.measure_sizes, self.stack_action.isChecked(),
                                       lambda: self.read_images(self.size_tab))
        if self.images is not None:
            self.size_tab.set_images(self.images, show=False)
        self.tabs.addTab(self.size_tab, "L/S CD" if result.horizontal_ls else "Contact size")

    def set_stacked(self, on: bool):
        """View > Maps one above the other (remembered, D197): the maps of the tabs shown placed again at once, with
        everything set on them kept; nothing is run or read again."""
        self.preferences.setValue("maps_stacked", "true" if on else "false")
        if self.result is None or self.failure is not None:  # a failed run has only its Stitching tab
            return
        self.registration_view.set_stacked(on)
        if self.size_tab is not None:
            self.size_tab.set_stacked(on)

    def set_gpu(self, on: bool):
        self.preferences.setValue("use_opengl", "true" if on else "false")
        if self.result is not None:
            self.show_result(self.result, self.failure)  # draw again with the new choice

    def set_high_performance(self, on: bool):
        """Analysis > High-performance mode (remembered, D151): on, the worker processes are kept after a run for the
        next ones, with a warning of what that costs; off, the kept ones are ended."""
        self.preferences.setValue("high_performance", "true" if on else "false")
        if on:
            QtWidgets.QMessageBox.warning(self, TITLE, HIGH_PERFORMANCE_WARNING.format(workers=worker_count()))
        else:
            self.stop_helpers()

    def fill_gpu_menu(self):
        """Analysis > Contour stitching on: the CPU, or the first 1, 2, ... of this PC's GPUs (looked for when the
        menu opens: that starts CUDA). Without a usable GPU the menu says why."""
        names, problem = gpu_names()
        self.gpu_menu.clear()
        choices = [(0, "CPU only")] + [(n, f"{n} GPU{'s' if n > 1 else ''} ({', '.join(sorted(set(names[:n])))})")
                                       for n in range(1, len(names) + 1)]
        for count, text in choices:
            action = self.gpu_menu.addAction(text, lambda count=count: self.set_stitch_gpus(count))
            action.setCheckable(True)
            action.setChecked(count == min(self.stitch_gpus, len(names)))
            action.setEnabled(not self.busy)
        if not names:
            self.gpu_menu.addAction(f"No GPU to use: {problem}").setEnabled(False)

    def set_stitch_gpus(self, count: int):
        """Remember how many GPUs the stitching by contours and its design comparison use from the next run on (D214,
        D223)."""
        self.stitch_gpus = count
        self.preferences.setValue("stitch_gpus", count)

    def kept_helpers(self):
        """The worker processes for a run: in high-performance mode the kept ones (made at the first run that needs
        them; they start as the first tiles are handed to them); else None, and the run starts its own."""
        if not self.speed_action.isChecked():
            return None
        if self.helpers is None:
            self.helpers = helper_pool()
        return self.helpers

    def stop_helpers(self):
        """End the kept worker processes: each finishes the tile in hand, the tiles not started are dropped."""
        if self.helpers is not None:
            self.helpers.shutdown(wait=False, cancel_futures=True)
            self.helpers = None

    # --- updates (update.py) -----------------------------------------------------------------------
    def check_for_update(self, quiet: bool = True):
        """Look for a newer MaskReg in the background. quiet (at start): say nothing unless one is found; else also
        say that this one is the newest, or why the server could not be asked."""
        self.update_quiet = quiet
        self.update_action.setEnabled(False)
        self.update_check.start(self.update_source)

    def _update_checked(self, found):
        self.update_action.setEnabled(True)
        if found is None:
            self.log(f"Update check: MaskReg {__version__} is the newest")
            if not self.update_quiet:
                QtWidgets.QMessageBox.information(self, TITLE, f"MaskReg {__version__} is the newest version.")
            return
        self.log(f"Update check: MaskReg {found[0]} is available")
        self.update_found = found
        self.offer_update()

    def _update_check_failed(self, error: str):
        self.update_action.setEnabled(True)
        self.log(f"Update check failed: {error}")
        if not self.update_quiet:
            QtWidgets.QMessageBox.warning(self, TITLE, f"Could not look for updates:\n{error}")

    def offer_update(self):
        """Ask whether to install the newer MaskReg found. While a job runs, it is asked once the job is done; No:
        asked again at the next start."""
        if self.busy or self.update_found is None:
            return
        found, self.update_found = self.update_found, None
        if QtWidgets.QMessageBox.question(
                self, TITLE, f"MaskReg {found[0]} is available (this is MaskReg {__version__}).\n\nInstall it now? "
                f"MaskReg closes, installs it and starts again; the analysis shown is already saved.") == \
                QtWidgets.QMessageBox.StandardButton.Yes:
            self.install_update(found)

    def install_update(self, found):
        """Download the installer (status bar), then run it and quit: it installs over this MaskReg and starts the
        new one."""
        version, name, size = found
        source, folder = self.update_source, Path(tempfile.gettempdir(), "MaskReg update")
        self.log(f"=== Downloading MaskReg {version}")

        def work(log, progress):
            return download_setup(source, name, size, folder, lambda fraction: progress(fraction, "Downloading"))

        def downloaded(setup):
            self.log(f"Starting {setup}")
            run_setup(setup)
            self.close()
        self.run(f"Updating to MaskReg {version}", work, downloaded)

    def about(self):
        QtWidgets.QMessageBox.about(self, "About MaskReg", f"<b>MaskReg {__version__}</b> - mask registration "
                                    f"analyzer<br><br>Stitches the SEM tiles of a folder, compares every contact with "
                                    f"the design and reports the registration error, measured − design, after a "
                                    f"moving-window affine along the stripes or one RANSAC affine for the whole run."
                                    f"<br><br>Saved analyses: file format {FORMAT}, "
                                    f"analysis {ANALYSIS}.")

    # --- showing a result -------------------------------------------------------------------------
    def show_new_result(self, result):
        self.images = self.design = self.contours = None  # those of another result
        self.show_result(result)
        if not run_mark(result):  # Open recent opens the folder's saved run, which a test run (D194) or a run file is not
            self.remember_folder(result.folder)

    def show_images(self, images, tab=None):
        """The SEM images read (read_images) to every tab, shown in tab (D198)."""
        self.images = images
        views = [self.stitching_view] + ([self.registration_view] if self.failure is None else []) + \
            ([self.size_tab] if self.size_tab is not None else [])
        for view in views:
            view.set_images(images, show=view is tab)
        # by identity: a tab drawn again while they were read (GPU switched) is deleted, and Qt cannot be asked of it
        where = f" ({self.tabs.tabText(self.tabs.indexOf(tab))} tab, SEM images)" if any(v is tab for v in views) else ""
        self.status.set_idle(f"{len(images)} SEM images loaded{where}")

    def show_result(self, result, failure: AnalysisFailed | None = None):
        """failure: result is the partial result of that failed run: only its Stitching tab, with the tiles not
        measured."""
        self.status.set_idle("Drawing...")
        QtWidgets.QApplication.processEvents()
        use_opengl = self.gpu_action.isChecked()
        tabs = QtWidgets.QTabWidget()
        self.stitching_view = StitchingView(result, use_opengl, self.load_images, self.load_design,
                                            None if failure is None else failure.not_measured, self.load_contours,
                                            self.choose, self.align_by_hand, self.edit_pins)
        if self.images is not None:
            self.stitching_view.set_images(self.images)
        if self.design is not None:
            self.stitching_view.set_design(self.design)
        if self.contours is not None:
            self.stitching_view.set_contours(self.contours)
        tabs.addTab(self.stitching_view, "Stitching")
        self.tabs, self.size_tab = tabs, None
        if failure is None:
            self.registration_view = RegistrationView(result, use_opengl, self.edit_areas,
                                                      lambda calibration: self.choose("calibration", calibration),
                                                      self.stack_action.isChecked(),
                                                      lambda: self.read_images(self.registration_view), self.fit_areas)
            if self.images is not None:
                self.registration_view.set_images(self.images, show=False)
            tabs.addTab(self.registration_view, "Registration")
            if self.size_action.isChecked() and result.settings.pattern != "contours":  # contacts only (D209)
                self._add_size_tab(result, use_opengl)
            tabs.setCurrentIndex(1)
        self.setCentralWidget(tabs)
        self.result, self.failure = result, failure
        name, drawing = Path(result.folder).name, f"drawing on the {'GPU' if use_opengl else 'CPU'}"
        mark = run_mark(result)  # a test run is named so, in words (D194), a run opened from its file by it (D227)
        titled, said = (f"{name} - {mark}", f"{name}: {mark}, ") if mark else (name, f"{name}: ")
        if failure is None:
            self.setWindowTitle(f"{TITLE} - {titled}")
            features = ("L/S centres" if result.horizontal_ls else
                        "patterns" if result.settings.pattern == "contours" else "contacts")
            self.status.set_idle(said + ("not saved  |  " if result.unsaved else "") +
                                 f"{len(result.tile_ids)} tiles, {len(result.design_nm)} {features} "
                                 f"({result.kind} folder)  |  {drawing}" + run_note(result))
        elif failure.stitched_only:  # pattern contours: no further yet (D156)
            self.setWindowTitle(f"{TITLE} - {titled} - stitched only")
            self.status.set_idle(f"{said}{len(result.tile_ids)} images stitched by their contours, nothing saved  "
                                 f"|  {drawing}")
        else:
            self.setWindowTitle(f"{TITLE} - {titled} - analysis failed")
            self.status.set_idle(f"{said}ANALYSIS FAILED, nothing saved: {failure}  |  {drawing}")
        self.update_actions()

    # --- background jobs --------------------------------------------------------------------------
    def run(self, title: str, work, on_done):
        """work(log, progress) in the background; on_done(its return value) afterwards, in the GUI thread."""
        self.busy, self.on_done = True, on_done
        self.status.begin(title)
        self.update_actions()
        self.job.start(work)

    def _job_done(self, value):
        self.busy = False
        self.on_done(value)
        self.update_actions()
        self.offer_update()  # a newer MaskReg found while the job ran

    def _job_failed(self, text: str, error: Exception):
        self.busy = False
        stitched_only = isinstance(error, AnalysisFailed) and error.stitched_only  # nothing failed (D156)
        self.log(str(error) if stitched_only else text)
        if isinstance(error, BrokenProcessPool) and self.helpers is not None:  # a kept worker ended (D151)
            self.stop_helpers()
            self.log("!! The kept worker processes stopped working: the next run starts new ones")
        if isinstance(error, AnalysisFailed):  # stopped after the stitching: show what it found
            self.images = self.design = self.contours = None  # those of the result shown before
            self.show_result(error.result, error)
        else:
            self.status.set_idle("Failed - see View > Log")
        self.update_actions()
        last = text.strip().splitlines()[-1]  # "SomeError: message"; the log has the whole traceback
        if stitched_only:
            QtWidgets.QMessageBox.information(self, TITLE, message_text(str(error)))
        else:
            QtWidgets.QMessageBox.critical(self, TITLE, message_text(last.partition(": ")[2] or last))
        self.offer_update()

    def cancel_job(self):
        """The status bar's Cancel (D152): the job stops at its next progress report, once the tiles or file in hand
        are done; until then the button says so."""
        if self.busy:
            self.job.cancel()
            self.status.cancelling()

    def _job_cancelled(self):
        """The job stopped on Cancel: nothing of it is shown or saved; what was shown before stays."""
        self.busy = False
        self.folder = None if self.result is None else self.result.folder  # Restart analysis: the folder shown
        self.selection = None if self.result is None else images_of(self.result)  # and its test run's images
        text = f"{self.status.title}: cancelled"
        self.log(text)
        self.status.set_idle(text)
        self.update_actions()
        self.offer_update()

    def update_actions(self):
        self.actions["open"].setEnabled(not self.busy)
        self.actions["open_run"].setEnabled(not self.busy)
        self.recent_menu.menuAction().setEnabled(not self.busy)
        self.actions["ftp"].setEnabled(not self.busy)
        self.actions["restart"].setEnabled(not self.busy and self.folder is not None)
        self.actions["restart_images"].setEnabled(not self.busy and self.folder is not None)
        self.actions["test_run"].setEnabled(not self.busy)
        self.actions["whole_folder"].setEnabled(not self.busy and self.selection is not None)  # a test run's (D194)
        self.actions["parameters"].setEnabled(not self.busy)
        self.actions["contours"].setEnabled(not self.busy)
        self.size_action.setEnabled(not self.busy)
        self.speed_action.setEnabled(not self.busy)  # the kept workers are made or ended only between runs
        if self.size_tab is not None:
            self.size_tab.update_state(self.busy)
        if self.result is not None and self.failure is None:
            self.registration_view.area_button.setEnabled(not self.busy)  # saving them needs the job (edit_areas)
            self.registration_view.update_state(self.busy)  # the Calibration chooser (D195)
        if self.result is not None:
            self.stitching_view.update_state(self.busy)  # the Method chooser (D195)
            self.stitching_view.load_button.setEnabled(
                not self.busy and self.images is None and bool(self.result.image_paths))
            self.stitching_view.design_button.setEnabled(
                not self.busy and self.design is None and any(self.result.oas_paths))
            self.stitching_view.contours_button.setEnabled(
                not self.busy and self.contours is None and bool(self.result.image_paths))

    def log(self, text: str):
        self.log_view.add(text)

    def settings(self) -> Settings:
        """The parameters chosen last (the release's defaults for any not saved)."""
        try:
            saved = json.loads(self.preferences.value("settings", "") or "{}")
        except ValueError:
            saved = {}
        known = {f.name for f in fields(Settings)}  # in today's names (an unticked stitch_refined: refinement none)
        return replace(DEFAULTS, **{name: value for name, value in current_names(saved).items() if name in known})

    def closeEvent(self, event):
        if self.busy and QtWidgets.QMessageBox.question(self, TITLE, "Still working. Quit anyway?") != \
                QtWidgets.QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self.stop_helpers()
        event.accept()


NOT_SAVED = "not saved (the folder's saved run, if any, stays as it was)"  # said once per test run (D194)


def message_text(text: str) -> str:
    """Text that names a file, folder or version, for a message box: Qt would read an HTML tag in it as formatting, and
    load what it names (D227). Text without "<" is always shown as it is."""
    return html.escape(text, quote=False) if "<" in text else text


def part_text(images: int, total: int) -> str:
    """How a test run is named (D194): 'Test run: 84 of 2000 images'."""
    return f"Test run: {images} of {total} images"


def run_mark(result) -> str:
    """The name of a test run (part_text), of a run opened from its file (D227: 'run file first.npz') or of one made
    again from it; '' for the folder's own run."""
    if result.run_file:
        return f"run file {Path(result.run_file).name}"
    if result.part_of:
        return part_text(len(result.image_paths), result.part_of)
    return "run again from a run file" if result.unsaved else ""


def images_of(result) -> list[str] | None:
    """The image files a test run (D194) or a run opened from its file (D227) analysed, which its restart analyses
    again without saving; empty for contour CSVs (all of them again, not saved); None: the folder's own run."""
    return list(result.image_paths) if result.unsaved or result.run_file else None


def chosen_records(records: list, images: list[str]) -> list:
    """The records of these image files (a test run's, D194), in the image list's order."""
    chosen = set(images)
    return [r for r in records if str(r.image_path) in chosen]


def run_note(result) -> str:
    """The status bar's note on a run made by another analysis than this MaskReg's ("" for its own)."""
    if result.analysis < ANALYSIS:
        updates = "" if result.run_file else "; Analysis > Restart analysis updates it"  # a file is never updated (D227)
        return f"  |  OUTDATED: made by {made_by(result.version)}{updates}"
    if result.analysis > ANALYSIS:
        return f"  |  made by {made_by(result.version)}, newer than this MaskReg {__version__}"
    return ""


def main():
    """Start MaskReg; `maskreg <folder>` also opens that folder."""
    multiprocessing.freeze_support()  # packaged as MaskReg.exe, the tile-loading workers start through here
    style.setup()
    app = pg.mkQApp(APP)
    try:
        source, problem = installed_source(), ""
    except (configparser.Error, ValueError) as error:
        source, problem = None, f"!! {UPDATE_INI} cannot be read, so MaskReg does not look for updates: {error}"
    window = MaskRegWindow(update_source=source)
    window.show()
    if problem:
        window.log(problem)
    if source is not None:
        window.check_for_update()
    if len(sys.argv) > 1:
        window.open_folder(sys.argv[1])
    app.exec()


if __name__ == "__main__":
    main()
