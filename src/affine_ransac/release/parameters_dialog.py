"""Analysis > Parameters... of MaskReg (docs/SPEC.md D77, D136): the research app's settings dialog with a row on
top to save the parameters under a name the user chooses and load them again, since datasets need different
parameters. The parameters are shown in sections, in the order the analysis runs (SECTIONS, D147): those set for most
datasets open, the others folded away.

The sets are kept in the preferences ("parameter_sets": JSON, name -> {parameter: value}), beside the parameters
chosen last ("settings"). A set holds every parameter a user can change (USER_PARAMETERS), those of both kinds of
folder, whichever kind the dialog shows. Loading puts a set in the dialog, and OK uses it as any change would. A
parameter the set does not have (added to MaskReg after the set was saved) takes its default. The settings users
cannot change keep their values.

DRAC's examples (D203) follow the user's sets in the list: the workflows to start from of the contour extraction
project DRAC_Delta (its workflow.PRESETS), each as MaskReg's contour detection parameters (EXAMPLES). Loading one
changes those parameters only; it cannot be deleted, nor saved over (Save as... another name keeps it as a set).
"""

import json
from dataclasses import replace

from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.analysis import CONTOUR_SETTINGS, Settings, current_names
from affine_ransac.app import SettingsDialog, set_editor_value
from affine_ransac.release import style
from affine_ransac.release.analysis import DEFAULTS, PARAMETERS

USER_PARAMETERS = list(dict.fromkeys(PARAMETERS["images"] + PARAMETERS["contour CSV"]))  # both kinds of folder
CONTOUR_DETECTION = ("pattern",) + CONTOUR_SETTINGS + ("canny_high", "canny_low_ratio", "min_length_px",
                                                      "inner_contours", "inner_from_design", "edges_before_denoise",
                                                      "max_edge_noise_px", "smooth_window")
# The dialog's sections, in the order the analysis runs (D147): (title, parameters, folded when it opens). Advanced:
# those set once with enough margin (e.g. the largest offsets the SEM's stage gives) or rarely needed (user). A
# folded section opens anyway when one of its parameters differs from its default: a changed value is never hidden.
SECTIONS = (("Stitching", ("stitch_method", "contour_stitching", "overlap_tolerance_nm"), False),
            ("In-image correction", ("in_image_correction",), False),
            ("Registration", ("calibration", "moving_window_um", "moving_step_um", "moving_window_per_stripe"), False),
            ("Contour detection", CONTOUR_DETECTION, True),
            ("Advanced", ("max_match_nm", "coarse_search_px", "outlier_factor", "min_matched", "design_max_match_nm",
                          "design_search_nm", "design_tolerance_nm", "corner_margin_nm", "piece_nm",
                          "min_match_fraction",
                          "realign", "tile_margin_nm", "in_image_order", "group_radius_nm", "row_gap_nm"), True))
DRAC = "DRAC: "  # the start of an example's name in the list
# DRAC's examples (D203): name -> (what it is for, its contour detection parameters that differ from DRAC's defaults).
# DRAC's defaults are MaskReg's (DEFAULTS) but detection otsu, with what MaskReg adds to them off (example_values).
EXAMPLES = {
    "Contact holes": (
        "Holes darker than the background, whole ones only: Otsu's threshold, each edge half-way up to its bright "
        "band. The place to start.", dict(pattern="contacts")),
    "Contact holes by their bright band": (
        "Holes no darker than the background, known by the bright band around them: everything but the band, the "
        "dented regions (background pinched off between bands) left out.",
        dict(pattern="contacts", detection="band", min_solidity=0.9)),
    "Holes without a bright band": (
        "Dark holes on a plain background: each edge where the image crosses the threshold's grey level, one level "
        "for the whole image.", dict(pattern="contacts", refinement="threshold")),
    "Any pattern": (
        "Lines, spaces, pads, anything: every region's whole boundary, its holes' too, open where the region runs out "
        "of the image.", dict(pattern="contours")),
    "Small features (upscaled)": (
        "Features only a few pixels across: the image upscaled 4 times first, for a finer outline; each edge at the "
        "threshold's grey level.", dict(pattern="contours", upscale=4, min_area_px=5, refinement="threshold")),
    "Noisy image": (
        "Few frames, low dose: the regions found in a strongly denoised image (median, then non-local means), their "
        "edges refined on the image before it, so that the denoising cannot move them, then smoothed.",
        dict(pattern="contours", denoise="median + non-local means", nlm_h=15.0, edges_before_denoise=True,
             smooth_window=9)),
    "Uneven background": (
        "Brightness that varies across the image (charging, shading): the background flattened first, so that one "
        "threshold fits the whole image.", dict(pattern="contours", background_px=60.0)),
    "Edges without a threshold (Canny)": (
        "No grey level divides the pattern from the background: the lines of steepest change followed, each point "
        "where the gradient peaks (Canny, Devernay), then smoothed. A bright band gives two contours.",
        dict(pattern="contours", detection="canny", detection_blur_px=2.0, refinement="none", smooth_window=9)),
}

YES = QtWidgets.QMessageBox.StandardButton.Yes


def read_sets(preferences: QtCore.QSettings) -> dict[str, dict]:
    """The saved sets by name ({} if none, or if they cannot be read)."""
    try:
        sets = json.loads(preferences.value("parameter_sets", "") or "{}")
    except ValueError:
        return {}
    return sets if isinstance(sets, dict) else {}


def write_sets(preferences: QtCore.QSettings, sets: dict[str, dict]):
    preferences.setValue("parameter_sets", json.dumps(sets))


def stored(settings: Settings) -> dict:
    """What a set keeps of the settings: every parameter a user can change."""
    return {name: getattr(settings, name) for name in USER_PARAMETERS}


def changed(settings: Settings, names: list[str]) -> bool:
    """Whether any of these parameters differs from its default."""
    return any(getattr(settings, name) != getattr(DEFAULTS, name) for name in names)


def loaded(settings: Settings, values: dict) -> Settings:
    """The settings with a set's parameters, read in today's names; one the set does not have takes its default."""
    values = current_names(values)
    return replace(settings, **{name: values.get(name, getattr(DEFAULTS, name)) for name in USER_PARAMETERS})


def example_values(name: str) -> dict:
    """Every contour detection parameter of DRAC's example `name` (EXAMPLES, without DRAC in front). The limit on the
    edge noise, on by default in MaskReg (D212), is off: DRAC has none."""
    return {**{parameter: getattr(DEFAULTS, parameter) for parameter in CONTOUR_DETECTION}, "detection": "otsu",
            "max_edge_noise_px": 0.0, **EXAMPLES[name][1]}


class ParametersDialog(SettingsDialog):
    """The parameters `names` of `settings`, with the saved sets on top, DRAC's examples after them: Load, Save as...,
    Delete."""

    def __init__(self, settings: Settings, names: list[str], preferences: QtCore.QSettings, parent=None):
        sections = [(title, section, folded and not changed(settings, [name for name in section if name in names]))
                    for title, section, folded in SECTIONS]
        super().__init__(settings, "", parent, names, sections)
        self.setWindowTitle("Parameters")
        self.preferences = preferences
        self.saved = QtWidgets.QComboBox(minimumWidth=260)
        self.load_button = QtWidgets.QPushButton("Load")
        self.save_button = QtWidgets.QPushButton("Save as...")
        self.delete_button = QtWidgets.QPushButton("Delete")
        self.note = QtWidgets.QLabel()
        self.note.setStyleSheet(f"color: {style.MUTED}")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Saved parameters"))
        row.addWidget(self.saved)
        for button, slot in ((self.load_button, self.load), (self.save_button, self.save),
                             (self.delete_button, self.delete)):
            button.setAutoDefault(False)  # Enter in a value still means OK
            button.clicked.connect(slot)
            row.addWidget(button)
        row.addWidget(self.note, 1)
        self.layout().insertLayout(0, row)
        self.saved.currentTextChanged.connect(self.chosen)

        # Open on the set the parameters in use come from, if they are one's.
        in_use = [name for name, values in read_sets(preferences).items() if loaded(settings, values) == settings]
        self.fill(min(in_use, key=str.casefold) if in_use else None)
        if in_use:
            self.note.setText(f"The parameters in use are '{self.saved.currentText()}'")

    def fill(self, chosen: str | None):
        """List the saved sets by name, then DRAC's examples (each with what it is for as its tooltip), `chosen`
        selected (None: the first)."""
        names = sorted(read_sets(self.preferences), key=str.casefold)
        self.saved.clear()
        self.saved.addItems(names)
        if names:
            self.saved.insertSeparator(len(names))
        for name, (purpose, _) in EXAMPLES.items():
            self.saved.addItem(DRAC + name)
            self.saved.setItemData(self.saved.count() - 1, purpose, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.saved.setCurrentIndex(max(self.saved.findText(chosen), 0) if chosen else 0)
        self.chosen(self.saved.currentText())

    def chosen(self, name: str):
        """Delete only the user's own sets."""
        self.delete_button.setEnabled(name in read_sets(self.preferences))

    def load(self):
        """Put the chosen set in the dialog: OK uses it, Cancel does not. An example of DRAC's changes the contour
        detection parameters only."""
        name = self.saved.currentText()
        if name.startswith(DRAC) and name[len(DRAC):] in EXAMPLES:
            self.settings = replace(self.values(), **example_values(name[len(DRAC):]))
            self.note.setText(f"'{name}' loaded, the contour detection parameters only: OK uses them")
        else:
            self.settings = loaded(self.settings, read_sets(self.preferences)[name])
            self.note.setText(f"'{name}' loaded: OK uses these parameters")
        for parameter, widget in self.editors.items():
            set_editor_value(widget, getattr(self.settings, parameter))

    def save(self):
        """Save the parameters in the dialog under the name the user types; an existing name only if they agree; an
        example's name never."""
        sets = read_sets(self.preferences)
        proposed = self.saved.currentText() if self.saved.currentText() in sets else ""
        name, ok = QtWidgets.QInputDialog.getText(self, "Save parameters", "Name:", text=proposed)
        name = name.strip()
        if not ok or not name:
            return
        if name.startswith(DRAC):
            self.note.setText(f"Names beginning with '{DRAC}' are DRAC's examples: choose another name")
            return
        if name in sets and QtWidgets.QMessageBox.question(
                self, "Save parameters", f"Replace the saved parameters '{name}'?") != YES:
            return
        sets[name] = stored(self.values())
        write_sets(self.preferences, sets)
        self.fill(name)
        self.note.setText(f"Saved as '{name}'")

    def delete(self):
        name = self.saved.currentText()
        if QtWidgets.QMessageBox.question(self, "Delete parameters", f"Delete the saved parameters '{name}'?") != YES:
            return
        sets = read_sets(self.preferences)
        sets.pop(name, None)
        write_sets(self.preferences, sets)
        self.fill(None)
        self.note.setText(f"'{name}' deleted")
