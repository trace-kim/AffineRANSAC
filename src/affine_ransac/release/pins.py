"""Pins (docs/SPEC.md D196): alignment by hand on the Stitching tab, a safety net for a few images that the stitching
placed a whole pitch off (on a repeating array every whole-pitch position pairs as well, and the stitching takes the
one nearest the stage position).

A pin is an image, named by its file (a test run holds part of the folder, so the images' indices differ between
runs), an offset in nm from its stage position, and a scope: the image alone, or the image and the images measured
after it in its stripe. Before the SEM stitching every image a pin covers starts from its stage position moved by
the offset (the SEM side only; the design never moves); every stitching method then runs as it does, so the hand
chooses the pitch and the fit still gives the fine position (release.analysis.stitch_pinned).

Saved with the run (its info, cache.run_arrays) and kept by every restart of the same folder, as the areas are."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pin:
    image: str                      # the image's file name, e.g. CD000123.jpg
    offset_nm: tuple[float, float]  # where the stitching starts the image from, from its stage position, mask nm
    rest_of_stripe: bool = False    # also every image measured after it in its stripe


def with_pin(pins: list[Pin], pin: Pin) -> list[Pin]:
    """The pins with this one added; it replaces a pin of the same image, in its place."""
    if any(p.image == pin.image for p in pins):
        return [pin if p.image == pin.image else p for p in pins]
    return list(pins) + [pin]


def pin_sources(pins: list[Pin], names: list[str], stripe: np.ndarray, order: np.ndarray) -> np.ndarray:
    """(n_images,) per image the pin (index into pins) its stitching starts from; -1: none. An image takes its own pin;
    else the pin of the image nearest before it in its stripe whose scope is the rest of the stripe; else none.
    names: each image's file name; stripe: each image's stripe; order: the measurement order (file numbers). A pin
    whose image is not among the names covers nothing."""
    source = np.full(len(names), -1)
    at = {name: k for k, name in enumerate(names)}
    pinned = {at[p.image]: n for n, p in enumerate(pins) if p.image in at}
    for k in sorted(pinned, key=lambda k: order[k]):  # in measurement order: a later pin takes the images after it
        if pins[pinned[k]].rest_of_stripe:
            source[(stripe == stripe[k]) & (order > order[k])] = pinned[k]
    for k, n in pinned.items():
        source[k] = n
    return source


def pin_offsets(pins: list[Pin], source: np.ndarray) -> np.ndarray:
    """(n_images, 2) the offset each image's stitching starts from (pin_sources), nm; 0 where no pin covers it."""
    offsets = np.zeros((len(source), 2))
    covered = source >= 0
    if covered.any():
        offsets[covered] = np.array([pins[n].offset_nm for n in source[covered]], dtype=float)
    return offsets


def offset_text(offset_nm) -> str:
    """An offset in words: '(+80.0, +0.0) nm'."""
    return f"({offset_nm[0]:+.1f}, {offset_nm[1]:+.1f}) nm"


def cover_text(pin: Pin, covered: int, stripe: int | None) -> str:
    """What a pin covers in a run, in words. covered: the images whose stitching starts from it (pin_sources), its own
    included; stripe: its image's stripe (numbered from 0), None if its image is not in the run."""
    if stripe is None:
        return "not in this run: kept, not applied"
    if not pin.rest_of_stripe:
        return "this image"
    after = covered - 1
    return f"this image and the {after} image{'' if after == 1 else 's'} measured after it in stripe {stripe + 1}"


def pins_to_list(pins: list[Pin]) -> list[dict]:
    """The pins as plain values (the run file's info)."""
    return [{"image": p.image, "x_nm": p.offset_nm[0], "y_nm": p.offset_nm[1], "rest_of_stripe": p.rest_of_stripe}
            for p in pins]


def pins_from_list(values: list[dict]) -> list[Pin]:
    """The pins from pins_to_list. Raises ValueError for anything else."""
    try:
        return [Pin(str(v["image"]), (float(v["x_nm"]), float(v["y_nm"])), bool(v["rest_of_stripe"])) for v in values]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"not a list of pins ({type(error).__name__}: {error})") from error
