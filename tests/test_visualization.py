"""Tests for the planar half-angle chords."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spinor_viz.visualization import plot_planar_chord_panel, plot_planar_chords_combined

COS, SIN = r"$2\cos\frac{\vartheta}{2}$", r"$2\sin\frac{\vartheta}{2}$"


def drawn_chords(ax):
    """For each colored chord, its signed length: negative if it is dashed."""
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    chords = {}
    for line in ax.lines:
        if line.get_color() in cycle[:2]:
            (x0, x1), (y0, y1) = line.get_data()
            sign = -1 if line.get_linestyle() == "--" else 1
            chords[cycle.index(line.get_color())] = sign * np.hypot(x1 - x0, y1 - y0)
    return chords[0], chords[1]


@pytest.mark.parametrize("degrees", [10, 50, 130, 190, 230, 350, 400, 590, 700])
def test_chords_have_the_signs_of_the_half_angle(degrees):
    """Dashed means negative, over the whole period of 720 degrees."""
    angle = np.deg2rad(degrees)
    ax = plot_planar_chord_panel(angle)
    np.testing.assert_allclose(drawn_chords(ax), [2 * np.cos(angle / 2), 2 * np.sin(angle / 2)], atol=1e-12)
    plt.close(ax.figure)


@pytest.mark.parametrize("degrees", [50, 120])
def test_labels_of_both_panels_match_the_drawing(degrees):
    """Half a turn later the first chord is -2 sin(ϑ/2), and the second is 2 cos(ϑ/2)."""
    theta = np.deg2rad(degrees)
    fig, axes = plot_planar_chords_combined(theta)
    values = {COS: 2 * np.cos(theta / 2), SIN: 2 * np.sin(theta / 2), SIN.replace("$2", "$-2"): -2 * np.sin(theta / 2)}
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax in axes:
        labels = {t.get_color(): values[t.get_text()] for t in ax.texts if t.get_color() in cycle[:2]}
        np.testing.assert_allclose(drawn_chords(ax), [labels[cycle[0]], labels[cycle[1]]], atol=1e-12)
    plt.close(fig)
