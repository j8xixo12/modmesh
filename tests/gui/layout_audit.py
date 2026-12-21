# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The faults of the layout of a window that a user sees and a test of single
widgets does not: a control cut off by its parent or by the window, a text
that does not fit its control, and two controls on the same place.

:func:`layout_problems` lists them for the window as it is, so a test can
ask for none at each window size it supports.
"""

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea,
                               QAbstractSlider, QAbstractSpinBox, QComboBox,
                               QLabel, QLineEdit, QMenu, QMenuBar, QScrollBar,
                               QTabBar, QWidget)

#: The controls a user reads or works.
CONTROLS = (QAbstractButton, QAbstractSlider, QAbstractSpinBox, QComboBox,
            QLabel, QLineEdit)
#: The parts of these are theirs to lay out, not controls of the window.
COMPOSITES = (QAbstractSpinBox, QComboBox, QScrollBar, QTabBar, QMenu,
              QMenuBar)
#: A widget is cut, or two overlap, by more than this many pixels.
SLACK = 2


def describe(widget):
    """A widget in words: its class and its text or its name."""
    text = widget.objectName()
    for attr in ('text', 'currentText', 'title'):
        if hasattr(widget, attr):
            value = getattr(widget, attr)()
            if value:
                text = value
                break
    return f"{type(widget).__name__} {str(text)[:40]!r}"


def _rect(widget, window):
    return QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())


def _scrolls(widget, window):
    """Whether ``widget`` is content of a scroll area: the user brings it
    into sight, so it may be cut."""
    parent = widget.parentWidget()
    while parent is not None and parent is not window:
        grand = parent.parentWidget()
        if isinstance(grand, QAbstractScrollArea) \
                and parent is grand.viewport():
            return True
        parent = grand
    return False


def controls(window, more=()):
    """The visible controls of ``window``: the :data:`CONTROLS`, and the
    widgets of the types ``more`` (the plots and the views of an app)."""
    found = []
    for widget in window.findChildren(QWidget):
        if not widget.isVisible() \
                or not isinstance(widget, CONTROLS + tuple(more)):
            continue
        if widget.objectName().startswith('qt_'):
            continue
        parent = widget.parentWidget()
        while parent is not None and not isinstance(parent, COMPOSITES):
            parent = parent.parentWidget()
        if parent is None:
            found.append(widget)
    return found


def layout_problems(window, more=(), least=None):
    """The faults of the layout of ``window`` as it is now.

    :param more: widget types to check beside the :data:`CONTROLS`
    :param least: ``{type: (width, height)}``: the least size of the
        widgets of a type that still shows their content
    :return: a list of sentences, empty for a sound layout
    """
    problems = []
    inside = QRect(QPoint(0, 0), window.size())
    checked = []
    for widget in controls(window, more):
        if _scrolls(widget, window):
            continue
        name = describe(widget)
        rect = _rect(widget, window)
        checked.append((widget, rect, name))
        # Cut off by the window or by a parent.
        clip = QRect(inside)
        parent = widget.parentWidget()
        while parent is not None and parent is not window:
            clip = clip.intersected(_rect(parent, window))
            parent = parent.parentWidget()
        seen = rect.intersected(clip)
        if seen.width() < rect.width() - SLACK \
                or seen.height() < rect.height() - SLACK:
            problems.append(
                f"{name} is cut off: {rect.width()} x {rect.height()} at "
                f"({rect.x()}, {rect.y()}), {seen.width()} x "
                f"{seen.height()} of it in sight")
        # A text that does not fit.
        if isinstance(widget, QAbstractButton) and widget.text() \
                and widget.width() < widget.sizeHint().width() - SLACK:
            problems.append(
                f"{name}: its text needs {widget.sizeHint().width()} "
                f"pixels, it has {widget.width()}")
        if isinstance(widget, QLabel) and widget.text() \
                and widget.pixmap().isNull():
            if widget.wordWrap():
                need = widget.heightForWidth(widget.width())
                if need > widget.height() + SLACK:
                    problems.append(
                        f"{name}: its text needs {need} pixels of "
                        f"height, it has {widget.height()}")
            else:
                # An eliding label asks for the width of its full text.
                need = QLabel.sizeHint(widget).width()
                if widget.width() < need - SLACK:
                    problems.append(f"{name}: its text needs {need} pixels, "
                                    f"it has {widget.width()}")
        for kind, (width, height) in (least or {}).items():
            if isinstance(widget, kind) and (
                    widget.width() < width or widget.height() < height):
                problems.append(
                    f"{name} is {widget.width()} x {widget.height()}, "
                    f"under the {width} x {height} that shows its content")
    # Two controls on one place.
    for at, (one, rect, name) in enumerate(checked):
        if one.property('overlay'):
            continue
        for other, other_rect, other_name in checked[at + 1:]:
            if other.property('overlay') or one.isAncestorOf(other) \
                    or other.isAncestorOf(one):
                continue
            shared = rect.intersected(other_rect)
            if shared.width() > SLACK and shared.height() > SLACK:
                problems.append(f"{name} and {other_name} overlap by "
                                f"{shared.width()} x {shared.height()}")
    return problems

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
