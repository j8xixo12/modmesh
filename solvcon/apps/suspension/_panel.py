# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The docked panels of the suspension app: the model tree, the properties of
the picked item, and the warnings.

The panels hold no state of the analysis.  They show what the session holds
and report what the user asks for through callbacks the app sets.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHeaderView, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

__all__ = [
    'ModelTree',
    'PropertyPanel',
    'WarningList',
]

#: The tree item role that holds the item name.
NAME_ROLE = Qt.UserRole


class ModelTree(QWidget):
    """The picked vehicle: its data and the parts of the corner of each
    axle.  Two axles have items of the same name, so an item is named by
    its group and its name.

    :ivar selected: Called with ``(group, name, properties)`` when an item
        is picked, when set.
    :ivar save_clicked: Called when "Save changes" is clicked, when set.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected = None
        self.save_clicked = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.file_label = QLabel("")
        self.file_label.setWordWrap(True)
        self.save_button = QPushButton("Save changes")
        self.save_button.setToolTip("Write the changes kept in this "
                                    "session to the files of the vehicle")
        self.save_button.clicked.connect(
            lambda: self.save_clicked() if self.save_clicked else None)
        self.dirty_label = QLabel("")
        self.dirty_label.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a component...")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_tree)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        layout.addWidget(self.file_label)
        layout.addWidget(self.save_button)
        layout.addWidget(self.dirty_label)
        layout.addWidget(self.search)
        self.search_empty = QLabel("No matching components")
        self.search_empty.setWordWrap(True)
        self.search_empty.hide()
        layout.addWidget(self.search_empty)
        layout.addWidget(self.tree, 1)
        self._items = {}
        self._properties = {}
        self._expanded_before_search = None

    def _filter_tree(self, text):
        query = text.strip().casefold()
        if query and self._expanded_before_search is None:
            self._expanded_before_search = {
                self.tree.topLevelItem(i).text(0):
                self.tree.topLevelItem(i).isExpanded()
                for i in range(self.tree.topLevelItemCount())}
        matches = False
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            group_match = query in group.text(0).casefold()
            visible = group_match
            for child_index in range(group.childCount()):
                child = group.child(child_index)
                match = group_match or query in child.text(0).casefold()
                child.setHidden(not match)
                visible = visible or match
            group.setHidden(not visible)
            matches = matches or visible
            if query and visible:
                group.setExpanded(True)
            elif not query and self._expanded_before_search is not None:
                group.setExpanded(self._expanded_before_search.get(
                    group.text(0), True))
        if not query:
            self._expanded_before_search = None
        self.search_empty.setVisible(bool(query) and not matches)

    def show_outline(self, outline, title, tip=""):
        """Fill the tree from :meth:`SuspensionSession.outline`; the picked
        item stays picked when it is still there."""
        self.file_label.setText(title)
        self.file_label.setToolTip(tip)
        picked = self.current()
        expanded = {self.tree.topLevelItem(i).text(0):
                    self.tree.topLevelItem(i).isExpanded()
                    for i in range(self.tree.topLevelItemCount())}
        scroll = self.tree.verticalScrollBar().value()
        self.tree.blockSignals(True)
        self.tree.clear()
        self._items = {}
        self._properties = {}
        for group, entries in outline:
            top = QTreeWidgetItem([group])
            self.tree.addTopLevelItem(top)
            for name, props in entries:
                item = QTreeWidgetItem([name])
                item.setData(0, NAME_ROLE, name)
                top.addChild(item)
                self._items[(group, name)] = item
                self._properties[(group, name)] = props
            top.setExpanded(expanded.get(group, True))
        if picked in self._items:
            self.tree.setCurrentItem(self._items[picked])
        self.tree.blockSignals(False)
        self._filter_tree(self.search.text())
        self.tree.verticalScrollBar().setValue(scroll)

    def names(self):
        """``[(group, name)]`` of the items."""
        return list(self._items)

    def select(self, group, name):
        """Select an item; return whether it exists."""
        item = self._items.get((group, name))
        if item is None:
            return False
        if item.isHidden() or item.parent().isHidden():
            self.search.clear()
        self.tree.setCurrentItem(item)
        return True

    def current(self):
        """``(group, name)`` of the picked item, or None."""
        item = self.tree.currentItem()
        if item is None or item.parent() is None:
            return None
        return item.parent().text(0), item.data(0, NAME_ROLE)

    def _on_selection(self):
        picked = self.current()
        if picked is None or self.selected is None:
            return
        self.selected(*picked, self._properties[picked])


class PropertyPanel(QWidget):
    """The values of the picked item of the model tree: the file values
    (editable) and then the derived ones.

    :ivar edited: Called with ``(path, text)`` when a file value is
        changed, when set.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.edited = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel("(pick an item in the model tree)")
        self.title.setWordWrap(True)
        self.table = QTreeWidget()
        self.table.setColumnCount(3)
        self.table.setHeaderLabels(["property", "value", "unit"])
        self.table.setToolTip("Double-click a file value to change it")
        self.table.itemChanged.connect(self._on_item_changed)
        self.edit_status = QLabel("")
        self.edit_status.setWordWrap(True)
        self.table.setRootIsDecorated(False)
        self.table.header().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        layout.addWidget(self.title)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.edit_status)

    def show_properties(self, title, props, editable=()):
        """Show the model file values of an item (``editable``: ``(label,
        path, unit, text)``, the value cell editable) and then its derived
        properties (``props``: ``(label, text)``, read only)."""
        self.title.setText(title)
        self.table.blockSignals(True)
        self.table.clear()
        for label, path, unit, text in editable:
            item = QTreeWidgetItem([label, text, unit])
            item.setFlags(item.flags() | Qt.ItemIsEditable)
            item.setData(1, Qt.UserRole, path)
            item.setToolTip(1, "file value: double-click to change")
            self.table.addTopLevelItem(item)
        for key, text in props:
            item = QTreeWidgetItem([key, text, ""])
            item.setForeground(0, Qt.gray)
            item.setForeground(1, Qt.gray)
            self.table.addTopLevelItem(item)
        self.table.blockSignals(False)

    def property_rows(self):
        return [(self.table.topLevelItem(it).text(0),
                 self.table.topLevelItem(it).text(1))
                for it in range(self.table.topLevelItemCount())]

    def edit_property(self, label, text):
        """Change the value of an editable row as a user does (for
        scripts)."""
        for it in range(self.table.topLevelItemCount()):
            item = self.table.topLevelItem(it)
            if item.text(0) == label and item.data(1, Qt.UserRole):
                item.setText(1, text)
                return
        raise KeyError(f"no editable property {label!r}")

    def _on_item_changed(self, item, column):
        path = item.data(1, Qt.UserRole)
        if 1 == column and path and self.edited is not None:
            self.edited(tuple(path), item.text(1))


class WarningList(QListWidget):
    """The warnings of the last analysis, the newest run only."""

    entries_changed = Signal(int, int)

    MARKS = {'error': "ERROR", 'warning': "WARNING", 'info': "info"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrap(True)
        self._show_info = False

    def show_info(self, visible):
        """Include informational messages with warnings and errors."""
        self._show_info = visible
        for index in range(self.count()):
            item = self.item(index)
            item.setHidden(not visible and item.data(Qt.UserRole) == 'info')

    def show_entries(self, entries):
        self.clear()
        for entry in entries:
            mark = self.MARKS.get(entry['level'], entry['level'])
            joint = entry.get('joint')
            where = f" [{joint}]" if joint else ""
            item = QListWidgetItem(f"{mark}{where}: {entry['message']}")
            item.setData(Qt.UserRole, entry['level'])
            if entry['level'] == 'error':
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.addItem(item)
        self.show_info(self._show_info)
        problems = sum(entry['level'] in ('warning', 'error')
                       for entry in entries)
        self.entries_changed.emit(len(entries), problems)

    def texts(self):
        return [self.item(it).text() for it in range(self.count())]

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
