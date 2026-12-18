# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The result the suspension app keeps: the last replay of each vehicle, and
the inputs that changed after it was computed.

A result is never dropped because an input changed.  It stays to look at
and is marked stale, with the changes that made it so; a new run of the
analysis replaces it.  A change back to the value the result was computed
with takes the mark away again.
"""

__all__ = [
    'ResultStore',
]


class ResultStore(object):
    """The last result of each vehicle, named by its stem."""

    def __init__(self):
        self._results = {}
        #: ``{stem: {key: (label, old, new)}}``: the inputs that differ
        #: from the ones the result was computed with.
        self._changes = {}

    def put(self, stem, out):
        """Keep ``out`` as the result of ``stem``; the result it replaces
        and its changes go."""
        self._results[stem] = out
        self._changes[stem] = {}

    def get(self, stem):
        """The result of ``stem``, or None."""
        return self._results.get(stem)

    def change(self, stem, key, label, old, new):
        """Note that the input ``key`` of ``stem`` changed from ``old`` to
        ``new``.  The first ``old`` of a key is the value the result was
        computed with; a change back to it removes the note.  A vehicle
        without a result takes no note.

        :param label: the name of the input in words
        """
        changes = self._changes.get(stem)
        if changes is None:
            return
        first = changes[key][1] if key in changes else old
        if first == new:
            changes.pop(key, None)
        else:
            changes[key] = (label, first, new)

    def compare(self, stem, before, now):
        """Note every input that differs between two states of the inputs
        (``{key: (label, value)}``)."""
        for key in sorted(set(before) | set(now)):
            label = (now.get(key) or before[key])[0]
            old = before[key][1] if key in before else "none"
            new = now[key][1] if key in now else "none"
            if old != new:
                self.change(stem, key, label, old, new)

    def stale(self, stem):
        """Whether the result of ``stem`` was computed with other inputs
        than the ones set now."""
        return bool(self._changes.get(stem))

    def describe(self, stem):
        """The changes since the result in words (empty: none)."""
        return "; ".join(f"{label} {old} -> {new}" for label, old, new
                         in self._changes.get(stem, {}).values())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
