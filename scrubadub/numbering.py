"""Scoped, shared numbering for :class:`scrubadub.post_processors.FilthReplacer`.

The built-in :class:`~scrubadub.post_processors.FilthReplacer` keeps a single
process-wide lookup table that maps ``(filth_type, lower-cased text)`` pairs to
numbers.  That means unrelated documents (or unrelated groups of reports) can
influence the numbers that each other receives.

:class:`NumberingScope` is an independent numbering table.  Pass the same scope
instance to :meth:`scrubadub.Scrubber.clean` and
:meth:`scrubadub.Scrubber.clean_documents` via ``numbering=scope`` and every
cleaning call that uses that scope continues the numbering where the previous
successful call left off.  Each scope (and the legacy class-level lookup) has
its own counters, so they never allocate numbers from each other's tables.

Numbers are only committed when a whole cleaning call succeeds.  While a call
is in progress its tentative numbers are kept in a private transaction and are
not visible through :meth:`NumberingScope.lookup`; if the call raises, the
transaction is discarded and none of its numbers are consumed.
"""

import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Tuple

NumberingKey = Tuple[str, str]


class _NumberingTransaction:
    """The tentative numbering plan for a single cleaning call.

    The plan starts as a snapshot of the committed scope table and is extended
    with the new ``(filth_type, text)`` keys encountered by this call, in the
    prescribed document/position order.  The :class:`FilthReplacer` reads the
    numbers from this transaction while the post-processors run.
    """

    def __init__(self, scope: "NumberingScope"):
        self._scope = scope
        with scope._state_lock:
            self._plan: Dict[NumberingKey, int] = dict(scope._numbers)
            self._next_number: Dict[str, int] = dict(scope._next_number)

    def reserve(self, filth_type: str, text: str) -> int:
        """Reserve (or reuse) the number for ``(filth_type, text.lower())``.

        Keys are reserved in the order that the filth sub-hits are sorted for a
        cleaning call, which is what gives the numbering its deterministic
        order.  Repeated identical keys within the call share one number.
        """
        key = (filth_type, text.lower())
        if key not in self._plan:
            number = self._next_number.get(filth_type, 0)
            self._plan[key] = number
            self._next_number[filth_type] = number + 1
        return self._plan[key]

    def number_for(self, filth_type: str, text: str) -> int:
        """Return the number previously reserved for a filth sub-hit."""
        return self._plan[(filth_type, text.lower())]

    def commit(self) -> None:
        """Publish the tentative plan to the scope's committed table."""
        with self._scope._state_lock:
            self._scope._numbers.update(self._plan)
            self._scope._next_number.update(self._next_number)


class NumberingScope:
    """An independent, thread-safe numbering table shared between cleanings.

    Create one scope per group of reports that should share replacement
    numbers and pass the same object to every cleaning call of that group::

        import scrubadub
        from scrubadub.post_processors import FilthReplacer

        scope = scrubadub.NumberingScope()
        scrubber = scrubadub.Scrubber(post_processor_list=[
            FilthReplacer(include_type=True, include_count=True, include_hash=False),
        ])

        scrubber.clean("Contact me at joe@example.com", numbering=scope)
        # 'Contact me at EMAIL-0'
        scrubber.clean("Ask joe@example.com or jane@example.com", numbering=scope)
        # 'Ask EMAIL-0 or EMAIL-1'

    Each ``Filth.type`` is numbered independently starting at ``0``; two
    filths of the same type whose ``text.lower()`` is equal receive the same
    number.  The scope's table is completely separate from the legacy
    ``FilthReplacer.typed_lookup`` class-level table.
    """

    def __init__(self):
        # Protects the committed number tables.  ``lookup`` only takes this
        # lock, so it never waits for a (potentially blocked) cleaning call
        # that holds the call-serialisation lock.
        self._state_lock = threading.RLock()
        # Serialises whole cleaning calls that share this scope.  Holding it
        # for the duration of a call makes successful calls on one scope
        # equivalent to some serial order, with calls that return first
        # committed before calls that started later.  Different scopes have
        # different locks and so never block each other.
        self._call_lock = threading.Lock()
        self._numbers: Dict[NumberingKey, int] = {}
        self._next_number: Dict[str, int] = defaultdict(int)

    def lookup(self, filth_type: str, text: str) -> Optional[int]:
        """Return the committed number for ``(filth_type, text.lower())``.

        The type and text rules are the same ones used when numbers are
        assigned: numbers are scoped per ``Filth.type`` and the text is compared
        case-insensitively via ``text.lower()``.

        Numbers from a cleaning call that is still in progress (or that failed)
        are not committed and therefore cannot be found here; this returns
        ``None`` when the key has no committed number.

        :param filth_type: The ``Filth.type`` of the filth, e.g. ``'email'``.
        :type filth_type: str
        :param text: The original text of the filth.
        :type text: str
        :return: The committed number, or ``None`` if it has not been assigned
            by a successful cleaning call.
        :rtype: int or None
        """
        key = (filth_type, text.lower())
        with self._state_lock:
            return self._numbers.get(key)

    @contextmanager
    def transaction(self) -> Iterator[_NumberingTransaction]:
        """Serialise one cleaning call and commit its numbers on success.

        The yielded :class:`_NumberingTransaction` is private to the call.  If
        the wrapped block raises, the transaction is not committed and the
        exception is propagated unchanged.
        """
        self._call_lock.acquire()
        transaction = _NumberingTransaction(self)
        try:
            yield transaction
        except BaseException:
            # The tentative transaction is simply dropped; the committed
            # tables are untouched so the failed call consumed no numbers.
            raise
        else:
            transaction.commit()
        finally:
            self._call_lock.release()


__all__ = ['NumberingScope']
