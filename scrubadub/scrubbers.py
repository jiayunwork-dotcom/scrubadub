import threading
import warnings
from typing import Optional, Sequence, Generator, Dict, Type, Union, List, Any

from . import detectors
from . import exceptions
from . import post_processors
from .detectors import Detector
from .post_processors import PostProcessor
from .post_processors.filth_replacer import FilthReplacer
from .filth import Filth, MergedFilth
from .numbering import NumberingScope, _NumberingTransaction


class _ConfigurationSnapshot:
    """An immutable view of the detectors and post-processors of a Scrubber.

    Every ``clean``/``clean_documents`` call and every filth iteration runs
    against one of these snapshots rather than the Scrubber's live
    registries, so adding or removing detectors or post-processors while a
    batch or iteration is in flight can never change which plugins that run
    uses or the order in which they run.
    """

    __slots__ = ('detectors', 'post_processors', 'detector_version', 'post_processor_version')

    def __init__(self, detectors: Dict[str, Detector], post_processors: List[PostProcessor],
                 detector_version: int, post_processor_version: int):
        # The dict is copied (preserving registration order) and the list is
        # copied (preserving post-processor order); both hold references to the
        # same plugin objects, but the containers themselves are detached from
        # the Scrubber's live registries.
        self.detectors = dict(detectors)
        self.post_processors = list(post_processors)
        self.detector_version = detector_version
        self.post_processor_version = post_processor_version


class _RunningProcess:
    """The frozen configuration of one in-flight cleaning call or iteration.

    The version counters identify the configuration that the run started with.
    A successful ``add_detector``/``remove_detector``/``add_post_processor``/
    ``remove_post_processor`` bumps the matching counter, which lets a run
    notice that the registries changed underneath it.
    """

    __slots__ = ('snapshot',)

    def __init__(self, snapshot: _ConfigurationSnapshot):
        self.snapshot = snapshot


class Scrubber:
    """The Scrubber class is used to clean personal information out of dirty
    dirty text. It manages a set of ``Detector``'s that are each responsible
    for identifying ``Filth``. ``PostProcessor`` objects are used to alter
    the found Filth. This could be to replace the Filth with a hash or token.
    """

    def __init__(self, detector_list: Optional[Sequence[Union[Type[Detector], Detector, str]]] = None,
                 post_processor_list: Optional[Sequence[Union[Type[PostProcessor], PostProcessor, str]]] = None,
                 locale: Optional[str] = None):
        """Create a ``Scrubber`` object.

        :param detector_list: The list of detectors to use in this scrubber.
        :type detector_list: Optional[Sequence[Union[Type[Detector], Detector, str]]]
        :param post_processor_list: The locale that the phone number should adhere to.
        :type post_processor_list: Optional[Sequence[Union[Type[Detector], Detector, str]]]
        :param locale: The locale of the documents in the format: 2 letter lower-case language code followed by an
                       underscore and the two letter upper-case country code, eg "en_GB" or "de_CH".
        :type locale: str, optional
        """
        super().__init__()

        # instantiate all of the detectors which, by default, uses all of the
        # detectors that are in the detectors.types dictionary
        self._detectors = {}  # type: Dict[str, Detector]
        self._post_processors = []  # type: List[PostProcessor]

        # Bumped once for every successful addition or removal of a registered
        # detector or post-processor.  In-flight runs compare these counters
        # against the values captured in their snapshot to detect a
        # configuration change.  ``_registry_lock`` guards the registries and
        # the counters together; it is only ever held briefly, so a detector or
        # post-processor callback that blocks never blocks configuration
        # changes (or any other run on a different NumberingScope).
        self._registry_lock = threading.RLock()
        self._detector_version = 0  # type: int
        self._post_processor_version = 0  # type: int

        if locale is None:
            locale = 'en_US'
        self._locale = locale  # type: str

        if detector_list is None:
            # First we gather all detectors that should automatically load
            detector_list = [
                detector
                for detector in detectors.catalogue.detector_catalogue.get_all().values()
                if detector.autoload and (
                    # Then we filter out ones that don't support the current locale
                    not hasattr(detector, 'supported_locale') or (
                        hasattr(detector, 'supported_locale') and
                        detector.supported_locale(locale)  # type: ignore
                    )
                )
            ]

        for detector in detector_list:
            self.add_detector(detector, warn=True)

        if post_processor_list is None:
            post_processor_list = [
                post_processor
                for post_processor in sorted(
                    post_processors.catalogue.post_processor_catalogue.get_all().values(),
                    key=lambda pp: pp.index,
                )
                if post_processor.autoload
            ]

        for post_processor in post_processor_list:
            self.add_post_processor(post_processor)

    def add_detector(self, detector: Union[Detector, Type[Detector], str], warn: bool = True):
        """Add a ``Detector`` to Scrubber

        You can add a detector to a ``Scrubber`` by passing one of three objects to this function:

            1. the uninitalised class to this function, which initialises the class with default settings.
            2. an instance of a ``Detector`` class, where you can initialise it with the settings desired.
            3. a string containing the name of the detector, which again initialises the class with default settings.

        .. code:: pycon

            >>> import scrubadub
            >>> scrubber = scrubadub.Scrubber(detector_list=[])
            >>> scrubber.add_detector(scrubadub.detectors.CreditCardDetector)
            >>> scrubber.add_detector('skype')
            >>> detector = scrubadub.detectors.DateOfBirthDetector(require_context=False)
            >>> scrubber.add_detector(detector)

        :param detector: The ``Detector`` to add to this scrubber.
        :type detector: a Detector class, a Detector instance, or a string with the detector's name
        :param warn: raise a warning if the locale is not supported by the detector.
        :type warn: bool, default True
        """
        if isinstance(detector, type):
            if not issubclass(detector, Detector):
                raise TypeError((
                    '"%(detector)s" is not a subclass of Detector'
                ) % locals())
            self._check_and_add_detector(detector(locale=self._locale), warn=warn)
        elif isinstance(detector, Detector):
            self._check_and_add_detector(detector, warn=warn)
        elif isinstance(detector, str):
            detector_cls = detectors.catalogue.detector_catalogue.get(detector)
            self._check_and_add_detector(detector_cls(locale=self._locale), warn=warn)

    def remove_detector(self, detector: Union[Detector, Type[Detector], str]):
        """Remove a ``Detector`` from a Scrubber

        You can remove a detector from a ``Scrubber`` by passing one of three objects to this function:

            1. the uninitalised class to this function, which removes the initalised detector of the same name.
            2. an instance of a ``Detector`` class, which removes the initalised detector of the same name.
            3. a string containing the name of the detector, which removed the detector of that name.

        .. code:: pycon

            >>> import scrubadub
            >>> scrubber = scrubadub.Scrubber()
            >>> scrubber.remove_detector(scrubadub.detectors.CreditCardDetector)
            >>> scrubber.remove_detector('url')
            >>> detector = scrubadub.detectors.email.EmailDetector()
            >>> scrubber.remove_detector(detector)

        :param detector: The ``Detector`` to remove from this scrubber.
        :type detector: a Detector class, a Detector instance, or a string with the detector's name
        """
        if isinstance(detector, type):
            with self._registry_lock:
                self._detectors.pop(detector().name)
                self._detector_version += 1
        elif isinstance(detector, detectors.base.Detector):
            with self._registry_lock:
                self._detectors.pop(detector.name)
                self._detector_version += 1
        elif isinstance(detector, str):
            with self._registry_lock:
                self._detectors.pop(detector)
                self._detector_version += 1

    def _check_and_add_detector(self, detector: Detector, warn: bool = False):
        """Check the types and add the detector to the scrubber"""
        if not isinstance(detector, Detector):
            raise TypeError((
                'The detector "{}" is not an instance of the '
                'Detector class.'
            ).format(detector))

        name = detector.name
        if hasattr(detector, 'supported_locale'):
            if not detector.supported_locale(self._locale):  # type: ignore
                if warn:
                    warnings.warn("Detector {} does not support the scrubber locale '{}'.".format(name, self._locale))
        with self._registry_lock:
            if name in self._detectors:
                raise KeyError((
                    'can not add Detector "%(name)s" to this Scrubber, this name is already in use. '
                    'Try removing it first.'
                ) % locals())
            self._detectors[name] = detector
            # Only a successful registration counts as a configuration change;
            # the KeyError above leaves the version counter untouched.
            self._detector_version += 1

    def add_post_processor(self, post_processor: Union[PostProcessor, Type[PostProcessor], str], index: int = None):
        """Add a ``PostProcessor`` to a Scrubber

        You can add a post-processor to a ``Scrubber`` by passing one of three objects to this function:

            1. the uninitalised class to this function, which initialises the class with default settings.
            2. an instance of a ``PostProcessor`` class, where you can initialise it with the settings desired.
            3. a string containing the name of the detector, which again initialises the class with default settings.

        .. code:: pycon

            >>> import scrubadub, scrubadub.post_processors
            >>> scrubber = scrubadub.Scrubber()
            >>> scrubber.add_post_processor('filth_replacer')
            >>> scrubber.add_post_processor(scrubadub.post_processors.PrefixSuffixReplacer)

        :param post_processor: The ``PostProcessor`` to remove from this scrubber.
        :type post_processor: a PostProcessor class, a PostProcessor instance, or a string with the post-processor's
            name
        """
        if isinstance(post_processor, type):
            if not issubclass(post_processor, PostProcessor):
                raise TypeError((
                    '"%(post_processor)s" is not a subclass of PostProcessor'
                ) % locals())
            self._check_and_add_post_processor(post_processor(), index=index)
        elif isinstance(post_processor, PostProcessor):
            self._check_and_add_post_processor(post_processor, index=index)
        elif isinstance(post_processor, str):
            if post_processor in post_processors.catalogue.post_processor_catalogue:
                self._check_and_add_post_processor(
                    post_processors.catalogue.post_processor_catalogue.get(post_processor)(), index=index
                )
            else:
                raise ValueError("Unknown PostProcessor: {}".format(post_processor))

    def remove_post_processor(self, post_processor: Union[PostProcessor, Type[PostProcessor], str]):
        """Remove a ``PostProcessor`` from a Scrubber

        You can remove a post-processor from a ``Scrubber`` by passing one of three objects to this function:

            1. the uninitalised class to this function, which removes the initalised post-processor of the same name.
            2. an instance of a ``PostProcessor`` class, which removes the initalised post-processor of the same name.
            3. a string containing the name of the detector, which removed the post-processor of that name.

        .. code:: pycon

            >>> import scrubadub, scrubadub.post_processors
            >>> scrubber = scrubadub.Scrubber()
            >>> scrubber.remove_post_processor('filth_type_replacer')
            >>> scrubber.remove_post_processor(scrubadub.post_processors.PrefixSuffixReplacer)

        :param post_processor: The ``PostProcessor`` to remove from this scrubber.
        :type post_processor: a PostProcessor class, a PostProcessor instance, or a string with the post-processor's
            name
        """
        with self._registry_lock:
            if isinstance(post_processor, type):
                self._post_processors = [x for x in self._post_processors if x.name != post_processor().name]
            elif isinstance(post_processor, post_processors.base.PostProcessor):
                self._post_processors = [x for x in self._post_processors if x.name != post_processor.name]
            elif isinstance(post_processor, str):
                self._post_processors = [x for x in self._post_processors if x.name != post_processor]
            else:
                return
            self._post_processor_version += 1

    def _check_and_add_post_processor(self, post_processor: PostProcessor, index: int = None):
        """Check the types and add the PostProcessor to the scrubber"""
        if not isinstance(post_processor, PostProcessor):
            raise TypeError((
                'The PostProcessor "{}" is not an instance of the '
                'PostProcessor class.'
            ).format(post_processor))
        name = post_processor.name
        with self._registry_lock:
            if name in [pp.name for pp in self._post_processors]:
                raise KeyError((
                    'can not add PostProcessor "%(name)s" to this Scrubber, this name is already in use. '
                    'Try removing it first.'
                ) % locals())
            if index is None:
                self._post_processors.append(post_processor)
            else:
                self._post_processors.insert(index, post_processor)
            # Only a successful registration bumps the version; the KeyError
            # above leaves the configuration and the counter untouched.
            self._post_processor_version += 1

    def _snapshot_configuration(self) -> _ConfigurationSnapshot:
        """Capture the currently registered detectors and post-processors."""
        with self._registry_lock:
            return _ConfigurationSnapshot(
                detectors=self._detectors,
                post_processors=self._post_processors,
                detector_version=self._detector_version,
                post_processor_version=self._post_processor_version,
            )

    def _begin_process(self) -> _RunningProcess:
        """Freeze the configuration for a new cleaning call or iteration."""
        return _RunningProcess(self._snapshot_configuration())

    def _raise_if_config_changed(self, process: _RunningProcess) -> None:
        """Raise if a registered detector or post-processor was added or
        removed after ``process`` started.

        Only successful registrations/removals bump the version counters, so
        mutating the attributes of an already registered object never triggers
        this and a run with no relevant configuration change is never rejected.
        """
        snapshot = process.snapshot
        with self._registry_lock:
            changed = (
                self._detector_version != snapshot.detector_version
                or self._post_processor_version != snapshot.post_processor_version
            )
        if changed:
            raise exceptions.ConfigurationChangedError(
                'The detectors or post-processors registered on this Scrubber were added or removed while a '
                'cleaning call or filth iteration was in progress. Each run uses the configuration that was '
                'registered when it started (iterators freeze on their first next() call); start a new run '
                'after reconfiguring the Scrubber.'
            )

    def clean(self, text: str, numbering: Optional[NumberingScope] = None, **kwargs) -> str:
        """This is the master method that cleans all of the filth out of the
        dirty dirty ``text``. All keyword arguments to this function are passed
        through to the  ``Filth.replace_with`` method to fine-tune how the
        ``Filth`` is cleaned.

        :param numbering: An optional :class:`scrubadub.NumberingScope` used to share deterministic,
            per-type replacement numbers between this and other cleaning calls that pass the same object.
            When omitted or ``None`` the legacy behaviour (including the ``FilthReplacer`` class-level
            lookup table) is used unchanged. When a scope is supplied the first post-processor must be a
            built-in ``FilthReplacer(include_type=True, include_count=True, include_hash=False)``.
        :type numbering: Optional[NumberingScope]
        """
        if 'replace_with' in kwargs:
            warnings.warn("Use of replace_with is depreciated in favour of using PostProcessors", DeprecationWarning)

        # The configuration is frozen for the whole call: the detectors and
        # post-processors registered right now are the only ones this cleaning
        # uses, in their current order, even if the Scrubber is reconfigured
        # before the call returns.
        process = self._begin_process()

        if numbering is None:
            return self._clean_without_numbering(text, process=process, **kwargs)
        return self._clean_with_numbering(text=text, numbering=numbering, process=process, **kwargs)

    def _clean_without_numbering(self, text: str, process: _RunningProcess, **kwargs) -> str:
        # We are collating all Filths so that they can all be passed to the post
        # processing step together. This is needed for some operations within the
        # PostProcessors. The iterator runs detection and the snapshot's
        # post-processors in one pass, checking the configuration after each
        # plugin (before any result is delivered).
        filth_list = list(
            self.iter_filth(text, document_name=None, process=process)
        )  # type: Sequence[Filth]
        return self._replace_text(text=text, filth_list=filth_list, document_name=None, **kwargs)

    def _clean_with_numbering(self, text: str, numbering: NumberingScope, process: _RunningProcess,
                              **kwargs) -> str:
        """Clean a single document using a transactional :class:`NumberingScope`."""
        snapshot = process.snapshot
        self._validate_numbering(numbering=numbering, post_processors=snapshot.post_processors)

        # The scope's call lock serialises whole calls sharing this scope; detection runs exactly once and
        # the tentative numbers are committed only if every step below succeeds.
        with numbering.transaction() as transaction:
            # Use the same internal document representation as ``iter_filth`` ({None: text}) so that the
            # resulting filths and the final replacement filter (document_name=None) match the normal path.
            filth_list = list(
                self._iter_filth_documents(
                    documents={None: text}, run_post_processors=False, process=process
                )
            )  # type: Sequence[Filth]

            document_ranks = {None: 0}  # type: Dict[Optional[str], int]
            ordered_leaves = self._ordered_numbering_leaves(filth_list, document_ranks)
            for filth in ordered_leaves:
                transaction.reserve(filth.type, filth.text)

            # The post-processors run on the frozen snapshot and re-check the
            # configuration after each one; the transaction is dropped without a
            # commit if that raises, so no numbers are consumed by a rejected run.
            filth_list = self._post_process_filth_list(
                filth_list, process=process, numbering=transaction
            )
            return self._replace_text(text=text, filth_list=filth_list, document_name=None, **kwargs)

    def clean_documents(self, documents: Union[Sequence[str], Dict[Optional[str], str]],
                        numbering: Optional[NumberingScope] = None, **kwargs) -> \
            Union[Dict[Optional[str], str], Sequence[str]]:
        """This is the master method that cleans all of the filth out of the
        dirty dirty ``text``. All keyword arguments to this function are passed
        through to the  ``Filth.replace_with`` method to fine-tune how the
        ``Filth`` is cleaned.

        :param numbering: An optional :class:`scrubadub.NumberingScope` used to share deterministic,
            per-type replacement numbers across the documents in this call and across other calls that pass
            the same object. Documents are numbered in list order, or by ascending dictionary key; within a
            document by start position (longer first at the same start). When omitted or ``None`` the
            legacy behaviour is used unchanged. When a scope is supplied the first post-processor must be a
            built-in ``FilthReplacer(include_type=True, include_count=True, include_hash=False)`` and a
            dictionary's keys must all be strings.
        :type numbering: Optional[NumberingScope]
        """
        if 'replace_with' in kwargs:
            warnings.warn("Use of replace_with is depreciated in favour of using PostProcessors", DeprecationWarning)

        if 'replace_with' in kwargs:
            warnings.warn("Use of replace_with is depreciated in favour of using PostProcessors", DeprecationWarning)

        # The configuration is frozen for the whole batch: every document is
        # processed with the detectors and post-processors registered right now,
        # in their current order, even if the Scrubber is reconfigured while the
        # batch is running.
        process = self._begin_process()

        if numbering is None:
            return self._clean_documents_without_numbering(documents, process=process, **kwargs)
        return self._clean_documents_with_numbering(
            documents=documents, numbering=numbering, process=process, **kwargs
        )

    def _clean_documents_without_numbering(self, documents: Union[Sequence[str], Dict[Optional[str], str]],
                                           process: _RunningProcess,
                                           **kwargs) -> Union[Dict[Optional[str], str], Sequence[str]]:
        # We are collating all Filths so that they can all be passed to the post processing step together.
        # This is needed for some operations within the PostProcesssors.
        # It could be improved if we know which post processors need collated Filths.
        filth_list = []  # type: Sequence[Filth]
        if isinstance(documents, (list, dict)):
            # Detection and the snapshot's post-processors run in one pass; the
            # generator checks the configuration after every plugin, before any
            # result is delivered.
            filth_list = list(
                self._iter_filth_documents(documents=documents, run_post_processors=True, process=process)
            )
        else:
            raise TypeError(
                'documents type should be one of: list of strings or a dict of strings with the key as the '
                'document title.'
            )

        if isinstance(documents, list):
            clean_documents = [
                self._replace_text(text=text, filth_list=filth_list, document_name=str(name), **kwargs)
                for name, text in enumerate(documents)
            ]  # type: Union[Dict[Optional[str], str], Sequence[str]]
        elif isinstance(documents, dict):
            clean_documents = {
                name: self._replace_text(text=text, filth_list=filth_list, document_name=name, **kwargs)
                for name, text in documents.items()
            }

        return clean_documents

    def _clean_documents_with_numbering(
            self,
            documents: Union[Sequence[str], Dict[Optional[str], str]],
            numbering: NumberingScope,
            process: _RunningProcess,
            **kwargs,
    ) -> Union[Dict[Optional[str], str], Sequence[str]]:
        """Clean a batch of documents using a transactional :class:`NumberingScope`."""
        snapshot = process.snapshot
        self._validate_numbering(
            numbering=numbering, documents=documents, post_processors=snapshot.post_processors
        )

        if isinstance(documents, list):
            # List order (not the lexicographic string ordering of the internal document names) determines
            # the numbering order.
            document_ranks = {str(index): index for index in range(len(documents))}  # type: Dict[Optional[str], int]
        elif isinstance(documents, dict):
            # Dictionary keys are numbered in ascending key order, while the returned mapping keeps the
            # insertion order of the input.  Validation above already guaranteed that every key is a str.
            document_ranks = {
                key: rank
                for rank, key in enumerate(sorted(key for key in documents.keys() if isinstance(key, str)))
            }
        else:
            raise TypeError(
                'documents type should be one of: list of strings or a dict of strings with the key as the '
                'document title.'
            )

        with numbering.transaction() as transaction:
            # A single detection pass over every document; merging gives the same overlapping-hit groups
            # that the normal cleaning path uses.
            filth_list = list(
                self._iter_filth_documents(documents=documents, run_post_processors=False, process=process)
            )  # type: Sequence[Filth]

            ordered_leaves = self._ordered_numbering_leaves(filth_list, document_ranks)
            for filth in ordered_leaves:
                transaction.reserve(filth.type, filth.text)

            filth_list = self._post_process_filth_list(
                filth_list, process=process, numbering=transaction
            )

            if isinstance(documents, list):
                return [
                    self._replace_text(text=text, filth_list=filth_list, document_name=str(name), **kwargs)
                    for name, text in enumerate(documents)
                ]
            else:
                return {
                    name: self._replace_text(text=text, filth_list=filth_list, document_name=name, **kwargs)
                    for name, text in documents.items()
                }

    def _validate_numbering(
            self,
            numbering: Any,
            documents: Any = None,
            post_processors: Optional[Sequence[PostProcessor]] = None,
    ) -> None:
        """Validate the preconditions for scope-based numbering, raising ``ValueError`` on misuse."""
        if not isinstance(numbering, NumberingScope):
            raise ValueError(
                'numbering must be a scrubadub.NumberingScope instance or None, got {} of type {!r}.'.format(
                    numbering, type(numbering).__name__
                )
            )

        if post_processors is None:
            post_processors = self._post_processors

        if len(post_processors) == 0 or not isinstance(post_processors[0], FilthReplacer):
            raise ValueError(
                'When numbering is enabled, the first post-processor must be the built-in '
                'scrubadub.post_processors.FilthReplacer(include_type=True, include_count=True, '
                'include_hash=False).'
            )

        first_post_processor = post_processors[0]
        if not (
            getattr(first_post_processor, 'include_type', False) is True
            and getattr(first_post_processor, 'include_count', False) is True
            and getattr(first_post_processor, 'include_hash', True) is False
        ):
            raise ValueError(
                'When numbering is enabled, the first post-processor must be the built-in '
                'FilthReplacer configured with include_type=True, include_count=True and '
                'include_hash=False; got include_type={!r}, include_count={!r}, include_hash={!r}.'.format(
                    getattr(first_post_processor, 'include_type', None),
                    getattr(first_post_processor, 'include_count', None),
                    getattr(first_post_processor, 'include_hash', None),
                )
            )

        if documents is not None and isinstance(documents, dict):
            for key in documents.keys():
                if not isinstance(key, str):
                    raise ValueError(
                        'documents dict keys must all be strings when numbering is enabled; found key {!r} '
                        'of type {}.'.format(key, type(key).__name__)
                    )

    @staticmethod
    def _ordered_numbering_leaves(
            merged_filth_list: Sequence[Filth],
            document_ranks: Dict[Optional[str], int],
    ) -> List[Filth]:
        """Return the individual sub-hits in the canonical numbering order.

        The order is: documents in the order given by ``document_ranks`` (list order or ascending dict
        keys), then start position ascending, then longer filths first at the same start.  The sort is
        stable, so fully tied filths keep their original detection order (the order in which the merged
        sub-hits were collected).  Each sub-hit of a :class:`MergedFilth` is returned separately so that
        every overlapping constituent gets its own number.
        """
        leaves = []  # type: List[Filth]
        for filth in merged_filth_list:
            if isinstance(filth, MergedFilth):
                leaves.extend(filth.filths)
            else:
                leaves.append(filth)

        leaves.sort(key=lambda f: (
            document_ranks.get(getattr(f, 'document_name', None), len(document_ranks)),
            f.beg,
            -f.end,
        ))

        # A filth without a type contributes no count piece to the FilthReplacer label (it is skipped by
        # filth_label), so it must not reserve a number either.
        return [filth for filth in leaves if getattr(filth, 'type', None) is not None]

    def _replace_text(
            self, text: str, filth_list: Sequence[Filth], document_name: Optional[str], **kwargs
    ) -> str:
        filth_list = [filth for filth in filth_list if filth.document_name == document_name]
        if len(filth_list) == 0:
            return text

        filth_list = self._sort_filths(filth_list)  # TODO: expensive sort may not be needed
        filth = None  # type: Optional[Filth]
        clean_chunks = []
        for next_filth in filth_list:
            clean_chunks.append(text[(0 if filth is None else filth.end):next_filth.beg])
            if next_filth.replacement_string is not None:
                clean_chunks.append(next_filth.replacement_string)
            else:
                clean_chunks.append(next_filth.replace_with(**kwargs))
            filth = next_filth
        if filth is not None:
            clean_chunks.append(text[filth.end:])
        return u''.join(clean_chunks)

    def _post_process_filth_list(
            self,
            filth_list: Sequence[Filth],
            process: Optional[_RunningProcess] = None,
            numbering: Optional[_NumberingTransaction] = None,
    ) -> Sequence[Filth]:
        # We are collating all Filths so that they can all be passed to the post processing step together.
        # This is needed for some operations within the PostProcesssors.
        # It could be improved if we know which post processors need collated Filths.
        if process is None:
            process = self._begin_process()
        post_processors = process.snapshot.post_processors
        total = len(post_processors)
        for index, post_processor in enumerate(post_processors):
            # Scope numbering is consumed by the validated, built-in FilthReplacer that is the first
            # post-processor.  Every later post-processor keeps the original one-argument interface and
            # only rewrites the replacement strings produced by the replacer.
            if numbering is not None and index == 0 and isinstance(post_processor, FilthReplacer):
                filth_list = post_processor.process_filth(filth_list, numbering=numbering)
            else:
                filth_list = post_processor.process_filth(filth_list)
            # A change observed after a post-processor ran makes the rest of the
            # run rejectable: the executed plugin is kept (never re-run) and the
            # remaining ones still come from the frozen snapshot.  There is
            # deliberately no check after the final post-processor, so when every
            # plugin has already run the call is allowed to finish on its snapshot.
            if index + 1 < total:
                self._raise_if_config_changed(process)

        return filth_list

    def iter_filth(
            self, text: str, document_name: Optional[str] = None, run_post_processors: bool = True,
            process: Optional[_RunningProcess] = None,
    ) -> Generator[Filth, None, None]:
        """Iterate over the different types of filth that can exist.

        The detector and post-processor configuration is frozen on the first
        ``next()`` call (not when this generator object is created), matching
        :meth:`iter_filth_documents`.
        """
        # Iterates using iter_filth documents.
        # If a name is not provided, passes a list with one element, [text]

        yield from self.iter_filth_documents(
            documents={document_name: text},
            run_post_processors=run_post_processors,
            process=process,
        )

    @staticmethod
    def _detector_iter_filth_iterator(detector: Detector, document_list: Sequence[str],
                                      document_names: Sequence[Optional[str]]) -> Generator[Filth, None, None]:
        for doc_name, text in zip(document_names, document_list):
            yield from detector.iter_filth(text, document_name=doc_name)

    def iter_filth_documents(
            self,
            documents: Union[Sequence[str], Dict[Optional[str], str]],
            run_post_processors: bool = True,
            process: Optional[_RunningProcess] = None,
    ) -> Generator[Filth, None, None]:
        """Iterate over the different types of filth that can exist.

        The detector and post-processor configuration is frozen on the first
        ``next()`` call: the detectors registered at that moment (and, when
        ``run_post_processors`` is true, the post-processors registered at that
        moment) are the only ones used for the whole iteration, in their
        registration order.  Reconfiguring the Scrubber afterwards either leaves
        the iteration running on its frozen snapshot or, before the first filth
        has been yielded, raises a
        :class:`scrubadub.exceptions.ConfigurationChangedError`.  Once the first
        filth has been yielded every remaining filth is delivered from the same
        snapshot.

        When ``run_post_processors`` is false the iteration depends only on the
        registered detectors and ignores post-processor changes.
        """
        # The type check and the configuration freeze both happen inside the
        # generator body, i.e. on the first next() call rather than when this
        # object is created.
        yield from self._iter_filth_documents(
            documents=documents,
            run_post_processors=run_post_processors,
            process=process,
        )

    def _iter_filth_documents(
            self,
            documents: Union[Sequence[str], Dict[Optional[str], str]],
            run_post_processors: bool = True,
            process: Optional[_RunningProcess] = None,
    ) -> Generator[Filth, None, None]:
        """Generator backing :meth:`iter_filth_documents` and the cleaning paths.

        ``process`` is supplied by ``clean``/``clean_documents`` so that their
        whole batch shares one frozen snapshot; a public iteration creates its own
        snapshot lazily on its first ``next()`` call.
        """
        if not isinstance(documents, (dict, list)):
            raise TypeError('documents must be one of a string, list of strings or dict of strings.')

        if process is None:
            # Lazy freeze: iterators capture the configuration when iteration
            # actually starts, not when the generator object is built.
            process = self._begin_process()
        snapshot = process.snapshot

        # Figures out which detectors have iter_filth_documents and applies to them

        if isinstance(documents, dict):
            document_names = list(documents.keys())
            document_texts = list(documents.values())
        elif isinstance(documents, (tuple, list)):
            document_texts = documents
            document_names = [str(x) for x in range(len(documents))]
        else:
            raise TypeError(f'documents should be one of dict, list or tuple, but got unsupported type: '
                            f'{type(documents)}')

        # currently doing this by aggregating all_filths and then sorting
        # inline instead of with a Filth.__cmp__ method, which is apparently
        # much slower http://stackoverflow.com/a/988728/564709
        #
        # NOTE: we could probably do this in a more efficient way by iterating
        # over all detectors simultaneously. just trying to get something
        # working right now and we can worry about efficiency later
        filth_list = []  # type: List[Filth]
        total_detectors = len(snapshot.detectors)
        for index, (name, detector) in enumerate(snapshot.detectors.items()):
            try:
                filth_iterator = detector.iter_filth_documents(
                    document_list=document_texts,
                    document_names=document_names,
                )
            except NotImplementedError:
                filth_iterator = self._detector_iter_filth_iterator(
                    detector=detector,
                    document_list=document_texts,
                    document_names=document_names,
                )

            for filth in filth_iterator:
                if not isinstance(filth, Filth):
                    raise TypeError('iter_filth must always yield Filth')
                if not filth.is_valid():
                    continue
                filth_list.append(filth)
            # Nothing has been yielded yet, so a change observed between
            # detectors can still reject the run cleanly.  After the final
            # detector there is deliberately no check: once detection as a whole
            # has completed, the run is allowed to finish on its frozen snapshot.
            if index + 1 < total_detectors:
                self._raise_if_config_changed(process)

        # This is split up so that we only have to use lists if we have to post_process Filth
        if run_post_processors:
            all_filths = list(self._merge_filths(filth_list))
            # ``_post_process_filth_list`` runs the snapshot's post-processors and
            # re-checks the configuration after each one, all before the first
            # yield, so a change can only surface as a ConfigurationChangedError
            # before any result is delivered.  If every post-processor has already
            # run by the time the change happens, the iteration simply finishes on
            # the frozen snapshot.
            all_filths = list(self._post_process_filth_list(all_filths, process=process))

            # Here we loop over a list of Filth...
            for filth in all_filths:
                yield filth
        else:
            # No post-processing means no further check points after the
            # per-detector ones above: a configuration change observed only once
            # detection has fully run is handled by finishing the iteration on
            # the frozen snapshot rather than rejecting work already completed.
            # ... but here, we're using a generator. If we try to use the same variable it would have two types and
            # fail static typing in mypy
            yield from self._merge_filths(filth_list)

    @staticmethod
    def _sort_filths(filth_list: Sequence[Filth]) -> List[Filth]:
        """Sorts a list of filths, needed before merging and concatenating"""
        # Sort by start position. If two filths start in the same place then
        # return the longer one first
        filth_list = list(filth_list)
        filth_list.sort(key=lambda f: (
            str(getattr(f, 'document_name', None) if hasattr(f, 'document_name') else ''), f.beg, -f.end
        ))
        return filth_list

    @staticmethod
    def _merge_filths(filth_list: Sequence[Filth]) -> Generator[Filth, None, None]:
        """This is where the Scrubber does its hard work and merges any
        overlapping filths.
        """
        if not filth_list:
            return

        document_name_set = {f.document_name for f in filth_list}
        document_names = []  # type: Sequence[Optional[str]]
        if None in document_name_set:
            list_with_none = [None]  # type: Sequence[Optional[str]]
            list_with_others = sorted([x for x in document_name_set if x is not None])  # type: Sequence[Optional[str]]
            document_names = list(list_with_none) + list(list_with_others)
        else:
            document_names = sorted([x for x in document_name_set if x is not None])

        for document_name in document_names:
            document_filth_list = Scrubber._sort_filths([f for f in filth_list if f.document_name == document_name])

            filth = document_filth_list[0]
            for next_filth in document_filth_list[1:]:
                if filth.end < next_filth.beg:
                    yield filth
                    filth = next_filth
                else:
                    filth = filth.merge(next_filth)
            yield filth
