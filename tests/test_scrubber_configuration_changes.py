"""Regression tests for reconfiguring a ``Scrubber`` while a cleaning call or
filth iteration is in progress.

The scenario these tests pin down is the maintenance one: a batch of documents
is still being scrubbed when a maintainer swaps the registered detectors or
replaces the ``FilthReplacer`` (and therefore the replacement labels).  The run
that already started must keep using the detectors and post-processors that
were registered when it started, in their registration order, for the whole
batch or iteration.

Rules covered here:

* ``clean`` and ``clean_documents`` freeze their configuration when called;
  ``iter_filth`` and ``iter_filth_documents`` freeze theirs on the first
  ``next()`` call;
* only successful ``add_detector``/``remove_detector``/``add_post_processor``/
  ``remove_post_processor`` calls count as configuration changes - mutating an
  attribute of an already registered object does not;
* a run may finish on its frozen snapshot or raise
  ``scrubadub.exceptions.ConfigurationChangedError`` before delivering any
  result, but it must never deliver results built from a mixed configuration;
* once an iterator has yielded its first filth, the rest of the iteration is
  delivered from the same snapshot;
* a rejected scope-numbered cleaning commits no numbers: its new labels are
  absent from ``NumberingScope.lookup`` and do not consume numbers, while
  numbers committed by earlier successful calls survive;
* plugin exceptions still propagate as themselves and already-executed plugins
  are never re-run after a configuration change;
* configuration changes stay possible while a detector/post-processor callback
  is blocked, as does another run that uses a different ``NumberingScope``;
* a callback that reconfigures the Scrubber itself follows the same rules.

The blocking detectors/replacers reuse the repository's email detection and
replacement fixtures (``EmailDetector``/``EmailFilth`` and the built-in
``FilthReplacer``).
"""

import re
import threading
import unittest

import scrubadub
from scrubadub import NumberingScope
from scrubadub.exceptions import ConfigurationChangedError
from scrubadub.detectors import EmailDetector, RegexDetector
from scrubadub.filth import Filth
from scrubadub.post_processors import FilthReplacer, PrefixSuffixReplacer, PostProcessor
from scrubadub.post_processors.filth_replacer import FilthReplacer as FilthReplacerClass


def count_replacer(**kwargs):
    """The required first post-processor configuration for scope numbering."""
    defaults = dict(include_type=True, include_count=True, include_hash=False)
    defaults.update(kwargs)
    return FilthReplacer(**defaults)


def make_scrubber(detectors=None, post_processors=None):
    if detectors is None:
        detectors = [EmailDetector()]
    if post_processors is None:
        post_processors = [count_replacer()]
    return scrubadub.Scrubber(detector_list=list(detectors), post_processor_list=list(post_processors))


def wait_until(predicate, timeout=5.0):
    deadline = threading.Event()
    timer = threading.Timer(timeout, deadline.set)
    timer.start()
    while not predicate() and not deadline.is_set():
        threading.Event().wait(0.01)
    timer.cancel()
    return predicate()


class ExtraFilth(Filth):
    type = 'extra'


class ExtraDetector(RegexDetector):
    """A second detector, matching the literal ``extra``, used for add/remove tests."""
    name = 'extra_detector'
    filth_cls = ExtraFilth
    regex = re.compile(r'extra')


class GateDetector(EmailDetector):
    """An email detector that blocks inside ``iter_filth`` until ``release`` is set."""
    name = 'gate_email_detector'

    def __init__(self, entered, release, **kwargs):
        super().__init__(**kwargs)
        self.entered = entered
        self.release = release

    def iter_filth(self, text, document_name=None):
        self.entered.set()
        self.release.wait(10)
        yield from super().iter_filth(text, document_name=document_name)


class LastGateDetector(EmailDetector):
    """A blocking detector intended to be registered last: once it unblocks
    there is no further configuration check before delivery, which makes the
    "finish on the frozen snapshot" outcome deterministic."""
    name = 'last_gate_email_detector'

    def __init__(self, entered, release, **kwargs):
        super().__init__(**kwargs)
        self.entered = entered
        self.release = release

    def iter_filth(self, text, document_name=None):
        self.entered.set()
        self.release.wait(10)
        yield from super().iter_filth(text, document_name=document_name)


class GatePostProcessor(PostProcessor):
    """Blocks inside ``process_filth`` until ``release`` is set, then passes filth through."""
    name = 'gate_post_processor'

    def __init__(self, entered, release):
        super().__init__()
        self.entered = entered
        self.release = release

    def process_filth(self, filth_list):
        self.entered.set()
        self.release.wait(10)
        return filth_list


class RaisingDetector(EmailDetector):
    name = 'raising_detector'

    def iter_filth(self, text, document_name=None):
        raise ValueError('detector failed on purpose')
        yield  # pragma: no cover - makes this a generator


class RaisingPostProcessor(PostProcessor):
    name = 'raising_post_processor'

    def process_filth(self, filth_list):
        raise RuntimeError('post processor failed on purpose')


class CountingPostProcessor(PostProcessor):
    """Records how often ``process_filth`` runs so re-runs can be detected."""
    name = 'counting_post_processor'

    def __init__(self, counter):
        super().__init__()
        self.counter = counter

    def process_filth(self, filth_list):
        self.counter['runs'] += 1
        return filth_list


class ReconfiguringPostProcessor(PostProcessor):
    """A post-processor that adds another post-processor to the Scrubber while running."""
    name = 'reconfiguring_post_processor'

    def __init__(self, scrubber):
        super().__init__()
        self.scrubber = scrubber

    def process_filth(self, filth_list):
        self.scrubber.add_post_processor(
            PrefixSuffixReplacer(name='added_during_run', prefix='[[', suffix=']]')
        )
        return filth_list


class ConfigurationChangeTestCase(unittest.TestCase):
    def setUp(self):
        FilthReplacerClass.reset_lookup()

    def tearDown(self):
        FilthReplacerClass.reset_lookup()

    # --- the exception itself ------------------------------------------------------

    def test_exception_is_part_of_public_api_and_scrubadub_base(self):
        self.assertTrue(issubclass(ConfigurationChangedError, scrubadub.exceptions.ScrubadubException))
        self.assertIs(scrubadub.exceptions.ConfigurationChangedError, ConfigurationChangedError)

    # --- clean / clean_documents keep their start-of-call configuration ------------

    def test_clean_ignores_detector_added_after_call_started(self):
        # Register the blocking detector last: once it unblocks there is no
        # further check point before the result is delivered, so the run finishes
        # deterministically on its frozen snapshot.
        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[ExtraDetector(), LastGateDetector(entered, release)])
        errors = []
        results = {}

        def run():
            try:
                results['clean'] = scrubber.clean('email a@example.com and extra')
            except BaseException as exc:  # pragma: no cover - reported via errors
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5), 'blocking detector never ran')

        # A second extra-matching detector is added while clean() is blocked.
        class SecondExtraDetector(ExtraDetector):
            name = 'second_extra_detector'

        scrubber.add_detector(SecondExtraDetector())
        self.assertIn('second_extra_detector', scrubber._detectors)

        release.set()
        worker.join(10)
        self.assertEqual(errors, [])
        # The started run used exactly the detectors it started with - one
        # email detector and one extra detector - and still found both.
        self.assertEqual(results['clean'], 'email EMAIL-0 and EXTRA-0')
        # A later, fresh run does pick up the new detector as well.
        fresh = list(scrubber.iter_filth('extra', run_post_processors=False))
        self.assertEqual(len(fresh), 1)
        self.assertEqual(len(fresh[0].filths), 2)

    def test_clean_ignores_detector_removed_after_call_started(self):
        entered = threading.Event()
        release = threading.Event()
        extra = ExtraDetector()
        scrubber = make_scrubber(detectors=[extra, LastGateDetector(entered, release)])
        errors = []
        results = {}

        def run():
            try:
                results['clean'] = scrubber.clean('contact a@example.com and extra')
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        # Remove a detector that the blocked run already finished with.
        scrubber.remove_detector('extra_detector')
        self.assertNotIn('extra_detector', scrubber._detectors)

        release.set()
        worker.join(10)
        self.assertEqual(errors, [])
        # The removed detector still contributed to the call that started with it.
        self.assertEqual(results['clean'], 'contact EMAIL-0 and EXTRA-0')

    def test_clean_documents_uses_one_snapshot_for_the_whole_batch(self):
        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[ExtraDetector(), LastGateDetector(entered, release)])
        documents = ['first a@example.com', 'second b@example.com', 'third extra']
        errors = []
        results = {}

        def run():
            try:
                results['docs'] = scrubber.clean_documents(documents)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.remove_detector('extra_detector')
        scrubber.remove_post_processor('filth_replacer')
        release.set()
        worker.join(10)

        self.assertEqual(errors, [])
        # Every document of the batch keeps the start-of-call detectors and
        # labels, even though the replacer and a detector were removed mid-batch.
        self.assertEqual(results['docs'],
                         ['first EMAIL-0', 'second EMAIL-1', 'third EXTRA-0'])

    def test_clean_keeps_post_processor_removed_while_blocked_inside_last_one(self):
        # The blocking post-processor is the last one in the chain, so after it
        # unblocks there is no post-processor check point left: the run must
        # finish on the snapshot it started with.
        entered = threading.Event()
        release = threading.Event()
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), GatePostProcessor(entered, release)],
        )
        errors = []
        results = {}

        def run():
            try:
                results['clean'] = scrubber.clean('a@example.com')
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5), 'blocking post-processor never ran')
        scrubber.remove_post_processor('gate_post_processor')
        # Swap the replacer too: the "new label" from the maintainer scenario.
        scrubber.remove_post_processor('filth_replacer')
        scrubber.add_post_processor(FilthReplacer(name='replacement_replacer'))
        release.set()
        worker.join(10)

        self.assertEqual(errors, [])
        # The started run finished on the replacer it started with and the
        # blocking processor still ran; the replacement replacer never touched it.
        self.assertEqual(results['clean'], 'EMAIL-0')

    def test_fresh_run_after_reconfiguration_uses_new_configuration(self):
        scrubber = make_scrubber()
        self.assertEqual(scrubber.clean('a@example.com'), 'EMAIL-0')

        scrubber.add_post_processor(PrefixSuffixReplacer(prefix='<<', suffix='>>'))
        self.assertEqual(scrubber.clean('a@example.com'), '<<EMAIL-0>>')

        scrubber.remove_post_processor('prefix_suffix_replacer')
        scrubber.remove_detector('email')
        self.assertEqual(scrubber.clean('a@example.com'), 'a@example.com')

    # --- iterators freeze on the first next() call --------------------------------

    def test_iter_filth_snapshot_is_taken_on_first_next_not_on_creation(self):
        scrubber = make_scrubber()
        iterator = scrubber.iter_filth('a@example.com and extra')

        # Reconfiguring before iteration starts is picked up by the snapshot.
        scrubber.add_detector(ExtraDetector())
        types = sorted(filth.type for filth in iterator)
        self.assertEqual(types, ['email', 'extra'])

    def test_iter_filth_documents_snapshot_is_taken_on_first_next(self):
        scrubber = make_scrubber()
        iterator = scrubber.iter_filth_documents(['a@example.com and extra'])
        scrubber.add_detector(ExtraDetector())
        self.assertEqual(sorted(f.type for f in iterator), ['email', 'extra'])

    def test_iter_filth_keeps_detector_removed_after_first_yield(self):
        entered = threading.Event()
        release = threading.Event()
        # The blocking detector is registered last, so the check after it is the
        # final detector check before the first yield; removing an earlier
        # detector while blocked therefore cannot be observed before delivery.
        scrubber = make_scrubber(detectors=[ExtraDetector(), LastGateDetector(entered, release)])
        iterator = scrubber.iter_filth('a@example.com and extra', run_post_processors=False)
        first = {}

        def start_iteration():
            first['filth'] = next(iterator)

        starter = threading.Thread(target=start_iteration)
        starter.start()
        self.assertTrue(entered.wait(5))
        scrubber.remove_detector('extra_detector')
        release.set()
        starter.join(10)

        # The first filth was delivered from the frozen snapshot even though
        # one of its detectors had already been removed.
        self.assertEqual(first['filth'].type, 'email')
        # Once the first item has been yielded, the rest of the iteration keeps
        # using the same snapshot, including the detector removed afterwards.
        remaining = list(iterator)
        self.assertEqual([filth.type for filth in remaining], ['extra'])

        # A fresh iteration on the reconfigured scrubber only sees the detector
        # that is still registered.
        self.assertEqual(
            [filth.type for filth in scrubber.iter_filth('a@example.com and extra',
                                                         run_post_processors=False)],
            ['email'],
        )

    def test_iter_filth_run_post_processors_false_ignores_post_processor_changes(self):
        entered = threading.Event()
        release = threading.Event()
        gate = GatePostProcessor(entered, release)
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), gate],
        )
        iterator = scrubber.iter_filth_documents(['a@example.com'], run_post_processors=False)

        worker = threading.Thread(target=lambda: list(iterator))
        worker.start()
        # With post-processors disabled nothing enters the gate; give the
        # worker a moment to run, then reconfigure freely.
        self.assertTrue(wait_until(lambda: not worker.is_alive()))
        scrubber.remove_post_processor('gate_post_processor')
        scrubber.add_post_processor(PrefixSuffixReplacer(name='late_prefix'))
        worker.join(10)

        filths = list(scrubber.iter_filth('a@example.com', run_post_processors=False))
        self.assertEqual(len(filths), 1)
        # No post-processor ran, so no replacement string was attached.
        self.assertIsNone(filths[0].replacement_string)

    # --- ConfigurationChangedError before any result is delivered ------------------

    def test_clean_may_raise_configuration_changed_error_before_delivery(self):
        # The contract permits either finishing on the snapshot (exercised by the
        # blocking tests above) or rejecting the run before any result is
        # delivered.  This test pins the rejection branch: two detectors are
        # registered, the first blocks, and the change is observed by the check
        # between the two detectors - before any result is delivered.
        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[GateDetector(entered, release), ExtraDetector()])
        box = {}

        def run():
            try:
                scrubber.clean('a@example.com and extra')
            except BaseException as exc:
                box['error'] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.add_post_processor(PrefixSuffixReplacer(name='added_late'))
        release.set()
        worker.join(10)
        self.assertIsInstance(box['error'], ConfigurationChangedError)

    def test_iterator_raises_configuration_changed_error_before_first_item(self):
        # The blocking detector is followed by another one, so the check between
        # the two detectors observes the change before any filth is yielded.
        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[GateDetector(entered, release), ExtraDetector()])
        iterator = scrubber.iter_filth('a@example.com and extra', run_post_processors=False)
        box = {}

        def run():
            try:
                next(iterator)
            except BaseException as exc:
                box['error'] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.add_post_processor(PrefixSuffixReplacer(name='added_late'))
        release.set()
        worker.join(10)
        self.assertIsInstance(box['error'], ConfigurationChangedError)
        # Nothing was delivered, so a fresh iterator on the new configuration works.
        self.assertEqual(sorted(f.type for f in scrubber.iter_filth('a@example.com and extra',
                                                                    run_post_processors=False)),
                         ['email', 'extra'])

    def test_post_processor_change_is_rejected_before_iteration_delivers(self):
        # Two post-processors: the first blocks, and the check between them
        # observes the removal before the iteration yields anything.
        entered = threading.Event()
        release = threading.Event()
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[GatePostProcessor(entered, release),
                                 PrefixSuffixReplacer(name='second_processor', prefix='((', suffix='))')],
        )
        iterator = scrubber.iter_filth_documents(['a@example.com'])
        box = {}

        def run():
            try:
                list(iterator)
            except BaseException as exc:
                box['error'] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.remove_post_processor('second_processor')
        release.set()
        worker.join(10)
        self.assertIsInstance(box['error'], ConfigurationChangedError)

    def test_callback_that_reconfigures_scrubber_is_rejected_before_delivery(self):
        # The reconfiguring processor is followed by another one; the check
        # between them raises before any result can be delivered.
        scrubber = make_scrubber()
        scrubber.add_post_processor(ReconfiguringPostProcessor(scrubber))
        scrubber.add_post_processor(PrefixSuffixReplacer(name='final_processor', prefix='((', suffix='))'))
        with self.assertRaises(ConfigurationChangedError):
            scrubber.clean('a@example.com')
        # A scrubber that was never reconfigured behaves normally.
        self.assertEqual(make_scrubber().clean('a@example.com'), 'EMAIL-0')

    # --- scope numbering: rejected runs consume no numbers -------------------------

    def test_rejected_numbered_clean_commits_no_numbers_and_keeps_old_ones(self):
        scope = NumberingScope()
        good = make_scrubber()
        self.assertEqual(good.clean('committed@example.com', numbering=scope), 'EMAIL-0')

        # A second detector follows the blocking one so the between-detector
        # check deterministically observes the reconfiguration.
        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[GateDetector(entered, release), ExtraDetector()])
        box = {}

        def run():
            try:
                scrubber.clean('rejected@example.com', numbering=scope)
            except BaseException as exc:
                box['error'] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.remove_detector('extra_detector')
        release.set()
        worker.join(10)
        self.assertIsInstance(box['error'], ConfigurationChangedError)

        # The rejected call's tentative numbers are neither visible nor consumed.
        self.assertIsNone(scope.lookup('email', 'rejected@example.com'))
        self.assertEqual(scope.lookup('email', 'committed@example.com'), 0)
        # A later successful call continues at 1, proving number 1 was not taken.
        self.assertEqual(good.clean('new@example.com', numbering=scope), 'EMAIL-1')
        self.assertEqual(scope.lookup('email', 'new@example.com'), 1)

    def test_rejected_numbered_clean_documents_consumes_no_numbers(self):
        scope = NumberingScope()
        good = make_scrubber()
        good.clean_documents(['committed@example.com'], numbering=scope)

        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[GateDetector(entered, release), ExtraDetector()])
        box = {}

        def run():
            try:
                scrubber.clean_documents(['x@example.com', 'y@example.com'], numbering=scope)
            except BaseException as exc:
                box['error'] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.remove_detector('extra_detector')
        release.set()
        worker.join(10)
        self.assertIsInstance(box['error'], ConfigurationChangedError)

        self.assertIsNone(scope.lookup('email', 'x@example.com'))
        self.assertIsNone(scope.lookup('email', 'y@example.com'))
        self.assertEqual(good.clean_documents(['next@example.com'], numbering=scope), ['EMAIL-1'])

    # --- plugin exceptions and no re-runs ------------------------------------------

    def test_plugin_exception_propagates_unchanged(self):
        scrubber = scrubadub.Scrubber(
            detector_list=[RaisingDetector()],
            post_processor_list=[count_replacer()],
        )
        with self.assertRaises(ValueError) as context:
            scrubber.clean('a@example.com')
        self.assertEqual(str(context.exception), 'detector failed on purpose')

        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), RaisingPostProcessor()],
        )
        with self.assertRaises(RuntimeError) as context:
            scrubber.clean('a@example.com')
        self.assertEqual(str(context.exception), 'post processor failed on purpose')

    def test_executed_post_processor_is_not_rerun_after_configuration_change(self):
        entered = threading.Event()
        release = threading.Event()
        counter = {'runs': 0}
        # The counting processor runs first and the blocking one second, with a
        # third processor following it; the check between the gate and the third
        # processor observes the change, after the counting processor has run
        # exactly once.
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[
                CountingPostProcessor(counter),
                GatePostProcessor(entered, release),
                PrefixSuffixReplacer(name='trailing_processor', prefix='((', suffix='))'),
            ],
        )
        box = {}

        def run():
            try:
                scrubber.clean('a@example.com')
            except BaseException as exc:
                box['error'] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        scrubber.add_post_processor(PrefixSuffixReplacer(name='late'))
        release.set()
        worker.join(10)
        self.assertIsInstance(box['error'], ConfigurationChangedError)
        # The counting processor ran exactly once before the change was detected
        # and was never re-run.
        self.assertEqual(counter['runs'], 1)

    # --- concurrency: blocked callbacks do not block reconfiguration ----------------

    def test_reconfiguration_completes_while_detector_callback_is_blocked(self):
        entered = threading.Event()
        release = threading.Event()
        scrubber = make_scrubber(detectors=[GateDetector(entered, release)])

        def run():
            try:
                list(scrubber.iter_filth_documents(['a@example.com'], run_post_processors=False))
            except ConfigurationChangedError:
                pass

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))

        completed = threading.Event()

        def reconfigure():
            scrubber.add_detector(ExtraDetector())
            scrubber.remove_detector('extra_detector')
            scrubber.add_post_processor(PrefixSuffixReplacer(name='while_blocked'))
            scrubber.remove_post_processor('while_blocked')
            completed.set()

        config_thread = threading.Thread(target=reconfigure)
        config_thread.start()
        self.assertTrue(completed.wait(5), 'reconfiguration blocked behind the detector callback')
        config_thread.join(10)

        release.set()
        worker.join(10)

    def test_other_scope_run_completes_while_a_callback_is_blocked(self):
        entered = threading.Event()
        release = threading.Event()
        blocked_scrubber = make_scrubber(detectors=[GateDetector(entered, release)])
        blocked_scope = NumberingScope()
        other_scrubber = make_scrubber()
        other_scope = NumberingScope()
        box = {}

        def blocked_run():
            try:
                blocked_scrubber.clean('blocked@example.com', numbering=blocked_scope)
            except BaseException as exc:  # pragma: no cover
                box['error'] = exc

        worker = threading.Thread(target=blocked_run)
        worker.start()
        self.assertTrue(entered.wait(5))

        # A run on a different NumberingScope must not wait on the blocked callback.
        self.assertTrue(wait_until(lambda: True, timeout=0.1))
        result = other_scrubber.clean('independent@example.com', numbering=other_scope)
        self.assertEqual(result, 'EMAIL-0')
        self.assertEqual(other_scope.lookup('email', 'independent@example.com'), 0)
        # The blocked call's tentative number stays uncommitted meanwhile.
        self.assertIsNone(blocked_scope.lookup('email', 'blocked@example.com'))

        release.set()
        worker.join(10)
        self.assertEqual(box, {})
        self.assertEqual(blocked_scope.lookup('email', 'blocked@example.com'), 0)

    # --- no false positives ---------------------------------------------------------

    def test_no_error_when_nothing_was_reconfigured(self):
        scrubber = make_scrubber()
        # Repeated runs and full iterations never raise without a real change.
        for _ in range(5):
            self.assertEqual(scrubber.clean('a@example.com and b@example.com'),
                             'EMAIL-0 and EMAIL-1')
            self.assertEqual(
                sorted(f.type for f in scrubber.iter_filth('a@example.com', run_post_processors=False)),
                ['email'],
            )
            self.assertEqual(
                scrubber.clean_documents(['a@example.com', 'b@example.com']),
                ['EMAIL-0', 'EMAIL-1'],
            )

    def test_mutating_registered_object_attributes_is_not_a_configuration_change(self):
        entered = threading.Event()
        release = threading.Event()
        replacer = count_replacer()

        class AttributeMutatingDetector(EmailDetector):
            name = 'attribute_mutating_detector'

            def iter_filth(self, text, document_name=None):
                entered.set()
                release.wait(10)
                yield from super().iter_filth(text, document_name=document_name)

        scrubber = scrubadub.Scrubber(
            detector_list=[AttributeMutatingDetector()],
            post_processor_list=[replacer],
        )
        errors = []
        results = {}

        def run():
            try:
                results['clean'] = scrubber.clean('a@example.com')
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(entered.wait(5))
        # Attribute changes on already registered objects are explicitly out of
        # scope: neither the version counters nor the run are affected.
        replacer.include_hash = True
        replacer.separator = '::'
        scrubber._detectors['attribute_mutating_detector'].locale = 'en_GB'
        release.set()
        worker.join(10)
        self.assertEqual(errors, [])
        # The snapshot holds the same replacer object, so its mutated attribute
        # is visible - but no ConfigurationChangedError is raised either way.
        self.assertIn('EMAIL', results['clean'])

    def test_failed_add_and_remove_do_not_count_as_changes(self):
        scrubber = make_scrubber()
        # Re-adding an existing name raises KeyError and must not bump the version.
        with self.assertRaises(KeyError):
            scrubber.add_detector(EmailDetector())
        with self.assertRaises(KeyError):
            scrubber.add_post_processor(count_replacer())
        # Removing an unknown detector name raises KeyError (dict.pop) and must
        # not be treated as a configuration change either.
        with self.assertRaises(KeyError):
            scrubber.remove_detector('not_registered')
        # Removing an unknown post-processor name is a silent no-op (unchanged
        # historical behaviour) and likewise changes nothing.
        scrubber.remove_post_processor('not_registered')

        # The untouched configuration still works exactly as before.
        self.assertEqual(scrubber.clean('a@example.com'), 'EMAIL-0')
        self.assertEqual(
            sorted(f.type for f in scrubber.iter_filth('a@example.com', run_post_processors=False)),
            ['email'],
        )


if __name__ == '__main__':
    unittest.main()
