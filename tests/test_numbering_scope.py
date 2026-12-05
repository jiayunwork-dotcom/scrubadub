"""Tests for ``scrubadub.NumberingScope`` and scope-shared replacement numbers.

These tests exercise the feature described in the NumberingScope specification:

* the same scope object continues numbering across ``Scrubber.clean`` and
  ``Scrubber.clean_documents`` calls (the cross-report use case);
* list-of-strings and string-keyed-dict documents keep their container type and
  order, while numbering follows list order / ascending dict keys;
* each ``Filth.type`` numbers from ``0`` and equal ``text.lower()`` shares a
  number; ordering follows start position, then longer-first, then original
  detection order;
* merged (overlapping) hits number every sub-hit separately and reuse the
  existing ``FilthReplacer`` label format;
* validation failures raise ``ValueError``;
* a cleaning call only commits its numbers when it succeeds and ``lookup``
  never shows tentative numbers;
* same-scope calls are serialised and different scopes do not block each other.

The overlap cases reuse the repository's existing overlap/replacement fixtures:
the multiple identical email detectors from
``ScrubberTestCase.test_add_detector_instance_with_name`` and the
``MergedFilth(EmailFilth(...), TestFilth(...))`` label fixture from
``FilthTypeReplacerTestCase.test_label_maker``.
"""

import re
import threading
import time
import unittest

import scrubadub
from scrubadub import NumberingScope
from scrubadub.detectors import EmailDetector, RegexDetector
from scrubadub.filth import EmailFilth, Filth, MergedFilth
from scrubadub.post_processors import FilthReplacer, PostProcessor, PrefixSuffixReplacer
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


# --- Controlled overlap fixtures -------------------------------------------------

class FixtureTestFilth(Filth):
    """A stand-in for the ``TestFilth`` used in test_postprocessor_filth_replacer."""
    type = 'test_type'


class AbEmailDetector(RegexDetector):
    """Matches the two-character span ``ab`` as an email-type filth."""
    name = 'fixture_email_ab'
    filth_cls = EmailFilth
    regex = re.compile(r'ab')


class BTestDetector(RegexDetector):
    """Matches the single character ``b`` (inside ``ab``) as a test-type filth."""
    name = 'fixture_test_b'
    filth_cls = FixtureTestFilth
    regex = re.compile(r'b')


class NestedFilth(Filth):
    type = 'nested_type'


class LongSpanDetector(RegexDetector):
    name = 'nested_long'
    filth_cls = NestedFilth
    regex = re.compile(r'abcde')


class ShortSpanDetector(RegexDetector):
    name = 'nested_short'
    filth_cls = NestedFilth
    regex = re.compile(r'abc')


class AlphaFilth(Filth):
    type = 'alpha_type'


class BetaFilth(Filth):
    type = 'beta_type'


class AlphaDetector(RegexDetector):
    name = 'tie_alpha'
    filth_cls = AlphaFilth
    regex = re.compile(r'abc')


class BetaDetector(RegexDetector):
    name = 'tie_beta'
    filth_cls = BetaFilth
    regex = re.compile(r'abc')


class AnimalFilth(Filth):
    type = 'animal'


class AnimalDetector(RegexDetector):
    name = 'animal_detector'
    filth_cls = AnimalFilth
    regex = re.compile(r'cat|dog')


class RaisingDetector(EmailDetector):
    name = 'raising_detector'

    def iter_filth(self, text, document_name=None):
        raise ValueError('detector failed on purpose')
        yield  # pragma: no cover - makes this a generator


class RaisingPostProcessor(PostProcessor):
    name = 'raising_post_processor'

    def process_filth(self, filth_list):
        raise RuntimeError('post processor failed on purpose')


class GatePostProcessor(PostProcessor):
    """Blocks inside ``process_filth`` until ``release`` is set."""
    name = 'gate_post_processor'

    def __init__(self, entered, release):
        super().__init__()
        self.entered = entered
        self.release = release

    def process_filth(self, filth_list):
        self.entered.set()
        self.release.wait(10)
        return filth_list


def wait_until(predicate, timeout=5.0):
    deadline = threading.Event()
    end = threading.Timer(timeout, deadline.set)
    end.start()
    while not predicate() and not deadline.is_set():
        threading.Event().wait(0.01)
    end.cancel()
    return predicate()


class NumberingScopeTestCase(unittest.TestCase):
    def setUp(self):
        FilthReplacerClass.reset_lookup()

    def tearDown(self):
        FilthReplacerClass.reset_lookup()

    # --- public API --------------------------------------------------------------

    def test_scope_is_exported_and_lookup_returns_none_for_unknown(self):
        self.assertIs(scrubadub.NumberingScope, NumberingScope)
        scope = NumberingScope()
        self.assertIsNone(scope.lookup('email', 'joe@example.com'))
        self.assertIsNone(scope.lookup('email', 'JOE@EXAMPLE.COM'))

    # --- the headline cross-report use case --------------------------------------

    def test_same_email_gets_same_number_across_reports(self):
        scope = NumberingScope()
        scrubber = make_scrubber()

        first = scrubber.clean('Report one: contact joe@example.com today', numbering=scope)
        self.assertEqual(first, 'Report one: contact EMAIL-0 today')
        self.assertEqual(scope.lookup('email', 'joe@example.com'), 0)

        # The same scope object continues numbering in later calls/reports.
        second = scrubber.clean('Report two: joe@example.com is the contact', numbering=scope)
        self.assertEqual(second, 'Report two: EMAIL-0 is the contact')
        self.assertEqual(scope.lookup('email', 'joe@example.com'), 0)

        # Case-insensitive text matching shares the number too.
        third = scrubber.clean('Report three: JOE@EXAMPLE.COM again', numbering=scope)
        self.assertEqual(third, 'Report three: EMAIL-0 again')
        self.assertEqual(scope.lookup('email', 'JOE@EXAMPLE.COM'), 0)

        # A new email in a later report gets the next number, while the old one keeps its number.
        fourth = scrubber.clean(
            'Report four: jane@example.com and joe@example.com', numbering=scope
        )
        self.assertEqual(fourth, 'Report four: EMAIL-1 and EMAIL-0')
        self.assertEqual(scope.lookup('email', 'jane@example.com'), 1)
        self.assertEqual(scope.lookup('email', 'joe@example.com'), 0)
        self.assertIsNone(scope.lookup('email', 'nobody@example.com'))

    def test_numbers_restart_at_zero_for_each_type(self):
        scope = NumberingScope()
        scrubber = make_scrubber(detectors=[AbEmailDetector(), BTestDetector()])

        result = scrubber.clean('ab', numbering=scope)
        # Both types have their own counter starting at zero; the existing label format joins the
        # sorted per-sub-hit pieces with '+'.
        self.assertEqual(result, 'EMAIL-0+TEST_TYPE-0')
        self.assertEqual(scope.lookup('email', 'ab'), 0)
        self.assertEqual(scope.lookup('test_type', 'b'), 0)

        # Each type keeps an independent counter; a new text of an existing type gets the next number.
        animal_scrubber = make_scrubber(detectors=[AnimalDetector()])
        animal_scope = NumberingScope()
        self.assertEqual(animal_scrubber.clean('cat and dog', numbering=animal_scope),
                         'ANIMAL-0 and ANIMAL-1')
        self.assertEqual(animal_scope.lookup('animal', 'cat'), 0)
        self.assertEqual(animal_scope.lookup('animal', 'dog'), 1)

        # A later call reuses the committed numbers for the same texts, while the within-document
        # position order determines which number appears first in the output.
        self.assertEqual(animal_scrubber.clean('dog and cat', numbering=animal_scope),
                         'ANIMAL-1 and ANIMAL-0')

    def test_scopes_are_independent_numbering_tables(self):
        scrubber = make_scrubber()
        scope_a = NumberingScope()
        scope_b = NumberingScope()

        self.assertEqual(scrubber.clean('foo@example.com', numbering=scope_a), 'EMAIL-0')
        self.assertEqual(scrubber.clean('foo@example.com', numbering=scope_b), 'EMAIL-0')
        self.assertEqual(scrubber.clean('bar@example.com', numbering=scope_a), 'EMAIL-1')
        self.assertEqual(scrubber.clean('bar@example.com', numbering=scope_b), 'EMAIL-1')

        self.assertEqual(scope_a.lookup('email', 'foo@example.com'), 0)
        self.assertEqual(scope_b.lookup('email', 'foo@example.com'), 0)
        self.assertEqual(scope_a.lookup('email', 'bar@example.com'), 1)
        self.assertEqual(scope_b.lookup('email', 'bar@example.com'), 1)

    def test_scope_and_legacy_lookup_table_never_share_numbers(self):
        # A scope-enabled call must not allocate from the process-wide FilthReplacer table.
        scope = NumberingScope()
        scrubber = make_scrubber()
        self.assertEqual(scrubber.clean('scope-only@example.com', numbering=scope), 'EMAIL-0')
        self.assertEqual(dict(FilthReplacerClass.typed_lookup['email'].table), {})
        self.assertEqual(scope.lookup('email', 'scope-only@example.com'), 0)

        # The legacy path still uses its own table and starts at zero after reset.
        legacy = make_scrubber()
        self.assertEqual(legacy.clean('legacy@example.com'), 'EMAIL-0')
        self.assertEqual(legacy.clean('scope-only@example.com'), 'EMAIL-1')
        self.assertEqual(dict(FilthReplacerClass.typed_lookup['email'].table), {
            'legacy@example.com': 0,
            'scope-only@example.com': 1,
        })

        # A fresh scope is unaffected by numbers consumed through the legacy table.
        fresh_scope = NumberingScope()
        self.assertEqual(legacy.clean('legacy@example.com', numbering=fresh_scope), 'EMAIL-0')
        self.assertEqual(fresh_scope.lookup('email', 'legacy@example.com'), 0)

    def test_omitted_and_none_numbering_keep_legacy_behavior(self):
        text = (
            'Contact me at taylordaniel@example.com or hernandezjenna@example.com, '
            'but taylordaniel@example.com is probably better.'
        )
        expected = (
            'Contact me at EMAIL-0 or EMAIL-1, but EMAIL-0 is probably better.'
        )
        scrubber = make_scrubber()

        FilthReplacerClass.reset_lookup()
        self.assertEqual(scrubber.clean(text), expected)

        FilthReplacerClass.reset_lookup()
        self.assertEqual(scrubber.clean(text, numbering=None), expected)

        # The legacy class-level table is shared across scrubbers (the problem the scope solves):
        # the two emails above already own numbers 0 and 1, so a new scrubber's new email continues at 2,
        # and the previously seen email keeps its number.
        other = make_scrubber()
        self.assertEqual(other.clean('brandnew@example.com'), 'EMAIL-2')
        self.assertEqual(other.clean('taylordaniel@example.com'), 'EMAIL-0')

    # --- validation --------------------------------------------------------------

    def test_wrong_numbering_type_raises_value_error(self):
        scrubber = make_scrubber()
        for bad_numbering in ['scope', 1, 1.5, object(), {'a': 1}, ['scope']]:
            with self.subTest(bad_numbering=bad_numbering):
                with self.assertRaises(ValueError):
                    scrubber.clean('a@example.com', numbering=bad_numbering)
                with self.assertRaises(ValueError):
                    scrubber.clean_documents(['a@example.com'], numbering=bad_numbering)

    def test_first_post_processor_must_be_required_builtin_replacer(self):
        scope = NumberingScope()

        # No post-processors at all (a default Scrubber has no autoloaded post-processors).
        with self.assertRaises(ValueError):
            scrubadub.Scrubber(detector_list=[EmailDetector()]).clean(
                'a@example.com', numbering=scope
            )

        # A custom first post-processor is rejected.
        with self.assertRaises(ValueError):
            scrubadub.Scrubber(
                detector_list=[EmailDetector()],
                post_processor_list=[RaisingPostProcessor()],
            ).clean('a@example.com', numbering=scope)

        # The built-in replacer is only accepted with the exact required flags.
        bad_configs = [
            dict(include_type=True, include_count=False, include_hash=False),
            dict(include_type=False, include_count=True, include_hash=False),
            dict(include_type=True, include_count=True, include_hash=True),
            dict(include_type=False, include_count=False, include_hash=False),
            dict(include_type=False, include_count=True, include_hash=True),
        ]
        for config in bad_configs:
            with self.subTest(config=config):
                bad_scrubber = scrubadub.Scrubber(
                    detector_list=[EmailDetector()],
                    post_processor_list=[FilthReplacer(**config)],
                )
                with self.assertRaises(ValueError):
                    bad_scrubber.clean('a@example.com', numbering=NumberingScope())

    def test_required_replacer_with_later_string_processor_works(self):
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[
                count_replacer(),
                PrefixSuffixReplacer(prefix='{{', suffix='}}'),
            ],
        )
        scope = NumberingScope()
        self.assertEqual(
            scrubber.clean('joe@example.com', numbering=scope),
            '{{EMAIL-0}}',
        )
        # The scope number was produced by the first replacer; the later processor only changed the string.
        self.assertEqual(scope.lookup('email', 'joe@example.com'), 0)

    def test_dict_documents_with_non_string_keys_raise_value_error(self):
        scrubber = make_scrubber()
        scope = NumberingScope()
        for bad_key in [1, 2.5, None, ('a',), True]:
            with self.subTest(bad_key=bad_key):
                with self.assertRaises(ValueError):
                    scrubber.clean_documents({bad_key: 'a@example.com'}, numbering=scope)

    def test_clean_documents_with_unsupported_container_keeps_type_error(self):
        scrubber = make_scrubber()
        with self.assertRaises(TypeError):
            scrubber.clean_documents('a@example.com', numbering=NumberingScope())

    # --- documents container and ordering -----------------------------------------

    def test_clean_documents_list_keeps_list_and_follows_list_order(self):
        documents = [
            'b@example.com a@example.com',
            'a@example.com c@example.com',
            'd@example.com',
        ]
        scope = NumberingScope()
        result = make_scrubber().clean_documents(documents, numbering=scope)

        self.assertIsInstance(result, list)
        self.assertEqual(
            result,
            [
                'EMAIL-0 EMAIL-1',   # doc 0: b first (position), then a
                'EMAIL-1 EMAIL-2',   # doc 1: a reuses 1, c is new
                'EMAIL-3',            # doc 2: d
            ],
        )
        self.assertEqual(scope.lookup('email', 'b@example.com'), 0)
        self.assertEqual(scope.lookup('email', 'a@example.com'), 1)
        self.assertEqual(scope.lookup('email', 'c@example.com'), 2)
        self.assertEqual(scope.lookup('email', 'd@example.com'), 3)

    def test_clean_documents_dict_numbers_by_sorted_keys_but_keeps_insertion_order(self):
        documents = {
            'z_report.txt': 'a@example.com',
            'a_report.txt': 'b@example.com',
            'm_report.txt': 'c@example.com',
        }
        scope = NumberingScope()
        result = make_scrubber().clean_documents(documents, numbering=scope)

        self.assertIsInstance(result, dict)
        # The returned mapping keeps the input insertion order and keys.
        self.assertEqual(list(result.keys()), ['z_report.txt', 'a_report.txt', 'm_report.txt'])
        # Numbering follows ascending keys: a_report (b), m_report (c), z_report (a).
        self.assertEqual(result['a_report.txt'], 'EMAIL-0')
        self.assertEqual(result['m_report.txt'], 'EMAIL-1')
        self.assertEqual(result['z_report.txt'], 'EMAIL-2')
        self.assertEqual(scope.lookup('email', 'b@example.com'), 0)
        self.assertEqual(scope.lookup('email', 'c@example.com'), 1)
        self.assertEqual(scope.lookup('email', 'a@example.com'), 2)

    def test_scope_shared_between_clean_and_clean_documents(self):
        scrubber = make_scrubber()
        scope = NumberingScope()

        self.assertEqual(scrubber.clean('joe@example.com', numbering=scope), 'EMAIL-0')
        self.assertEqual(
            scrubber.clean_documents(
                ['joe@example.com', 'new@example.com'], numbering=scope
            ),
            ['EMAIL-0', 'EMAIL-1'],
        )
        self.assertEqual(
            scrubber.clean_documents(
                {'report.txt': 'joe@example.com and newer@example.com'}, numbering=scope
            ),
            {'report.txt': 'EMAIL-0 and EMAIL-2'},
        )
        self.assertEqual(scrubber.clean('joe@example.com', numbering=scope), 'EMAIL-0')
        self.assertEqual(scope.lookup('email', 'newer@example.com'), 2)

    def test_empty_documents(self):
        scrubber = make_scrubber()
        scope = NumberingScope()
        self.assertEqual(scrubber.clean_documents([], numbering=scope), [])
        self.assertEqual(scrubber.clean_documents({}, numbering=scope), {})
        self.assertEqual(scope.lookup('email', 'x@example.com'), None)

    # --- overlap / merged hit ordering and label format --------------------------

    def test_same_start_longer_span_gets_lower_number(self):
        scrubber = make_scrubber(detectors=[LongSpanDetector(), ShortSpanDetector()])
        scope = NumberingScope()

        result = scrubber.clean('abcde', numbering=scope)
        # The two overlapping sub-hits are numbered separately and assembled with the existing format.
        self.assertEqual(result, 'NESTED_TYPE-0+NESTED_TYPE-1')
        # Longer span (abcde, end=5) is ordered before the shorter (abc, end=3) at the same start.
        self.assertEqual(scope.lookup('nested_type', 'abcde'), 0)
        self.assertEqual(scope.lookup('nested_type', 'abc'), 1)

    def test_exact_tie_overlap_merges_and_numbers_each_subhit(self):
        # Two detectors matching the exact same span with different types are merged into one hit;
        # each sub-hit is numbered by its own type counter and the label keeps the existing '+' format.
        scrubber = make_scrubber(detectors=[AlphaDetector(), BetaDetector()])
        scope = NumberingScope()

        result = scrubber.clean('abc', numbering=scope)
        self.assertEqual(result, 'ALPHA_TYPE-0+BETA_TYPE-0')
        self.assertEqual(scope.lookup('alpha_type', 'abc'), 0)
        self.assertEqual(scope.lookup('beta_type', 'abc'), 0)

        filths = list(scrubber.iter_filth('abc', run_post_processors=False))
        self.assertEqual(len(filths), 1)
        self.assertIsInstance(filths[0], MergedFilth)
        self.assertEqual([type(f).__name__ for f in filths[0].filths], ['AlphaFilth', 'BetaFilth'])

    def test_exact_ties_keep_original_detection_order(self):
        # White-box check of the ordering helper's stable tie-break.
        f_alpha = Filth(beg=0, end=3, text='abc', document_name='0')
        f_alpha.type = 'alpha_type'
        f_beta = Filth(beg=0, end=3, text='abc', document_name='0')
        f_beta.type = 'beta_type'
        f_long = Filth(beg=0, end=5, text='abcde', document_name='0')
        f_long.type = 'nested_type'

        # Input order is the original detection order; the stable sort keeps it for fully tied spans.
        ordered = scrubadub.Scrubber._ordered_numbering_leaves(
            [f_alpha, f_beta, f_long], {'0': 0}
        )
        # Longer span first at the same start; the two equal spans keep detection order (alpha, beta).
        self.assertEqual([f.type for f in ordered], ['nested_type', 'alpha_type', 'beta_type'])

        # Document ranks override the internal lexicographic document names.
        f_doc1 = Filth(beg=0, end=1, text='a', document_name='10')
        f_doc1.type = 'email'
        f_doc0 = Filth(beg=0, end=1, text='b', document_name='0')
        f_doc0.type = 'email'
        ordered = scrubadub.Scrubber._ordered_numbering_leaves(
            [f_doc1, f_doc0], {'0': 0, '10': 10}
        )
        self.assertEqual([f.document_name for f in ordered], ['0', '10'])

    def test_multiple_identical_email_detectors_merge_and_share_number(self):
        # Mirrors ScrubberTestCase.test_add_detector_instance_with_name: three email detectors with
        # distinct names all detect the same address and are merged into one MergedFilth.
        scrubber = scrubadub.Scrubber(
            detector_list=[
                EmailDetector(name='email_one'),
                EmailDetector(name='email_two'),
                EmailDetector(name='email_three'),
            ],
            post_processor_list=[count_replacer()],
        )
        scope = NumberingScope()
        text = 'hello jane@example.com'
        result = scrubber.clean(text, numbering=scope)
        self.assertEqual(result, 'hello EMAIL-0')

        filths = list(scrubber.iter_filth(text, run_post_processors=False))
        self.assertEqual(len(filths), 1)
        self.assertIsInstance(filths[0], MergedFilth)
        self.assertEqual(len(filths[0].filths), 3)
        self.assertEqual(scope.lookup('email', 'jane@example.com'), 0)

    def test_merged_email_and_test_fixture_uses_existing_label_format(self):
        # Directly reuses the overlap/replacement fixture shape from
        # FilthTypeReplacerTestCase.test_label_maker:
        #   MergedFilth(EmailFilth(0, 2, 'ab'), TestFilth(1, 2, 'b')) -> 'EMAIL+TEST_TYPE'
        scrubber = make_scrubber(detectors=[AbEmailDetector(), BTestDetector()])
        scope = NumberingScope()

        self.assertEqual(scrubber.clean('ab', numbering=scope), 'EMAIL-0+TEST_TYPE-0')

        # The separator/uppercase behaviour of the built-in replacer is unchanged.
        separator_scrubber = scrubadub.Scrubber(
            detector_list=[AbEmailDetector(), BTestDetector()],
            post_processor_list=[count_replacer(separator='::', uppercase=False)],
        )
        self.assertEqual(
            separator_scrubber.clean('ab', numbering=NumberingScope()),
            'email-0::test_type-0',
        )

        # A later prefix/suffix processor wraps the single assembled merged label once.
        wrapped = scrubadub.Scrubber(
            detector_list=[AbEmailDetector(), BTestDetector()],
            post_processor_list=[count_replacer(), PrefixSuffixReplacer(prefix='<b>', suffix='</b>')],
        )
        self.assertEqual(
            wrapped.clean('ab', numbering=NumberingScope()),
            '<b>EMAIL-0+TEST_TYPE-0</b>',
        )

    def test_repo_overlap_fixture_text_cross_report(self):
        # The overlap-style text from ScrubberTestCase.test_filth_merge
        # ("you can skype me at john.doe", matched by the email detector).
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer()],
        )
        scope = NumberingScope()
        doc = 'you can skype me at john.doe'

        first = scrubber.clean(doc, numbering=scope)
        self.assertEqual(first, 'you can skype EMAIL-0')
        # The same overlapping-looking fixture in a second report reuses the number.
        second = scrubber.clean('again: ' + doc, numbering=scope)
        self.assertEqual(second, 'again: you can skype EMAIL-0')
        self.assertEqual(scope.lookup('email', 'me at john.doe'), 0)

    # --- atomic commit / rollback -------------------------------------------------

    def test_failing_post_processor_commits_no_numbers(self):
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), RaisingPostProcessor()],
        )
        scope = NumberingScope()

        with self.assertRaises(RuntimeError) as context:
            scrubber.clean('rollback@example.com', numbering=scope)
        self.assertEqual(str(context.exception), 'post processor failed on purpose')
        self.assertIsNone(scope.lookup('email', 'rollback@example.com'))

        # A subsequent successful call on the same scope starts the key at number 0.
        good_scrubber = make_scrubber()
        self.assertEqual(good_scrubber.clean('rollback@example.com', numbering=scope), 'EMAIL-0')
        self.assertEqual(scope.lookup('email', 'rollback@example.com'), 0)

    def test_failing_clean_documents_commits_no_numbers(self):
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), RaisingPostProcessor()],
        )
        scope = NumberingScope()
        with self.assertRaises(RuntimeError):
            scrubber.clean_documents(
                ['rollback-doc@example.com', 'other@example.com'], numbering=scope
            )
        self.assertIsNone(scope.lookup('email', 'rollback-doc@example.com'))
        self.assertIsNone(scope.lookup('email', 'other@example.com'))

        good_scrubber = make_scrubber()
        result = good_scrubber.clean_documents(
            ['rollback-doc@example.com', 'other@example.com'], numbering=scope
        )
        self.assertEqual(result, ['EMAIL-0', 'EMAIL-1'])

    def test_failing_detection_propagates_and_commits_nothing(self):
        scrubber = scrubadub.Scrubber(
            detector_list=[RaisingDetector()],
            post_processor_list=[count_replacer()],
        )
        scope = NumberingScope()
        with self.assertRaises(ValueError) as context:
            scrubber.clean('anything@example.com', numbering=scope)
        self.assertEqual(str(context.exception), 'detector failed on purpose')
        self.assertIsNone(scope.lookup('email', 'anything@example.com'))

    # --- concurrency --------------------------------------------------------------

    def test_concurrent_calls_same_scope_get_unique_serial_numbers(self):
        scrubber = make_scrubber()
        scope = NumberingScope()
        results = {}
        errors = []

        def worker(index):
            try:
                results[index] = scrubber.clean(
                    'user{:02d}@example.com'.format(index), numbering=scope
                )
            except BaseException as exc:  # pragma: no cover - reported via errors
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)

        self.assertEqual(errors, [])
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        numbers = []
        for index in range(16):
            output = results[index]
            number = int(output.split('EMAIL-')[1])
            numbers.append(number)
            self.assertEqual(
                scope.lookup('email', 'user{:02d}@example.com'.format(index)), number
            )
        self.assertEqual(sorted(numbers), list(range(16)))

    def test_blocked_same_scope_call_serializes_before_later_call(self):
        entered = threading.Event()
        release = threading.Event()
        scrubber = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), GatePostProcessor(entered, release)],
        )
        scope = NumberingScope()
        results = {}
        errors = []

        def run_first():
            try:
                results['first'] = scrubber.clean('first@example.com', numbering=scope)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        first_thread = threading.Thread(target=run_first)
        first_thread.start()
        self.assertTrue(entered.wait(5), 'first call never reached the blocking post-processor')

        # The in-flight (tentative) number is not visible through lookup, and lookup does not block
        # behind the call lock.
        self.assertIsNone(scope.lookup('email', 'first@example.com'))

        second_results = {}

        def run_second():
            try:
                second_results['second'] = scrubber.clean('second@example.com', numbering=scope)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        second_thread = threading.Thread(target=run_second)
        second_thread.start()
        self.assertTrue(wait_until(second_thread.is_alive), 'second call did not queue on the scope')
        self.assertTrue(second_thread.is_alive())

        release.set()
        first_thread.join(10)
        second_thread.join(10)
        self.assertEqual(errors, [])
        self.assertFalse(first_thread.is_alive())
        self.assertFalse(second_thread.is_alive())

        self.assertEqual(results['first'], 'EMAIL-0')
        self.assertEqual(second_results['second'], 'EMAIL-1')
        self.assertEqual(scope.lookup('email', 'first@example.com'), 0)
        self.assertEqual(scope.lookup('email', 'second@example.com'), 1)

    def test_blocked_post_processor_of_one_scope_does_not_block_another_scope(self):
        entered_a = threading.Event()
        release_a = threading.Event()
        scrubber_a = scrubadub.Scrubber(
            detector_list=[EmailDetector()],
            post_processor_list=[count_replacer(), GatePostProcessor(entered_a, release_a)],
        )
        scrubber_b = make_scrubber()
        scope_a = NumberingScope()
        scope_b = NumberingScope()
        results_a = {}
        errors = []

        def run_a():
            try:
                results_a['a'] = scrubber_a.clean('blocked-a@example.com', numbering=scope_a)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        thread_a = threading.Thread(target=run_a)
        thread_a.start()
        self.assertTrue(entered_a.wait(5))

        # A different scope must number and complete even though scope A's post-processor is blocked.
        started = time.monotonic()
        result_b = scrubber_b.clean('independent-b@example.com', numbering=scope_b)
        elapsed = time.monotonic() - started
        self.assertEqual(result_b, 'EMAIL-0')
        self.assertLess(elapsed, 5.0)
        self.assertEqual(scope_b.lookup('email', 'independent-b@example.com'), 0)
        # Scope A's tentative number is still uncommitted.
        self.assertIsNone(scope_a.lookup('email', 'blocked-a@example.com'))

        release_a.set()
        thread_a.join(10)
        self.assertEqual(errors, [])
        self.assertFalse(thread_a.is_alive())
        self.assertEqual(results_a['a'], 'EMAIL-0')
        self.assertEqual(scope_a.lookup('email', 'blocked-a@example.com'), 0)


if __name__ == '__main__':
    unittest.main()
