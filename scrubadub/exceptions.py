

# this is the base exception that is thrown by scrubadub to make it
# easy to suppress all Scrubadub exceptions
class ScrubadubException(Exception):

    def __init__(self, *args, **kwargs):
        self.issues_url = 'http://github.com/LeapBeyond/scrubadub/issues'

    def render(self, msg):
        return msg % vars(self)


class UnicodeRequired(ScrubadubException):
    """Scrubadub requires unicode. Throw a useful error to lead users to
    the promised land.
    """

    def __str__(self):
        return self.render((
            'scrubadub works best with unicode.\n'
            'Frustrated by unicode?\n'
            'Yeah, me too.\n'
            'But unicode sandwiches are awesome.\n'
            'http://bit.ly/unipain @nedbat\n'
        ))


class UnexpectedFilth(ScrubadubException):
    pass


class FilthMergeError(ScrubadubException):
    pass


class InvalidReplaceWith(ScrubadubException):

    def __init__(self, replace_with):
        super(InvalidReplaceWith, self).__init__()
        self.replace_with = replace_with

    def __str__(self):
        return self.render((
            'Invalid replace_with parameter %(replace_with)s. Can only use '
            '`placeholder` for the time being. If you have other ideas for '
            'replace_with functionality, please make a suggestion at '
            '%(issues_url)s'
        ))


class ConfigurationChangedError(ScrubadubException):
    """Raised when the detectors or post-processors registered on a
    :class:`~scrubadub.Scrubber` are successfully added or removed while a
    cleaning call or filth iteration that started earlier is still in
    progress.

    Every processing run works from an immutable snapshot of the detectors and
    post-processors that were registered when the run started (``clean`` and
    ``clean_documents`` freeze their configuration when called; ``iter_filth``
    and ``iter_filth_documents`` freeze theirs on the first ``next`` call).  A
    run may either complete using that snapshot or raise this error before it
    delivers any result; once an iterator has yielded its first filth the rest
    of the iteration is always delivered from the same snapshot.
    """
