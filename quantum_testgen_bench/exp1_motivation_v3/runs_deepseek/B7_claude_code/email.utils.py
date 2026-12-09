"""Comprehensive pytest suite for the installed ``email.utils`` module.

All symbols are imported from the real installed package (never from
``target_source_readonly``).
"""

import datetime
import re
import random as _random
import warnings

import pytest

import email.utils as eu
from email.charset import Charset


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports_are_present():
    for name in eu.__all__:
        assert hasattr(eu, name), name


def test_all_star_import_matches():
    ns = {}
    exec("from email.utils import *", ns)
    for name in eu.__all__:
        assert name in ns


def test_module_constants():
    assert eu.COMMASPACE == ', '
    assert eu.EMPTYSTRING == ''
    assert eu.UEMPTYSTRING == ''
    assert eu.CRLF == '\r\n'
    assert eu.TICK == "'"
    assert eu.supports_strict_parsing is True


# ---------------------------------------------------------------------------
# formataddr
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,address,expected", [
    ('Foo Bar', 'foo@bar.com', 'Foo Bar <foo@bar.com>'),
    ('', 'foo@bar.com', 'foo@bar.com'),
    (None, 'foo@bar.com', 'foo@bar.com'),
    ('Eric', 'eric@example.com', 'Eric <eric@example.com>'),
])
def test_formataddr_basic(name, address, expected):
    assert eu.formataddr((name, address)) == expected


def test_formataddr_quotes_specials():
    assert eu.formataddr(('Foo, Bar', 'f@b.com')) == '"Foo, Bar" <f@b.com>'


def test_formataddr_escapes_quotes_and_backslashes():
    assert eu.formataddr(('Foo "x"', 'f@b.com')) == '"Foo \\"x\\"" <f@b.com>'
    assert eu.formataddr(('a\\b', 'f@b.com')) == '"a\\\\b" <f@b.com>'


def test_formataddr_non_ascii_uses_charset():
    result = eu.formataddr(('\xdcnicode', 'f@b.com'))
    assert result == '=?utf-8?q?=C3=9Cnicode?= <f@b.com>'


def test_formataddr_non_ascii_with_charset_object():
    ch = Charset('utf-8')
    result = eu.formataddr(('\xdcnicode', 'f@b.com'), charset=ch)
    assert result.startswith('=?utf-8?')
    assert result.endswith(' <f@b.com>')


def test_formataddr_non_ascii_custom_charset():
    result = eu.formataddr(('\xdcnicode', 'f@b.com'), charset='iso-8859-1')
    assert result == '=?iso-8859-1?q?=DCnicode?= <f@b.com>'


def test_formataddr_non_ascii_name_must_be_encodable():
    with pytest.raises(UnicodeEncodeError):
        eu.formataddr(('\xdcnicode', 'f@b.com'), charset='us-ascii')


def test_formataddr_non_ascii_address_raises():
    with pytest.raises(UnicodeError):
        eu.formataddr(('name', 'f\xdc@b.com'))


def test_formataddr_roundtrip_with_parseaddr():
    for pair in [('Foo Bar', 'foo@bar.com'), ('', 'a@b.com')]:
        assert eu.parseaddr(eu.formataddr(pair)) == pair


# ---------------------------------------------------------------------------
# parseaddr
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ('Foo Bar <foo@bar.com>', ('Foo Bar', 'foo@bar.com')),
    ('foo@bar.com', ('', 'foo@bar.com')),
    ('"Foo Bar" <foo@bar.com>', ('Foo Bar', 'foo@bar.com')),
    ('', ('', '')),
    ('   ', ('', '')),
])
def test_parseaddr_basic(raw, expected):
    assert eu.parseaddr(raw) == expected


def test_parseaddr_strict_rejects_malformed():
    assert eu.parseaddr('alice@example.com <bob@example.com>') == ('', '')


def test_parseaddr_non_strict_returns_first():
    assert eu.parseaddr('alice@example.com <bob@example.com>',
                         strict=False) == ('', 'alice@example.com')


def test_parseaddr_non_strict_empty():
    assert eu.parseaddr('', strict=False) == ('', '')


def test_parseaddr_list_input_uses_first():
    assert eu.parseaddr(['Foo <f@b.com>', 'ignored'], strict=True) == \
        ('Foo', 'f@b.com')


def test_parseaddr_non_str_returns_empty():
    assert eu.parseaddr(12345) == ('', '')
    assert eu.parseaddr(None) == ('', '')


def test_parseaddr_unbalanced_parens_invalid():
    assert eu.parseaddr('Foo <f@b.com> (') == ('', '')


def test_parseaddr_quoted_commas_in_name():
    assert eu.parseaddr('"Foo, Bar" <f@b.com>') == ('Foo, Bar', 'f@b.com')


# ---------------------------------------------------------------------------
# getaddresses
# ---------------------------------------------------------------------------

def test_getaddresses_simple():
    assert eu.getaddresses(['a@b.com, c@d.com']) == \
        [('', 'a@b.com'), ('', 'c@d.com')]


def test_getaddresses_multiple_fields():
    assert eu.getaddresses(['a@b.com', 'Foo <c@d.com>']) == \
        [('', 'a@b.com'), ('Foo', 'c@d.com')]


def test_getaddresses_strict_malformed_returns_empty_pair():
    assert eu.getaddresses(['a@b.com <c@d.com>']) == [('', '')]


def test_getaddresses_non_strict_malformed():
    assert eu.getaddresses(['alice@example.com <bob@example.com>'],
                           strict=False) == \
        [('', 'alice@example.com'), ('', 'bob@example.com')]


def test_getaddresses_empty_list():
    assert eu.getaddresses([]) == []


def test_getaddresses_quoted_comma_realname():
    assert eu.getaddresses(['"a, b" <x@y.com>']) == [('a, b', 'x@y.com')]


def test_getaddresses_non_str_values_coerced():
    assert eu.getaddresses([42]) == eu.getaddresses(['42'])


def test_getaddresses_type_check():
    with pytest.raises(TypeError):
        eu.getaddresses(['a@b.com'], strict='yes')


# ---------------------------------------------------------------------------
# unquote
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ('"abc"', 'abc'),
    ('<abc>', 'abc'),
    ('abc', 'abc'),
    ('""', '""'),
    ('<a>', 'a'),
    ('"a\\"b"', 'a"b'),
    ('"a\\\\b"', 'a\\b'),
    ('', ''),
    ('<', '<'),
])
def test_unquote(raw, expected):
    assert eu.unquote(raw) == expected


# ---------------------------------------------------------------------------
# formatdate / format_datetime
# ---------------------------------------------------------------------------

def test_formatdate_epoch_utc():
    assert eu.formatdate(0, localtime=False) == 'Thu, 01 Jan 1970 00:00:00 -0000'


def test_formatdate_epoch_usegmt():
    assert eu.formatdate(0, localtime=False, usegmt=True) == \
        'Thu, 01 Jan 1970 00:00:00 GMT'


def test_formatdate_localtime_disables_usegmt():
    out = eu.formatdate(0, localtime=True, usegmt=True)
    assert out.endswith('GMT') is False
    assert 'Thu, 01 Jan 1970' in out


def test_formatdate_known_timestamp():
    # 2001-11-09 01:08:47 UTC
    assert eu.formatdate(1005181727, localtime=False) == \
        'Fri, 09 Nov 2001 01:08:47 -0000'


def test_format_datetime_naive_gives_minus_zero():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0000'


def test_format_datetime_utc_offset():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47,
                           tzinfo=datetime.timezone.utc)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 +0000'


def test_format_datetime_usegmt():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47,
                           tzinfo=datetime.timezone.utc)
    assert eu.format_datetime(dt, usegmt=True) == \
        'Fri, 09 Nov 2001 01:08:47 GMT'


def test_format_datetime_non_utc_offset():
    tz = datetime.timezone(datetime.timedelta(hours=2))
    dt = datetime.datetime(2001, 11, 9, 3, 8, 47, tzinfo=tz)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 03:08:47 +0200'


def test_format_datetime_usegmt_requires_utc():
    with pytest.raises(ValueError):
        eu.format_datetime(datetime.datetime(2001, 1, 1), usegmt=True)


def test_format_datetime_usegmt_non_utc_aware_raises():
    tz = datetime.timezone(datetime.timedelta(hours=1))
    dt = datetime.datetime(2001, 1, 1, tzinfo=tz)
    with pytest.raises(ValueError):
        eu.format_datetime(dt, usegmt=True)


def test_formatdate_default_timeval_is_now(monkeypatch):
    monkeypatch.setattr(eu.time, 'time', lambda: 0)
    assert eu.formatdate(localtime=False) == 'Thu, 01 Jan 1970 00:00:00 -0000'


def test_roundtrip_format_parse():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47,
                           tzinfo=datetime.timezone.utc)
    s = eu.format_datetime(dt)
    assert eu.parsedate_to_datetime(s) == dt


# ---------------------------------------------------------------------------
# parsedate / parsedate_tz / parsedate_to_datetime / mktime_tz
# ---------------------------------------------------------------------------

def test_parsedate_tz_basic():
    assert eu.parsedate_tz('Fri, 09 Nov 2001 01:08:47 -0000') == \
        (2001, 11, 9, 1, 8, 47, 0, 1, -1, 0)


def test_parsedate_returns_nine_tuple():
    result = eu.parsedate('Fri, 09 Nov 2001 01:08:47 +0000')
    assert result == (2001, 11, 9, 1, 8, 47, 0, 1, -1)


def test_parsedate_invalid():
    assert eu.parsedate('not a date') is None
    assert eu.parsedate_tz('not a date') is None


def test_parsedate_to_datetime_naive_when_no_tz():
    dt = eu.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47')
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert dt.tzinfo is None


def test_parsedate_to_datetime_gmt_aware():
    dt = eu.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 GMT')
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47,
                                   tzinfo=datetime.timezone.utc)


def test_parsedate_to_datetime_offset():
    dt = eu.parsedate_to_datetime('Fri, 09 Nov 2001 03:08:47 +0200')
    assert dt.utcoffset() == datetime.timedelta(hours=2)
    assert dt.hour == 3


def test_parsedate_to_datetime_invalid():
    with pytest.raises(ValueError):
        eu.parsedate_to_datetime('garbage')


def test_mktime_tz_roundtrip():
    parsed = eu.parsedate_tz('Fri, 09 Nov 2001 01:08:47 +0000')
    assert eu.mktime_tz(parsed) == 1005181727


# ---------------------------------------------------------------------------
# make_msgid
# ---------------------------------------------------------------------------

def test_make_msgid_format():
    msgid = eu.make_msgid()
    assert msgid.startswith('<') and msgid.endswith('>')
    assert '@' in msgid


def test_make_msgid_idstring_and_domain():
    msgid = eu.make_msgid('xyz', 'dom.com')
    assert re.fullmatch(r'<\d+\.\d+\.\d+\.xyz@dom\.com>', msgid)


def test_make_msgid_domain_only():
    msgid = eu.make_msgid(domain='example.org')
    assert msgid.endswith('@example.org>')


def test_make_msgid_unique():
    assert eu.make_msgid() != eu.make_msgid()


def test_make_msgid_deterministic_with_seed(monkeypatch):
    monkeypatch.setattr(_random, 'getrandbits', lambda n: 12345)
    msgid = eu.make_msgid('id', 'example.com')
    assert '12345' in msgid


# ---------------------------------------------------------------------------
# RFC 2231 helpers
# ---------------------------------------------------------------------------

def test_decode_rfc2231_full():
    assert eu.decode_rfc2231("utf-8'en'foo%20bar") == \
        ('utf-8', 'en', 'foo%20bar')


def test_decode_rfc2231_missing_parts():
    assert eu.decode_rfc2231('foo') == (None, None, 'foo')
    assert eu.decode_rfc2231("utf-8'en'") == ('utf-8', 'en', '')


def test_encode_rfc2231_no_charset():
    assert eu.encode_rfc2231('a b') == 'a%20b'


def test_encode_rfc2231_charset_no_language():
    assert eu.encode_rfc2231('a b', charset='utf-8') == "utf-8''a%20b"


def test_encode_rfc2231_charset_and_language():
    assert eu.encode_rfc2231('a b', charset='utf-8', language='en') == \
        "utf-8'en'a%20b"


def test_encode_decode_rfc2231_roundtrip():
    encoded = eu.encode_rfc2231('hej m\xe5l', charset='utf-8', language='en')
    assert eu.decode_rfc2231(encoded) == ('utf-8', 'en', 'hej%20m%C3%A5l')


def test_decode_params_continuations():
    result = eu.decode_params([('Content-Type', 'text/plain'),
                               ('name*0*', 'a'), ('name*1*', 'b'),
                               ('foo', 'bar')])
    assert ('Content-Type', 'text/plain') in result
    assert ('foo', '"bar"') in result
    assert ('name', (None, None, '"ab"')) in result


def test_decode_params_sorts_numerically():
    result = eu.decode_params([('x', 'v'), ('p*0', 'a'), ('p*1', 'b'),
                               ('p*10', 'c')])
    mapping = dict(result)
    assert mapping['p'] == '"abc"'


def test_decode_params_unencoded_continuation():
    result = eu.decode_params([('x', 'v'), ('p*0', 'a'), ('p*1', 'b')])
    assert ('p', '"ab"') in result


def test_decode_params_encoded_charset():
    result = eu.decode_params([('x', 'v'),
                               ('n*0*', "utf-8'en'%E2%82%AC")])
    mapping = dict(result)
    assert mapping['n'] == ('utf-8', 'en', '"%E2%82%AC"')


def test_decode_params_single_param_only():
    assert eu.decode_params([('a', 'b')]) == [('a', 'b')]


def test_collapse_rfc2231_value_tuple():
    assert eu.collapse_rfc2231_value(('us-ascii', '', 'hello')) == 'hello'


def test_collapse_rfc2231_value_non_tuple():
    assert eu.collapse_rfc2231_value('"quoted"') == 'quoted'
    assert eu.collapse_rfc2231_value('<bracketed>') == 'bracketed'


def test_collapse_rfc2231_value_wrong_length_tuple():
    assert eu.collapse_rfc2231_value(('a', 'b')) == "('a', 'b')"


def test_collapse_rfc2231_value_none_charset_fallback():
    assert eu.collapse_rfc2231_value((None, None, 'hi')) == 'hi'


def test_collapse_rfc2231_value_unknown_charset():
    assert eu.collapse_rfc2231_value(('not-a-codec', '', '"text"')) == 'text'


def test_collapse_rfc2231_value_utf8_bytes():
    text = '\xc3\xa9'
    assert eu.collapse_rfc2231_value(('utf-8', '', text)) == '\xe9'


def test_collapse_rfc2231_value_replace_errors():
    result = eu.collapse_rfc2231_value(('utf-8', '', '\xff'), errors='replace')
    assert result == '�'


# ---------------------------------------------------------------------------
# localtime
# ---------------------------------------------------------------------------

def test_localtime_naive_becomes_aware():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0)
    result = eu.localtime(dt)
    assert result.tzinfo is not None


def test_localtime_aware_preserved():
    tz = datetime.timezone.utc
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    assert eu.localtime(dt).tzinfo is not None


def test_localtime_no_args():
    assert eu.localtime().tzinfo is not None


def test_localtime_isdst_deprecated():
    with pytest.warns(DeprecationWarning):
        eu.localtime(datetime.datetime(2020, 1, 1), isdst=1)


# ---------------------------------------------------------------------------
# Internal helpers (behavioral coverage)
# ---------------------------------------------------------------------------

def test_has_surrogates():
    assert eu._has_surrogates('abc') is False
    assert eu._has_surrogates('\udc80') is True


def test_sanitize_replaces_surrogates():
    assert eu._sanitize('\udc80') == '�'
    assert eu._sanitize('abc') == 'abc'


def test_iter_escaped_chars():
    assert list(eu._iter_escaped_chars('a\\bc')) == \
        [(0, 'a'), (1, '\\b'), (3, 'c')]


def test_iter_escaped_chars_trailing_backslash():
    assert list(eu._iter_escaped_chars('a\\')) == [(0, 'a'), (1, '\\')]


def test_strip_quoted_realnames():
    assert eu._strip_quoted_realnames('"a, b" <x@y.com>') == ' <x@y.com>'
    assert eu._strip_quoted_realnames('no quotes') == 'no quotes'


def test_check_parenthesis():
    assert eu._check_parenthesis('(a)') is True
    assert eu._check_parenthesis('(a') is False
    assert eu._check_parenthesis('a)') is False
    assert eu._check_parenthesis('"(a)"') is True


def test_format_timetuple_and_zone():
    timetuple = (2001, 11, 9, 1, 8, 47, 4, 313, -1)
    assert eu._format_timetuple_and_zone(timetuple, '+0200') == \
        'Fri, 09 Nov 2001 01:08:47 +0200'


def test_pre_and_post_parse_validation():
    assert eu._pre_parse_validation(['(bad']) == ["('', '')"]
    assert eu._post_parse_validation([('a', 'b[')]) == [('', '')]
    assert eu._post_parse_validation([('a', 'b')]) == [('a', 'b')]


def test_rfc2231_continuation_regex():
    mo = eu.rfc2231_continuation.match('name*1*')
    assert mo.group('name') == 'name'
    assert mo.group('num') == '1'
    assert eu.rfc2231_continuation.match('plain') is not None
    assert eu.rfc2231_continuation.match('bad-name*') is None
