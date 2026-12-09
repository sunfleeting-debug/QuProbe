"""Comprehensive deterministic pytest suite for the stdlib `email.utils` module.

Run with:  python -m pytest -q test_generated.py
"""

import datetime
import os
import re
import socket

import pytest

import email.utils as u

# Literal backslash, used to keep this test source free of escape-sequence
# ambiguity while still exercising backslash-sensitive code paths.
BS = chr(92)


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports_exist():
    for name in u.__all__:
        assert hasattr(u, name), name


def test_core_constants():
    assert u.COMMASPACE == ', '
    assert u.EMPTYSTRING == ''
    assert u.CRLF == '\r\n'
    assert u.TICK == "'"
    assert u.supports_strict_parsing is True


def test_regexes_match_expected():
    assert u.specialsre.search('a b') is None
    assert u.specialsre.search('a,b') is not None
    assert u.specialsre.search('a' + BS + 'b') is not None
    assert u.specialsre.search('a@b') is not None
    assert u.escapesre.search('a"b') is not None
    assert u.escapesre.search('a' + BS + 'b') is not None
    assert u.escapesre.search('a,b') is None


# ---------------------------------------------------------------------------
# _has_surrogates / _sanitize
# ---------------------------------------------------------------------------

def test_has_surrogates_plain_text():
    assert u._has_surrogates('hello') is False
    assert u._has_surrogates('') is False
    assert u._has_surrogates('\u00a3\u4e2d') is False


def test_has_surrogates_with_surrogate():
    assert u._has_surrogates('\udcff') is True


def test_sanitize_replaces_surrogates():
    assert '\ufffd' in u._sanitize('abc\udcff')
    assert u._sanitize('plain') == 'plain'


# ---------------------------------------------------------------------------
# formataddr
# ---------------------------------------------------------------------------

def test_formataddr_false_name_returns_address():
    assert u.formataddr(('', 'a@b.com')) == 'a@b.com'
    assert u.formataddr((None, 'a@b.com')) == 'a@b.com'


def test_formataddr_simple_ascii():
    assert u.formataddr(('Bob', 'bob@example.com')) == 'Bob <bob@example.com>'


def test_formataddr_quotes_specials():
    assert u.formataddr(('Hello, world', 'a@b.com')) == '"Hello, world" <a@b.com>'


def test_formataddr_escapes_quote():
    assert u.formataddr(('a"b', 'a@b.com')) == '"a' + BS + '"b" <a@b.com>'


def test_formataddr_escapes_backslash():
    assert u.formataddr(('a' + BS + 'b', 'a@b.com')) == '"a' + BS * 2 + 'b" <a@b.com>'


def test_formataddr_nonascii_name_encoded():
    assert u.formataddr(('\u00dcn\u00efcode', 'a@b.com')) == '=?utf-8?b?w5xuw69jb2Rl?= <a@b.com>'


def test_formataddr_nonascii_name_custom_charset():
    result = u.formataddr(('\u00dc', 'a@b.com'), charset='iso-8859-1')
    assert result.startswith('=?iso-8859-1?')
    assert result.endswith(' <a@b.com>')


def test_formataddr_charset_object():
    from email.charset import Charset
    assert u.formataddr(('\u00dc', 'a@b.com'), charset=Charset('utf-8')).endswith(' <a@b.com>')


def test_formataddr_nonascii_address_raises():
    with pytest.raises(UnicodeEncodeError):
        u.formataddr(('Bob', 'b\u00f8b@example.com'))


@pytest.mark.parametrize('name,address', [
    ('Bob Smith', 'bob@example.com'),
    ('Last, First', 'a@b.com'),
    ('A. B. C.', 'abc@example.org'),
])
def test_formataddr_then_parseaddr_roundtrip(name, address):
    assert u.parseaddr(u.formataddr((name, address))) == (name, address)


# ---------------------------------------------------------------------------
# _iter_escaped_chars
# ---------------------------------------------------------------------------

def test_iter_escaped_chars_basic():
    assert list(u._iter_escaped_chars('a' + BS + 'bc')) == [(0, 'a'), (2, BS + 'b'), (3, 'c')]


def test_iter_escaped_chars_trailing_backslash():
    assert list(u._iter_escaped_chars('ab' + BS)) == [(0, 'a'), (1, 'b'), (2, BS)]


def test_iter_escaped_chars_empty():
    assert list(u._iter_escaped_chars('')) == []


# ---------------------------------------------------------------------------
# _strip_quoted_realnames
# ---------------------------------------------------------------------------

def test_strip_quoted_realnames_no_quotes_fastpath():
    assert u._strip_quoted_realnames('a@b.com') == 'a@b.com'


def test_strip_quoted_realnames_removes_quoted():
    assert u._strip_quoted_realnames('"a,b" <c@d.com>') == ' <c@d.com>'


def test_strip_quoted_realnames_escaped_quote_not_terminator():
    assert u._strip_quoted_realnames('"a' + BS + '"b" x') == ' x'


# ---------------------------------------------------------------------------
# unquote
# ---------------------------------------------------------------------------

def test_unquote_double_quotes():
    assert u.unquote('"hello"') == 'hello'


def test_unquote_angle_brackets():
    assert u.unquote('<hello>') == 'hello'


def test_unquote_unescapes_backslash():
    assert u.unquote('"a' + BS * 2 + 'b"') == 'a' + BS + 'b'


def test_unquote_unescapes_quote():
    assert u.unquote('"a' + BS + '"b"') == 'a"b'


@pytest.mark.parametrize('text', ['', '"', 'abc', '"abc', 'abc"'])
def test_unquote_unmatched_unchanged(text):
    assert u.unquote(text) == text


# ---------------------------------------------------------------------------
# _check_parenthesis / _pre_parse_validation / _post_parse_validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text,expected', [
    ('a@b.com', True),
    ('(comment) a@b.com', True),
    ('((nested))', True),
    ('a) b', False),
    ('(unclosed', False),
    ('"(paren)"', True),
])
def test_check_parenthesis(text, expected):
    assert u._check_parenthesis(text) is expected


def test_pre_parse_validation_replaces_bad():
    assert u._pre_parse_validation(['a@b.com', 'bad)']) == ['a@b.com', "('', '')"]


def test_post_parse_validation_strips_brackets():
    out = u._post_parse_validation([('', 'a@[1.2.3.4]'), ('Bob', 'bob@x.com')])
    assert out == [('', ''), ('Bob', 'bob@x.com')]


# ---------------------------------------------------------------------------
# getaddresses
# ---------------------------------------------------------------------------

def test_getaddresses_simple():
    assert u.getaddresses(['a@b.com, Bob <bob@c.com>']) == [('', 'a@b.com'), ('Bob', 'bob@c.com')]


def test_getaddresses_non_string_values():
    assert u.getaddresses(['a@b.com', None]) == [('', 'a@b.com'), ('', 'None')]


def test_getaddresses_malformed_strict_returns_empty():
    assert u.getaddresses(['alice@example.com <bob@example.com>']) == [('', '')]


def test_getaddresses_malformed_nonstrict():
    assert u.getaddresses(['alice@example.com <bob@example.com>'], strict=False) == [
        ('', 'alice@example.com'), ('', 'bob@example.com')]


def test_getaddresses_quoted_comma_in_realname():
    assert u.getaddresses(['"Last, First" <a@b.com>']) == [('Last, First', 'a@b.com')]


def test_getaddresses_empty_inputs():
    assert u.getaddresses([]) == []
    assert u.getaddresses(['']) == [('', '')]


def test_getaddresses_multiple_fieldvalues():
    assert u.getaddresses(['a@b.com', 'c@d.com']) == [('', 'a@b.com'), ('', 'c@d.com')]


# ---------------------------------------------------------------------------
# parseaddr
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text,expected', [
    ('Bob <bob@example.com>', ('Bob', 'bob@example.com')),
    ('bob@example.com', ('', 'bob@example.com')),
    ('', ('', '')),
    ('Bob', ('', 'Bob')),
])
def test_parseaddr_cases(text, expected):
    assert u.parseaddr(text) == expected


def test_parseaddr_list_input():
    assert u.parseaddr(['a@b.com', 'x@y.com']) == ('', 'a@b.com')


def test_parseaddr_non_string():
    assert u.parseaddr(123) == ('', '')
    assert u.parseaddr(None) == ('', '')


def test_parseaddr_strict_rejects_domain_literal():
    assert u.parseaddr('Bob <bob@[1.2.3.4]>') == ('', '')


def test_parseaddr_nonstrict_multi():
    assert u.parseaddr('a@b.com, x@y.com', strict=False) == ('', 'a@b.com')


# ---------------------------------------------------------------------------
# formatdate / format_datetime / _format_timetuple_and_zone
# ---------------------------------------------------------------------------

def test_format_timetuple_and_zone():
    tt = (2001, 11, 9, 1, 8, 47, 4, 313, 0)
    assert u._format_timetuple_and_zone(tt, '-0000') == 'Fri, 09 Nov 2001 01:08:47 -0000'


def test_formatdate_epoch():
    assert u.formatdate(0) == 'Thu, 01 Jan 1970 00:00:00 -0000'


def test_formatdate_usegmt():
    assert u.formatdate(0, usegmt=True) == 'Thu, 01 Jan 1970 00:00:00 GMT'


def test_formatdate_known_value():
    assert u.formatdate(784111777) == 'Sun, 06 Nov 1994 08:49:37 -0000'


def test_formatdate_default_is_rfc2822_shaped():
    assert re.match(r'^[A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2} -0000$',
                    u.formatdate())


def test_formatdate_localtime_uses_local_offset():
    s = u.formatdate(0, localtime=True)
    expected = datetime.datetime.fromtimestamp(0, datetime.timezone.utc).astimezone().strftime('%z')
    assert s.endswith(expected)
    assert not s.endswith('GMT')


def test_format_datetime_naive():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert u.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0000'


def test_format_datetime_utc_usegmt():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    assert u.format_datetime(dt, usegmt=True) == 'Fri, 09 Nov 2001 01:08:47 GMT'


def test_format_datetime_offset_zone():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert u.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0500'


def test_format_datetime_usegmt_requires_utc():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    with pytest.raises(ValueError):
        u.format_datetime(dt, usegmt=True)
    tz = datetime.timezone(datetime.timedelta(hours=1))
    with pytest.raises(ValueError):
        u.format_datetime(dt.replace(tzinfo=tz), usegmt=True)


def test_format_datetime_roundtrip_with_parsedate_to_datetime():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    s = u.format_datetime(dt, usegmt=True)
    assert u.parsedate_to_datetime(s) == dt


# ---------------------------------------------------------------------------
# parsedate / parsedate_tz / mktime_tz / parsedate_to_datetime
# ---------------------------------------------------------------------------

def test_parsedate_tz_known():
    assert u.parsedate_tz('Fri, 09 Nov 2001 01:08:47 -0000') == (2001, 11, 9, 1, 8, 47, 0, 1, -1, 0)


def test_parsedate_known():
    assert u.parsedate('Fri, 09 Nov 2001 01:08:47 -0000') == (2001, 11, 9, 1, 8, 47, 0, 1, -1)


def test_mktime_tz_known():
    assert u.mktime_tz(u.parsedate_tz('Fri, 09 Nov 2001 01:08:47 -0000')) == 1005268127


def test_parsedate_to_datetime_naive():
    dt = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 -0000')
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert dt.tzinfo is None


def test_parsedate_to_datetime_aware():
    dt = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 +0200')
    assert dt.utcoffset() == datetime.timedelta(hours=2)
    assert dt == datetime.datetime(
        2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))


def test_parsedate_to_datetime_invalid():
    with pytest.raises(ValueError):
        u.parsedate_to_datetime('not a date')


# ---------------------------------------------------------------------------
# make_msgid
# ---------------------------------------------------------------------------

def test_make_msgid_default_shape():
    msgid = u.make_msgid()
    assert msgid.startswith('<') and msgid.endswith('>')
    assert '@' in msgid
    assert re.match(r'^<\d+\.\d+\.\d+@.+>$', msgid)


def test_make_msgid_idstring_and_domain():
    msgid = u.make_msgid('abc', 'example.com')
    assert msgid.endswith('.abc@example.com>')
    assert re.match(r'^<\d+\.\d+\.\d+\.abc@example\.com>$', msgid)


def test_make_msgid_domain_defaults_to_fqdn():
    assert u.make_msgid().endswith('@%s>' % socket.getfqdn())


def test_make_msgid_contains_pid():
    parts = u.make_msgid()[1:-1].split('@')[0].split('.')
    assert parts[1] == str(os.getpid())


def test_make_msgid_ids_are_distinct():
    assert len({u.make_msgid() for _ in range(5)}) == 5


# ---------------------------------------------------------------------------
# RFC 2231 encode/decode primitives
# ---------------------------------------------------------------------------

def test_decode_rfc2231_full():
    assert u.decode_rfc2231("utf-8'en'%C2%A3") == ['utf-8', 'en', '%C2%A3']


@pytest.mark.parametrize('value', ['plainvalue', "a'b", ''])
def test_decode_rfc2231_partial_returns_none(value):
    assert u.decode_rfc2231(value) == (None, None, value)


def test_encode_rfc2231_no_charset_no_language():
    assert u.encode_rfc2231('abc') == 'abc'


def test_encode_rfc2231_charset_only():
    assert u.encode_rfc2231('\u00a3', 'utf-8') == "utf-8''%C2%A3"


def test_encode_rfc2231_charset_and_language():
    assert u.encode_rfc2231('\u00a3', 'utf-8', 'en') == "utf-8'en'%C2%A3"


def test_encode_rfc2231_roundtrip_through_decode():
    encoded = u.encode_rfc2231('a b\u00a3', 'utf-8', 'en')
    assert u.decode_rfc2231(encoded) == ['utf-8', 'en', 'a%20b%C2%A3']


def test_rfc2231_continuation_regex():
    assert u.rfc2231_continuation.match('name*') is not None
    assert u.rfc2231_continuation.match('name*0') is not None
    assert u.rfc2231_continuation.match('name*0*') is not None
    assert u.rfc2231_continuation.match('name') is None


# ---------------------------------------------------------------------------
# decode_params
# ---------------------------------------------------------------------------

def test_decode_params_single():
    assert u.decode_params([('a', 'b')]) == [('a', 'b')]


def test_decode_params_plain_values_get_quoted():
    assert u.decode_params([('a', 'b'), ('c', 'd')]) == [('a', 'b'), ('c', '"d"')]


def test_decode_params_continuation_concatenated():
    out = u.decode_params([
        ('x', 'y'),
        ('z*0*', '%41%42'),
        ('z*1', 'C'),
    ])
    assert out == [('x', 'y'), ('z', (None, None, '"ABC"'))]


def test_decode_params_unquote_value():
    assert u.decode_params([('a', 'b'), ('c', '"quoted"')]) == [('a', 'b'), ('c', '"quoted"')]


def test_decode_params_keeps_first_param_verbatim():
    # The first parameter is always copied through unchanged.
    assert u.decode_params([('first', 'Weird*value')]) == [('first', 'Weird*value')]


# ---------------------------------------------------------------------------
# collapse_rfc2231_value
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('value', ['"abc"', 'abc', ''])
def test_collapse_rfc2231_value_non_tuple(value):
    assert u.collapse_rfc2231_value(value) == u.unquote(value)


def test_collapse_rfc2231_value_wrong_length_tuple_raises():
    # A non-3-tuple falls through to unquote(), which rejects non-strings.
    with pytest.raises(AttributeError):
        u.collapse_rfc2231_value(('a', 'b'))


def test_collapse_rfc2231_value_charset_none_uses_fallback():
    # raw-unicode-escape of '\u00c2\u00a3' is b'\xc2\xa3'; with a utf-8 fallback
    # charset this decodes to the pound sign.
    assert u.collapse_rfc2231_value((None, None, '\u00c2\u00a3'),
                                    fallback_charset='utf-8') == '\u00a3'
    # The default us-ascii fallback cannot decode the >0x7f octets, so the
    # replacement character is substituted for each of them.
    assert u.collapse_rfc2231_value((None, None, '\u00c2\u00a3')) == '\ufffd\ufffd'


def test_collapse_rfc2231_value_explicit_charset():
    assert u.collapse_rfc2231_value(('utf-8', 'en', '\u00c2\u00a3')) == '\u00a3'


def test_collapse_rfc2231_value_unknown_charset_falls_back_to_unquote():
    assert u.collapse_rfc2231_value(('no-such-charset', 'en', '"abc"')) == 'abc'


def test_collapse_rfc2231_value_errors_replace():
    assert u.collapse_rfc2231_value(('utf-8', 'en', '\u00ff')) == '\ufffd'


def test_collapse_rfc2231_value_errors_ignore():
    assert u.collapse_rfc2231_value(('utf-8', 'en', '\u00ff'), errors='ignore') == ''


# ---------------------------------------------------------------------------
# localtime
# ---------------------------------------------------------------------------

def test_localtime_no_args_is_aware():
    assert u.localtime().tzinfo is not None


def test_localtime_naive_assumed_local():
    dt = datetime.datetime(2020, 1, 1, 12, 0)
    result = u.localtime(dt)
    assert result.tzinfo is not None
    assert result.replace(tzinfo=None) == dt


def test_localtime_aware_instant_preserved():
    dt = datetime.datetime(2020, 1, 1, 12, 0, tzinfo=datetime.timezone.utc)
    assert u.localtime(dt) == dt


def test_localtime_isdst_deprecated():
    dt = datetime.datetime(2020, 1, 1, 12, 0)
    with pytest.warns(DeprecationWarning):
        u.localtime(dt, isdst=0)


# ===========================================================================
# Refinement pass: additional edge cases and stronger invariants
# ===========================================================================

def test_decode_params_out_of_order_continuations_sorted_numerically():
    out = u.decode_params([('n', 'v'), ('z*1', 'B'), ('z*0', 'A')])
    assert out == [('n', 'v'), ('z', '"AB"')]


def test_decode_params_zero_and_bare_star_ignored_when_zero_present():
    # A bare 'z*' (num is None) is dropped when a numbered 'z*0' exists.
    out = u.decode_params([('n', 'v'), ('z*0', 'A'), ('z*1', 'B'), ('z*', 'X')])
    assert out == [('n', 'v'), ('z', '"AB"')]


def test_decode_params_missing_zero_is_treated_as_zero():
    out = u.decode_params([('n', 'v'), ('z*1', 'B')])
    assert out == [('n', 'v'), ('z', '"B"')]


def test_decode_params_extended_segment_gets_charset_split():
    out = u.decode_params([('n', 'v'), ("f*0*", "utf-8'en'%C2%A3")])
    assert out == [('n', 'v'), ('f', ('utf-8', 'en', '"Â£"'))]


def test_decode_params_extended_segment_without_charset_spec():
    out = u.decode_params([('n', 'v'), ('z*1*', '%C3%A9')])
    assert out == [('n', 'v'), ('z', (None, None, '"\u00c3\u00a9"'))]


def test_decode_params_first_param_passthrough_even_when_starred():
    assert u.decode_params([('weird*0', 'X')]) == [('weird*0', 'X')]


def test_decode_rfc2231_extra_tick_kept_in_value():
    assert u.decode_rfc2231("a'b'c'd") == ['a', 'b', "c'd"]


def test_encode_rfc2231_quotes_special_chars():
    assert u.encode_rfc2231('a*b', 'utf-8') == "utf-8''a%2Ab"


def test_getaddresses_empty_string_in_middle():
    assert u.getaddresses(['a@b.com', '']) == [('', 'a@b.com'), ('', '')]


def test_getaddresses_comma_separated_plain_list():
    assert u.getaddresses(['a,b,c']) == [('', 'a'), ('', 'b'), ('', 'c')]


def test_getaddresses_strict_false_returns_raw_parse():
    assert u.getaddresses(['a@b.com'], strict=False) == [('', 'a@b.com')]


def test_parsedate_to_datetime_gmt_is_aware_zero_offset():
    dt = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 GMT')
    assert dt.tzinfo is not None
    assert dt.utcoffset() == datetime.timedelta(0)
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)


def test_parsedate_tz_invalid_returns_none():
    assert u.parsedate_tz('garbage') is None


def test_parsedate_invalid_returns_none():
    assert u.parsedate(None) is None


def test_formataddr_quotes_at_sign_in_name():
    assert u.formataddr(('a@b', 'x@y.com')) == '"a@b" <x@y.com>'


def test_collapse_rfc2231_value_ascii_roundtrip():
    assert u.collapse_rfc2231_value(('us-ascii', 'en', 'abc')) == 'abc'


def test_sanitize_utf8_surrogateescape_bytes_are_recovered():
    # A valid utf-8 byte encoded via surrogateescape is decoded back.
    raw = '\u00a3'.encode('utf-8')
    escaped = raw.decode('ascii', 'surrogateescape')
    assert u._sanitize(escaped) == '\u00a3'


def test_has_surrogates_flags_any_unencodable_surrogate():
    # Any unencodable surrogate (high or low) makes _has_surrogates True.
    assert u._has_surrogates('\ud800') is True
    assert u._has_surrogates('\udcff') is True
    assert u._has_surrogates('plain ascii') is False


def test_sanitize_raises_for_high_surrogate():
    # _sanitize uses surrogateescape, which only handles the low DC80-DCFF
    # range; a high surrogate is not encodable and propagates the error.
    with pytest.raises(UnicodeEncodeError):
        u._sanitize('\ud800')


def test_make_msgid_no_idstring_produces_no_extra_dot():
    msgid = u.make_msgid(domain='example.com')
    local = msgid[1:-1].split('@')[0]
    assert local.count('.') == 2


# ===========================================================================
# Final refinement pass: cross-function invariants and remaining branches
# ===========================================================================

def test_getaddresses_comma_count_mismatch_returns_single_empty():
    # Two addresses parsed but only one expected (no comma) -> reject.
    assert u.getaddresses(['a@b.com c@d.com']) == [('', '')]


def test_formataddr_name_only_specials_is_quoted():
    assert u.formataddr(('()', 'a@b.com')) == '"()" <a@b.com>'


def test_check_parenthesis_escaped_paren_is_ignored():
    # An escaped parenthesis must not affect the balance.
    assert u._check_parenthesis('a' + BS + '(b') is True


def test_format_datetime_then_parsedate_tz_consistency():
    tz = datetime.timezone(datetime.timedelta(hours=3))
    dt = datetime.datetime(2020, 6, 15, 10, 30, 0, tzinfo=tz)
    parsed = u.parsedate_tz(u.format_datetime(dt))
    assert parsed[:6] == (2020, 6, 15, 10, 30, 0)
    assert parsed[-1] == 3 * 3600


def test_localtime_returns_timezone_with_utcoffset():
    now = u.localtime()
    assert isinstance(now, datetime.datetime)
    assert now.utcoffset() is not None


def test_collapse_rfc2231_value_from_decode_params_tuple():
    # End-to-end: decode_params -> collapse_rfc2231_value.
    params = u.decode_params([('n', 'v'), ("f*0*", "utf-8'en'%C2%A3")])
    charset, language, text = params[1][1]
    assert u.collapse_rfc2231_value((charset, language, text)) == '\u00a3'


def test_unquote_does_not_strip_unmatched_brackets():
    assert u.unquote('<abc') == '<abc'
    assert u.unquote('abc>') == 'abc>'
