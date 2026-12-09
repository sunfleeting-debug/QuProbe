"""Deterministic pytest unit tests for the installed `email.utils` module."""

import datetime
import re
import time

import pytest

import email.utils as eu


# ---------------------------------------------------------------------------
# Module-level constants and helpers
# ---------------------------------------------------------------------------

def test_module_constants():
    assert eu.COMMASPACE == ', '
    assert eu.EMPTYSTRING == ''
    assert eu.UEMPTYSTRING == ''
    assert eu.CRLF == '\r\n'
    assert eu.TICK == "'"
    assert eu.supports_strict_parsing is True


def test_all_exports_present():
    for name in eu.__all__:
        assert hasattr(eu, name), name


def test_has_surrogates():
    assert eu._has_surrogates('plain ascii') is False
    assert eu._has_surrogates('caf\u00e9') is False
    assert eu._has_surrogates('\udcff') is True


def test_sanitize():
    assert eu._sanitize('hello') == 'hello'
    # A lone surrogate is replaced with the unicode replacement char.
    assert eu._sanitize('\udcff') == '\ufffd'


# ---------------------------------------------------------------------------
# formataddr
# ---------------------------------------------------------------------------

def test_formataddr_simple():
    assert eu.formataddr(('', 'foo@bar.com')) == 'foo@bar.com'
    assert eu.formataddr(('Real Name', 'foo@bar.com')) == 'Real Name <foo@bar.com>'


def test_formataddr_quotes_specials():
    assert eu.formataddr(('Real, Name', 'foo@bar.com')) == '"Real, Name" <foo@bar.com>'
    assert eu.formataddr(('Name.', 'foo@bar.com')) == '"Name." <foo@bar.com>'


def test_formataddr_escapes_quotes_and_backslashes():
    assert eu.formataddr(('a"b', 'x@y.com')) == '"a\\"b" <x@y.com>'
    assert eu.formataddr(('a\\b', 'x@y.com')) == '"a\\\\b" <x@y.com>'


def test_formataddr_non_ascii_name():
    result = eu.formataddr(('Caf\u00e9', 'foo@bar.com'))
    assert result.endswith('<foo@bar.com>')
    assert '=?utf-8?' in result


def test_formataddr_non_ascii_address_raises():
    with pytest.raises(UnicodeEncodeError):
        eu.formataddr(('name', 'caf\u00e9@bar.com'))


def test_formataddr_charset_object():
    from email.charset import Charset
    result = eu.formataddr(('Caf\u00e9', 'foo@bar.com'), charset=Charset('utf-8'))
    assert result.endswith('<foo@bar.com>')


# ---------------------------------------------------------------------------
# parseaddr
# ---------------------------------------------------------------------------

def test_parseaddr_basic():
    assert eu.parseaddr('foo@bar.com') == ('', 'foo@bar.com')
    assert eu.parseaddr('Real Name <foo@bar.com>') == ('Real Name', 'foo@bar.com')
    assert eu.parseaddr('"Real Name" <foo@bar.com>') == ('Real Name', 'foo@bar.com')


def test_parseaddr_empty():
    assert eu.parseaddr('') == ('', '')


def test_parseaddr_non_string():
    assert eu.parseaddr(None) == ('', '')
    assert eu.parseaddr(123) == ('', '')


def test_parseaddr_list_input():
    assert eu.parseaddr(['foo@bar.com']) == ('', 'foo@bar.com')


def test_parseaddr_strict_rejects_multiple():
    assert eu.parseaddr('a@b.com, c@d.com') == ('', '')


def test_parseaddr_non_strict():
    assert eu.parseaddr('a@b.com, c@d.com', strict=False) == ('', 'a@b.com')
    assert eu.parseaddr('', strict=False) == ('', '')


def test_parseaddr_unbalanced_parens():
    assert eu.parseaddr('(unbalanced <foo@bar.com>') == ('', '')


# ---------------------------------------------------------------------------
# getaddresses
# ---------------------------------------------------------------------------

def test_getaddresses_basic():
    assert eu.getaddresses(['foo@bar.com']) == [('', 'foo@bar.com')]
    assert eu.getaddresses(['a@b.com, c@d.com']) == [('', 'a@b.com'), ('', 'c@d.com')]


def test_getaddresses_realnames():
    assert eu.getaddresses(['Real Name <a@b.com>']) == [('Real Name', 'a@b.com')]


def test_getaddresses_comma_in_quoted_name():
    result = eu.getaddresses(['"Last, First" <a@b.com>'])
    assert result == [('Last, First', 'a@b.com')]


def test_getaddresses_malformed_strict():
    assert eu.getaddresses(['alice@example.com <bob@example.com>']) == [('', '')]


def test_getaddresses_non_strict():
    result = eu.getaddresses(['a@b.com, c@d.com'], strict=False)
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]


def test_getaddresses_empty():
    assert eu.getaddresses([]) == []


# ---------------------------------------------------------------------------
# formatdate / format_datetime
# ---------------------------------------------------------------------------

def test_formatdate_known_value():
    # 2001-11-09 01:08:47 UTC
    t = 1005268127
    assert eu.formatdate(t) == 'Fri, 09 Nov 2001 01:08:47 -0000'
    assert eu.formatdate(t, usegmt=True) == 'Fri, 09 Nov 2001 01:08:47 GMT'


def test_formatdate_localtime_ignores_usegmt():
    t = 1005268127
    out = eu.formatdate(t, localtime=True, usegmt=True)
    assert out.startswith('Fri, 09 Nov 2001')
    assert not out.endswith('GMT')


def test_formatdate_none_uses_now():
    out = eu.formatdate()
    assert re.match(r'^[A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} '
                    r'\d{2}:\d{2}:\d{2} [-+]\d{4}$', out)


def test_format_datetime_naive():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0000'


def test_format_datetime_utc_gmt():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    assert eu.format_datetime(dt, usegmt=True) == 'Fri, 09 Nov 2001 01:08:47 GMT'


def test_format_datetime_usegmt_requires_utc():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    with pytest.raises(ValueError):
        eu.format_datetime(dt, usegmt=True)


def test_format_datetime_offset():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0500'


# ---------------------------------------------------------------------------
# make_msgid
# ---------------------------------------------------------------------------

def test_make_msgid_format():
    msgid = eu.make_msgid()
    assert msgid.startswith('<') and msgid.endswith('>')
    assert '@' in msgid


def test_make_msgid_idstring_and_domain():
    msgid = eu.make_msgid(idstring='abc', domain='example.com')
    assert msgid.endswith('@example.com>')
    assert '.abc@' in msgid


# ---------------------------------------------------------------------------
# parsedate / parsedate_tz / parsedate_to_datetime
# ---------------------------------------------------------------------------

def test_parsedate():
    assert eu.parsedate('Fri, 09 Nov 2001 01:08:47 -0000') == (
        2001, 11, 9, 1, 8, 47, 0, 1, -1)


def test_parsedate_tz():
    result = eu.parsedate_tz('Fri, 09 Nov 2001 01:08:47 -0000')
    assert result[:6] == (2001, 11, 9, 1, 8, 47)
    assert result[9] == 0


def test_parsedate_to_datetime_utc():
    dt = eu.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 +0000')
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47,
                                   tzinfo=datetime.timezone.utc)


def test_parsedate_to_datetime_dash_zero_is_naive():
    dt = eu.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 -0000')
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert dt.tzinfo is None


def test_parsedate_to_datetime_no_tz():
    dt = eu.parsedate_to_datetime('09 Nov 2001 01:08:47')
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert dt.tzinfo is None


def test_parsedate_to_datetime_invalid():
    with pytest.raises(ValueError):
        eu.parsedate_to_datetime('not a date')


# ---------------------------------------------------------------------------
# unquote
# ---------------------------------------------------------------------------

def test_unquote():
    assert eu.unquote('"hello"') == 'hello'
    assert eu.unquote('<hello>') == 'hello'
    assert eu.unquote('hello') == 'hello'
    assert eu.unquote('"') == '"'
    assert eu.unquote('"a\\"b"') == 'a"b'
    assert eu.unquote('"a\\\\b"') == 'a\\b'


# ---------------------------------------------------------------------------
# RFC 2231 helpers
# ---------------------------------------------------------------------------

def test_decode_rfc2231():
    assert eu.decode_rfc2231("utf-8'en'hello") == ['utf-8', 'en', 'hello']
    assert eu.decode_rfc2231('plain') == (None, None, 'plain')


def test_encode_rfc2231():
    assert eu.encode_rfc2231('hello') == 'hello'
    assert eu.encode_rfc2231('hello', charset='utf-8') == "utf-8''hello"
    assert eu.encode_rfc2231('hello', charset='utf-8', language='en') == \
        "utf-8'en'hello"
    assert eu.encode_rfc2231('caf\u00e9', charset='utf-8') == "utf-8''caf%C3%A9"


def test_decode_params_simple():
    params = [('name', 'value')]
    assert eu.decode_params(params) == [('name', 'value')]


def test_decode_params_continuation():
    params = [('name', 'value'),
              ('file*0*', "utf-8'en'%C3%A9"),
              ('file*1*', '%C3%A9')]
    result = eu.decode_params(params)
    assert result[0] == ('name', 'value')
    assert result[1][0] == 'file'


def test_collapse_rfc2231_value_non_tuple():
    assert eu.collapse_rfc2231_value('"hello"') == 'hello'


def test_collapse_rfc2231_value_tuple():
    assert eu.collapse_rfc2231_value(('utf-8', 'en', 'hello')) == 'hello'


def test_collapse_rfc2231_value_none_charset():
    assert eu.collapse_rfc2231_value((None, None, 'hello')) == 'hello'


def test_collapse_rfc2231_value_unknown_charset():
    assert eu.collapse_rfc2231_value(('not-a-charset', 'en', 'hello')) == 'hello'


# ---------------------------------------------------------------------------
# localtime
# ---------------------------------------------------------------------------

def test_localtime_returns_aware():
    dt = eu.localtime()
    assert dt.tzinfo is not None


def test_localtime_with_naive_dt():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    result = eu.localtime(dt)
    assert result.tzinfo is not None


# ---------------------------------------------------------------------------
# Internal helpers: _iter_escaped_chars, _strip_quoted_realnames,
# _check_parenthesis, _pre/_post_parse_validation
# ---------------------------------------------------------------------------

def test_iter_escaped_chars_basic():
    assert list(eu._iter_escaped_chars('abc')) == [(0, 'a'), (1, 'b'), (2, 'c')]


def test_iter_escaped_chars_escapes():
    assert list(eu._iter_escaped_chars('a\\bc')) == [(0, 'a'), (2, '\\b'), (3, 'c')]


def test_iter_escaped_chars_trailing_backslash():
    assert list(eu._iter_escaped_chars('ab\\')) == [(0, 'a'), (1, 'b'), (2, '\\')]


def test_strip_quoted_realnames_fast_path():
    assert eu._strip_quoted_realnames('no quotes here') == 'no quotes here'


def test_strip_quoted_realnames_removes_quoted():
    assert eu._strip_quoted_realnames('"a,b" <x@y.com>') == ' <x@y.com>'


def test_strip_quoted_realnames_escaped_quote():
    # The escaped quote should not toggle the quoted region.
    assert eu._strip_quoted_realnames('"a\\"b" rest') == ' rest'


def test_check_parenthesis_balanced():
    assert eu._check_parenthesis('(a)') is True
    assert eu._check_parenthesis('') is True


def test_check_parenthesis_unbalanced():
    assert eu._check_parenthesis('(a') is False
    assert eu._check_parenthesis('a)') is False


def test_check_parenthesis_ignores_quoted():
    assert eu._check_parenthesis('"(a)"') is True


def test_pre_parse_validation_replaces_bad():
    assert eu._pre_parse_validation(['(bad']) == ["('', '')"]
    assert eu._pre_parse_validation(['good']) == ['good']


def test_post_parse_validation_replaces_bracket():
    assert eu._post_parse_validation([('', 'a[b')]) == [('', '')]
    assert eu._post_parse_validation([('n', 'a@b.com')]) == [('n', 'a@b.com')]


# ---------------------------------------------------------------------------
# Additional decode_params coverage
# ---------------------------------------------------------------------------

def test_decode_params_quotes_plain_values():
    assert eu.decode_params([('name', 'value'), ('foo', 'bar')]) == [
        ('name', 'value'), ('foo', '"bar"')]


def test_decode_params_continuation_unencoded():
    assert eu.decode_params([('name', 'v'), ('file*0', 'a'), ('file*1', 'b')]) == [
        ('name', 'v'), ('file', '"ab"')]


def test_decode_params_continuation_encoded():
    result = eu.decode_params([('name', 'v'), ('file*0*', "utf-8'en'%C3%A9")])
    assert result[0] == ('name', 'v')
    assert result[1][0] == 'file'
    assert result[1][1][0] == 'utf-8'
    assert result[1][1][1] == 'en'


def test_decode_params_continuation_ordering():
    # Out-of-order continuations should be sorted numerically.
    result = eu.decode_params([('name', 'v'), ('file*1', 'b'), ('file*0', 'a')])
    assert result[1] == ('file', '"ab"')


def test_decode_params_zero_preferred_over_none():
    # When a 0 continuation exists, the None (no-number) one is dropped.
    result = eu.decode_params([('name', 'v'), ('file*', 'x'), ('file*0', 'a')])
    assert result[1] == ('file', '"a"')


# ---------------------------------------------------------------------------
# Additional collapse_rfc2231_value coverage
# ---------------------------------------------------------------------------

def test_collapse_rfc2231_value_decodes_utf8():
    # 'caf\u00c3\u00a9' as raw-unicode-escape bytes is UTF-8 for 'café'.
    assert eu.collapse_rfc2231_value(('utf-8', 'en', 'caf\u00c3\u00a9')) == 'caf\u00e9'


def test_collapse_rfc2231_value_wrong_length_tuple():
    # A tuple of the wrong length is passed to unquote(), which expects a str.
    with pytest.raises(AttributeError):
        eu.collapse_rfc2231_value(('a', 'b'))


def test_collapse_rfc2231_value_errors_replace():
    # Invalid byte for the charset is replaced.
    out = eu.collapse_rfc2231_value(('ascii', 'en', '\u00ff'), errors='replace')
    assert out == '\ufffd'


# ---------------------------------------------------------------------------
# Additional formataddr coverage
# ---------------------------------------------------------------------------

def test_formataddr_charset_string():
    result = eu.formataddr(('Caf\u00e9', 'a@b.com'), charset='iso-8859-1')
    assert result == '=?iso-8859-1?q?Caf=E9?= <a@b.com>'


def test_formataddr_empty_name_returns_address():
    assert eu.formataddr(('', 'a@b.com')) == 'a@b.com'


# ---------------------------------------------------------------------------
# Additional getaddresses coverage
# ---------------------------------------------------------------------------

def test_getaddresses_coerces_non_string():
    assert eu.getaddresses([123]) == [('', '123')]


def test_getaddresses_multiple_fieldvalues():
    result = eu.getaddresses(['a@b.com', 'c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]


# ---------------------------------------------------------------------------
# Additional parsedate_to_datetime coverage
# ---------------------------------------------------------------------------

def test_parsedate_to_datetime_overflow_raises_valueerror():
    with pytest.raises(ValueError):
        eu.parsedate_to_datetime('99999999999999999999')


def test_parsedate_to_datetime_offset():
    dt = eu.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 -0500')
    assert dt.utcoffset() == datetime.timedelta(hours=-5)


# ---------------------------------------------------------------------------
# localtime deprecation of isdst
# ---------------------------------------------------------------------------

def test_localtime_isdst_deprecated():
    with pytest.warns(DeprecationWarning):
        eu.localtime(datetime.datetime(2001, 11, 9), isdst=0)


def test_localtime_aware_input_preserved_instant():
    aware = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    result = eu.localtime(aware)
    assert result == aware


# ---------------------------------------------------------------------------
# Final edge-case coverage
# ---------------------------------------------------------------------------

def test_formataddr_tab_not_quoted():
    # Tab is not in the specials regex, so no quoting occurs.
    assert eu.formataddr(('a\tb', 'x@y.com')) == 'a\tb <x@y.com>'


def test_parseaddr_quoted_address():
    assert eu.parseaddr('"a@b.com"') == ('', 'a@b.com')


def test_parseaddr_with_comment():
    assert eu.parseaddr('a@b.com (comment)') == ('comment', 'a@b.com')


def test_getaddresses_trailing_comma_strict():
    # Trailing comma produces an extra empty address -> mismatch -> invalid.
    assert eu.getaddresses(['a@b.com,']) == [('', '')]


def test_getaddresses_trailing_comma_space_strict():
    assert eu.getaddresses(['a@b.com, ']) == [('', 'a@b.com'), ('', '')]


def test_unquote_empty_brackets():
    assert eu.unquote('<>') == ''
    assert eu.unquote('""') == ''


def test_encode_rfc2231_space_encoded():
    assert eu.encode_rfc2231('a b', charset='utf-8') == "utf-8''a%20b"


def test_decode_rfc2231_extra_ticks():
    # split with maxsplit=2 keeps the remainder intact.
    assert eu.decode_rfc2231("a'b'c'd") == ['a', 'b', "c'd"]


def test_format_datetime_half_hour_offset():
    tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 +0530'


def test_format_datetime_negative_offset():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert eu.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0500'


def test_make_msgid_unique():
    ids = {eu.make_msgid() for _ in range(20)}
    assert len(ids) == 20


def test_parsedate_invalid_returns_none():
    assert eu.parsedate('not a date') is None


def test_parsedate_tz_invalid_returns_none():
    assert eu.parsedate_tz('not a date') is None
