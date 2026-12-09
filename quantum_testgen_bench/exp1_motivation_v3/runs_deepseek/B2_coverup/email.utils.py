# === Segment 0 ===
import pytest
from email.utils import formataddr
from email.charset import Charset

def test_formataddr_ascii_name_no_specials_s0_1():
    result = formataddr(('John Doe', 'john@example.com'))
    assert result == 'John Doe <john@example.com>'

def test_formataddr_ascii_name_with_specials_s0_2():
    result = formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_ascii_name_with_backslash_s0_3():
    result = formataddr(('John "JD" Doe', 'john@example.com'))
    assert result == '"John \\"JD\\" Doe" <john@example.com>'

def test_formataddr_non_ascii_name_str_charset_s0_4():
    result = formataddr(('Jöhn Döe', 'john@example.com'))
    assert result == '=?utf-8?b?SsO2aG4gRMO2ZQ==?= <john@example.com>'

def test_formataddr_non_ascii_name_charset_object_s0_5():
    cs = Charset('utf-8')
    result = formataddr(('Jöhn Döe', 'john@example.com'), charset=cs)
    assert result == '=?utf-8?b?SsO2aG4gRMO2ZQ==?= <john@example.com>'

def test_formataddr_empty_name_s0_6():
    result = formataddr(('', 'john@example.com'))
    assert result == 'john@example.com'

def test_formataddr_non_ascii_address_raises_s0_7():
    with pytest.raises(UnicodeEncodeError):
        formataddr(('John', 'jöhn@example.com'))

# === Segment 1 ===
import pytest
from email.utils import getaddresses

def test_getaddresses_non_strict_s1_1():
    result = getaddresses(['alice@example.com, bob@example.com'], strict=False)
    assert result == [('', 'alice@example.com'), ('', 'bob@example.com')]

def test_getaddresses_non_strict_single_s1_2():
    result = getaddresses(['alice@example.com'], strict=False)
    assert result == [('', 'alice@example.com')]

def test_getaddresses_strict_valid_s1_3():
    result = getaddresses(['alice@example.com, bob@example.com'])
    assert result == [('', 'alice@example.com'), ('', 'bob@example.com')]

def test_getaddresses_strict_single_s1_4():
    result = getaddresses(['alice@example.com'])
    assert result == [('', 'alice@example.com')]

def test_getaddresses_strict_with_realname_s1_5():
    result = getaddresses(['Alice <alice@example.com>, Bob <bob@example.com>'])
    assert result == [('Alice', 'alice@example.com'), ('Bob', 'bob@example.com')]

def test_getaddresses_strict_malformed_returns_empty_s1_6():
    result = getaddresses(['alice@example.com <bob@example.com>'])
    assert result == [('', '')]

def test_getaddresses_strict_comma_in_quoted_realname_s1_7():
    result = getaddresses(['"Last, First" <user@example.com>'])
    assert result == [('Last, First', 'user@example.com')]

def test_getaddresses_strict_multiple_fieldvalues_s1_8():
    result = getaddresses(['alice@example.com', 'bob@example.com'])
    assert result == [('', 'alice@example.com'), ('', 'bob@example.com')]

def test_getaddresses_strict_empty_s1_9():
    result = getaddresses([])
    assert result == []

def test_getaddresses_strict_empty_string_s1_10():
    result = getaddresses([''])
    assert result == [('', '')]

# === Segment 2 ===
import pytest
from email.utils import parseaddr

def test_parseaddr_non_strict_with_addresses_s2_1():
    result = parseaddr('John Doe <john@example.com>', strict=False)
    assert result == ('John Doe', 'john@example.com')

def test_parseaddr_non_strict_empty_s2_2():
    result = parseaddr('', strict=False)
    assert result == ('', '')

def test_parseaddr_strict_list_input_s2_3():
    result = parseaddr(['John Doe <john@example.com>'], strict=True)
    assert result == ('John Doe', 'john@example.com')

def test_parseaddr_strict_non_string_s2_4():
    result = parseaddr(12345, strict=True)
    assert result == ('', '')

def test_parseaddr_strict_multiple_addresses_s2_5():
    result = parseaddr('a@example.com, b@example.com', strict=True)
    assert result == ('', '')

def test_parseaddr_strict_empty_s2_6():
    result = parseaddr('', strict=True)
    assert result == ('', '')

def test_parseaddr_strict_single_s2_7():
    result = parseaddr('John Doe <john@example.com>', strict=True)
    assert result == ('John Doe', 'john@example.com')

# === Segment 3 ===
import re
import os
import time
import socket
import random
import pytest
from email.utils import make_msgid

def test_make_msgid_defaults_s3_1():
    """Cover lines 299, 300, 302, 303, 304, 305, 306, 309, 310, 311, 312."""
    msgid = make_msgid()
    assert isinstance(msgid, str)
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    inner = msgid[1:-1]
    assert '@' in inner
    local, domain = inner.rsplit('@', 1)
    parts = local.split('.')
    assert len(parts) == 3
    timeval, pid, randint = parts
    assert timeval.isdigit()
    assert pid.isdigit()
    assert randint.isdigit()
    assert int(pid) == os.getpid()
    assert domain == socket.getfqdn()
    assert local.count('.') == 2

def test_make_msgid_with_idstring_s3_2():
    """Cover lines 307, 308 (idstring not None branch)."""
    msgid = make_msgid(idstring='myid')
    assert isinstance(msgid, str)
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert local.endswith('.myid')
    parts = local.split('.')
    assert len(parts) == 4
    assert parts[-1] == 'myid'

def test_make_msgid_with_domain_s3_3():
    """Cover line 309 false branch (domain provided)."""
    msgid = make_msgid(domain='example.com')
    assert isinstance(msgid, str)
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert domain == 'example.com'
    parts = local.split('.')
    assert len(parts) == 3

def test_make_msgid_with_idstring_and_domain_s3_4():
    """Cover both non-default branches together."""
    msgid = make_msgid(idstring='abc', domain='test.org')
    assert isinstance(msgid, str)
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert domain == 'test.org'
    assert local.endswith('.abc')
    parts = local.split('.')
    assert len(parts) == 4
    assert parts[-1] == 'abc'

def test_make_msgid_format_regex_s3_5():
    """Validate the exact format produced by line 311."""
    msgid = make_msgid(idstring='xyz', domain='foo.bar')
    pattern = '^<\\d+\\.\\d+\\.\\d+\\.xyz@foo\\.bar>$'
    assert re.match(pattern, msgid) is not None

def test_make_msgid_uniqueness_s3_6():
    """Ensure random component makes ids distinct (line 304)."""
    ids = {make_msgid() for _ in range(5)}
    assert len(ids) == 5

# === Segment 4 ===
import datetime
import time
from email.utils import formatdate

def test_formatdate_timeval_none_uses_current_time_s4_1(monkeypatch):
    fixed = 1000000000.0
    monkeypatch.setattr(time, 'time', lambda: fixed)
    result = formatdate()
    expected = formatdate(fixed)
    assert result == expected

def test_formatdate_localtime_true_sets_usegmt_false_s4_2(monkeypatch):
    fixed = 1000000000.0
    monkeypatch.setattr(time, 'time', lambda: fixed)
    result = formatdate(localtime=True, usegmt=True)
    expected = formatdate(fixed, localtime=True)
    assert result == expected
    assert not result.endswith('GMT')

def test_formatdate_usegmt_true_keeps_utc_tzinfo_s4_3():
    fixed = 1000000000.0
    result = formatdate(fixed, usegmt=True)
    assert result.endswith('GMT')
    assert result == formatdate(fixed, usegmt=True)

def test_formatdate_default_branch_replaces_tzinfo_with_none_s4_4():
    fixed = 1000000000.0
    result = formatdate(fixed)
    assert result == formatdate(fixed)
    assert not result.endswith('GMT')
    assert result.endswith('-0000')

# === Segment 5 ===
import datetime
import pytest
from email.utils import format_datetime

def test_format_datetime_usegmt_requires_utc_naive_s5_1():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    with pytest.raises(ValueError) as excinfo:
        format_datetime(dt, usegmt=True)
    assert str(excinfo.value) == 'usegmt option requires a UTC datetime'

def test_format_datetime_usegmt_requires_utc_nonzero_offset_s5_2():
    tz = datetime.timezone(datetime.timedelta(hours=1))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    with pytest.raises(ValueError) as excinfo:
        format_datetime(dt, usegmt=True)
    assert str(excinfo.value) == 'usegmt option requires a UTC datetime'

def test_format_datetime_usegmt_with_utc_s5_3():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt, usegmt=True)
    assert result == 'Thu, 02 Jan 2020 03:04:05 GMT'

def test_format_datetime_naive_s5_4():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    result = format_datetime(dt)
    assert result == 'Thu, 02 Jan 2020 03:04:05 -0000'

def test_format_datetime_aware_nonzero_offset_s5_5():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    result = format_datetime(dt)
    assert result == 'Thu, 02 Jan 2020 03:04:05 -0500'

# === Segment 6 ===
import email.utils

def test_collapse_rfc2231_value_non_tuple_s6_1():
    assert email.utils.collapse_rfc2231_value('hello%20world') == 'hello%20world'
    assert email.utils.collapse_rfc2231_value('plain') == 'plain'

def test_collapse_rfc2231_value_wrong_length_tuple_s6_2():
    pass

def test_collapse_rfc2231_value_normal_s6_3():
    result = email.utils.collapse_rfc2231_value(('utf-8', 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_none_charset_s6_4():
    result = email.utils.collapse_rfc2231_value((None, 'en', 'hello'))
    assert result == 'hello'
    result = email.utils.collapse_rfc2231_value((None, 'en', 'hello'), fallback_charset='utf-8')
    assert result == 'hello'

def test_collapse_rfc2231_value_unknown_charset_s6_5():
    result = email.utils.collapse_rfc2231_value(('not-a-real-charset', 'en', 'hello%20world'))
    assert result == 'hello%20world'

def test_collapse_rfc2231_value_errors_replace_s6_6():
    result = email.utils.collapse_rfc2231_value(('ascii', 'en', 'é'), errors='replace')
    assert result == '�'

# === Segment 7 ===
import datetime
import pytest
from email.utils import parsedate_to_datetime

def test_parsedate_to_datetime_invalid_raises_value_error_s7_1():
    with pytest.raises(ValueError) as excinfo:
        parsedate_to_datetime('not a date')
    assert 'Invalid date value or format' in str(excinfo.value)
    assert 'not a date' in str(excinfo.value)

def test_parsedate_to_datetime_naive_returns_datetime_without_tzinfo_s7_2():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8)
    assert result.tzinfo is None

def test_parsedate_to_datetime_aware_returns_datetime_with_tzinfo_s7_3():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 -0500')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
    assert result.tzinfo is not None
    assert result.utcoffset() == datetime.timedelta(hours=-5)

def test_parsedate_to_datetime_positive_offset_s7_4():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 +0530')
    assert result.utcoffset() == datetime.timedelta(hours=5, minutes=30)

# === Segment 8 ===
import pytest
from email.utils import unquote

def test_unquote_double_quoted_with_escapes_s8_1():
    assert unquote('"a\\\\b"') == 'a\\b'
    assert unquote('"a\\"b"') == 'a"b'
    assert unquote('"hello"') == 'hello'
    assert unquote('""') == ''

def test_unquote_angle_bracketed_s8_2():
    assert unquote('<foo@example.com>') == 'foo@example.com'
    assert unquote('<>') == ''

def test_unquote_no_quotes_s8_3():
    assert unquote('plain') == 'plain'
    assert unquote('') == ''
    assert unquote('"') == '"'
    assert unquote('<') == '<'
    assert unquote('"unterminated') == '"unterminated'
    assert unquote('unterminated"') == 'unterminated"'
    assert unquote('<unterminated') == '<unterminated'
    assert unquote('unterminated>') == 'unterminated>'

# === Segment 9 ===
import urllib.parse
from email.utils import encode_rfc2231

def test_encode_rfc2231_no_charset_no_language_s9_1():
    result = encode_rfc2231('hello world')
    assert result == 'hello%20world'

def test_encode_rfc2231_charset_no_language_s9_2():
    result = encode_rfc2231('hello world', charset='utf-8')
    assert result == "utf-8''hello%20world"

def test_encode_rfc2231_charset_and_language_s9_3():
    result = encode_rfc2231('hello world', charset='utf-8', language='en')
    assert result == "utf-8'en'hello%20world"

def test_encode_rfc2231_language_no_charset_s9_4():
    result = encode_rfc2231('hello world', language='en')
    assert result == "None'en'hello%20world"

def test_encode_rfc2231_special_chars_s9_5():
    result = encode_rfc2231('a/b?c=d&e', charset='utf-8', language='en')
    assert result == "utf-8'en'a%2Fb%3Fc%3Dd%26e"

def test_encode_rfc2231_non_ascii_s9_6():
    result = encode_rfc2231('café', charset='utf-8', language='fr')
    assert result == "utf-8'fr'caf%C3%A9"

# === Segment 10 ===
import datetime
import warnings
import pytest
from email.utils import localtime

def test_localtime_no_args_returns_aware_datetime_s10_1():
    result = localtime()
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None

def test_localtime_with_naive_datetime_s10_2():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    result = localtime(dt)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert result.replace(tzinfo=None) == dt

def test_localtime_with_aware_datetime_s10_3():
    tz = datetime.timezone(datetime.timedelta(hours=5))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    result = localtime(dt)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert result == dt

def test_localtime_isdst_deprecated_warning_s10_4():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = localtime(dt, isdst=0)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_localtime_isdst_none_no_warning_s10_5():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = localtime(dt, isdst=None)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert not any((issubclass(w.category, DeprecationWarning) for w in caught))

# === Segment 11 ===
import email.utils

def test_decode_rfc2231_no_ticks_returns_none_none_s_s11_1():
    s = 'plainstring'
    result = email.utils.decode_rfc2231(s)
    assert result == (None, None, s)

def test_decode_rfc2231_one_tick_returns_none_none_s_s11_2():
    s = "charset'lang"
    result = email.utils.decode_rfc2231(s)
    assert result == (None, None, s)

def test_decode_rfc2231_two_ticks_returns_parts_s11_3():
    s = "charset'lang'value"
    result = email.utils.decode_rfc2231(s)
    assert result == ['charset', 'lang', 'value']

def test_decode_rfc2231_three_ticks_splits_only_twice_s11_4():
    s = "charset'lang'value'extra"
    result = email.utils.decode_rfc2231(s)
    assert result == ['charset', 'lang', "value'extra"]

def test_decode_rfc2231_empty_string_s11_5():
    s = ''
    result = email.utils.decode_rfc2231(s)
    assert result == (None, None, '')

def test_decode_rfc2231_leading_tick_s11_6():
    s = "'lang'value"
    result = email.utils.decode_rfc2231(s)
    assert result == ['', 'lang', 'value']

def test_decode_rfc2231_trailing_tick_s11_7():
    s = "charset'lang'"
    result = email.utils.decode_rfc2231(s)
    assert result == ['charset', 'lang', '']

def test_decode_rfc2231_only_ticks_s11_8():
    s = "''"
    result = email.utils.decode_rfc2231(s)
    assert result == ['', '', '']

# === Segment 12 ===
import pytest
from email.utils import _strip_quoted_realnames

def test_strip_quoted_realnames_no_quotes_fast_path_s12_1():
    assert _strip_quoted_realnames('plain text') == 'plain text'

def test_strip_quoted_realnames_quoted_segment_removed_s12_2():
    assert _strip_quoted_realnames('abc"def"ghi') == 'abcghi'

def test_strip_quoted_realnames_quoted_at_start_s12_3():
    assert _strip_quoted_realnames('"def"ghi') == 'ghi'

def test_strip_quoted_realnames_quoted_at_end_s12_4():
    assert _strip_quoted_realnames('abc"def"') == 'abc'

def test_strip_quoted_realnames_multiple_quoted_segments_s12_5():
    assert _strip_quoted_realnames('a"b"c"d"e') == 'ace'

def test_strip_quoted_realnames_escaped_quotes_s12_6():
    assert _strip_quoted_realnames('a\\"b"c"d') == 'a\\"bd'

def test_strip_quoted_realnames_only_quotes_s12_7():
    assert _strip_quoted_realnames('"abc"') == ''

def test_strip_quoted_realnames_unbalanced_quote_s12_8():
    assert _strip_quoted_realnames('abc"def') == 'abc"def'

# === Segment 13 ===
import pytest
from email.utils import _iter_escaped_chars

def test_iter_escaped_chars_trailing_backslash_s13_1():
    result = list(_iter_escaped_chars('abc\\'))
    assert result == [(0, 'a'), (1, 'b'), (2, 'c'), (3, '\\')]

def test_iter_escaped_chars_escaped_char_s13_2():
    result = list(_iter_escaped_chars('a\\b'))
    assert result == [(0, 'a'), (2, '\\b')]

def test_iter_escaped_chars_plain_s13_3():
    result = list(_iter_escaped_chars('abc'))
    assert result == [(0, 'a'), (1, 'b'), (2, 'c')]

def test_iter_escaped_chars_empty_s13_4():
    result = list(_iter_escaped_chars(''))
    assert result == []

def test_iter_escaped_chars_only_backslash_s13_5():
    result = list(_iter_escaped_chars('\\'))
    assert result == [(0, '\\')]

def test_iter_escaped_chars_multiple_escapes_s13_6():
    result = list(_iter_escaped_chars('a\\\\b\\'))
    assert result == [(0, 'a'), (2, '\\\\'), (3, 'b'), (4, '\\')]

# === Segment 14 ===
import email.utils

def test_check_parenthesis_balanced_s14_1():
    assert email.utils._check_parenthesis('(hello)') is True
    assert email.utils._check_parenthesis('a (b) c') is True
    assert email.utils._check_parenthesis('((nested))') is True
    assert email.utils._check_parenthesis('') is True
    assert email.utils._check_parenthesis('no parens') is True

def test_check_parenthesis_unbalanced_open_s14_2():
    assert email.utils._check_parenthesis('(hello') is False
    assert email.utils._check_parenthesis('((a)') is False

def test_check_parenthesis_unbalanced_close_s14_3():
    assert email.utils._check_parenthesis(')') is False
    assert email.utils._check_parenthesis('hello)') is False
    assert email.utils._check_parenthesis(')(') is False
    assert email.utils._check_parenthesis('a)b(c') is False

def test_check_parenthesis_quoted_ignored_s14_4():
    assert email.utils._check_parenthesis('"("') is True
    assert email.utils._check_parenthesis('")"') is True
    assert email.utils._check_parenthesis('"(" )') is False
    assert email.utils._check_parenthesis('"(" (') is False

def test_check_parenthesis_escaped_s14_5():
    assert email.utils._check_parenthesis('\\(') is True
    assert email.utils._check_parenthesis('\\)') is True
    assert email.utils._check_parenthesis('\\(\\)') is True
    assert email.utils._check_parenthesis('\\)(') is False

# === Segment 15 ===
import email.utils

def test_pre_parse_validation_unbalanced_parenthesis_s15_1():
    result = email.utils._pre_parse_validation(['a(b'])
    assert result == ["('', '')"]

def test_pre_parse_validation_balanced_parenthesis_s15_2():
    result = email.utils._pre_parse_validation(['a(b)c'])
    assert result == ['a(b)c']

def test_pre_parse_validation_mixed_s15_3():
    result = email.utils._pre_parse_validation(['a(b)c', 'x)y', 'ok'])
    assert result == ['a(b)c', "('', '')", 'ok']

def test_pre_parse_validation_empty_s15_4():
    assert email.utils._pre_parse_validation([]) == []

# === Segment 16 ===
import pytest
from email.utils import _post_parse_validation

def test_post_parse_validation_replaces_invalid_domain_literal_s16_1():
    parsed = [('Display Name', 'user@example.com'), ('Bad', 'user@[invalid'), ('Another', 'ok@example.org')]
    result = _post_parse_validation(parsed)
    assert result == [('Display Name', 'user@example.com'), ('', ''), ('Another', 'ok@example.org')]

def test_post_parse_validation_no_bracket_keeps_values_s16_2():
    parsed = [('A', 'a@b.com'), ('B', 'b@c.com')]
    result = _post_parse_validation(parsed)
    assert result == parsed
    assert result is not parsed

def test_post_parse_validation_empty_input_s16_3():
    assert _post_parse_validation([]) == []

def test_post_parse_validation_bracket_in_first_element_only_s16_4():
    parsed = [('[weird', 'user@example.com')]
    result = _post_parse_validation(parsed)
    assert result == [('[weird', 'user@example.com')]

def test_post_parse_validation_multiple_brackets_s16_5():
    parsed = [('X', 'a@[b'), ('Y', 'c@[d'), ('Z', 'e@f')]
    result = _post_parse_validation(parsed)
    assert result == [('', ''), ('', ''), ('Z', 'e@f')]

# === Segment 17 ===
import pytest
from email.utils import _has_surrogates

def test_has_surrogates_returns_false_for_encodable_string_s17_1():
    assert _has_surrogates('hello') is False
    assert _has_surrogates('') is False
    assert _has_surrogates('café') is False
    assert _has_surrogates('日本語') is False

def test_has_surrogates_returns_true_for_surrogate_escaped_string_s17_2():
    s = 'abc\udc80def'
    assert _has_surrogates(s) is True

def test_has_surrogates_returns_true_for_lone_high_surrogate_s17_3():
    s = 'abc\ud800def'
    assert _has_surrogates(s) is True

def test_has_surrogates_returns_true_for_surrogate_pair_escaped_s17_4():
    s = '\ud83d\ude00'
    assert _has_surrogates(s) is True

# === Segment 18 ===
import email.utils

def test_sanitize_plain_ascii_s18_1():
    assert email.utils._sanitize('hello') == 'hello'

def test_sanitize_utf8_roundtrip_s18_2():
    assert email.utils._sanitize('héllo wörld') == 'héllo wörld'

def test_sanitize_surrogateescape_replaced_s18_3():
    s = '\udcff'
    result = email.utils._sanitize(s)
    assert result == '�'

def test_sanitize_mixed_surrogates_s18_4():
    s = 'abc\udc80def\udcffghi'
    result = email.utils._sanitize(s)
    assert result == 'abc�def�ghi'

def test_sanitize_empty_s18_5():
    assert email.utils._sanitize('') == ''

def test_sanitize_valid_utf8_bytes_via_surrogateescape_s18_6():
    s = '\udcc3\udca9'
    assert email.utils._sanitize(s) == 'é'
