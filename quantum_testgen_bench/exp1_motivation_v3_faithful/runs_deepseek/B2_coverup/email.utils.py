# === Segment 0 ===
import email.utils
import urllib.parse
from email._parseaddr import quote

def test_decode_params_plain_and_quoted_s0_1():
    params = [('text/plain', 'charset="utf-8"'), ('name', 'foo bar')]
    result = email.utils.decode_params(params)
    assert result[0] == ('text/plain', 'charset="utf-8"')
    assert result[1] == ('name', '"foo bar"')

def test_decode_params_continuation_with_zero_s0_2():
    params = [('text/plain', ''), ('name*0*', "us-ascii'en'This%20is%20"), ('name*1*', 'even%20more%20'), ('name*2', '%2A%2A%2A')]
    result = email.utils.decode_params(params)
    assert result[0] == ('text/plain', '')
    assert result[1] == ('name', ('us-ascii', 'en', '"This is even more %2A%2A%2A"'))

def test_decode_params_continuation_without_zero_s0_3():
    params = [('text/plain', ''), ('name*1', 'second'), ('name*2', 'third')]
    result = email.utils.decode_params(params)
    assert result[0] == ('text/plain', '')
    assert result[1] == ('name', '"secondthird"')

def test_decode_params_continuation_none_num_s0_4():
    params = [('text/plain', ''), ('name*', 'value')]
    result = email.utils.decode_params(params)
    assert result[0] == ('text/plain', '')
    assert result[1] == ('name', (None, None, '"value"'))

def test_decode_params_encoded_continuation_s0_5():
    params = [('text/plain', ''), ('name*0*', "us-ascii'en'%C3%A9")]
    result = email.utils.decode_params(params)
    assert result[0] == ('text/plain', '')
    assert result[1] == ('name', ('us-ascii', 'en', '"Ã©"'))

# === Segment 1 ===
import pytest
from email.utils import formataddr
from email.charset import Charset

def test_formataddr_ascii_name_s1_1():
    result = formataddr(('John Doe', 'john@example.com'))
    assert result == 'John Doe <john@example.com>'

def test_formataddr_ascii_name_with_specials_s1_2():
    result = formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_ascii_name_with_backslash_s1_3():
    result = formataddr(('John "JD" Doe', 'john@example.com'))
    assert result == '"John \\"JD\\" Doe" <john@example.com>'

def test_formataddr_non_ascii_name_str_charset_s1_4():
    result = formataddr(('Jöhn Döe', 'john@example.com'))
    assert 'john@example.com' in result
    assert result.endswith('>')
    assert 'Jöhn Döe' not in result

def test_formataddr_non_ascii_name_charset_object_s1_5():
    cs = Charset('utf-8')
    result = formataddr(('Jöhn Döe', 'john@example.com'), charset=cs)
    assert 'john@example.com' in result
    assert result.endswith('>')

def test_formataddr_false_name_s1_6():
    result = formataddr(('', 'john@example.com'))
    assert result == 'john@example.com'

def test_formataddr_non_ascii_address_raises_s1_7():
    with pytest.raises(UnicodeEncodeError):
        formataddr(('John', 'jöhn@example.com'))

# === Segment 2 ===
import email.utils

def test_parseaddr_not_strict_with_valid_address_s2_1():
    result = email.utils.parseaddr('John Doe <john@example.com>', strict=False)
    assert result == ('John Doe', 'john@example.com')

def test_parseaddr_not_strict_with_empty_address_s2_2():
    result = email.utils.parseaddr('', strict=False)
    assert result == ('', '')

def test_parseaddr_strict_with_list_s2_3():
    result = email.utils.parseaddr(['John Doe <john@example.com>'], strict=True)
    assert result == ('John Doe', 'john@example.com')

def test_parseaddr_strict_with_non_str_s2_4():
    result = email.utils.parseaddr(12345, strict=True)
    assert result == ('', '')

def test_parseaddr_strict_valid_single_address_s2_5():
    result = email.utils.parseaddr('John Doe <john@example.com>', strict=True)
    assert result == ('John Doe', 'john@example.com')

def test_parseaddr_strict_multiple_addresses_s2_6():
    result = email.utils.parseaddr('John Doe <john@example.com>, Jane <jane@example.com>', strict=True)
    assert result == ('', '')

def test_parseaddr_strict_empty_after_validation_s2_7():
    result = email.utils.parseaddr('John Doe <john@example.com>)', strict=True)
    assert result == ('', '')

def test_parseaddr_strict_bracket_in_address_s2_8():
    result = email.utils.parseaddr('John Doe <john@[example.com]>', strict=True)
    assert result == ('', '')

# === Segment 3 ===
import email.utils

def test_getaddresses_non_strict_s3_1():
    result = email.utils.getaddresses(['alice@example.com <bob@example.com>'], strict=False)
    assert result == [('', 'alice@example.com'), ('', 'bob@example.com')]

def test_getaddresses_strict_valid_s3_2():
    result = email.utils.getaddresses(['Alice <alice@example.com>'])
    assert result == [('Alice', 'alice@example.com')]

def test_getaddresses_strict_mismatch_returns_empty_s3_3():
    result = email.utils.getaddresses(['alice@example.com <bob@example.com>'])
    assert result == [('', '')]

def test_getaddresses_strict_comma_in_quoted_realname_s3_4():
    result = email.utils.getaddresses(['"Doe, John" <john@example.com>'])
    assert result == [('Doe, John', 'john@example.com')]

def test_getaddresses_strict_multiple_fieldvalues_s3_5():
    result = email.utils.getaddresses(['Alice <alice@example.com>', 'Bob <bob@example.com>'])
    assert result == [('Alice', 'alice@example.com'), ('Bob', 'bob@example.com')]

def test_getaddresses_strict_parenthesis_invalid_s3_6():
    result = email.utils.getaddresses(['Alice <alice@example.com> ('])
    assert result == [('', '')]

# === Segment 4 ===
import re
import socket
import email.utils

def test_make_msgid_defaults_s4_1(monkeypatch):
    monkeypatch.setattr(socket, 'getfqdn', lambda: 'example.com')
    msgid = email.utils.make_msgid()
    assert msgid.startswith('<')
    assert msgid.endswith('@example.com>')
    assert re.match('^<\\d+\\.\\d+\\.\\d+@example\\.com>$', msgid)

def test_make_msgid_with_idstring_and_domain_s4_2(monkeypatch):
    monkeypatch.setattr(socket, 'getfqdn', lambda: 'should.not.be.used')
    msgid = email.utils.make_msgid(idstring='myid', domain='mydomain.org')
    assert msgid.endswith('.myid@mydomain.org>')
    assert re.match('^<\\d+\\.\\d+\\.\\d+\\.myid@mydomain\\.org>$', msgid)

# === Segment 5 ===
import datetime
import time
import email.utils

def test_formatdate_none_timeval_uses_current_time_s5_1(monkeypatch):
    fixed = 1000000000.0
    monkeypatch.setattr(time, 'time', lambda: fixed)
    result = email.utils.formatdate()
    expected = email.utils.formatdate(fixed)
    assert result == expected
    assert result.endswith('-0000')

def test_formatdate_localtime_true_s5_2(monkeypatch):
    fixed = 1000000000.0
    monkeypatch.setattr(time, 'time', lambda: fixed)
    result = email.utils.formatdate(fixed, localtime=True)
    dt = datetime.datetime.fromtimestamp(fixed, datetime.timezone.utc).astimezone()
    expected = email.utils.format_datetime(dt, False)
    assert result == expected
    assert not result.endswith('GMT')

def test_formatdate_localtime_true_overrides_usegmt_s5_3():
    fixed = 1000000000.0
    result = email.utils.formatdate(fixed, localtime=True, usegmt=True)
    dt = datetime.datetime.fromtimestamp(fixed, datetime.timezone.utc).astimezone()
    expected = email.utils.format_datetime(dt, False)
    assert result == expected
    assert not result.endswith('GMT')

def test_formatdate_usegmt_true_s5_4():
    fixed = 1000000000.0
    result = email.utils.formatdate(fixed, usegmt=True)
    assert result.endswith('GMT')
    dt = datetime.datetime.fromtimestamp(fixed, datetime.timezone.utc)
    assert result == email.utils.format_datetime(dt, True)

def test_formatdate_default_naive_utc_s5_5():
    fixed = 1000000000.0
    result = email.utils.formatdate(fixed)
    assert result.endswith('-0000')
    dt = datetime.datetime.fromtimestamp(fixed, datetime.timezone.utc).replace(tzinfo=None)
    assert result == email.utils.format_datetime(dt, False)

# === Segment 6 ===
import datetime
import pytest
from email.utils import format_datetime

def test_format_datetime_usegmt_naive_raises_s6_1():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0)
    with pytest.raises(ValueError, match='usegmt option requires a UTC datetime'):
        format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_non_utc_raises_s6_2():
    tz = datetime.timezone(datetime.timedelta(hours=5))
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    with pytest.raises(ValueError, match='usegmt option requires a UTC datetime'):
        format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_utc_ok_s6_3():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt, usegmt=True)
    assert result.endswith('GMT')
    assert result == 'Wed, 01 Jan 2020 12:00:00 GMT'

# === Segment 7 ===
import email.utils

def test_collapse_rfc2231_value_non_tuple_s7_1():
    assert email.utils.collapse_rfc2231_value('"hello world"') == 'hello world'

def test_collapse_rfc2231_value_wrong_length_tuple_s7_2():
    value = ('a', 'b')
    try:
        email.utils.collapse_rfc2231_value(value)
    except AttributeError:
        pass
    else:
        raise AssertionError('expected AttributeError for non-string value')

def test_collapse_rfc2231_value_none_charset_uses_fallback_s7_3():
    result = email.utils.collapse_rfc2231_value((None, 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_none_charset_custom_fallback_s7_4():
    result = email.utils.collapse_rfc2231_value((None, 'en', 'hello'), fallback_charset='us-ascii')
    assert result == 'hello'

def test_collapse_rfc2231_value_valid_charset_s7_5():
    result = email.utils.collapse_rfc2231_value(('us-ascii', 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_unknown_charset_lookuperror_s7_6():
    result = email.utils.collapse_rfc2231_value(('not-a-real-codec', 'en', '"hello world"'))
    assert result == 'hello world'

def test_collapse_rfc2231_value_unknown_charset_no_quotes_s7_7():
    result = email.utils.collapse_rfc2231_value(('bogus-codec', 'en', 'plain'))
    assert result == 'plain'

# === Segment 8 ===
import email.utils

def test_unquote_angle_brackets_s8_1():
    result = email.utils.unquote('<foo@bar.com>')
    assert result == 'foo@bar.com'

def test_unquote_angle_brackets_single_char_inside_s8_2():
    result = email.utils.unquote('ab')
    assert result == 'ab'

def test_unquote_short_string_s8_3():
    assert email.utils.unquote('a') == 'a'
    assert email.utils.unquote('') == ''

def test_unquote_double_quotes_s8_4():
    result = email.utils.unquote('"hello"')
    assert result == 'hello'

def test_unquote_escaped_quotes_s8_5():
    result = email.utils.unquote('"he said \\"hi\\""')
    assert result == 'he said "hi"'

# === Segment 9 ===
import datetime
import pytest
from email.utils import parsedate_to_datetime

def test_parsedate_to_datetime_invalid_raises_value_error_s9_1():
    with pytest.raises(ValueError) as excinfo:
        parsedate_to_datetime('this is not a date')
    assert 'Invalid date value or format' in str(excinfo.value)
    assert 'this is not a date' in str(excinfo.value)

def test_parsedate_to_datetime_none_raises_value_error_s9_2():
    with pytest.raises(ValueError):
        parsedate_to_datetime(None)

def test_parsedate_to_datetime_without_timezone_s9_3():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8)
    assert result.tzinfo is None

def test_parsedate_to_datetime_with_timezone_s9_4():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 -0500')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
    assert result.tzinfo is not None
    assert result.utcoffset() == datetime.timedelta(hours=-5)

def test_parsedate_to_datetime_with_utc_s9_5():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 +0000')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8, tzinfo=datetime.timezone.utc)
    assert result.utcoffset() == datetime.timedelta(0)

# === Segment 10 ===
import urllib.parse
from email.utils import encode_rfc2231

def test_encode_rfc2231_no_charset_no_language_s10_1():
    result = encode_rfc2231('hello world')
    assert result == urllib.parse.quote('hello world', safe='', encoding='ascii')
    assert result == 'hello%20world'

def test_encode_rfc2231_charset_no_language_s10_2():
    result = encode_rfc2231('café', charset='utf-8')
    assert result == "utf-8''caf%C3%A9"

def test_encode_rfc2231_charset_and_language_s10_3():
    result = encode_rfc2231('café', charset='utf-8', language='en')
    assert result == "utf-8'en'caf%C3%A9"

def test_encode_rfc2231_language_only_s10_4():
    result = encode_rfc2231('abc', language='en')
    assert result == "None'en'abc"

# === Segment 11 ===
import datetime
import warnings
import pytest
import email.utils

def test_localtime_isdst_deprecation_warning_s11_1(monkeypatch):
    calls = []

    def fake_deprecated(name, message=None, remove=None):
        calls.append((name, message, remove))
    monkeypatch.setattr(warnings, '_deprecated', fake_deprecated)
    result = email.utils.localtime(isdst=True)
    assert len(calls) == 1
    name, message, remove = calls[0]
    assert name == "The 'isdst' parameter to 'localtime'"
    assert message == '{name} is deprecated and slated for removal in Python {remove}'
    assert remove == (3, 14)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None

def test_localtime_isdst_false_still_warns_s11_2(monkeypatch):
    calls = []

    def fake_deprecated(name, message=None, remove=None):
        calls.append((name, message, remove))
    monkeypatch.setattr(warnings, '_deprecated', fake_deprecated)
    result = email.utils.localtime(isdst=False)
    assert len(calls) == 1
    assert calls[0][0] == "The 'isdst' parameter to 'localtime'"
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None

def test_localtime_no_args_returns_aware_now_s11_3(monkeypatch):
    fixed = datetime.datetime(2020, 1, 2, 3, 4, 5)

    class FakeDateTime(datetime.datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed
    monkeypatch.setattr(email.utils.datetime, 'datetime', FakeDateTime)
    result = email.utils.localtime()
    assert result == fixed.astimezone()
    assert result.tzinfo is not None

def test_localtime_with_naive_dt_s11_4(monkeypatch):
    dt = datetime.datetime(2021, 6, 7, 8, 9, 10)
    result = email.utils.localtime(dt)
    assert result == dt.astimezone()
    assert result.tzinfo is not None

def test_localtime_with_aware_dt_s11_5():
    tz = datetime.timezone(datetime.timedelta(hours=5))
    dt = datetime.datetime(2022, 3, 4, 5, 6, 7, tzinfo=tz)
    result = email.utils.localtime(dt)
    assert result == dt.astimezone()
    assert result.tzinfo is not None

# === Segment 12 ===
import email.utils

def test_strip_quoted_realnames_with_prefix_s12_1():
    addr = 'abc"quoted"'
    result = email.utils._strip_quoted_realnames(addr)
    assert result == 'abc'

def test_strip_quoted_realnames_ends_with_quote_s12_2():
    addr = '"quoted"'
    result = email.utils._strip_quoted_realnames(addr)
    assert result == ''

def test_strip_quoted_realnames_no_quotes_fast_path_s12_3():
    addr = 'plain'
    result = email.utils._strip_quoted_realnames(addr)
    assert result == 'plain'

def test_strip_quoted_realnames_trailing_content_s12_4():
    addr = '"quoted"tail'
    result = email.utils._strip_quoted_realnames(addr)
    assert result == 'tail'

# === Segment 13 ===
import email.utils

def test_iter_escaped_chars_trailing_backslash_s13_1():
    result = list(email.utils._iter_escaped_chars('abc\\'))
    assert result == [(0, 'a'), (1, 'b'), (2, 'c'), (3, '\\')]

def test_iter_escaped_chars_escaped_char_s13_2():
    result = list(email.utils._iter_escaped_chars('a\\bc'))
    assert result == [(0, 'a'), (2, '\\b'), (3, 'c')]

def test_iter_escaped_chars_escape_then_trailing_s13_3():
    result = list(email.utils._iter_escaped_chars('a\\'))
    assert result == [(0, 'a'), (1, '\\')]

def test_iter_escaped_chars_empty_s13_4():
    result = list(email.utils._iter_escaped_chars(''))
    assert result == []

def test_iter_escaped_chars_plain_s13_5():
    result = list(email.utils._iter_escaped_chars('xyz'))
    assert result == [(0, 'x'), (1, 'y'), (2, 'z')]

# === Segment 14 ===
import email.utils

def test_check_parenthesis_unbalanced_closing_s14_1(monkeypatch):
    monkeypatch.setattr(email.utils, '_strip_quoted_realnames', lambda addr: addr)
    assert email.utils._check_parenthesis(')') is False
    assert email.utils._check_parenthesis('a)b') is False
    assert email.utils._check_parenthesis('())') is False

def test_check_parenthesis_balanced_s14_2(monkeypatch):
    monkeypatch.setattr(email.utils, '_strip_quoted_realnames', lambda addr: addr)
    assert email.utils._check_parenthesis('') is True
    assert email.utils._check_parenthesis('()') is True
    assert email.utils._check_parenthesis('(a(b)c)') is True

def test_check_parenthesis_unbalanced_opening_s14_3(monkeypatch):
    monkeypatch.setattr(email.utils, '_strip_quoted_realnames', lambda addr: addr)
    assert email.utils._check_parenthesis('(') is False
    assert email.utils._check_parenthesis('(a') is False

# === Segment 15 ===
import email.utils

def test_has_surrogates_returns_false_for_encodable_string_s15_1():
    assert email.utils._has_surrogates('hello world') is False

def test_has_surrogates_returns_true_for_surrogate_string_s15_2():
    surrogate_string = 'hello\udc80world'
    assert email.utils._has_surrogates(surrogate_string) is True

# === Segment 16 ===
import email.utils

def test_sanitize_with_surrogate_escaped_bytes_s16_1():
    raw = b'\xff\xfe'
    string = raw.decode('utf-8', 'surrogateescape')
    assert email.utils._has_surrogates(string)
    result = email.utils._sanitize(string)
    assert result == '��'
    assert not email.utils._has_surrogates(result)

def test_sanitize_with_valid_utf8_surrogate_escaped_bytes_s16_2():
    raw = 'héllo'.encode('utf-8')
    string = raw.decode('utf-8', 'surrogateescape')
    assert not email.utils._has_surrogates(string)
    result = email.utils._sanitize(string)
    assert result == 'héllo'
    assert not email.utils._has_surrogates(result)

def test_sanitize_with_mixed_valid_and_invalid_bytes_s16_3():
    raw = b'abc\xffdef'
    string = raw.decode('utf-8', 'surrogateescape')
    assert email.utils._has_surrogates(string)
    result = email.utils._sanitize(string)
    assert result == 'abc�def'
    assert not email.utils._has_surrogates(result)

def test_sanitize_with_plain_ascii_s16_4():
    result = email.utils._sanitize('plain ascii')
    assert result == 'plain ascii'
    assert not email.utils._has_surrogates(result)
