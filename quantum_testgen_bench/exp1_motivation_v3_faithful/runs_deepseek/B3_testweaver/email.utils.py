# === Segment 0 ===
import pytest
from email.utils import decode_params

def test_decode_params_simple_s0_1():
    params = [('text/plain', 'charset="us-ascii"')]
    result = decode_params(params)
    assert result == [('text/plain', 'charset="us-ascii"')]

def test_decode_params_plain_value_s0_2():
    params = [('text/plain', 'x'), ('name', 'value')]
    result = decode_params(params)
    assert result[0] == ('text/plain', 'x')
    assert result[1] == ('name', '"value"')

def test_decode_params_quoted_value_s0_3():
    params = [('text/plain', 'x'), ('name', 'a b')]
    result = decode_params(params)
    assert result[1] == ('name', '"a b"')

def test_decode_params_rfc2231_single_encoded_s0_4():
    params = [('text/plain', 'x'), ('name*', "us-ascii'en'This%20is%20a%20test")]
    result = decode_params(params)
    assert result[1] == ('name', ('us-ascii', 'en', '"This is a test"'))

def test_decode_params_rfc2231_continuations_s0_5():
    params = [('text/plain', 'x'), ('name*0*', "us-ascii'en'This%20is%20"), ('name*1*', 'a%20test')]
    result = decode_params(params)
    assert result[1] == ('name', ('us-ascii', 'en', '"This is a test"'))

def test_decode_params_rfc2231_continuations_unencoded_s0_6():
    params = [('text/plain', 'x'), ('name*0', 'This is '), ('name*1', 'a test')]
    result = decode_params(params)
    assert result[1] == ('name', '"This is a test"')

def test_decode_params_rfc2231_mixed_continuations_s0_7():
    params = [('text/plain', 'x'), ('name*0*', "us-ascii'en'This%20is%20"), ('name*1', 'a test')]
    result = decode_params(params)
    assert result[1] == ('name', ('us-ascii', 'en', '"This is a test"'))

def test_decode_params_rfc2231_no_number_s0_8():
    params = [('text/plain', 'x'), ('name*', "us-ascii'en'hello%20world")]
    result = decode_params(params)
    assert result[1] == ('name', ('us-ascii', 'en', '"hello world"'))

def test_decode_params_rfc2231_encoded_no_charset_s0_9():
    params = [('text/plain', 'x'), ('name*', 'hello%20world')]
    result = decode_params(params)
    assert result[1] == ('name', (None, None, '"hello world"'))

def test_decode_params_rfc2231_continuation_order_s0_10():
    params = [('text/plain', 'x'), ('name*1', 'world'), ('name*0', 'hello ')]
    result = decode_params(params)
    assert result[1] == ('name', '"hello world"')

def test_decode_params_rfc2231_zero_and_none_s0_11():
    params = [('text/plain', 'x'), ('name*', 'hello '), ('name*1', 'world')]
    result = decode_params(params)
    assert result[1] == ('name', (None, None, '"hello world"'))

def test_decode_params_rfc2231_has_zero_ignores_none_s0_12():
    params = [('text/plain', 'x'), ('name*', 'ignored'), ('name*0', 'hello '), ('name*1', 'world')]
    result = decode_params(params)
    assert result[1] == ('name', '"hello world"')

# === Segment 1 ===
import pytest
from email.utils import formataddr
from email.charset import Charset

def test_formataddr_ascii_name_s1_1():
    assert formataddr(('John Doe', 'john@example.com')) == 'John Doe <john@example.com>'

def test_formataddr_empty_name_s1_2():
    assert formataddr(('', 'john@example.com')) == 'john@example.com'

def test_formataddr_none_name_s1_3():
    assert formataddr((None, 'john@example.com')) == 'john@example.com'

def test_formataddr_false_name_s1_4():
    assert formataddr((0, 'john@example.com')) == 'john@example.com'

def test_formataddr_special_chars_quoted_s1_5():
    result = formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_escapes_backslash_s1_6():
    result = formataddr(('John \\ Doe', 'john@example.com'))
    assert result == '"John \\\\ Doe" <john@example.com>'

def test_formataddr_escapes_quote_s1_7():
    result = formataddr(('John "Doe"', 'john@example.com'))
    assert result == '"John \\"Doe\\"" <john@example.com>'

def test_formataddr_non_ascii_name_default_charset_s1_8():
    result = formataddr(('José', 'jose@example.com'))
    assert 'jose@example.com' in result
    assert 'José' not in result
    assert result.startswith('=?utf-8?')

def test_formataddr_non_ascii_name_custom_charset_str_s1_9():
    result = formataddr(('José', 'jose@example.com'), charset='iso-8859-1')
    assert 'jose@example.com' in result
    assert result.startswith('=?iso-8859-1?')

def test_formataddr_non_ascii_name_charset_object_s1_10():
    cs = Charset('utf-8')
    result = formataddr(('José', 'jose@example.com'), charset=cs)
    assert 'jose@example.com' in result
    assert result.startswith('=?utf-8?')

def test_formataddr_non_ascii_address_raises_s1_11():
    with pytest.raises(UnicodeEncodeError):
        formataddr(('John', 'josé@example.com'))

def test_formataddr_ascii_name_no_quotes_s1_12():
    result = formataddr(('John Doe', 'john@example.com'))
    assert result == 'John Doe <john@example.com>'
    assert '"' not in result

def test_formataddr_roundtrip_parseaddr_s1_13():
    from email.utils import parseaddr
    name = 'John Doe'
    addr = 'john@example.com'
    formatted = formataddr((name, addr))
    parsed_name, parsed_addr = parseaddr(formatted)
    assert parsed_addr == addr
    assert parsed_name == name

# === Segment 2 ===
import pytest
from email.utils import getaddresses

def test_getaddresses_basic_s2_1():
    result = getaddresses(['alice@example.com'])
    assert result == [('', 'alice@example.com')]

def test_getaddresses_with_realname_s2_2():
    result = getaddresses(['Alice <alice@example.com>'])
    assert result == [('Alice', 'alice@example.com')]

def test_getaddresses_multiple_in_one_string_s2_3():
    result = getaddresses(['alice@example.com, bob@example.com'])
    assert result == [('', 'alice@example.com'), ('', 'bob@example.com')]

def test_getaddresses_multiple_fieldvalues_s2_4():
    result = getaddresses(['alice@example.com', 'bob@example.com'])
    assert result == [('', 'alice@example.com'), ('', 'bob@example.com')]

def test_getaddresses_quoted_realname_with_comma_s2_5():
    result = getaddresses(['"Doe, John" <john@example.com>'])
    assert result == [('Doe, John', 'john@example.com')]

def test_getaddresses_empty_list_s2_6():
    assert getaddresses([]) == []

def test_getaddresses_empty_string_s2_7():
    assert getaddresses(['']) == [('', '')]

def test_getaddresses_malformed_strict_s2_8():
    result = getaddresses(['alice@example.com <bob@example.com>'])
    assert result == [('', '')]

def test_getaddresses_malformed_non_strict_s2_9():
    result = getaddresses(['alice@example.com <bob@example.com>'], strict=False)
    assert isinstance(result, list)
    assert all((isinstance(item, tuple) and len(item) == 2 for item in result))

def test_getaddresses_non_string_input_s2_10():
    result = getaddresses([123])
    assert result == [('', '123')]

def test_getaddresses_multiple_with_realnames_s2_11():
    result = getaddresses(['Alice <alice@example.com>, Bob <bob@example.com>'])
    assert result == [('Alice', 'alice@example.com'), ('Bob', 'bob@example.com')]

def test_getaddresses_strict_keyword_only_s2_12():
    with pytest.raises(TypeError):
        getaddresses(['alice@example.com'], False)

def test_getaddresses_returns_list_of_tuples_s2_13():
    result = getaddresses(['Alice <alice@example.com>', 'bob@example.com'])
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 2
        assert isinstance(item[0], str)
        assert isinstance(item[1], str)

# === Segment 3 ===
import pytest
from email.utils import parseaddr

def test_parseaddr_basic_s3_1():
    assert parseaddr('John Doe <john@example.com>') == ('John Doe', 'john@example.com')

def test_parseaddr_no_realname_s3_2():
    assert parseaddr('john@example.com') == ('', 'john@example.com')

def test_parseaddr_quoted_realname_s3_3():
    assert parseaddr('"Doe, John" <john@example.com>') == ('Doe, John', 'john@example.com')

def test_parseaddr_empty_string_s3_4():
    assert parseaddr('') == ('', '')

def test_parseaddr_whitespace_only_s3_5():
    assert parseaddr('   ') == ('', '')

def test_parseaddr_invalid_no_at_s3_6():
    assert parseaddr('not an email') == ('', 'not')

def test_parseaddr_multiple_addresses_strict_s3_7():
    assert parseaddr('a@example.com, b@example.com') == ('', '')

def test_parseaddr_multiple_addresses_non_strict_s3_8():
    assert parseaddr('a@example.com, b@example.com', strict=False) == ('', 'a@example.com')

def test_parseaddr_list_input_strict_s3_9():
    assert parseaddr(['john@example.com', 'jane@example.com']) == ('', 'john@example.com')

def test_parseaddr_non_string_input_s3_10():
    assert parseaddr(12345) == ('', '')
    assert parseaddr(None) == ('', '')

def test_parseaddr_non_strict_empty_s3_11():
    assert parseaddr('', strict=False) == ('', '')

def test_parseaddr_non_strict_invalid_s3_12():
    assert parseaddr('not an email', strict=False) == ('', 'not')

def test_parseaddr_angle_brackets_only_s3_13():
    assert parseaddr('<john@example.com>') == ('', 'john@example.com')

def test_parseaddr_realname_with_angle_s3_14():
    assert parseaddr('John <john@example.com>') == ('John', 'john@example.com')

def test_parseaddr_comment_style_s3_15():
    assert parseaddr('john@example.com (John Doe)') == ('John Doe', 'john@example.com')

def test_parseaddr_returns_tuple_s3_16():
    result = parseaddr('john@example.com')
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert all((isinstance(part, str) for part in result))

def test_parseaddr_strict_keyword_only_s3_17():
    with pytest.raises(TypeError):
        parseaddr('john@example.com', False)

# === Segment 4 ===
import re
import socket
import os
import time
from email.utils import make_msgid

def test_make_msgid_basic_format_s4_1():
    msgid = make_msgid()
    assert isinstance(msgid, str)
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    inner = msgid[1:-1]
    assert inner.count('@') == 1

def test_make_msgid_default_domain_is_fqdn_s4_2():
    msgid = make_msgid()
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert domain == socket.getfqdn()

def test_make_msgid_custom_domain_s4_3():
    msgid = make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')

def test_make_msgid_idstring_included_s4_4():
    msgid = make_msgid(idstring='myid', domain='example.com')
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert local.endswith('.myid')
    assert domain == 'example.com'

def test_make_msgid_empty_idstring_s4_5():
    msgid = make_msgid(idstring='', domain='example.com')
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert local.endswith('.')
    assert domain == 'example.com'

def test_make_msgid_none_idstring_s4_6():
    msgid = make_msgid(idstring=None, domain='example.com')
    inner = msgid[1:-1]
    local, domain = inner.rsplit('@', 1)
    assert not local.endswith('.')
    assert domain == 'example.com'

def test_make_msgid_local_part_structure_s4_7():
    msgid = make_msgid(domain='example.com')
    inner = msgid[1:-1]
    local, _ = inner.rsplit('@', 1)
    parts = local.split('.')
    assert len(parts) == 3
    assert parts[0].isdigit()
    assert parts[1].isdigit()
    assert parts[2].isdigit()

def test_make_msgid_uniqueness_s4_8():
    ids = {make_msgid() for _ in range(50)}
    assert len(ids) == 50

def test_make_msgid_matches_regex_s4_9():
    msgid = make_msgid(idstring='abc', domain='example.com')
    pattern = re.compile('^<\\d+\\.\\d+\\.\\d+\\.abc@example\\.com>$')
    assert pattern.match(msgid)

def test_make_msgid_timeval_reflects_time_s4_10():
    before = int(time.time() * 100)
    msgid = make_msgid(domain='example.com')
    after = int(time.time() * 100)
    inner = msgid[1:-1]
    local, _ = inner.rsplit('@', 1)
    timeval = int(local.split('.')[0])
    assert before <= timeval <= after

def test_make_msgid_pid_matches_s4_11():
    msgid = make_msgid(domain='example.com')
    inner = msgid[1:-1]
    local, _ = inner.rsplit('@', 1)
    pid = int(local.split('.')[1])
    assert pid == os.getpid()

# === Segment 5 ===
import time
import datetime
import pytest
from email.utils import formatdate

def test_formatdate_default_returns_rfc2822_string_s5_1():
    result = formatdate()
    assert isinstance(result, str)
    from email.utils import parsedate_tz
    parsed = parsedate_tz(result)
    assert parsed is not None

def test_formatdate_with_known_timeval_utc_s5_2():
    timeval = 1005268127.0
    result = formatdate(timeval)
    assert result == 'Fri, 09 Nov 2001 01:08:47 -0000'

def test_formatdate_with_known_timeval_usegmt_s5_3():
    timeval = 1005268127.0
    result = formatdate(timeval, usegmt=True)
    assert result == 'Fri, 09 Nov 2001 01:08:47 GMT'

def test_formatdate_localtime_ignores_usegmt_s5_4():
    timeval = 1005268127.0
    result = formatdate(timeval, localtime=True, usegmt=True)
    assert 'GMT' not in result
    from email.utils import parsedate_tz
    assert parsedate_tz(result) is not None

def test_formatdate_localtime_uses_local_timezone_s5_5():
    timeval = 1005268127.0
    result = formatdate(timeval, localtime=True)
    dt_utc = datetime.datetime.fromtimestamp(timeval, datetime.timezone.utc)
    dt_local = dt_utc.astimezone()
    offset = dt_local.utcoffset()
    total_minutes = int(offset.total_seconds() // 60)
    sign = '+' if total_minutes >= 0 else '-'
    total_minutes = abs(total_minutes)
    expected_offset = '{}{:02d}{:02d}'.format(sign, total_minutes // 60, total_minutes % 60)
    assert result.endswith(expected_offset)

def test_formatdate_epoch_s5_6():
    result = formatdate(0.0)
    assert result == 'Thu, 01 Jan 1970 00:00:00 -0000'

def test_formatdate_epoch_usegmt_s5_7():
    result = formatdate(0.0, usegmt=True)
    assert result == 'Thu, 01 Jan 1970 00:00:00 GMT'

def test_formatdate_returns_string_type_s5_8():
    assert isinstance(formatdate(0.0), str)
    assert isinstance(formatdate(0.0, usegmt=True), str)
    assert isinstance(formatdate(0.0, localtime=True), str)

def test_formatdate_parsed_roundtrip_s5_9():
    from email.utils import parsedate_tz, mktime_tz
    timeval = 1234567890.0
    result = formatdate(timeval)
    parsed = parsedate_tz(result)
    assert parsed is not None
    assert mktime_tz(parsed) == int(timeval)

def test_formatdate_usegmt_parsed_roundtrip_s5_10():
    from email.utils import parsedate_tz, mktime_tz
    timeval = 1234567890.0
    result = formatdate(timeval, usegmt=True)
    parsed = parsedate_tz(result)
    assert parsed is not None
    assert mktime_tz(parsed) == int(timeval)

# === Segment 6 ===
import datetime
import pytest
from email.utils import format_datetime

def test_format_datetime_naive_s6_1():
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45)
    result = format_datetime(dt)
    assert result == 'Sun, 15 Jan 2023 12:30:45 -0000'

def test_format_datetime_aware_utc_s6_2():
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt)
    assert result == 'Sun, 15 Jan 2023 12:30:45 +0000'

def test_format_datetime_aware_utc_usegmt_s6_3():
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt, usegmt=True)
    assert result == 'Sun, 15 Jan 2023 12:30:45 GMT'

def test_format_datetime_aware_non_utc_s6_4():
    tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45, tzinfo=tz)
    result = format_datetime(dt)
    assert result == 'Sun, 15 Jan 2023 12:30:45 +0530'

def test_format_datetime_aware_negative_offset_s6_5():
    tz = datetime.timezone(datetime.timedelta(hours=-8))
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45, tzinfo=tz)
    result = format_datetime(dt)
    assert result == 'Sun, 15 Jan 2023 12:30:45 -0800'

def test_format_datetime_usegmt_naive_raises_s6_6():
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45)
    with pytest.raises(ValueError):
        format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_non_utc_raises_s6_7():
    tz = datetime.timezone(datetime.timedelta(hours=1))
    dt = datetime.datetime(2023, 1, 15, 12, 30, 45, tzinfo=tz)
    with pytest.raises(ValueError):
        format_datetime(dt, usegmt=True)

def test_format_datetime_midnight_s6_8():
    dt = datetime.datetime(2023, 6, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt)
    assert result == 'Thu, 01 Jun 2023 00:00:00 +0000'

def test_format_datetime_end_of_day_s6_9():
    dt = datetime.datetime(2023, 12, 31, 23, 59, 59, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt)
    assert result == 'Sun, 31 Dec 2023 23:59:59 +0000'

def test_format_datetime_usegmt_midnight_s6_10():
    dt = datetime.datetime(2023, 6, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    result = format_datetime(dt, usegmt=True)
    assert result == 'Thu, 01 Jun 2023 00:00:00 GMT'

def test_format_datetime_naive_negative_zero_zone_s6_11():
    dt = datetime.datetime(2023, 3, 10, 8, 5, 3)
    result = format_datetime(dt)
    assert result.endswith('-0000')
    assert result == 'Fri, 10 Mar 2023 08:05:03 -0000'

# === Segment 7 ===
import datetime
import pytest
from email.utils import parsedate_to_datetime

def test_parsedate_to_datetime_naive_s7_1():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8)
    assert result.tzinfo is None

def test_parsedate_to_datetime_with_tz_offset_s7_2():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 -0500')
    assert result == datetime.datetime(1995, 11, 20, 19, 12, 8, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
    assert result.tzinfo is not None
    assert result.utcoffset() == datetime.timedelta(hours=-5)

def test_parsedate_to_datetime_with_positive_tz_offset_s7_3():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 +0530')
    assert result.utcoffset() == datetime.timedelta(hours=5, minutes=30)

def test_parsedate_to_datetime_with_utc_s7_4():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 +0000')
    assert result.utcoffset() == datetime.timedelta(0)
    assert result.tzinfo == datetime.timezone.utc

def test_parsedate_to_datetime_with_named_tz_s7_5():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 GMT')
    assert result.utcoffset() == datetime.timedelta(0)

def test_parsedate_to_datetime_invalid_raises_value_error_s7_6():
    with pytest.raises(ValueError):
        parsedate_to_datetime('this is not a date')

def test_parsedate_to_datetime_empty_string_raises_s7_7():
    with pytest.raises(ValueError):
        parsedate_to_datetime('')

def test_parsedate_to_datetime_none_raises_s7_8():
    with pytest.raises(ValueError):
        parsedate_to_datetime(None)

def test_parsedate_to_datetime_roundtrip_utc_s7_9():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    formatted = dt.strftime('%a, %d %b %Y %H:%M:%S +0000')
    result = parsedate_to_datetime(formatted)
    assert result == dt

def test_parsedate_to_datetime_seconds_precision_s7_10():
    result = parsedate_to_datetime('Mon, 20 Nov 1995 19:12:08 -0500')
    assert result.second == 8
    assert result.minute == 12
    assert result.hour == 19
    assert result.day == 20
    assert result.month == 11
    assert result.year == 1995

# === Segment 8 ===
import pytest
from email.utils import unquote

def test_unquote_plain_string_s8_1():
    assert unquote('hello') == 'hello'

def test_unquote_empty_string_s8_2():
    assert unquote('') == ''

def test_unquote_single_quote_char_s8_3():
    assert unquote('"') == '"'

def test_unquote_single_angle_char_s8_4():
    assert unquote('<') == '<'

def test_unquote_double_quoted_simple_s8_5():
    assert unquote('"hello"') == 'hello'

def test_unquote_double_quoted_with_escaped_quote_s8_6():
    assert unquote('"he said \\"hi\\""') == 'he said "hi"'

def test_unquote_double_quoted_with_escaped_backslash_s8_7():
    assert unquote('"a\\\\b"') == 'a\\b'

def test_unquote_double_quoted_with_both_escapes_s8_8():
    assert unquote('"a\\\\b\\"c"') == 'a\\b"c'

def test_unquote_angle_brackets_s8_9():
    assert unquote('<hello>') == 'hello'

def test_unquote_angle_brackets_with_spaces_s8_10():
    assert unquote('<hello world>') == 'hello world'

def test_unquote_mismatched_quotes_s8_11():
    assert unquote('"hello') == '"hello'
    assert unquote('hello"') == 'hello"'

def test_unquote_mismatched_angle_brackets_s8_12():
    assert unquote('<hello') == '<hello'
    assert unquote('hello>') == 'hello>'

def test_unquote_quotes_inside_angle_brackets_s8_13():
    assert unquote('<"hello">') == '"hello"'

def test_unquote_angle_brackets_inside_quotes_s8_14():
    assert unquote('"<hello>"') == '<hello>'

def test_unquote_only_quotes_s8_15():
    assert unquote('""') == ''

def test_unquote_only_angle_brackets_s8_16():
    assert unquote('<>') == ''

def test_unquote_escaped_backslash_only_s8_17():
    assert unquote('"\\\\"') == '\\'

def test_unquote_escaped_quote_only_s8_18():
    assert unquote('"\\""') == '"'

def test_unquote_no_quotes_with_backslash_s8_19():
    assert unquote('a\\\\b') == 'a\\\\b'

def test_unquote_no_quotes_with_escaped_quote_s8_20():
    assert unquote('a\\"b') == 'a\\"b'

def test_unquote_returns_same_object_for_plain_s8_21():
    s = 'plain'
    assert unquote(s) is s

def test_unquote_returns_same_object_for_single_char_s8_22():
    s = 'x'
    assert unquote(s) is s

def test_unquote_returns_same_object_for_mismatched_s8_23():
    s = '"abc'
    assert unquote(s) is s

# === Segment 9 ===
import pytest
from email.utils import encode_rfc2231

def test_encode_rfc2231_no_charset_no_language_s9_1():
    assert encode_rfc2231('hello') == 'hello'
    assert encode_rfc2231('hello world') == 'hello%20world'
    assert encode_rfc2231('a/b?c=d&e') == 'a%2Fb%3Fc%3Dd%26e'

def test_encode_rfc2231_charset_only_s9_2():
    result = encode_rfc2231('hello', charset='utf-8')
    assert result == "utf-8''hello"

def test_encode_rfc2231_charset_and_language_s9_3():
    result = encode_rfc2231('hello', charset='utf-8', language='en')
    assert result == "utf-8'en'hello"

def test_encode_rfc2231_language_only_s9_4():
    result = encode_rfc2231('hello', language='en')
    assert result == "None'en'hello"

def test_encode_rfc2231_special_characters_s9_5():
    result = encode_rfc2231('a b/c?d=e&f', charset='utf-8', language='en')
    assert result == "utf-8'en'a%20b%2Fc%3Fd%3De%26f"

def test_encode_rfc2231_non_ascii_s9_6():
    result = encode_rfc2231('café', charset='utf-8')
    assert result == "utf-8''caf%C3%A9"

def test_encode_rfc2231_empty_string_s9_7():
    assert encode_rfc2231('') == ''
    assert encode_rfc2231('', charset='utf-8') == "utf-8''"
    assert encode_rfc2231('', charset='utf-8', language='en') == "utf-8'en'"

def test_encode_rfc2231_quotes_and_percent_s9_8():
    result = encode_rfc2231('100% "quoted"', charset='utf-8', language='en')
    assert result == "utf-8'en'100%25%20%22quoted%22"

def test_encode_rfc2231_default_charset_ascii_s9_9():
    result = encode_rfc2231('abc', language='en')
    assert result == "None'en'abc"

# === Segment 10 ===
import datetime
import warnings
import pytest
from email.utils import localtime

def test_localtime_no_args_returns_aware_datetime_s10_1():
    result = localtime()
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None

def test_localtime_naive_datetime_returns_aware_s10_2():
    naive = datetime.datetime(2020, 1, 1, 12, 0, 0)
    result = localtime(naive)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert result.replace(tzinfo=None) == naive

def test_localtime_aware_datetime_returns_aware_s10_3():
    tz = datetime.timezone(datetime.timedelta(hours=5))
    aware = datetime.datetime(2020, 6, 15, 8, 30, 0, tzinfo=tz)
    result = localtime(aware)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert result == aware

def test_localtime_aware_utc_datetime_s10_4():
    aware = datetime.datetime(2021, 3, 14, 0, 0, 0, tzinfo=datetime.timezone.utc)
    result = localtime(aware)
    assert result.tzinfo is not None
    assert result == aware

def test_localtime_isdst_deprecated_warning_s10_5():
    naive = datetime.datetime(2020, 1, 1, 12, 0, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = localtime(naive, isdst=False)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_localtime_isdst_none_no_warning_s10_6():
    naive = datetime.datetime(2020, 1, 1, 12, 0, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = localtime(naive, isdst=None)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert not any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_localtime_returns_datetime_subclass_preserved_s10_7():

    class MyDateTime(datetime.datetime):
        pass
    naive = MyDateTime(2020, 1, 1, 12, 0, 0)
    result = localtime(naive)
    assert isinstance(result, datetime.datetime)
    assert result.tzinfo is not None
    assert result.replace(tzinfo=None) == naive

# === Segment 11 ===
import pytest
from email.utils import _iter_escaped_chars

def test_iter_escaped_chars_empty_s11_1():
    assert list(_iter_escaped_chars('')) == []

def test_iter_escaped_chars_no_escapes_s11_2():
    assert list(_iter_escaped_chars('abc')) == [(0, 'a'), (1, 'b'), (2, 'c')]

def test_iter_escaped_chars_simple_escape_s11_3():
    assert list(_iter_escaped_chars('a\\b')) == [(0, 'a'), (2, '\\b')]

def test_iter_escaped_chars_escaped_backslash_s11_4():
    assert list(_iter_escaped_chars('a\\\\b')) == [(0, 'a'), (2, '\\\\'), (3, 'b')]

def test_iter_escaped_chars_leading_escape_s11_5():
    assert list(_iter_escaped_chars('\\a')) == [(1, '\\a')]

def test_iter_escaped_chars_trailing_escape_s11_6():
    assert list(_iter_escaped_chars('a\\')) == [(0, 'a'), (1, '\\')]

def test_iter_escaped_chars_only_escape_s11_7():
    assert list(_iter_escaped_chars('\\')) == [(0, '\\')]

def test_iter_escaped_chars_multiple_escapes_s11_8():
    assert list(_iter_escaped_chars('\\a\\b\\c')) == [(1, '\\a'), (3, '\\b'), (5, '\\c')]

def test_iter_escaped_chars_escape_then_escape_s11_9():
    assert list(_iter_escaped_chars('\\\\')) == [(1, '\\\\')]

def test_iter_escaped_chars_positions_are_correct_s11_10():
    result = list(_iter_escaped_chars('x\\y\\'))
    assert result == [(0, 'x'), (2, '\\y'), (3, '\\')]

def test_iter_escaped_chars_returns_generator_s11_11():
    gen = _iter_escaped_chars('a')
    assert hasattr(gen, '__iter__')
    assert hasattr(gen, '__next__')
    assert next(gen) == (0, 'a')
    with pytest.raises(StopIteration):
        next(gen)

def test_iter_escaped_chars_escaped_special_chars_s11_12():
    assert list(_iter_escaped_chars('\\,\\;')) == [(1, '\\,'), (3, '\\;')]

# === Segment 12 ===
import pytest
from email.utils import _check_parenthesis

def test_check_parenthesis_balanced_s12_1():
    assert _check_parenthesis('(foo)') is True
    assert _check_parenthesis('foo (bar) baz') is True
    assert _check_parenthesis('((foo))') is True
    assert _check_parenthesis('(a)(b)(c)') is True
    assert _check_parenthesis('') is True
    assert _check_parenthesis('no parens here') is True

def test_check_parenthesis_unbalanced_s12_2():
    assert _check_parenthesis('(foo') is False
    assert _check_parenthesis('foo)') is False
    assert _check_parenthesis(')(') is False
    assert _check_parenthesis('(()') is False
    assert _check_parenthesis('())') is False
    assert _check_parenthesis(')') is False
    assert _check_parenthesis('(') is False

def test_check_parenthesis_quoted_realnames_ignored_s12_3():
    assert _check_parenthesis('"(" <foo@example.com>') is True
    assert _check_parenthesis('")" <foo@example.com>') is True
    assert _check_parenthesis('"()" <foo@example.com>') is True
    assert _check_parenthesis('"(" <foo@example.com> (comment)') is True
    assert _check_parenthesis('"(" <foo@example.com> (comment') is False

def test_check_parenthesis_escaped_chars_s12_4():
    assert _check_parenthesis('\\(') is True
    assert _check_parenthesis('\\)') is True
    assert _check_parenthesis('\\(\\)') is True
    assert _check_parenthesis('(\\))') is True
    assert _check_parenthesis('(\\()') is True

def test_check_parenthesis_nested_and_mixed_s12_5():
    assert _check_parenthesis('a(b(c)d)e') is True
    assert _check_parenthesis('a(b(c)d') is False
    assert _check_parenthesis('a)b(c(d') is False
    assert _check_parenthesis('(a(b)c)') is True
    assert _check_parenthesis('((()))') is True
    assert _check_parenthesis('(()())') is True
    assert _check_parenthesis('(()))(') is False

# === Segment 13 ===
import pytest
from email.utils import _pre_parse_validation, _check_parenthesis

def test_pre_parse_validation_normal_inputs_s13_1():
    valid = "('Display Name', 'user@example.com')"
    result = _pre_parse_validation([valid])
    assert result == [valid]

def test_pre_parse_validation_invalid_replaced_s13_2():
    invalid = "('Display Name', 'user@example.com'"
    result = _pre_parse_validation([invalid])
    assert result == ["('', '')"]

def test_pre_parse_validation_mixed_s13_3():
    valid = "('A', 'a@b.com')"
    invalid = "('B', 'b@b.com'"
    result = _pre_parse_validation([valid, invalid])
    assert result == [valid, "('', '')"]

def test_pre_parse_validation_empty_list_s13_4():
    assert _pre_parse_validation([]) == []

def test_pre_parse_validation_returns_new_list_s13_5():
    valid = "('A', 'a@b.com')"
    original = [valid]
    result = _pre_parse_validation(original)
    assert result == original
    assert result is not original

def test_pre_parse_validation_consistency_with_check_parenthesis_s13_6():
    samples = ["('A', 'a@b.com')", "('A', 'a@b.com'", 'A, a@b.com', "('A', 'a@b.com'))", '', '()', '(())']
    result = _pre_parse_validation(samples)
    expected = [v if _check_parenthesis(v) else "('', '')" for v in samples]
    assert result == expected

def test_pre_parse_validation_accepts_iterable_s13_7():
    valid = "('A', 'a@b.com')"
    invalid = "('B', 'b@b.com'"
    result = _pre_parse_validation(iter([valid, invalid]))
    assert result == [valid, "('', '')"]

# === Segment 14 ===
import pytest
from email.utils import _post_parse_validation

def test_post_parse_validation_normal_input_s14_1():
    """Test with normal, valid parsed email header tuples."""
    input_tuples = [('John Doe', 'john@example.com'), ('Jane Smith', 'jane@example.org')]
    result = _post_parse_validation(input_tuples)
    assert result == [('John Doe', 'john@example.com'), ('Jane Smith', 'jane@example.org')]

def test_post_parse_validation_with_bracket_in_value_s14_2():
    """Test that tuples with '[' in the second element are replaced with ('', '')."""
    input_tuples = [('Valid Name', 'valid@example.com'), ('Bad Name', '[invalid@example.com'), ('Another Bad', 'foo[bar')]
    result = _post_parse_validation(input_tuples)
    assert result == [('Valid Name', 'valid@example.com'), ('', ''), ('', '')]

def test_post_parse_validation_empty_input_s14_3():
    """Test with an empty list."""
    result = _post_parse_validation([])
    assert result == []

def test_post_parse_validation_all_brackets_s14_4():
    """Test when all tuples contain '[' in the second element."""
    input_tuples = [('Name1', '[addr1'), ('Name2', '[addr2')]
    result = _post_parse_validation(input_tuples)
    assert result == [('', ''), ('', '')]

def test_post_parse_validation_bracket_in_first_element_only_s14_5():
    """Test that '[' in the first element does not trigger replacement."""
    input_tuples = [('[Name', 'valid@example.com')]
    result = _post_parse_validation(input_tuples)
    assert result == [('[Name', 'valid@example.com')]

def test_post_parse_validation_returns_new_list_s14_6():
    """Test that the function returns a new list and does not mutate the input."""
    input_tuples = [('Name', 'valid@example.com'), ('Bad', '[bad')]
    original = list(input_tuples)
    result = _post_parse_validation(input_tuples)
    assert input_tuples == original
    assert result is not input_tuples

def test_post_parse_validation_preserves_tuple_types_s14_7():
    """Test that the output elements are tuples."""
    input_tuples = [('Name', 'valid@example.com'), ('Bad', '[bad')]
    result = _post_parse_validation(input_tuples)
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 2

def test_post_parse_validation_empty_strings_s14_8():
    """Test with empty strings in tuples."""
    input_tuples = [('', ''), ('Name', ''), ('', 'addr@example.com')]
    result = _post_parse_validation(input_tuples)
    assert result == [('', ''), ('Name', ''), ('', 'addr@example.com')]

def test_post_parse_validation_bracket_at_start_of_value_s14_9():
    """Test with '[' at the very start of the second element."""
    input_tuples = [('Name', '[literal]')]
    result = _post_parse_validation(input_tuples)
    assert result == [('', '')]

def test_post_parse_validation_bracket_at_end_of_value_s14_10():
    """Test with '[' at the end of the second element."""
    input_tuples = [('Name', 'value[')]
    result = _post_parse_validation(input_tuples)
    assert result == [('', '')]

# === Segment 15 ===
import pytest
from email.utils import _has_surrogates

def test_has_surrogates_returns_false_for_ascii_s15_1():
    assert _has_surrogates('hello world') is False

def test_has_surrogates_returns_false_for_empty_string_s15_2():
    assert _has_surrogates('') is False

def test_has_surrogates_returns_false_for_unicode_s15_3():
    assert _has_surrogates('café') is False
    assert _has_surrogates('日本語') is False
    assert _has_surrogates('emoji: 😀') is False

def test_has_surrogates_returns_true_for_lone_high_surrogate_s15_4():
    assert _has_surrogates('\ud800') is True

def test_has_surrogates_returns_true_for_lone_low_surrogate_s15_5():
    assert _has_surrogates('\udc00') is True

def test_has_surrogates_returns_true_for_surrogate_pair_escaped_s15_6():
    assert _has_surrogates('\ud83d\ude00') is True

def test_has_surrogates_returns_true_when_surrogate_embedded_s15_7():
    assert _has_surrogates('abc\ud800def') is True
    assert _has_surrogates('prefix\udcff') is True

def test_has_surrogates_returns_true_for_all_surrogate_range_s15_8():
    assert _has_surrogates('\ud800') is True
    assert _has_surrogates('\udbff') is True
    assert _has_surrogates('\udc00') is True
    assert _has_surrogates('\udfff') is True

def test_has_surrogates_returns_false_for_boundary_non_surrogates_s15_9():
    assert _has_surrogates('\ud7ff') is False
    assert _has_surrogates('\ue000') is False

def test_has_surrogates_returns_false_for_max_unicode_s15_10():
    assert _has_surrogates('\U0010ffff') is False

# === Segment 16 ===
import pytest
from email.utils import _sanitize

def test_sanitize_plain_ascii_s16_1():
    assert _sanitize('hello') == 'hello'

def test_sanitize_empty_string_s16_2():
    assert _sanitize('') == ''

def test_sanitize_unicode_passthrough_s16_3():
    assert _sanitize('héllo wörld') == 'héllo wörld'

def test_sanitize_emoji_passthrough_s16_4():
    assert _sanitize('a😀b') == 'a😀b'

def test_sanitize_surrogate_escape_replaced_s16_5():
    s = '\udcff'
    result = _sanitize(s)
    assert result == '�'

def test_sanitize_multiple_surrogates_s16_6():
    s = 'a\udcffb\udcfec'
    result = _sanitize(s)
    assert result == 'a�b�c'

def test_sanitize_valid_utf8_from_surrogates_s16_7():
    s = '\udcc3\udca9'
    result = _sanitize(s)
    assert result == 'é'

def test_sanitize_mixed_valid_and_invalid_s16_8():
    s = 'a\udcc3\udca9\udcff'
    result = _sanitize(s)
    assert result == 'aé�'

def test_sanitize_returns_str_s16_9():
    assert isinstance(_sanitize('test'), str)
    assert isinstance(_sanitize('\udcff'), str)

def test_sanitize_idempotent_on_clean_input_s16_10():
    s = 'clean text 123'
    assert _sanitize(_sanitize(s)) == s

# === Segment 17 ===
import pytest
from email.utils import collapse_rfc2231_value, unquote

def test_collapse_rfc2231_value_non_tuple_reaches_target_line_s17_1():
    """Calling with a non-tuple value executes line 451 and takes the
    `not isinstance(value, tuple)` branch, returning unquote(value)."""
    result = collapse_rfc2231_value('hello world')
    assert result == 'hello world'

def test_collapse_rfc2231_value_quoted_string_s17_2():
    """Non-tuple quoted string should be unquoted."""
    result = collapse_rfc2231_value('"hello world"')
    assert result == 'hello world'

def test_collapse_rfc2231_value_valid_tuple_s17_3():
    """A 3-tuple passes the isinstance/len check (line 451 is False)
    and the value is decoded using the given charset."""
    result = collapse_rfc2231_value(('utf-8', 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_none_charset_uses_fallback_s17_4():
    """A 3-tuple with charset None uses fallback_charset."""
    result = collapse_rfc2231_value((None, 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_unknown_charset_falls_back_to_unquote_s17_5():
    """A 3-tuple with an unknown charset falls back to unquote(text)."""
    result = collapse_rfc2231_value(('not-a-real-charset', 'en', 'hello'))
    assert result == 'hello'

# === Segment 18 ===
import pytest
from email.utils import _strip_quoted_realnames

def test_strip_quoted_realnames_reaches_append_line_s18_1():
    """Test that _strip_quoted_realnames reaches the result.append line
    (line 137) when there is non-quote content before a quoted real name.

    Line 137 is only reached when:
    1. The input contains a double quote (otherwise fast path returns early).
    2. A closing quote is found (open_pos is not None).
    3. There is content before the opening quote (start != open_pos).
    """
    assert _strip_quoted_realnames('foo"bar"') == 'foo'
    assert _strip_quoted_realnames('foo"bar"baz') == 'foobaz'
    assert _strip_quoted_realnames('a"b"c"d"e') == 'ace'
    assert _strip_quoted_realnames('John "Johnny" Doe <john@example.com>') == 'John  Doe <john@example.com>'
    assert _strip_quoted_realnames('foobar') == 'foobar'
    assert _strip_quoted_realnames('"bar"') == ''
    assert _strip_quoted_realnames('') == ''
