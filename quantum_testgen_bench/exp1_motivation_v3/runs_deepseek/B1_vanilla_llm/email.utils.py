import datetime
import re
import time
import warnings

import pytest

from email.utils import (
    collapse_rfc2231_value,
    decode_params,
    decode_rfc2231,
    encode_rfc2231,
    formataddr,
    formatdate,
    format_datetime,
    getaddresses,
    make_msgid,
    mktime_tz,
    parseaddr,
    parsedate,
    parsedate_tz,
    parsedate_to_datetime,
    unquote,
)


# ---------------------------------------------------------------------------
# formataddr
# ---------------------------------------------------------------------------

def test_formataddr_plain():
    assert formataddr(('', 'foo@bar.com')) == 'foo@bar.com'


def test_formataddr_simple_name():
    assert formataddr(('John Doe', 'john@example.com')) == 'John Doe <john@example.com>'


def test_formataddr_quotes_special_chars():
    result = formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'


def test_formataddr_escapes_quotes():
    result = formataddr(('John "Johnny" Doe', 'john@example.com'))
    assert result == '"John \\"Johnny\\" Doe" <john@example.com>'


def test_formataddr_non_ascii_uses_charset():
    result = formataddr(('Jöhn Döe', 'john@example.com'))
    assert result.endswith('<john@example.com>')
    assert '=?utf-8?' in result


def test_formataddr_non_ascii_custom_charset():
    result = formataddr(('Jöhn', 'john@example.com'), charset='iso-8859-1')
    assert '=?iso-8859-1?' in result


def test_formataddr_empty_name():
    assert formataddr(('', 'a@b.com')) == 'a@b.com'


# ---------------------------------------------------------------------------
# parseaddr
# ---------------------------------------------------------------------------

def test_parseaddr_simple():
    assert parseaddr('foo@bar.com') == ('', 'foo@bar.com')


def test_parseaddr_with_name():
    assert parseaddr('John Doe <john@example.com>') == ('John Doe', 'john@example.com')


def test_parseaddr_quoted_name():
    assert parseaddr('"Doe, John" <john@example.com>') == ('Doe, John', 'john@example.com')


def test_parseaddr_empty():
    assert parseaddr('') == ('', '')


def test_parseaddr_non_string():
    assert parseaddr(None) == ('', '')


def test_parseaddr_list_input():
    assert parseaddr(['a@b.com']) == ('', 'a@b.com')


def test_parseaddr_multiple_addresses_returns_empty():
    assert parseaddr('a@b.com, c@d.com') == ('', '')


def test_parseaddr_strict_false():
    assert parseaddr('a@b.com, c@d.com', strict=False) == ('', 'a@b.com')


def test_parseaddr_unbalanced_parens():
    assert parseaddr('(unbalanced <a@b.com>') == ('', '')


# ---------------------------------------------------------------------------
# getaddresses
# ---------------------------------------------------------------------------

def test_getaddresses_single():
    assert getaddresses(['foo@bar.com']) == [('', 'foo@bar.com')]


def test_getaddresses_multiple():
    result = getaddresses(['a@b.com, c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]


def test_getaddresses_with_names():
    result = getaddresses(['John <john@example.com>, Jane <jane@example.com>'])
    assert result == [('John', 'john@example.com'), ('Jane', 'jane@example.com')]


def test_getaddresses_empty():
    assert getaddresses([]) == []


def test_getaddresses_strict_false():
    result = getaddresses(['a@b.com, c@d.com'], strict=False)
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]


def test_getaddresses_unbalanced_parens_returns_empty_pair():
    result = getaddresses(['(unbalanced <a@b.com>'])
    assert result == [('', '')]


# ---------------------------------------------------------------------------
# formatdate / format_datetime
# ---------------------------------------------------------------------------

def test_formatdate_known_timestamp():
    # 2001-01-01 00:00:00 UTC
    ts = 978307200
    result = formatdate(ts, usegmt=True)
    assert result == 'Mon, 01 Jan 2001 00:00:00 GMT'


def test_formatdate_no_gmt():
    ts = 978307200
    result = formatdate(ts)
    assert result == 'Mon, 01 Jan 2001 00:00:00 -0000'


def test_formatdate_localtime():
    ts = 978307200
    result = formatdate(ts, localtime=True)
    # Should not end with GMT
    assert not result.endswith('GMT')
    # Should be a valid RFC 2822 date string
    assert re.match(
        r'^[A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2} [+-]\d{4}$',
        result,
    )


def test_format_datetime_naive():
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0)
    assert format_datetime(dt) == 'Mon, 01 Jan 2001 00:00:00 -0000'


def test_format_datetime_utc():
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    assert format_datetime(dt, usegmt=True) == 'Mon, 01 Jan 2001 00:00:00 GMT'


def test_format_datetime_usegmt_requires_utc():
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0)
    with pytest.raises(ValueError):
        format_datetime(dt, usegmt=True)


def test_format_datetime_with_offset():
    tz = datetime.timezone(datetime.timedelta(hours=2))
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0, tzinfo=tz)
    assert format_datetime(dt) == 'Mon, 01 Jan 2001 00:00:00 +0200'


# ---------------------------------------------------------------------------
# make_msgid
# ---------------------------------------------------------------------------

def test_make_msgid_format():
    msgid = make_msgid()
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    assert '@' in msgid


def test_make_msgid_idstring():
    msgid = make_msgid(idstring='myid')
    assert '.myid@' in msgid


def test_make_msgid_domain():
    msgid = make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')


# ---------------------------------------------------------------------------
# parsedate / parsedate_tz / parsedate_to_datetime
# ---------------------------------------------------------------------------

def test_parsedate_basic():
    result = parsedate('Mon, 01 Jan 2001 00:00:00 GMT')
    assert result[:6] == (2001, 1, 1, 0, 0, 0)


def test_parsedate_invalid():
    assert parsedate('not a date') is None


def test_parsedate_tz_basic():
    result = parsedate_tz('Mon, 01 Jan 2001 00:00:00 GMT')
    assert result[:6] == (2001, 1, 1, 0, 0, 0)
    assert result[9] == 0


def test_parsedate_tz_offset():
    result = parsedate_tz('Mon, 01 Jan 2001 00:00:00 +0200')
    assert result[9] == 7200


def test_parsedate_to_datetime_naive():
    dt = parsedate_to_datetime('Mon, 01 Jan 2001 00:00:00 -0000')
    assert dt == datetime.datetime(2001, 1, 1, 0, 0, 0)


def test_parsedate_to_datetime_utc():
    dt = parsedate_to_datetime('Mon, 01 Jan 2001 00:00:00 +0000')
    assert dt.tzinfo is not None
    assert dt.utcoffset() == datetime.timedelta(0)


def test_parsedate_to_datetime_offset():
    dt = parsedate_to_datetime('Mon, 01 Jan 2001 00:00:00 +0200')
    assert dt.utcoffset() == datetime.timedelta(hours=2)


def test_parsedate_to_datetime_invalid():
    with pytest.raises(ValueError):
        parsedate_to_datetime('not a date')


# ---------------------------------------------------------------------------
# mktime_tz
# ---------------------------------------------------------------------------

def test_mktime_tz_utc():
    parsed = parsedate_tz('Mon, 01 Jan 2001 00:00:00 +0000')
    assert mktime_tz(parsed) == 978307200


def test_mktime_tz_offset():
    parsed = parsedate_tz('Mon, 01 Jan 2001 00:00:00 +0200')
    assert mktime_tz(parsed) == 978307200 - 7200


# ---------------------------------------------------------------------------
# unquote
# ---------------------------------------------------------------------------

def test_unquote_plain():
    assert unquote('hello') == 'hello'


def test_unquote_double_quotes():
    assert unquote('"hello"') == 'hello'


def test_unquote_angle_brackets():
    assert unquote('<hello>') == 'hello'


def test_unquote_escaped_quotes():
    assert unquote('"he\\"llo"') == 'he"llo'


def test_unquote_escaped_backslash():
    assert unquote('"he\\\\llo"') == 'he\\llo'


def test_unquote_single_char():
    assert unquote('"') == '"'


# ---------------------------------------------------------------------------
# decode_rfc2231 / encode_rfc2231
# ---------------------------------------------------------------------------

def test_decode_rfc2231_valid():
    assert decode_rfc2231("utf-8'en'hello") == ['utf-8', 'en', 'hello']


def test_decode_rfc2231_no_charset():
    assert decode_rfc2231('hello') == (None, None, 'hello')


def test_encode_rfc2231_plain():
    assert encode_rfc2231('hello') == 'hello'


def test_encode_rfc2231_with_charset():
    result = encode_rfc2231('hello', charset='utf-8')
    assert result == "utf-8''hello"


def test_encode_rfc2231_with_language():
    result = encode_rfc2231('hello', charset='utf-8', language='en')
    assert result == "utf-8'en'hello"


def test_encode_rfc2231_quotes_special():
    result = encode_rfc2231('a b', charset='utf-8')
    assert result == "utf-8''a%20b"


def test_encode_decode_roundtrip():
    encoded = encode_rfc2231('héllo', charset='utf-8', language='en')
    charset, language, value = decode_rfc2231(encoded)
    assert charset == 'utf-8'
    assert language == 'en'
    assert value == 'h%C3%A9llo'


# ---------------------------------------------------------------------------
# decode_params
# ---------------------------------------------------------------------------

def test_decode_params_simple():
    result = decode_params([('text/plain', ''), ('charset', 'utf-8')])
    assert result[0] == ('text/plain', '')
    assert result[1] == ('charset', '"utf-8"')


def test_decode_params_rfc2231_encoded():
    result = decode_params([('text/plain', ''), ('name*', "utf-8'en'hello")])
    assert result[1][0] == 'name'
    assert result[1][1] == ('utf-8', 'en', '"hello"')


def test_decode_params_continuation():
    params = [('text/plain', ''), ('name*0', 'hello'), ('name*1', 'world')]
    result = decode_params(params)
    assert result[1] == ('name', '"helloworld"')


def test_decode_params_continuation_encoded():
    params = [('text/plain', ''), ('name*0*', 'utf-8'), ('name*1*', 'hello')]
    result = decode_params(params)
    assert result[1][0] == 'name'


# ---------------------------------------------------------------------------
# collapse_rfc2231_value
# ---------------------------------------------------------------------------

def test_collapse_rfc2231_value_plain():
    assert collapse_rfc2231_value('hello') == 'hello'


def test_collapse_rfc2231_value_quoted():
    assert collapse_rfc2231_value('"hello"') == 'hello'


def test_collapse_rfc2231_value_tuple():
    result = collapse_rfc2231_value(('utf-8', 'en', 'hello'))
    assert result == 'hello'


def test_collapse_rfc2231_value_tuple_none_charset():
    result = collapse_rfc2231_value((None, 'en', 'hello'))
    assert result == 'hello'


def test_collapse_rfc2231_value_unknown_charset():
    result = collapse_rfc2231_value(('not-a-charset', 'en', 'hello'))
    assert result == 'hello'


def test_collapse_rfc2231_value_errors_replace():
    # Invalid byte sequence for utf-8
    result = collapse_rfc2231_value(('utf-8', 'en', '\xff'))
    assert isinstance(result, str)