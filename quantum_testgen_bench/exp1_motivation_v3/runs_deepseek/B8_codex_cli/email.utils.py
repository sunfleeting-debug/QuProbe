"""Deterministic pytest suite for the installed `email.utils` module.

All symbols are imported from the real installed package `email.utils`,
never from `target_source_readonly`.
"""

import datetime
import os
import re
import time
import warnings

import pytest

import email.utils as eu
from email._parseaddr import AddressList as _AddressList
from email._parseaddr import quote
from email.charset import Charset


# --------------------------------------------------------------------------
# Module-level surface / constants
# --------------------------------------------------------------------------

EXPECTED_ALL = {
    "collapse_rfc2231_value",
    "decode_params",
    "decode_rfc2231",
    "encode_rfc2231",
    "formataddr",
    "formatdate",
    "format_datetime",
    "getaddresses",
    "make_msgid",
    "mktime_tz",
    "parseaddr",
    "parsedate",
    "parsedate_tz",
    "parsedate_to_datetime",
    "unquote",
}


def test_module_exports_exact_set():
    assert set(eu.__all__) == EXPECTED_ALL
    for name in eu.__all__:
        assert hasattr(eu, name), name


def test_module_constants():
    assert eu.COMMASPACE == ", "
    assert eu.EMPTYSTRING == ""
    assert eu.UEMPTYSTRING == ""
    assert eu.CRLF == "\r\n"
    assert eu.TICK == "'"
    assert eu.supports_strict_parsing is True


def test_reexported_parseaddr_helpers():
    # mktime_tz / parsedate / parsedate_tz come from email._parseaddr
    from email import _parseaddr

    assert eu.mktime_tz is _parseaddr.mktime_tz
    assert eu.parsedate is _parseaddr.parsedate
    assert eu.parsedate_tz is _parseaddr.parsedate_tz


def test_compiled_regexes():
    assert eu.specialsre.search("@") is not None
    assert eu.specialsre.search("plain") is None
    assert eu.escapesre.search("a\\b") is not None
    assert eu.escapesre.search("ab") is None


# --------------------------------------------------------------------------
# _has_surrogates / _sanitize
# --------------------------------------------------------------------------

def test_has_surrogates_false_for_plain():
    assert eu._has_surrogates("hello") is False
    assert eu._has_surrogates("") is False
    assert eu._has_surrogates("\u00e9\u4e2d") is False


def test_has_surrogates_true_for_surrogateescape():
    s = b"\xff\xfe".decode("utf-8", "surrogateescape")
    assert eu._has_surrogates(s) is True


def test_sanitize_replaces_escaped_bytes():
    s = b"abc\xff".decode("utf-8", "surrogateescape")
    out = eu._sanitize(s)
    assert out.startswith("abc")
    assert "\ufffd" in out  # unknown char replacement
    assert eu._has_surrogates(out) is False


def test_sanitize_roundtrip_utf8_bytes():
    # surrogate-escaped utf-8 bytes get decoded back correctly
    s = "caf\u00e9".encode("utf-8").decode("utf-8", "surrogateescape")
    assert eu._sanitize(s) == "caf\u00e9"


def test_sanitize_plain_passthrough():
    assert eu._sanitize("plain") == "plain"


# --------------------------------------------------------------------------
# formataddr
# --------------------------------------------------------------------------

def test_formataddr_false_name_returns_address():
    assert eu.formataddr(("", "foo@bar.com")) == "foo@bar.com"
    assert eu.formataddr((None, "foo@bar.com")) == "foo@bar.com"


def test_formataddr_plain_name():
    assert eu.formataddr(("Foo Bar", "foo@bar.com")) == "Foo Bar <foo@bar.com>"


def test_formataddr_special_chars_are_quoted():
    assert eu.formataddr(("Doe, John", "j@x.com")) == '"Doe, John" <j@x.com>'
    assert eu.formataddr(("a.b", "a@x.com")) == '"a.b" <a@x.com>'


def test_formataddr_escapes_backslash_and_quote():
    assert eu.formataddr(('He said "hi"', "a@x.com")) == (
        '"He said \\"hi\\"" <a@x.com>'
    )
    assert eu.formataddr(("back\\slash", "a@x.com")) == (
        '"back\\\\slash" <a@x.com>'
    )


def test_formataddr_non_ascii_name_encoded():
    out = eu.formataddr(("Zo\u00eb", "z@x.com"))
    assert out.endswith("<z@x.com>")
    assert out.startswith("=?utf-8?")


def test_formataddr_accepts_charset_object():
    cs = Charset("utf-8")
    out = eu.formataddr(("Zo\u00eb", "z@x.com"), charset=cs)
    assert out.endswith("<z@x.com>")
    assert "?=" in out


def test_formataddr_non_ascii_address_raises():
    with pytest.raises(UnicodeEncodeError):
        eu.formataddr(("name", "\u00e9@x.com"))


def test_formataddr_roundtrip_with_parseaddr():
    name = "Some Name"
    addr = "some@example.com"
    assert eu.parseaddr(eu.formataddr((name, addr))) == (name, addr)


# --------------------------------------------------------------------------
# _iter_escaped_chars
# --------------------------------------------------------------------------

def test_iter_escaped_chars_basic():
    assert list(eu._iter_escaped_chars("ab")) == [(0, "a"), (1, "b")]


def test_iter_escaped_chars_escape_pairs():
    out = list(eu._iter_escaped_chars('\\"'))
    assert out == [(1, '\\"')]


def test_iter_escaped_chars_trailing_backslash():
    assert list(eu._iter_escaped_chars("a\\")) == [(0, "a"), (1, "\\")]


def test_iter_escaped_chars_double_backslash():
    # '\\' -> escape then escaped backslash
    assert list(eu._iter_escaped_chars("\\\\")) == [(1, "\\\\")]


def test_iter_escaped_chars_empty():
    assert list(eu._iter_escaped_chars("")) == []


# --------------------------------------------------------------------------
# _strip_quoted_realnames
# --------------------------------------------------------------------------

def test_strip_quoted_realnames_fast_path():
    assert eu._strip_quoted_realnames("a,b,c") == "a,b,c"


def test_strip_quoted_realnames_removes_quoted():
    assert eu._strip_quoted_realnames('"a,b",c') == ",c"


def test_strip_quoted_realnames_ignores_escaped_quote():
    # escaped quote does not open/close a realname region
    assert eu._strip_quoted_realnames('"a\\"b,c")') == ")"


def test_strip_quoted_realnames_unbalanced_keeps_rest():
    assert eu._strip_quoted_realnames('a,"b') == 'a,"b'


# --------------------------------------------------------------------------
# getaddresses
# --------------------------------------------------------------------------

def test_getaddresses_simple():
    assert eu.getaddresses(["a@x.com, b@y.com"]) == [
        ("", "a@x.com"),
        ("", "b@y.com"),
    ]


def test_getaddresses_with_realname():
    assert eu.getaddresses(["Foo <foo@x.com>"]) == [("Foo", "foo@x.com")]


def test_getaddresses_multiple_fields():
    assert eu.getaddresses(["a@x.com", "b@y.com"]) == [
        ("", "a@x.com"),
        ("", "b@y.com"),
    ]


def test_getaddresses_quoted_comma_in_name():
    assert eu.getaddresses(['"Doe, John" <j@x.com>']) == [("Doe, John", "j@x.com")]


def test_getaddresses_malformed_strict_returns_empty_tuple():
    # malformed input: an address wrapped in angle brackets but not valid
    res = eu.getaddresses(["alice@example.com <bob@example.com>"])
    assert res == [("", "")]


def test_getaddresses_bad_parenthesis_strict():
    assert eu.getaddresses(["Foo <foo@x.com>)"]) == [("", "")]


def test_getaddresses_strict_false_allows_bad_parenthesis():
    # non-strict parsing skips parenthesis validation and parses both parts
    assert eu.getaddresses(["Foo <foo@x.com>)"], strict=False) == [
        ("Foo", "foo@x.com"),
        ("", ""),
    ]


def test_getaddresses_strict_false_accepts_non_strings():
    assert eu.getaddresses([42], strict=False) == [("", "42")]


def test_getaddresses_empty_list():
    assert eu.getaddresses([]) == []


# --------------------------------------------------------------------------
# _check_parenthesis / validation helpers
# --------------------------------------------------------------------------

def test_check_parenthesis_balanced():
    assert eu._check_parenthesis("(a)") is True
    assert eu._check_parenthesis("") is True
    assert eu._check_parenthesis("no parens") is True


def test_check_parenthesis_unbalanced_false():
    assert eu._check_parenthesis("(a") is False
    assert eu._check_parenthesis("a)") is False
    assert eu._check_parenthesis(")(") is False


def test_check_parenthesis_ignores_quoted():
    assert eu._check_parenthesis('"("') is True


def test_pre_parse_validation_replaces_bad():
    assert eu._pre_parse_validation(["ok", "bad)"]) == ["ok", "('', '')"]


def test_post_parse_validation_strips_bracket_domain():
    assert eu._post_parse_validation([("n", "[bad]"), ("m", "ok@x.com")]) == [
        ("", ""),
        ("m", "ok@x.com"),
    ]


# --------------------------------------------------------------------------
# _format_timetuple_and_zone
# --------------------------------------------------------------------------

def test_format_timetuple_and_zone():
    import time as _time

    tt = _time.gmtime(0)
    out = eu._format_timetuple_and_zone(tt, "+0000")
    assert out == "Thu, 01 Jan 1970 00:00:00 +0000"


def test_format_timetuple_and_zone_indexes():
    tt = (2001, 11, 9, 1, 8, 47, 4, 0, 0)
    assert eu._format_timetuple_and_zone(tt, "-0000") == (
        "Fri, 09 Nov 2001 01:08:47 -0000"
    )


# --------------------------------------------------------------------------
# formatdate / format_datetime
# --------------------------------------------------------------------------

def test_formatdate_known_epoch_utc():
    assert eu.formatdate(0) == "Thu, 01 Jan 1970 00:00:00 -0000"


def test_formatdate_usegmt():
    assert eu.formatdate(0, usegmt=True) == "Thu, 01 Jan 1970 00:00:00 GMT"


def test_formatdate_localtime_has_offset():
    out = eu.formatdate(0, localtime=True)
    assert out.startswith("Thu, 01 Jan 1970")
    assert re.search(r"[+-]\d{4}$", out)


def test_formatdate_shape_regex():
    assert re.fullmatch(
        r"[A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} "
        r"\d{2}:\d{2}:\d{2} ([+-]\d{4}|GMT)",
        eu.formatdate(1234567890),
    )


def test_format_datetime_naive_uses_neg_zero():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert eu.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 -0000"


def test_format_datetime_aware_offset():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47,
                           tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
    assert eu.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 -0500"


def test_format_datetime_usegmt_utc():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    assert eu.format_datetime(dt, usegmt=True) == "Fri, 09 Nov 2001 01:08:47 GMT"


def test_format_datetime_usegmt_requires_utc():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    with pytest.raises(ValueError):
        eu.format_datetime(dt, usegmt=True)
    dt2 = dt.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=3)))
    with pytest.raises(ValueError):
        eu.format_datetime(dt2, usegmt=True)


# --------------------------------------------------------------------------
# make_msgid
# --------------------------------------------------------------------------

MSGID_RE = re.compile(r"^<\d+\.\d+\.\d+(?:\.[^@>]+)?@[^>]+>$")


def test_make_msgid_default_shape():
    msgid = eu.make_msgid()
    assert MSGID_RE.match(msgid), msgid


def test_make_msgid_idstring():
    msgid = eu.make_msgid(idstring="abc")
    assert msgid.startswith("<")
    assert msgid.endswith(">")
    assert ".abc@" in msgid


def test_make_msgid_domain():
    msgid = eu.make_msgid(idstring="x", domain="example.com")
    assert msgid.endswith("@example.com>")
    assert ".x@example.com>" in msgid


def test_make_msgid_uniqueness():
    a = eu.make_msgid(idstring="same", domain="d.com")
    b = eu.make_msgid(idstring="same", domain="d.com")
    # random component should make these differ (extremely likely)
    assert a != b


# --------------------------------------------------------------------------
# parsedate_to_datetime
# --------------------------------------------------------------------------

def test_parsedate_to_datetime_naive():
    dt = eu.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 -0000")
    assert dt == datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert dt.tzinfo is None


def test_parsedate_to_datetime_aware():
    dt = eu.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 +0000")
    assert dt.tzinfo == datetime.timezone.utc


def test_parsedate_to_datetime_offset():
    dt = eu.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 -0500")
    assert dt.utcoffset() == datetime.timedelta(hours=-5)


def test_parsedate_to_datetime_invalid_raises():
    with pytest.raises(ValueError):
        eu.parsedate_to_datetime("not a date")


# --------------------------------------------------------------------------
# parseaddr
# --------------------------------------------------------------------------

def test_parseaddr_basic():
    assert eu.parseaddr("foo@bar.com") == ("", "foo@bar.com")


def test_parseaddr_with_name():
    assert eu.parseaddr("Foo Bar <foo@bar.com>") == ("Foo", "foo@bar.com")


def test_parseaddr_quoted_name():
    assert eu.parseaddr('"Doe, John" <j@x.com>') == ("Doe, John", "j@x.com")


def test_parseaddr_non_string_returns_empty():
    assert eu.parseaddr(None) == ("", "")
    assert eu.parseaddr(42) == ("", "")


def test_parseaddr_list_takes_first():
    assert eu.parseaddr(["a@x.com", "b@y.com"]) == ("", "a@x.com")


def test_parseaddr_malformed_strict():
    assert eu.parseaddr("Foo <foo@x.com>, bar@y.com") == ("", "")


def test_parseaddr_strict_false_bad_parenthesis():
    assert eu.parseaddr("Foo <foo@x.com>)", strict=False) == ("Foo", "foo@x.com")


def test_parseaddr_non_ascii_header_raises():
    with pytest.raises(UnicodeEncodeError):
        eu.parseaddr("Foo <foo@\u00e9.com>")


# --------------------------------------------------------------------------
# unquote
# --------------------------------------------------------------------------

def test_unquote_double_quotes():
    assert eu.unquote('"abc"') == "abc"


def test_unquote_strips_escapes():
    assert eu.unquote('"a\\"b"') == 'a"b'
    assert eu.unquote('"a\\\\b"') == "a\\b"


def test_unquote_angle_brackets():
    assert eu.unquote("<abc>") == "abc"


def test_unquote_short_and_plain():
    assert eu.unquote('"') == '"'
    assert eu.unquote("abc") == "abc"
    assert eu.unquote("") == ""


def test_unquote_angle_no_close():
    assert eu.unquote("<abc") == "<abc"


# --------------------------------------------------------------------------
# decode_rfc2231 / encode_rfc2231
# --------------------------------------------------------------------------

def test_decode_rfc2231_plain():
    assert eu.decode_rfc2231("abc") == (None, None, "abc")


def test_decode_rfc2231_full():
    assert eu.decode_rfc2231("utf-8'en'abc") == ("utf-8", "en", "abc")


def test_decode_rfc2231_maxsplit():
    assert eu.decode_rfc2231("a'b'c'd") == ("a", "b", "c'd")


def test_encode_rfc2231_plain_returns_as_is():
    assert eu.encode_rfc2231("abc") == "abc"


def test_encode_rfc2231_charset_only():
    assert eu.encode_rfc2231("abc", "utf-8") == "utf-8''abc"


def test_encode_rfc2231_full():
    assert eu.encode_rfc2231("a b", "utf-8", "en") == "utf-8'en'a%20b"


def test_encode_decode_rfc2231_roundtrip():
    enc = eu.encode_rfc2231("\u00e9", "utf-8", "en")
    charset, language, value = eu.decode_rfc2231(enc)
    assert charset == "utf-8"
    assert language == "en"
    assert value == "%C3%A9"


# --------------------------------------------------------------------------
# decode_params
# --------------------------------------------------------------------------

def test_decode_params_simple_quotes_values():
    out = eu.decode_params([("type", "text/plain"), ("charset", "utf-8")])
    assert out[0] == ("type", "text/plain")
    assert out[1] == ("charset", '"utf-8"')


def test_decode_params_continuation():
    out = eu.decode_params([("x", "y"), ("name*0", "ab"), ("name*1", "cd")])
    d = dict(out)
    assert d["name"] == '"abcd"'


def test_decode_params_encoded_continuation_collapses():
    params = [
        ("attachment", "x.txt"),
        ("filename*", "utf-8''%C3%A9.txt"),
    ]
    out = eu.decode_params(params)
    d = dict(out)
    assert isinstance(d["filename"], tuple)
    assert eu.collapse_rfc2231_value(d["filename"]) == "\u00e9.txt"


def test_decode_params_none_zero_handling():
    # a plain (no-index) continuation is treated as index 0
    out = eu.decode_params([("x", "y"), ("name*", "ab"), ("name*1", "cd")])
    d = dict(out)
    assert d["name"] == '"abcd"'


def test_decode_params_first_element_untouched():
    first = ("first", "value")
    out = eu.decode_params([first, ("a", "b")])
    assert out[0] is first


# --------------------------------------------------------------------------
# collapse_rfc2231_value
# --------------------------------------------------------------------------

def test_collapse_non_tuple_passthrough():
    assert eu.collapse_rfc2231_value("abc") == "abc"
    assert eu.collapse_rfc2231_value('"abc"') == "abc"


def test_collapse_ascii_tuple():
    assert eu.collapse_rfc2231_value(("us-ascii", "", "abc")) == "abc"


def test_collapse_none_charset_fallback():
    assert eu.collapse_rfc2231_value((None, None, "abc")) == "abc"


def test_collapse_unknown_charset_falls_back_to_unquote():
    assert eu.collapse_rfc2231_value(("no-such-codec", "", "abc")) == "abc"


def test_collapse_utf8_tuple():
    text = "\u00e9".encode("utf-8").decode("raw-unicode-escape")
    assert eu.collapse_rfc2231_value(("utf-8", "", text)) == "\u00e9"


def test_collapse_wrong_length_tuple():
    # length != 3 is treated as a non-tuple (unquoted)
    assert eu.collapse_rfc2231_value(("a", "b")) == "('a', 'b')"


# --------------------------------------------------------------------------
# mktime_tz (re-exported)
# --------------------------------------------------------------------------

def test_mktime_tz_utc_offset():
    import calendar

    tt = (2001, 11, 9, 1, 8, 47, 0, 0, 0, 0)
    assert eu.mktime_tz(tt) == calendar.timegm(tt[:9])


def test_mktime_tz_with_offset():
    import calendar

    tt = (2001, 11, 9, 1, 8, 47, 0, 0, 0, 3600)
    assert eu.mktime_tz(tt) == calendar.timegm(tt[:9]) - 3600


# --------------------------------------------------------------------------
# localtime
# --------------------------------------------------------------------------

def test_localtime_now_is_aware():
    dt = eu.localtime()
    assert dt.tzinfo is not None


def test_localtime_naive_assumed_local():
    naive = datetime.datetime(2020, 1, 1, 12, 0, 0)
    out = eu.localtime(naive)
    assert out.tzinfo is not None
    assert out.replace(tzinfo=None) == naive


def test_localtime_aware_converted():
    aware = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    out = eu.localtime(aware)
    assert out == aware


def test_localtime_isdst_deprecated():
    with pytest.warns(DeprecationWarning):
        eu.localtime(datetime.datetime(2020, 1, 1), isdst=0)
