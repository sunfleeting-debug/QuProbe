"""Comprehensive, deterministic pytest suite for the installed ``email.utils``.

The suite exercises the *real installed* package only; the read-only reference
file in this workspace is never imported. Randomness is seeded and time-related
calls are pinned so results are reproducible.
"""

import datetime
import random
import re
import time
import warnings

import pytest

from email import utils
from email.charset import Charset
from email.header import decode_header


RFC2822_DATE = re.compile(
    r"^[A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} "
    r"\d{2}:\d{2}:\d{2} (?:[-+]\d{4}|GMT)$"
)


# ---------------------------------------------------------------------------
# Module-level constants, regexes and exports
# ---------------------------------------------------------------------------
def test_module_constants():
    assert utils.COMMASPACE == ", "
    assert utils.EMPTYSTRING == ""
    assert utils.UEMPTYSTRING == ""
    assert utils.CRLF == "\r\n"
    assert utils.TICK == "'"


def test_supports_strict_parsing_flag():
    assert utils.supports_strict_parsing is True


def test_specialsre_matches_specials():
    assert utils.specialsre.search("plain") is None
    for ch in "[]\\()<>@,:;\"":
        assert utils.specialsre.search(ch) is not None, ch
    assert utils.specialsre.search(".") is not None


def test_escapesre_matches_backslash_and_quote():
    assert utils.escapesre.search("plain") is None
    assert utils.escapesre.search("\\") is not None
    assert utils.escapesre.search('"') is not None


def test_rfc2231_continuation_regex():
    pat = utils.rfc2231_continuation
    assert pat.match("name*")
    assert pat.match("name*0*")
    assert pat.match("name*12")
    assert not pat.match("name")
    assert not pat.match("na me*")
    assert not pat.match("*")


def test_all_exports_present_and_importable():
    for name in utils.__all__:
        assert hasattr(utils, name), name


# ---------------------------------------------------------------------------
# formataddr
# ---------------------------------------------------------------------------
def test_formataddr_empty_name_returns_address_unchanged():
    assert utils.formataddr(("", "tk@example.com")) == "tk@example.com"


def test_formataddr_falsy_name_returns_address():
    assert utils.formataddr((None, "tk@example.com")) == "tk@example.com"


def test_formataddr_plain_name():
    assert utils.formataddr(("Terry", "tk@example.com")) == "Terry <tk@example.com>"


def test_formataddr_unicode_in_address_is_rejected():
    with pytest.raises(UnicodeEncodeError):
        utils.formataddr(("name", "\u00dc@example.com"))


def test_formataddr_quotes_specials_in_name():
    assert (
        utils.formataddr(("Terry, Jones", "tk@example.com"))
        == '"Terry, Jones" <tk@example.com>'
    )


def test_formataddr_escapes_quotes():
    name = 'Terry "the" penguin'
    assert (
        utils.formataddr((name, "a@b.com"))
        == '"Terry \\"the\\" penguin" <a@b.com>'
    )


def test_formataddr_escapes_backslashes():
    assert utils.formataddr(("a\\b", "a@b.com")) == '"a\\\\b" <a@b.com>'


def test_formataddr_non_ascii_name_uses_charset():
    got = utils.formataddr(("\u00dcn\u00efc\u00f6d\u00e9", "u@example.com"))
    assert got.endswith(" <u@example.com>")
    encoded_word = got[: -len(" <u@example.com>")]
    decoded, charset = decode_header(encoded_word)[0]
    if isinstance(decoded, bytes):
        decoded = decoded.decode(charset)
    assert decoded == "\u00dcn\u00efc\u00f6d\u00e9"


def test_formataddr_non_ascii_with_charset_object():
    got = utils.formataddr(("\u00dcn\u00efc\u00f6d\u00e9", "u@example.com"), Charset("utf-8"))
    assert "<u@example.com>" in got


def test_formataddr_roundtrips_with_parseaddr():
    name, addr = "Terry Jones", "tk@example.com"
    assert utils.parseaddr(utils.formataddr((name, addr))) == (name, addr)


def test_formataddr_requires_two_tuple():
    with pytest.raises(ValueError):
        utils.formataddr(("only-one",))


# ---------------------------------------------------------------------------
# unquote
# ---------------------------------------------------------------------------
def test_unquote_strips_double_quotes():
    assert utils.unquote('"hello"') == "hello"


def test_unquote_unescapes_backslash():
    assert utils.unquote('"a\\\\b"') == "a\\b"


def test_unquote_unescapes_quote():
    assert utils.unquote('"a\\"b"') == 'a"b'


def test_unquote_strips_angle_brackets():
    assert utils.unquote("<a@b.com>") == "a@b.com"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("plain", "plain"),
        ("", ""),
        ('"', '"'),
        ("<>", ""),
        ("<a@b.com> extra", "<a@b.com> extra"),
    ],
)
def test_unquote_passthrough_cases(value, expected):
    assert utils.unquote(value) == expected


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------
def test_has_surrogates():
    assert utils._has_surrogates("abc") is False
    assert utils._has_surrogates("caf\u00e9") is False
    assert utils._has_surrogates("\udcff") is True


def test_sanitize():
    assert utils._sanitize("caf\u00e9") == "caf\u00e9"
    assert utils._sanitize("a\udcffb") == "a\ufffdb"


def test_iter_escaped_chars_simple():
    assert list(utils._iter_escaped_chars("ab")) == [(0, "a"), (1, "b")]


def test_iter_escaped_chars_escaped_pair_uses_first_position():
    assert list(utils._iter_escaped_chars("a\\b")) == [(0, "a"), (2, "\\b")]


def test_iter_escaped_chars_trailing_backslash():
    assert list(utils._iter_escaped_chars("ab\\")) == [(0, "a"), (1, "b"), (2, "\\")]


def test_strip_quoted_realnames_removes_quoted_comma_name():
    assert utils._strip_quoted_realnames('"a,b" <x@y>') == " <x@y>"


def test_strip_quoted_realnames_fast_path_without_quote():
    assert utils._strip_quoted_realnames("no quotes here") == "no quotes here"


def test_strip_quoted_realnames_entire_string_quoted():
    assert utils._strip_quoted_realnames('"only"') == ""


def test_check_parenthesis_balanced_and_unbalanced():
    assert utils._check_parenthesis("a (b) c") is True
    assert utils._check_parenthesis("a (b") is False
    assert utils._check_parenthesis("a )b( ") is False
    assert utils._check_parenthesis("") is True


def test_check_parenthesis_ignores_parenthesis_in_quoted_name():
    assert utils._check_parenthesis('"(not counted)"') is True


def test_pre_parse_validation_rewrites_bad_parenthesis():
    assert utils._pre_parse_validation(["ok"]) == ["ok"]
    assert utils._pre_parse_validation(["a)("]) == ["('', '')"]
    assert utils._pre_parse_validation([]) == []


def test_post_parse_validation_flags_leftover_bracket():
    assert utils._post_parse_validation([("n", "a[b]"), ("n", "a@b")]) == [
        ("", ""),
        ("n", "a@b"),
    ]
    assert utils._post_parse_validation([]) == []


def test_format_timetuple_and_zone():
    timetuple = (2001, 11, 9, 1, 8, 47, 4, 0, 0)
    assert (
        utils._format_timetuple_and_zone(timetuple, "-0000")
        == "Fri, 09 Nov 2001 01:08:47 -0000"
    )


# ---------------------------------------------------------------------------
# getaddresses
# ---------------------------------------------------------------------------
def test_getaddresses_single_address():
    assert utils.getaddresses(["a@b.com"]) == [("", "a@b.com")]


def test_getaddresses_multiple_in_one_field():
    assert utils.getaddresses(["a@b.com, c@d.com"]) == [
        ("", "a@b.com"),
        ("", "c@d.com"),
    ]


def test_getaddresses_multiple_fields():
    assert utils.getaddresses(["a@b.com", "C <c@d.com>"]) == [
        ("", "a@b.com"),
        ("C", "c@d.com"),
    ]


def test_getaddresses_quoted_comma_is_not_a_delimiter():
    assert utils.getaddresses(['"Doe, John" <j@d.com>']) == [("Doe, John", "j@d.com")]


def test_getaddresses_strict_rejects_malformed_input():
    assert utils.getaddresses(["alice@example.com <bob@example.com>"]) == [("", "")]


def test_getaddresses_strict_rejects_leftover_bracket():
    assert utils.getaddresses(["a@b.com [x]"]) == [("", "")]


def test_getaddresses_empty_input():
    assert utils.getaddresses([]) == []


def test_getaddresses_accepts_tuple_and_coerces_non_strings():
    assert utils.getaddresses(("a@b.com", "c@d.com")) == [
        ("", "a@b.com"),
        ("", "c@d.com"),
    ]
    assert utils.getaddresses([123]) == [("", "123")]


def test_getaddresses_non_strict_mode():
    result = utils.getaddresses(["a@b.com, c@d.com"], strict=False)
    assert result == [("", "a@b.com"), ("", "c@d.com")]


# ---------------------------------------------------------------------------
# parseaddr
# ---------------------------------------------------------------------------
def test_parseaddr_basic():
    assert utils.parseaddr("Terry <tk@example.com>") == ("Terry", "tk@example.com")


def test_parseaddr_plain_address():
    assert utils.parseaddr("tk@example.com") == ("", "tk@example.com")


def test_parseaddr_keeps_comment_in_realname():
    assert utils.parseaddr("Name (comment) <a@b.com>") == ("Name (comment)", "a@b.com")


def test_parseaddr_empty_string():
    assert utils.parseaddr("") == ("", "")


def test_parseaddr_non_string_returns_empty():
    assert utils.parseaddr(123) == ("", "")
    assert utils.parseaddr(b"a@b.com") == ("", "")


def test_parseaddr_list_uses_first_element():
    assert utils.parseaddr(["a@b.com", "c@d.com"]) == ("", "a@b.com")


def test_parseaddr_empty_list_raises():
    with pytest.raises(IndexError):
        utils.parseaddr([])


def test_parseaddr_strict_rejects_multiple_addresses():
    assert utils.parseaddr("a@b.com, c@d.com") == ("", "")


def test_parseaddr_strict_rejects_bad_parenthesis():
    assert utils.parseaddr("Name) <a@b.com>") == ("", "")


def test_parseaddr_strict_rejects_bracket():
    assert utils.parseaddr("a@b.com [x]") == ("", "")


def test_parseaddr_non_strict_takes_first_of_many():
    assert utils.parseaddr("A <a@b.com>, B <b@c.com>", strict=False) == ("A", "a@b.com")


# ---------------------------------------------------------------------------
# formatdate / format_datetime
# ---------------------------------------------------------------------------
def test_formatdate_utc_default():
    assert utils.formatdate(1000000000) == "Sun, 09 Sep 2001 01:46:40 -0000"


def test_formatdate_usegmt():
    assert utils.formatdate(1000000000, usegmt=True) == "Sun, 09 Sep 2001 01:46:40 GMT"


def test_formatdate_none_is_now_like():
    assert RFC2822_DATE.match(utils.formatdate())


def test_formatdate_localtime_roundtrips_instant():
    text = utils.formatdate(1000000000, localtime=True)
    assert RFC2822_DATE.match(text)
    assert utils.mktime_tz(utils.parsedate_tz(text)) == 1000000000


def test_formatdate_localtime_ignores_usegmt():
    text = utils.formatdate(1000000000, localtime=True, usegmt=True)
    assert not text.endswith("GMT")
    assert utils.mktime_tz(utils.parsedate_tz(text)) == 1000000000


def test_format_datetime_naive_uses_negative_zero():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert utils.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 -0000"


def test_format_datetime_aware_utc_numeric():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    assert utils.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 +0000"


def test_format_datetime_aware_utc_usegmt():
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)
    assert utils.format_datetime(dt, usegmt=True) == "Fri, 09 Nov 2001 01:08:47 GMT"


def test_format_datetime_positive_offset():
    tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert utils.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 +0530"


def test_format_datetime_negative_offset():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert utils.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 -0500"


def test_format_datetime_usegmt_requires_utc_aware():
    naive = datetime.datetime(2001, 11, 9, 1, 8, 47)
    with pytest.raises(ValueError):
        utils.format_datetime(naive, usegmt=True)
    nonutc = datetime.datetime(
        2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone(datetime.timedelta(hours=1))
    )
    with pytest.raises(ValueError):
        utils.format_datetime(nonutc, usegmt=True)


# ---------------------------------------------------------------------------
# make_msgid
# ---------------------------------------------------------------------------
def test_make_msgid_deterministic(monkeypatch):
    monkeypatch.setattr(utils.time, "time", lambda: 1234.5)
    monkeypatch.setattr(utils.os, "getpid", lambda: 4321)
    random.seed(0)
    expected_rand = random.getrandbits(64)
    random.seed(0)
    got = utils.make_msgid("abc", "example.com")
    assert got == "<%d.4321.%d.abc@example.com>" % (123450, expected_rand)


def test_make_msgid_without_idstring(monkeypatch):
    monkeypatch.setattr(utils.time, "time", lambda: 1.0)
    monkeypatch.setattr(utils.os, "getpid", lambda: 7)
    random.seed(42)
    expected_rand = random.getrandbits(64)
    random.seed(42)
    got = utils.make_msgid(None, "d.com")
    assert got == "<100.7.%d@d.com>" % expected_rand


def test_make_msgid_shape_with_idstring():
    got = utils.make_msgid("xyz", "example.com")
    assert re.fullmatch(r"<\d+\.\d+\.\d+\.xyz@example\.com>", got)


def test_make_msgid_shape_without_idstring():
    got = utils.make_msgid(domain="example.com")
    assert re.fullmatch(r"<\d+\.\d+\.\d+@example\.com>", got)


def test_make_msgid_default_domain(monkeypatch):
    monkeypatch.setattr("socket.getfqdn", lambda: "host.example")
    assert utils.make_msgid().endswith("@host.example>")


def test_make_msgid_empty_domain():
    got = utils.make_msgid(domain="")
    assert got.endswith("@>")


# ---------------------------------------------------------------------------
# re-exported date parsers
# ---------------------------------------------------------------------------
def test_parsedate_and_parsedate_tz():
    assert utils.parsedate("Fri, 09 Nov 2001 01:08:47 -0000") == (
        2001, 11, 9, 1, 8, 47, 0, 1, -1,
    )
    assert utils.parsedate_tz("Fri, 09 Nov 2001 01:08:47 -0000")[9] == 0
    assert utils.parsedate("nonsense") is None
    assert utils.parsedate_tz("nonsense") is None


def test_mktime_tz_roundtrip():
    tt = utils.parsedate_tz("Fri, 09 Nov 2001 01:08:47 -0000")
    assert utils.mktime_tz(tt) == 1005268127


def test_mktime_tz_none_raises():
    with pytest.raises(TypeError):
        utils.mktime_tz(None)


def test_parsedate_to_datetime_naive_for_unknown_zone():
    got = utils.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 -0000")
    assert got == datetime.datetime(2001, 11, 9, 1, 8, 47)
    assert got.tzinfo is None


def test_parsedate_to_datetime_naive_without_zone():
    got = utils.parsedate_to_datetime("09 Nov 2001 01:08:47")
    assert got.tzinfo is None


def test_parsedate_to_datetime_utc():
    got = utils.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 +0000")
    assert got.tzinfo == datetime.timezone.utc


def test_parsedate_to_datetime_offset():
    got = utils.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 +0100")
    assert got.utcoffset() == datetime.timedelta(hours=1)


def test_parsedate_to_datetime_named_zone():
    got = utils.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 GMT")
    assert got.tzinfo == datetime.timezone.utc


def test_parsedate_to_datetime_invalid_raises():
    with pytest.raises(ValueError):
        utils.parsedate_to_datetime("garbage")


# ---------------------------------------------------------------------------
# RFC 2231 - decode/encode
# ---------------------------------------------------------------------------
def test_decode_rfc2231_valid():
    assert utils.decode_rfc2231("UTF-8'en'%C3%A9") == ["UTF-8", "en", "%C3%A9"]


def test_decode_rfc2231_no_ticks():
    assert utils.decode_rfc2231("no-ticks") == (None, None, "no-ticks")


def test_decode_rfc2231_extra_ticks_kept_in_value():
    assert utils.decode_rfc2231("a'b'c'd") == ["a", "b", "c'd"]


def test_decode_rfc2231_empty():
    assert utils.decode_rfc2231("") == (None, None, "")


def test_encode_rfc2231_no_charset_returns_quoted():
    assert utils.encode_rfc2231("abc") == "abc"
    assert utils.encode_rfc2231("a b") == "a%20b"


def test_encode_rfc2231_charset_without_language():
    assert utils.encode_rfc2231("abc", "utf-8") == "utf-8''abc"


def test_encode_rfc2231_charset_and_language():
    assert utils.encode_rfc2231("abc", "utf-8", "en") == "utf-8'en'abc"


def test_encode_rfc2231_language_only_uses_none_charset():
    assert utils.encode_rfc2231("abc", language="en") == "None'en'abc"


# ---------------------------------------------------------------------------
# decode_params
# ---------------------------------------------------------------------------
def test_decode_params_single_param_unchanged():
    assert utils.decode_params([("Content-Type", "text/plain")]) == [
        ("Content-Type", "text/plain")
    ]


def test_decode_params_plain_param_is_quoted():
    assert utils.decode_params([("CT", "x"), ("charset", "utf-8")]) == [
        ("CT", "x"),
        ("charset", '"utf-8"'),
    ]


def test_decode_params_encoded_continuations_combine():
    result = utils.decode_params(
        [("CT", "x"), ("foo*0*", "%C3%"), ("foo*1*", "%A9")]
    )
    assert result[0] == ("CT", "x")
    name, value = result[1]
    assert name == "foo"
    assert value[0] is None and value[1] is None
    assert value[2] == '"\u00c3%\u00a9"'


def test_decode_params_encoded_single_segment():
    result = utils.decode_params([("CT", "x"), ("bar*", "us-ascii'en'%C3%A9")])
    assert result[1] == ("bar", ("us-ascii", "en", '"\u00c3\u00a9"'))


def test_decode_params_positional_zero_wins_over_unindexed():
    assert utils.decode_params([("CT", "x"), ("baz*", "ab"), ("baz*0", "cd")]) == [
        ("CT", "x"),
        ("baz", '"cd"'),
    ]


def test_decode_params_unindexed_segments_default_to_zero():
    assert utils.decode_params([("CT", "x"), ("qux*", "ab"), ("qux*", "cd")]) == [
        ("CT", "x"),
        ("qux", (None, None, '"abcd"')),
    ]


def test_decode_params_mixed_encoded_and_plain():
    assert utils.decode_params([("CT", "x"), ("mix*", "a"), ("mix*0*", "%41")]) == [
        ("CT", "x"),
        ("mix", (None, None, '"A"')),
    ]


def test_decode_params_requires_at_least_one_param():
    with pytest.raises(IndexError):
        utils.decode_params([])


# ---------------------------------------------------------------------------
# collapse_rfc2231_value
# ---------------------------------------------------------------------------
def test_collapse_rfc2231_value_plain_string():
    assert utils.collapse_rfc2231_value('"hi"') == "hi"


def test_collapse_rfc2231_value_decodes_charset():
    assert utils.collapse_rfc2231_value(("utf-8", "", "h\u00c3\u00a9")) == "h\u00e9"


def test_collapse_rfc2231_value_none_charset_uses_fallback():
    assert utils.collapse_rfc2231_value((None, "", "x")) == "x"


def test_collapse_rfc2231_value_unknown_charset_falls_back_to_unquote():
    assert utils.collapse_rfc2231_value(("does-not-exist", "", '"x"')) == "x"


def test_collapse_rfc2231_value_errors_replace():
    assert utils.collapse_rfc2231_value(("utf-8", "", "\xff"), errors="replace") == "\ufffd"


def test_collapse_rfc2231_value_wrong_tuple_length():
    with pytest.raises(AttributeError):
        utils.collapse_rfc2231_value(("a", "b"))
    with pytest.raises(AttributeError):
        utils.collapse_rfc2231_value(("u", "l", "x", "y"))


def test_collapse_rfc2231_value_non_string():
    with pytest.raises(TypeError):
        utils.collapse_rfc2231_value(123)


# ---------------------------------------------------------------------------
# localtime
# ---------------------------------------------------------------------------
def test_localtime_no_args_is_aware():
    assert utils.localtime().tzinfo is not None


def test_localtime_naive_becomes_aware():
    out = utils.localtime(datetime.datetime(2020, 6, 1, 12, 0, 0))
    assert out.tzinfo is not None


def test_localtime_aware_preserves_instant():
    aware = datetime.datetime(2020, 6, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    out = utils.localtime(aware)
    assert out.tzinfo is not None
    assert out == aware


def test_localtime_isdst_is_deprecated():
    with pytest.warns(DeprecationWarning):
        utils.localtime(datetime.datetime(2020, 1, 1), isdst=0)


def test_localtime_no_warning_without_isdst():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        utils.localtime()
    assert not [w for w in record if issubclass(w.category, DeprecationWarning)]

# ---------------------------------------------------------------------------
# Refinement pass: additional edge cases and stronger invariants
# ---------------------------------------------------------------------------
def test_formataddr_accepts_duck_typed_charset():
    class Duck:
        def header_encode(self, name):
            return "ENC(%s)" % name

    assert utils.formataddr(("\u00dc", "a@b.com"), Duck()) == "ENC(\u00dc) <a@b.com>"


def test_collapse_rfc2231_value_default_replace():
    assert utils.collapse_rfc2231_value(("utf-8", "", "\xff")) == "\ufffd"


def test_collapse_rfc2231_value_strict_errors_raise():
    with pytest.raises(UnicodeDecodeError):
        utils.collapse_rfc2231_value(("utf-8", "", "\xff"), errors="strict")


def test_decode_params_quotes_and_escapes_plain_values():
    assert utils.decode_params([("CT", "x"), ("n", '"v"')]) == [
        ("CT", "x"),
        ("n", '"v"'),
    ]
    assert utils.decode_params([("CT", "x"), ("n", "a\\b")]) == [
        ("CT", "x"),
        ("n", '"a\\\\b"'),
    ]


def test_decode_params_keeps_unrelated_params_quoted():
    assert utils.decode_params([("CT", "x"), ("lang", "en-US")]) == [
        ("CT", "x"),
        ("lang", '"en-US"'),
    ]


def test_getaddresses_non_strict_splits_malformed():
    assert utils.getaddresses(["a@b.com <c@d.com>"], strict=False) == [
        ("", "a@b.com"),
        ("", "c@d.com"),
    ]


def test_getaddresses_accepts_generator():
    gen = ("a@b.com" for _ in range(1))
    assert utils.getaddresses(gen) == [("", "a@b.com")]


def test_format_datetime_uncommon_offset():
    tz = datetime.timezone(datetime.timedelta(hours=5, minutes=45))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert utils.format_datetime(dt) == "Fri, 09 Nov 2001 01:08:47 +0545"


def test_parsedate_to_datetime_negative_offset():
    got = utils.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 -0530")
    assert got.utcoffset() == datetime.timedelta(hours=-5, minutes=-30)


def test_strip_quoted_realnames_multiple_segments():
    assert utils._strip_quoted_realnames('"a" x "b" y') == " x  y"


def test_strip_quoted_realnames_escaped_quote_is_not_a_delimiter():
    assert utils._strip_quoted_realnames('"a\\"b" <x@y>') == " <x@y>"


def test_make_msgid_empty_idstring_adds_dot():
    got = utils.make_msgid("", "d.com")
    assert re.fullmatch(r"<\d+\.\d+\.\d+\.@d\.com>", got)


def test_check_parenthesis_ignores_escaped_parens():
    assert utils._check_parenthesis("a \\(") is True


def test_formatdate_truncates_float_timeval():
    assert utils.formatdate(1000000000.75) == "Sun, 09 Sep 2001 01:46:40 -0000"


def test_unquote_unbalanced_quote_unchanged():
    assert utils.unquote('"a') == '"a'


def test_parseaddr_non_strict_empty():
    assert utils.parseaddr("", strict=False) == ("", "")


@pytest.mark.parametrize("ts", [0, 1, 1000000000, 1234567890, 2147483647])
def test_formatdate_utc_roundtrip(ts):
    text = utils.formatdate(ts)
    assert RFC2822_DATE.match(text)
    assert utils.mktime_tz(utils.parsedate_tz(text)) == ts

# ---------------------------------------------------------------------------
# Refinement pass: invariants and remaining branches
# ---------------------------------------------------------------------------
def test_sanitize_decodes_surrogate_escaped_utf8():
    assert utils._sanitize("caf\udcc3\udca9") == "caf\u00e9"


def test_sanitize_mixes_replacement_and_decoded_bytes():
    assert utils._sanitize("x\udcffy\udcc3\udca9") == "x\ufffdy\u00e9"


def test_has_surrogates_high_surrogate():
    assert utils._has_surrogates("\ud800") is True


def test_unquote_leading_space_prevents_stripping():
    assert utils.unquote(' "a" ') == ' "a" '


@pytest.mark.parametrize(
    "name,addr",
    [
        ("Doe, John", "j@d.com"),
        ("Smith", "s@d.com"),
        ("A. B. C.", "abc@d.com"),
    ],
)
def test_formataddr_parseaddr_roundtrip_quoted(name, addr):
    assert utils.parseaddr(utils.formataddr((name, addr))) == (name, addr)


def test_decode_params_combines_continuations_in_order():
    assert utils.decode_params(
        [("CT", "x"), ("a*0", "one"), ("b*0", "two"), ("a*1", "more")]
    ) == [("CT", "x"), ("a", '"onemore"'), ("b", '"two"')]


def test_getaddresses_result_count_matches_input():
    values = ["a@b.com, c@d.com, d@e.com"]
    result = utils.getaddresses(values)
    expected = sum(1 + v.count(",") for v in values)
    assert len(result) == expected == 3


def test_collapse_rfc2231_value_latin1():
    assert utils.collapse_rfc2231_value(("latin-1", "", "h\u00e9")) == "h\u00e9"


def test_localtime_isdst_true_still_returns_aware():
    with pytest.warns(DeprecationWarning):
        out = utils.localtime(datetime.datetime(2020, 1, 1), isdst=1)
    assert out.tzinfo is not None


def test_iter_escaped_chars_empty():
    assert list(utils._iter_escaped_chars("")) == []


def test_parsedate_to_datetime_matches_parsedate_for_unknown_zone():
    text = "Fri, 09 Nov 2001 01:08:47 -0000"
    expected = datetime.datetime(*utils.parsedate(text)[:6])
    assert utils.parsedate_to_datetime(text) == expected


def test_format_datetime_zero_offset_timezone_usegmt():
    tz = datetime.timezone(datetime.timedelta(0))
    dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
    assert utils.format_datetime(dt, usegmt=True) == "Fri, 09 Nov 2001 01:08:47 GMT"


def test_parsedate_to_datetime_negative_offset_value():
    got = utils.parsedate_to_datetime("Fri, 09 Nov 2001 01:08:47 -0530")
    expected = datetime.datetime(
        2001, 11, 9, 1, 8, 47,
        tzinfo=datetime.timezone(datetime.timedelta(hours=-5, minutes=-30)),
    )
    assert got == expected