"""Deterministic unit tests for the installed ``email.utils`` module.

Only the real installed module is imported; ``target_source_readonly`` is
never referenced.
"""

import datetime
import re
import time

import pytest

import email.utils as u
from email.charset import Charset


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

EXPECTED_ALL = [
    'collapse_rfc2231_value',
    'decode_params',
    'decode_rfc2231',
    'encode_rfc2231',
    'formataddr',
    'formatdate',
    'format_datetime',
    'getaddresses',
    'make_msgid',
    'mktime_tz',
    'parseaddr',
    'parsedate',
    'parsedate_tz',
    'parsedate_to_datetime',
    'unquote',
]


def test_module_identity():
    assert u.__name__ == 'email.utils'


def test_all_is_exactly_as_documented():
    assert u.__all__ == EXPECTED_ALL


@pytest.mark.parametrize('name', EXPECTED_ALL)
def test_every_export_exists_and_is_callable(name):
    assert callable(getattr(u, name))


def test_module_constants():
    assert u.COMMASPACE == ', '
    assert u.EMPTYSTRING == ''
    assert u.CRLF == '\r\n'
    assert u.TICK == "'"


def test_strict_parsing_is_supported():
    assert u.supports_strict_parsing is True


# ---------------------------------------------------------------------------
# _has_surrogates / _sanitize
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text', ['', 'ascii', 'Ünïcode', '日本語', '\U0001f600'])
def test_has_surrogates_false_for_encodable(text):
    assert u._has_surrogates(text) is False


def test_has_surrogates_true_for_surrogate_escape():
    assert u._has_surrogates('a\udcffb') is True


def test_sanitize_replaces_surrogate_bytes():
    assert u._sanitize('a\udcffb') == 'a\ufffdb'


def test_sanitize_roundtrips_plain_text():
    assert u._sanitize('hello') == 'hello'


def test_sanitize_decodes_valid_utf8_surrogates():
    # A surrogate-escaped utf-8 sequence becomes the decoded character.
    assert u._sanitize('caf\udcc3\udca9') == 'café'


# ---------------------------------------------------------------------------
# unquote
# ---------------------------------------------------------------------------

class TestUnquote:
    def test_plain_string_unchanged(self):
        assert u.unquote('abc') == 'abc'

    def test_single_char_unchanged(self):
        assert u.unquote('"') == '"'

    def test_empty_string(self):
        assert u.unquote('') == ''

    def test_double_quotes_removed(self):
        assert u.unquote('"abc"') == 'abc'

    def test_angle_brackets_removed(self):
        assert u.unquote('<abc>') == 'abc'

    def test_only_outer_quotes_removed(self):
        assert u.unquote('""abc""') == '"abc"'

    def test_backslash_quote_unescaped(self):
        assert u.unquote('"a\\"b"') == 'a"b'

    def test_backslash_backslash_unescaped(self):
        assert u.unquote('"a\\\\b"') == 'a\\b'

    def test_order_of_replacements(self):
        # \\\\ -> \\ and \\" -> " ; the first replacement must not
        # accidentally consume the second.
        assert u.unquote('"a\\\\\\"b"') == 'a\\"b'

    def test_mismatched_quotes_unchanged(self):
        assert u.unquote('"abc') == '"abc'
        assert u.unquote('abc"') == 'abc"'

    def test_mismatched_brackets_unchanged(self):
        assert u.unquote('<abc') == '<abc'
        assert u.unquote('abc>') == 'abc>'


# ---------------------------------------------------------------------------
# formataddr
# ---------------------------------------------------------------------------

class TestFormataddr:
    def test_empty_name_returns_address(self):
        assert u.formataddr(('', 'foo@bar.com')) == 'foo@bar.com'

    def test_none_name_returns_address(self):
        assert u.formataddr((None, 'foo@bar.com')) == 'foo@bar.com'

    def test_plain_ascii_name(self):
        assert u.formataddr(('John Doe', 'jd@example.com')) == 'John Doe <jd@example.com>'

    def test_name_with_comma_is_quoted(self):
        assert u.formataddr(('Doe, John', 'jd@example.com')) == '"Doe, John" <jd@example.com>'

    @pytest.mark.parametrize('name', [
        'a@b', 'a:b', 'a;b', 'a.b', 'a<b', 'a>b', 'a(b', 'a)b', 'a[b', 'a]b',
        'a\\b', 'a,b', 'a"b',
    ])
    def test_special_characters_force_quoting(self, name):
        result = u.formataddr((name, 'x@y.com'))
        assert result.startswith('"')
        assert result.endswith('" <x@y.com>')
        assert 'x@y.com' in result

    def test_embedded_quote_and_backslash_escaped(self):
        assert u.formataddr(('a"b\\c', 'x@y.com')) == '"a\\"b\\\\c" <x@y.com>'

    def test_non_ascii_address_raises(self):
        with pytest.raises(UnicodeEncodeError):
            u.formataddr(('name', 'ünï@example.com'))

    def test_non_ascii_name_is_rfc2047_encoded(self):
        result = u.formataddr(('Ünïcode', 'a@b.com'))
        assert result == '=?utf-8?b?w5xuw69jb2Rl?= <a@b.com>'

    def test_non_ascii_name_custom_charset_string(self):
        result = u.formataddr(('Ünïcode', 'a@b.com'), 'iso-8859-1')
        assert result == '=?iso-8859-1?q?=DCn=EFcode?= <a@b.com>'

    def test_non_ascii_name_charset_instance(self):
        result = u.formataddr(('Ünïcode', 'a@b.com'), Charset('utf-8'))
        assert result.startswith('=?utf-8?')
        assert result.endswith(' <a@b.com>')

    def test_encoded_name_survives_parseaddr_as_encoded_word(self):
        # parseaddr does not RFC 2047-decode the display name.
        result = u.formataddr(('Ünïcode', 'a@b.com'))
        name, addr = u.parseaddr(result)
        assert name == '=?utf-8?b?w5xuw69jb2Rl?='
        assert addr == 'a@b.com'


# ---------------------------------------------------------------------------
# _iter_escaped_chars / _strip_quoted_realnames / parenthesis helpers
# ---------------------------------------------------------------------------

class TestEscapedCharHelpers:
    def test_plain_characters(self):
        assert list(u._iter_escaped_chars('abc')) == [(0, 'a'), (1, 'b'), (2, 'c')]

    def test_escaped_character_paired_with_backslash(self):
        assert list(u._iter_escaped_chars('a\\b')) == [(0, 'a'), (2, '\\b')]

    def test_trailing_backslash(self):
        assert list(u._iter_escaped_chars('ab\\')) == [(0, 'a'), (1, 'b'), (2, '\\')]

    def test_lone_backslash(self):
        assert list(u._iter_escaped_chars('\\')) == [(0, '\\')]

    def test_empty(self):
        assert list(u._iter_escaped_chars('')) == []


class TestStripQuotedRealnames:
    def test_fast_path_without_quotes_returns_same_object(self):
        s = 'no quotes here'
        assert u._strip_quoted_realnames(s) is s

    def test_simple_quoted_section_removed(self):
        assert u._strip_quoted_realnames('foo"bar"baz') == 'foobaz'

    def test_quoted_only(self):
        assert u._strip_quoted_realnames('"bar"') == ''

    def test_unterminated_quote_keeps_text(self):
        assert u._strip_quoted_realnames('a"b') == 'a"b'

    def test_escaped_quote_is_not_a_delimiter(self):
        assert u._strip_quoted_realnames('a\\"b"c') == 'a\\"b"c'


class TestParenthesisValidation:
    @pytest.mark.parametrize('addr', [
        '', 'plain', '(comment)', 'a(b)c', '(a)(b)', 'nested(a(b)c)d',
    ])
    def test_balanced_returns_true(self, addr):
        assert u._check_parenthesis(addr) is True

    @pytest.mark.parametrize('addr', ['(', ')', 'a)', '((a)', '(a))'])
    def test_unbalanced_returns_false(self, addr):
        assert u._check_parenthesis(addr) is False

    def test_parenthesis_inside_quotes_ignored(self):
        assert u._check_parenthesis('"unbalanced ("') is True

    def test_escaped_parenthesis_ignored(self):
        assert u._check_parenthesis('a\\(') is True

    def test_pre_parse_validation_replaces_bad_values(self):
        assert u._pre_parse_validation(['ok', '(bad']) == ['ok', "('', '')"]

    def test_post_parse_validation_clears_domain_literal_failures(self):
        parsed = [('', 'a@b.com'), ('', 'a@[1.2.3.4'), ('n', 'x@y.com')]
        assert u._post_parse_validation(parsed) == [
            ('', 'a@b.com'), ('', ''), ('n', 'x@y.com')]


# ---------------------------------------------------------------------------
# getaddresses
# ---------------------------------------------------------------------------

class TestGetaddresses:
    def test_empty_list(self):
        assert u.getaddresses([]) == []

    def test_single_address(self):
        assert u.getaddresses(['a@b.com']) == [('', 'a@b.com')]

    def test_multiple_addresses_in_one_value(self):
        assert u.getaddresses(['a@b.com, c@d.com']) == [
            ('', 'a@b.com'), ('', 'c@d.com')]

    def test_multiple_field_values_are_joined(self):
        assert u.getaddresses(['a@b.com', 'c@d.com']) == [
            ('', 'a@b.com'), ('', 'c@d.com')]

    def test_real_name(self):
        assert u.getaddresses(['John Doe <jd@example.com>']) == [
            ('John Doe', 'jd@example.com')]

    def test_quoted_real_name_with_comma(self):
        assert u.getaddresses(['"Doe, John" <jd@example.com>, x@y.com']) == [
            ('Doe, John', 'jd@example.com'), ('', 'x@y.com')]

    def test_comment_becomes_real_name(self):
        assert u.getaddresses(['foo@example.com (comment)']) == [
            ('comment', 'foo@example.com')]

    def test_non_string_values_are_coerced(self):
        assert u.getaddresses([123]) == [('', '123')]

    def test_strict_rejects_too_many_addresses(self):
        # A single field value that parses to two addresses is malformed.
        assert u.getaddresses(['alice@example.com <bob@example.com>']) == [('', '')]

    def test_non_strict_accepts_malformed(self):
        assert u.getaddresses(['alice@example.com <bob@example.com>'],
                              strict=False) == [
            ('', 'alice@example.com'), ('', 'bob@example.com')]

    def test_unbalanced_parenthesis_rejected(self):
        assert u.getaddresses(['(unclosed']) == [('', '')]

    def test_domain_literal_rejected_by_post_validation(self):
        # _post_parse_validation rejects any parsed address still containing
        # a '[' -- even a syntactically valid domain literal.
        assert u.getaddresses(['ok@[1.2.3.4]']) == [('', '')]
        assert u.getaddresses(['ok@[1.2.3.4]'], strict=False) == [
            ('', 'ok@[1.2.3.4]')]

    def test_address_count_matches_comma_count(self):
        result = u.getaddresses(['a@b.com, c@d.com, e@f.com'])
        assert len(result) == 3

    def test_strict_default_is_true(self):
        with pytest.raises(TypeError):
            u.getaddresses(['a@b.com'], True)  # strict is keyword-only


# ---------------------------------------------------------------------------
# format_datetime / formatdate / _format_timetuple_and_zone
# ---------------------------------------------------------------------------

class TestFormatTimetupleAndZone:
    def test_known_tuple(self):
        # Friday, 9 November 2001.
        assert u._format_timetuple_and_zone(
            (2001, 11, 9, 1, 8, 47, 4, 0, 0), '-0000'
        ) == 'Fri, 09 Nov 2001 01:08:47 -0000'

    def test_weekday_and_month_lookup(self):
        # 2000-01-01 is a Saturday, January.
        assert u._format_timetuple_and_zone(
            (2000, 1, 1, 0, 0, 0, 5, 0, 0), '+0100'
        ) == 'Sat, 01 Jan 2000 00:00:00 +0100'


class TestFormatDatetime:
    def test_naive_datetime_gets_minus_zero_zone(self):
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
        assert u.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0000'

    def test_aware_utc_datetime_gets_plus_zero_zone(self):
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47,
                               tzinfo=datetime.timezone.utc)
        assert u.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 +0000'

    def test_aware_offset_datetime(self):
        tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
        assert u.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 +0530'

    def test_usegmt_with_utc(self):
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47,
                               tzinfo=datetime.timezone.utc)
        assert u.format_datetime(dt, usegmt=True) == \
            'Fri, 09 Nov 2001 01:08:47 GMT'

    def test_usegmt_with_naive_raises(self):
        with pytest.raises(ValueError, match='usegmt'):
            u.format_datetime(datetime.datetime(2001, 1, 1), usegmt=True)

    def test_usegmt_with_non_utc_raises(self):
        tz = datetime.timezone(datetime.timedelta(hours=1))
        dt = datetime.datetime(2001, 1, 1, tzinfo=tz)
        with pytest.raises(ValueError, match='usegmt'):
            u.format_datetime(dt, usegmt=True)

    def test_zero_padding(self):
        dt = datetime.datetime(2000, 1, 2, 3, 4, 5)
        assert u.format_datetime(dt) == 'Sun, 02 Jan 2000 03:04:05 -0000'


class TestFormatdate:
    TS = 1005268127  # 2001-11-09 01:08:47 UTC

    def test_fixed_timestamp(self):
        assert u.formatdate(self.TS) == 'Fri, 09 Nov 2001 01:08:47 -0000'

    def test_usegmt(self):
        assert u.formatdate(self.TS, usegmt=True) == \
            'Fri, 09 Nov 2001 01:08:47 GMT'

    def test_localtime_ignores_usegmt(self):
        result = u.formatdate(self.TS, localtime=True, usegmt=True)
        assert result.startswith('Fri, 09 Nov 2001 01:08:47')
        assert not result.endswith('GMT')

    def test_localtime_matches_astimezone(self):
        expected = u.format_datetime(
            datetime.datetime.fromtimestamp(self.TS).astimezone())
        assert u.formatdate(self.TS, localtime=True) == expected

    def test_none_uses_current_time(self, monkeypatch):
        monkeypatch.setattr(u.time, 'time', lambda: float(self.TS))
        assert u.formatdate() == 'Fri, 09 Nov 2001 01:08:47 -0000'

    def test_result_is_parsable(self):
        parsed = u.parsedate_tz(u.formatdate(self.TS))
        assert parsed[:5] == (2001, 11, 9, 1, 8)


# ---------------------------------------------------------------------------
# make_msgid
# ---------------------------------------------------------------------------

class TestMakeMsgid:
    def test_structure_with_explicit_domain(self):
        msgid = u.make_msgid(domain='example.com')
        assert re.fullmatch(r'<\d+\.\d+\.\d+@example\.com>', msgid)

    def test_idstring_is_inserted(self):
        msgid = u.make_msgid(idstring='abc', domain='example.com')
        assert re.fullmatch(r'<\d+\.\d+\.\d+\.abc@example\.com>', msgid)

    def test_deterministic_with_monkeypatch(self, monkeypatch):
        monkeypatch.setattr(u.time, 'time', lambda: 1234.5)
        monkeypatch.setattr('random.getrandbits', lambda n: 42)
        msgid = u.make_msgid(domain='example.com')
        assert re.fullmatch(r'<123450\.\d+\.42@example\.com>', msgid)

    def test_unique_across_calls(self):
        ids = {u.make_msgid(domain='example.com') for _ in range(20)}
        assert len(ids) == 20

    def test_default_domain_used(self):
        msgid = u.make_msgid()
        assert msgid.startswith('<') and msgid.endswith('>')
        assert '@' in msgid


# ---------------------------------------------------------------------------
# parsedate_to_datetime
# ---------------------------------------------------------------------------

class TestParsedateToDatetime:
    def test_with_utc_offset(self):
        result = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 +0000')
        assert result == datetime.datetime(
            2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)

    def test_minus_zero_offset_means_unknown_naive(self):
        # RFC 2822 '-0000' means the offset is unknown, so the result is naive.
        result = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 -0000')
        assert result.tzinfo is None
        assert result == datetime.datetime(2001, 11, 9, 1, 8, 47)

    def test_with_gmt(self):
        result = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 GMT')
        assert result.tzinfo is datetime.timezone.utc

    def test_with_positive_offset(self):
        result = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 +0530')
        assert result.utcoffset() == datetime.timedelta(hours=5, minutes=30)

    def test_without_timezone_is_naive(self):
        result = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47')
        assert result.tzinfo is None
        assert result == datetime.datetime(2001, 11, 9, 1, 8, 47)

    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError, match='Invalid date value or format'):
            u.parsedate_to_datetime('bogus')

    def test_invalid_message_mentions_input(self):
        with pytest.raises(ValueError, match='bogus'):
            u.parsedate_to_datetime('bogus')

    def test_none_raises(self):
        with pytest.raises(ValueError):
            u.parsedate_to_datetime(None)

    def test_roundtrip_with_formatdate(self):
        ts = 1005268127
        parsed = u.parsedate_to_datetime(u.formatdate(ts, usegmt=True))
        assert parsed == datetime.datetime(
            2001, 11, 9, 1, 8, 47, tzinfo=datetime.timezone.utc)


# ---------------------------------------------------------------------------
# parseaddr
# ---------------------------------------------------------------------------

class TestParseaddr:
    def test_plain_address(self):
        assert u.parseaddr('foo@bar.com') == ('', 'foo@bar.com')

    def test_real_name(self):
        assert u.parseaddr('John Doe <jd@example.com>') == (
            'John Doe', 'jd@example.com')

    def test_quoted_real_name(self):
        assert u.parseaddr('"Doe, John" <jd@example.com>') == (
            'Doe, John', 'jd@example.com')

    def test_comment(self):
        assert u.parseaddr('foo@example.com (comment)') == (
            'comment', 'foo@example.com')

    def test_empty_string(self):
        assert u.parseaddr('') == ('', '')

    def test_non_string_returns_empty(self):
        assert u.parseaddr(123) == ('', '')
        assert u.parseaddr(None) == ('', '')

    def test_list_takes_first_element(self):
        assert u.parseaddr(['a@b.com', 'c@d.com']) == ('', 'a@b.com')

    def test_strict_rejects_two_addresses(self):
        assert u.parseaddr('a@b.com, c@d.com') == ('', '')

    def test_non_strict_takes_first_address(self):
        assert u.parseaddr('a@b.com, c@d.com', strict=False) == ('', 'a@b.com')

    def test_strict_rejects_unbalanced_parenthesis(self):
        assert u.parseaddr('(unclosed') == ('', '')

    def test_non_strict_empty_returns_empty(self):
        assert u.parseaddr('', strict=False) == ('', '')

    def test_strict_rejects_domain_literal_failure(self):
        assert u.parseaddr('a@[bad') == ('', '')

    def test_roundtrip_formataddr(self):
        for pair in [('John Doe', 'jd@example.com'),
                     ('Doe, John', 'jd@example.com'),
                     ('', 'jd@example.com')]:
            assert u.parseaddr(u.formataddr(pair)) == pair


# ---------------------------------------------------------------------------
# RFC 2231 encoding / decoding
# ---------------------------------------------------------------------------

class TestDecodeRfc2231:
    def test_three_parts(self):
        assert u.decode_rfc2231("utf-8'en'abc") == ['utf-8', 'en', 'abc']

    def test_two_parts_returns_none_none_input(self):
        assert u.decode_rfc2231("a'b") == (None, None, "a'b")

    def test_no_tick(self):
        assert u.decode_rfc2231('plain') == (None, None, 'plain')

    def test_empty_string(self):
        assert u.decode_rfc2231('') == (None, None, '')

    def test_extra_ticks_kept_in_value(self):
        assert u.decode_rfc2231("a'b'c'd") == ['a', 'b', "c'd"]

    def test_empty_charset_and_language(self):
        assert u.decode_rfc2231("''value") == ['', '', 'value']


class TestEncodeRfc2231:
    def test_no_charset_no_language(self):
        assert u.encode_rfc2231('a b') == 'a%20b'

    def test_charset_only(self):
        assert u.encode_rfc2231('a b', 'utf-8') == "utf-8''a%20b"

    def test_charset_and_language(self):
        assert u.encode_rfc2231('a b', 'utf-8', 'en') == "utf-8'en'a%20b"

    def test_non_ascii(self):
        assert u.encode_rfc2231('ünï', 'utf-8') == "utf-8''%C3%BCn%C3%AF"

    def test_non_ascii_without_charset_raises(self):
        with pytest.raises(UnicodeEncodeError):
            u.encode_rfc2231('ünï')

    def test_roundtrip_with_decode_rfc2231(self):
        encoded = u.encode_rfc2231('ünï', 'utf-8', 'de')
        assert u.decode_rfc2231(encoded) == ['utf-8', 'de', '%C3%BCn%C3%AF']


class TestDecodeParams:
    def test_first_param_is_preserved_verbatim(self):
        params = [('Content-Type', 'text/plain'), ('charset', 'us-ascii')]
        assert u.decode_params(params)[0] == ('Content-Type', 'text/plain')

    def test_plain_param_is_quoted(self):
        result = u.decode_params([('ctype', 'text/plain'), ('name', 'value')])
        assert result == [('ctype', 'text/plain'), ('name', '"value"')]

    def test_continuation_combined_in_order(self):
        result = u.decode_params([('ctype', 'text/plain'),
                                  ('name*0', 'foo'),
                                  ('name*1', 'bar')])
        assert result == [('ctype', 'text/plain'), ('name', '"foobar"')]

    def test_continuations_sorted_numerically(self):
        result = u.decode_params([('ctype', 'text/plain'),
                                  ('name*1', 'bar'),
                                  ('name*0', 'foo')])
        assert result == [('ctype', 'text/plain'), ('name', '"foobar"')]

    def test_encoded_continuation_decodes_charset_language(self):
        result = u.decode_params([('ctype', 'text/plain'),
                                  ('name*0*', "utf-8''hello%20"),
                                  ('name*1', 'world')])
        assert result[0] == ('ctype', 'text/plain')
        name, value = result[1]
        assert name == 'name'
        assert isinstance(value, tuple)
        assert len(value) == 3
        charset, language, text = value
        assert charset == 'utf-8'
        assert language == ''
        assert 'hello world' in u.collapse_rfc2231_value(value)

    def test_asterisk_without_number_is_encoded(self):
        result = u.decode_params([('ctype', 'text/plain'),
                                  ('title*', "utf-8'en'%C3%BC")])
        name, value = result[1]
        assert name == 'title'
        assert value[0] == 'utf-8'
        assert value[1] == 'en'
        assert 'ü' in u.collapse_rfc2231_value(value)

    def test_unquote_applied_to_plain_values(self):
        result = u.decode_params([('ctype', 'text/plain'),
                                  ('name', '"quoted"')])
        assert result[1] == ('name', '"quoted"')

    def test_single_param_list(self):
        assert u.decode_params([('ctype', 'text/plain')]) == [
            ('ctype', 'text/plain')]

    def test_continuation_without_zero_uses_sequence(self):
        result = u.decode_params([('ctype', 'text/plain'),
                                  ('name*1', 'b'),
                                  ('name*2', 'c')])
        assert result == [('ctype', 'text/plain'), ('name', '"bc"')]


class TestCollapseRfc2231Value:
    def test_non_tuple_is_unquoted(self):
        assert u.collapse_rfc2231_value('"abc"') == 'abc'

    def test_plain_string(self):
        assert u.collapse_rfc2231_value('abc') == 'abc'

    def test_three_tuple_ascii(self):
        assert u.collapse_rfc2231_value(('us-ascii', 'en', 'abc')) == 'abc'

    def test_none_charset_uses_fallback(self):
        assert u.collapse_rfc2231_value((None, None, 'abc')) == 'abc'

    def test_custom_fallback_charset(self):
        value = (None, None, '\xe9')
        assert u.collapse_rfc2231_value(
            value, fallback_charset='iso-8859-1') == 'é'

    def test_raw_unicode_escape_bytes_decoded(self):
        # The text's code points are interpreted directly as octets.
        assert u.collapse_rfc2231_value(('iso-8859-1', 'en', '\xe9')) == 'é'

    def test_utf8_text(self):
        assert u.collapse_rfc2231_value(('utf-8', '', 'caf\xc3\xa9')) == 'café'

    def test_unknown_charset_falls_back_to_unquote(self):
        assert u.collapse_rfc2231_value(('no-such-codec', 'en', '"abc"')) == 'abc'

    def test_errors_parameter(self):
        # 0x80 is invalid utf-8; 'replace' yields U+FFFD.
        result = u.collapse_rfc2231_value(('utf-8', '', '\x80'), errors='replace')
        assert result == '\ufffd'

    def test_errors_ignore(self):
        assert u.collapse_rfc2231_value(
            ('utf-8', '', '\x80'), errors='ignore') == ''


# ---------------------------------------------------------------------------
# Re-exported date helpers
# ---------------------------------------------------------------------------

class TestParsedateExports:
    def test_parsedate_tz_known_value(self):
        assert u.parsedate_tz('Fri, 09 Nov 2001 01:08:47 -0000') == (
            2001, 11, 9, 1, 8, 47, 0, 1, -1, 0)

    def test_parsedate_drops_timezone(self):
        assert u.parsedate('Fri, 09 Nov 2001 01:08:47 -0000') == (
            2001, 11, 9, 1, 8, 47, 0, 1, -1)

    def test_parsedate_invalid(self):
        assert u.parsedate_tz('bogus') is None

    def test_mktime_tz(self):
        assert u.mktime_tz((2001, 11, 9, 1, 8, 47, 0, 0, 0, 0)) == 1005268127

    def test_mktime_tz_none_offset(self):
        # With no timezone the tuple is interpreted as UTC.
        assert u.mktime_tz((2001, 11, 9, 1, 8, 47, 0, 0, 0, None)) == 1005268127


# ---------------------------------------------------------------------------
# localtime
# ---------------------------------------------------------------------------

class TestLocaltime:
    def test_returns_aware_datetime(self):
        result = u.localtime(datetime.datetime(2001, 11, 9, 1, 8, 47))
        assert result.tzinfo is not None

    def test_naive_assumed_local(self):
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47)
        assert u.localtime(dt) == dt.astimezone()

    def test_aware_preserves_instant(self):
        tz = datetime.timezone(datetime.timedelta(hours=3))
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47, tzinfo=tz)
        result = u.localtime(dt)
        # Same instant, converted into the local time zone.
        assert result == dt
        assert result.tzinfo is not None
        assert result.utcoffset() == result.astimezone().utcoffset()

    def test_no_argument_returns_now(self):
        before = datetime.datetime.now().astimezone()
        result = u.localtime()
        after = datetime.datetime.now().astimezone()
        assert before - datetime.timedelta(seconds=5) <= result <= \
            after + datetime.timedelta(seconds=5)

    def test_isdst_emits_deprecation_warning(self):
        with pytest.warns(DeprecationWarning):
            u.localtime(datetime.datetime(2001, 11, 9), isdst=False)

    def test_no_warning_without_isdst(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            u.localtime(datetime.datetime(2001, 11, 9))


# ---------------------------------------------------------------------------
# Additional edge cases and behavioural invariants
# ---------------------------------------------------------------------------

class TestRefinementEdgeCases:
    def test_epoch_formats_correctly(self):
        assert u.formatdate(0) == 'Thu, 01 Jan 1970 00:00:00 -0000'

    def test_formatdate_accepts_float(self):
        assert u.formatdate(float(1005268127)) == \
            'Fri, 09 Nov 2001 01:08:47 -0000'

    def test_formatdate_usegmt_requires_utc_zone_only_with_flag(self):
        # usegmt has no effect when localtime is true.
        result = u.formatdate(1005268127, localtime=True, usegmt=True)
        assert 'GMT' not in result

    def test_format_datetime_ignores_microseconds(self):
        dt = datetime.datetime(2001, 11, 9, 1, 8, 47, 123456)
        assert u.format_datetime(dt) == 'Fri, 09 Nov 2001 01:08:47 -0000'

    def test_format_datetime_usegmt_with_non_utc_named_zone_raises(self):
        tz = datetime.timezone(datetime.timedelta(hours=-5), 'EST')
        dt = datetime.datetime(2001, 11, 9, tzinfo=tz)
        with pytest.raises(ValueError):
            u.format_datetime(dt, usegmt=True)

    def test_parsedate_to_datetime_named_zone(self):
        result = u.parsedate_to_datetime('Fri, 09 Nov 2001 01:08:47 EST')
        assert result.utcoffset() == datetime.timedelta(hours=-5)

    def test_mktime_tz_applies_offset(self):
        assert u.mktime_tz((2001, 11, 9, 1, 8, 47, 0, 0, 0, 3600)) == \
            1005268127 - 3600

    def test_getaddresses_accepts_iterator(self):
        assert u.getaddresses(iter(['a@b.com', 'c@d.com'])) == [
            ('', 'a@b.com'), ('', 'c@d.com')]

    def test_getaddresses_keeps_empty_entry_between_commas(self):
        assert u.getaddresses(['a@b.com, , c@d.com']) == [
            ('', 'a@b.com'), ('', ''), ('', 'c@d.com')]

    def test_strip_quoted_realnames_multiple_sections(self):
        assert u._strip_quoted_realnames('a"b"c"d"e') == 'ace'

    def test_decode_params_ignores_numberless_segment_when_zero_present(self):
        # 'name*' (implicit 0) is dropped when an explicit 'name*0' exists.
        result = u.decode_params([('c', 't'), ('name*', 'x'), ('name*0', 'y')])
        assert result == [('c', 't'), ('name', '"y"')]

    def test_decode_params_non_ascii_name_is_not_a_continuation(self):
        result = u.decode_params([('c', 't'), ('näme*0', 'x')])
        assert result == [('c', 't'), ('näme*0', '"x"')]

    def test_encode_rfc2231_language_without_charset(self):
        # Documents the literal behaviour when charset is omitted but
        # language is supplied.
        assert u.encode_rfc2231('a b', None, 'en') == "None'en'a%20b"

    def test_parseaddr_bytes_returns_empty(self):
        assert u.parseaddr(b'a@b.com') == ('', '')

    def test_parseaddr_non_strict_matches_strict_for_plain_string(self):
        for value in ['a@b.com', 'John <a@b.com>', '"Doe, John" <jd@x.com>']:
            assert u.parseaddr(value, strict=False) == u.parseaddr(value)

    def test_sanitize_invalid_utf8_surrogate(self):
        assert u._sanitize('\udc80') == '\ufffd'

    def test_collapse_wrong_length_tuple_documented_behaviour(self):
        # The non-3-tuple guard delegates to unquote(), which expects a
        # string; a shorter tuple therefore raises AttributeError.
        with pytest.raises(AttributeError):
            u.collapse_rfc2231_value(('a', 'b'))

    def test_collapse_non_tuple_sequence_documented_behaviour(self):
        with pytest.raises(AttributeError):
            u.collapse_rfc2231_value(['a', 'b', 'c'])

    def test_make_msgid_same_idstring_different_ids(self):
        ids = {u.make_msgid(idstring='tag', domain='example.com')
               for _ in range(20)}
        assert len(ids) == 20
        assert all('.tag@example.com>' in i for i in ids)

    def test_getaddresses_strict_comma_counting_with_quoted_names(self):
        result = u.getaddresses(
            ['"a, b" <a@b.com>, "c, d" <c@d.com>, e@f.com'])
        assert result == [
            ('a, b', 'a@b.com'), ('c, d', 'c@d.com'), ('', 'e@f.com')]


class TestModuleRegexes:
    def test_specialsre_matches_expected_characters(self):
        for ch in '][\\()<>@,:;".':
            assert u.specialsre.search(ch), ch

    def test_specialsre_does_not_match_plain_letters(self):
        assert u.specialsre.search('abcXYZ019 _-') is None

    def test_escapesre_matches_only_backslash_and_quote(self):
        assert u.escapesre.search('\\') is not None
        assert u.escapesre.search('"') is not None
        assert u.escapesre.search("'") is None
        assert u.escapesre.search('abc') is None

    def test_rfc2231_continuation_pattern(self):
        mo = u.rfc2231_continuation.match('name*12*')
        assert mo.group('name') == 'name'
        assert mo.group('num') == '12'
        mo = u.rfc2231_continuation.match('name*')
        assert mo.group('name') == 'name'
        assert mo.group('num') is None
        assert u.rfc2231_continuation.match('name') is None
        assert u.rfc2231_continuation.match('name*-1') is None
