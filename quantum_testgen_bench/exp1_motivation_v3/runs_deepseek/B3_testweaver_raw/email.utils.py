# === Segment 0 ===
import datetime
import re
import time
import pytest
from email import utils

def test_formataddr_plain_address_only_s0_1():
    assert utils.formataddr(('', 'user@example.com')) == 'user@example.com'

def test_formataddr_simple_name_s0_2():
    assert utils.formataddr(('John Doe', 'john@example.com')) == 'John Doe <john@example.com>'

def test_formataddr_name_with_specials_gets_quoted_s0_3():
    result = utils.formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_escapes_quotes_and_backslashes_s0_4():
    result = utils.formataddr(('He said "hi"', 'a@b.com'))
    assert result == '"He said \\"hi\\"" <a@b.com>'

def test_formataddr_non_ascii_name_uses_charset_s0_5():
    result = utils.formataddr(('José', 'jose@example.com'))
    assert 'jose@example.com' in result
    assert 'José' not in result

def test_formataddr_non_ascii_address_raises_s0_6():
    with pytest.raises(UnicodeEncodeError):
        utils.formataddr(('Name', 'josé@example.com'))

def test_parseaddr_simple_s0_7():
    assert utils.parseaddr('John Doe <john@example.com>') == ('John Doe', 'john@example.com')

def test_parseaddr_bare_address_s0_8():
    assert utils.parseaddr('john@example.com') == ('', 'john@example.com')

def test_parseaddr_quoted_name_s0_9():
    assert utils.parseaddr('"Doe, John" <john@example.com>') == ('Doe, John', 'john@example.com')

def test_parseaddr_empty_string_s0_10():
    assert utils.parseaddr('') == ('', '')

def test_parseaddr_non_string_returns_empty_s0_11():
    assert utils.parseaddr(None) == ('', '')

def test_parseaddr_multiple_addresses_returns_empty_s0_12():
    assert utils.parseaddr('a@b.com, c@d.com') == ('', '')

def test_parseaddr_strict_false_returns_first_s0_13():
    assert utils.parseaddr('a@b.com, c@d.com', strict=False) == ('', 'a@b.com')

def test_parseaddr_roundtrip_with_formataddr_s0_14():
    name, addr = ('Jane Roe', 'jane@example.com')
    assert utils.parseaddr(utils.formataddr((name, addr))) == (name, addr)

def test_getaddresses_single_s0_15():
    assert utils.getaddresses(['John <john@example.com>']) == [('John', 'john@example.com')]

def test_getaddresses_multiple_in_one_field_s0_16():
    result = utils.getaddresses(['a@b.com, c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_multiple_fields_s0_17():
    result = utils.getaddresses(['a@b.com', 'c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_empty_s0_18():
    assert utils.getaddresses([]) == []

def test_getaddresses_strict_false_s0_19():
    result = utils.getaddresses(['a@b.com, c@d.com'], strict=False)
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_formatdate_known_timestamp_s0_20():
    result = utils.formatdate(1000000000, usegmt=True)
    assert result == 'Sun, 09 Sep 2001 01:46:40 GMT'

def test_formatdate_default_returns_string_s0_21():
    result = utils.formatdate()
    assert isinstance(result, str)
    assert re.match('^[A-Z][a-z]{2}, \\d{2} [A-Z][a-z]{2} \\d{4} \\d{2}:\\d{2}:\\d{2} ', result)

def test_formatdate_localtime_s0_22():
    result = utils.formatdate(1000000000, localtime=True)
    assert isinstance(result, str)
    assert '2001' in result

def test_format_datetime_naive_s0_23():
    dt = datetime.datetime(2001, 9, 9, 1, 46, 40)
    assert utils.format_datetime(dt) == 'Sun, 09 Sep 2001 01:46:40 -0000'

def test_format_datetime_utc_with_usegmt_s0_24():
    dt = datetime.datetime(2001, 9, 9, 1, 46, 40, tzinfo=datetime.timezone.utc)
    assert utils.format_datetime(dt, usegmt=True) == 'Sun, 09 Sep 2001 01:46:40 GMT'

def test_format_datetime_usegmt_requires_utc_s0_25():
    dt = datetime.datetime(2001, 9, 9, 1, 46, 40)
    with pytest.raises(ValueError):
        utils.format_datetime(dt, usegmt=True)

def test_format_datetime_with_offset_s0_26():
    tz = datetime.timezone(datetime.timedelta(hours=2))
    dt = datetime.datetime(2001, 9, 9, 1, 46, 40, tzinfo=tz)
    assert utils.format_datetime(dt) == 'Sun, 09 Sep 2001 01:46:40 +0200'

def test_make_msgid_default_s0_27():
    msgid = utils.make_msgid()
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    assert '@' in msgid

def test_make_msgid_with_idstring_and_domain_s0_28():
    msgid = utils.make_msgid(idstring='myid', domain='example.com')
    assert msgid.endswith('.myid@example.com>')

def test_make_msgid_with_domain_only_s0_29():
    msgid = utils.make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')

def test_parsedate_basic_s0_30():
    result = utils.parsedate('Sun, 09 Sep 2001 01:46:40 GMT')
    assert result[:6] == (2001, 9, 9, 1, 46, 40)

def test_parsedate_invalid_returns_none_s0_31():
    assert utils.parsedate('not a date') is None

def test_parsedate_tz_basic_s0_32():
    result = utils.parsedate_tz('Sun, 09 Sep 2001 01:46:40 GMT')
    assert result[:6] == (2001, 9, 9, 1, 46, 40)
    assert result[9] == 0

def test_parsedate_tz_with_offset_s0_33():
    result = utils.parsedate_tz('Sun, 09 Sep 2001 01:46:40 +0200')
    assert result[9] == 7200

def test_parsedate_to_datetime_naive_s0_34():
    dt = utils.parsedate_to_datetime('Sun, 09 Sep 2001 01:46:40 -0000')
    assert dt == datetime.datetime(2001, 9, 9, 1, 46, 40)
    assert dt.tzinfo is None

def test_parsedate_to_datetime_aware_s0_35():
    dt = utils.parsedate_to_datetime('Sun, 09 Sep 2001 01:46:40 +0200')
    assert dt.tzinfo is not None
    assert dt.utcoffset() == datetime.timedelta(hours=2)

def test_parsedate_to_datetime_invalid_raises_s0_36():
    with pytest.raises(ValueError):
        utils.parsedate_to_datetime('garbage')

def test_mktime_tz_roundtrip_s0_37():
    parsed = utils.parsedate_tz('Sun, 09 Sep 2001 01:46:40 GMT')
    assert utils.mktime_tz(parsed) == 1000000000

def test_mktime_tz_with_offset_s0_38():
    parsed = utils.parsedate_tz('Sun, 09 Sep 2001 03:46:40 +0200')
    assert utils.mktime_tz(parsed) == 1000000000

def test_unquote_double_quoted_s0_39():
    assert utils.unquote('"hello"') == 'hello'

def test_unquote_angle_brackets_s0_40():
    assert utils.unquote('<hello>') == 'hello'

def test_unquote_escapes_s0_41():
    assert utils.unquote('"a\\"b"') == 'a"b'
    assert utils.unquote('"a\\\\b"') == 'a\\b'

def test_unquote_no_quotes_s0_42():
    assert utils.unquote('hello') == 'hello'

def test_unquote_single_char_s0_43():
    assert utils.unquote('"') == '"'

def test_decode_rfc2231_valid_s0_44():
    assert utils.decode_rfc2231("utf-8''hello") == ['utf-8', '', 'hello']

def test_decode_rfc2231_no_charset_s0_45():
    assert utils.decode_rfc2231('hello') == (None, None, 'hello')

def test_encode_rfc2231_plain_s0_46():
    assert utils.encode_rfc2231('hello') == 'hello'

def test_encode_rfc2231_with_charset_s0_47():
    result = utils.encode_rfc2231('hello', charset='utf-8')
    assert result == "utf-8''hello"

def test_encode_rfc2231_with_charset_and_language_s0_48():
    result = utils.encode_rfc2231('hello', charset='utf-8', language='en')
    assert result == "utf-8'en'hello"

def test_encode_rfc2231_quotes_specials_s0_49():
    result = utils.encode_rfc2231('a b', charset='utf-8')
    assert result == "utf-8''a%20b"

def test_rfc2231_roundtrip_s0_50():
    encoded = utils.encode_rfc2231('héllo', charset='utf-8')
    charset, language, text = utils.decode_rfc2231(encoded)
    assert charset == 'utf-8'
    assert language == ''
    assert text == 'h%C3%A9llo'

def test_decode_params_simple_s0_51():
    result = utils.decode_params([('text/plain', ''), ('charset', 'us-ascii')])
    assert result[0] == ('text/plain', '')
    assert ('charset', '"us-ascii"') in result

def test_decode_params_rfc2231_encoded_s0_52():
    params = [('text/plain', ''), ('title*', "utf-8'en'hello%20world")]
    result = utils.decode_params(params)
    assert ('title', ('utf-8', 'en', '"hello world"')) in result

def test_decode_params_continuation_s0_53():
    params = [('text/plain', ''), ('title*0*', "utf-8'en'hello%20"), ('title*1*', 'world')]
    result = utils.decode_params(params)
    assert ('title', ('utf-8', 'en', '"hello world"')) in result

def test_collapse_rfc2231_value_plain_string_s0_54():
    assert utils.collapse_rfc2231_value('"hello"') == 'hello'

def test_collapse_rfc2231_value_tuple_s0_55():
    value = ('utf-8', 'en', 'hello')
    assert utils.collapse_rfc2231_value(value) == 'hello'

def test_collapse_rfc2231_value_none_charset_uses_fallback_s0_56():
    value = (None, '', 'hello')
    assert utils.collapse_rfc2231_value(value) == 'hello'

def test_collapse_rfc2231_value_unknown_charset_falls_back_s0_57():
    value = ('no-such-charset-xyz', '', 'hello')
    assert utils.collapse_rfc2231_value(value) == 'hello'

def test_localtime_returns_aware_datetime_s0_58():
    dt = utils.localtime()
    assert isinstance(dt, datetime.datetime)
    assert dt.tzinfo is not None

def test_localtime_with_naive_datetime_s0_59():
    naive = datetime.datetime(2001, 9, 9, 1, 46, 40)
    result = utils.localtime(naive)
    assert result.tzinfo is not None
    assert result.replace(tzinfo=None) == naive

def test_localtime_with_aware_datetime_s0_60():
    aware = datetime.datetime(2001, 9, 9, 1, 46, 40, tzinfo=datetime.timezone.utc)
    result = utils.localtime(aware)
    assert result.tzinfo is not None
    assert result == aware

# === Segment 1 ===
import datetime
import re
import time
import warnings
import pytest
from email import utils

def test_formataddr_non_ascii_name_with_charset_object_s1_1():
    from email.charset import Charset
    result = utils.formataddr(('Ünïcödé', 'a@b.com'), charset=Charset('utf-8'))
    assert result.endswith('<a@b.com>')
    assert 'a@b.com' in result

def test_formataddr_non_ascii_name_with_charset_string_s1_2():
    result = utils.formataddr(('Ünïcödé', 'a@b.com'), charset='utf-8')
    assert result.endswith('<a@b.com>')

def test_formataddr_empty_name_returns_address_only_s1_3():
    assert utils.formataddr(('', 'a@b.com')) == 'a@b.com'

def test_formataddr_special_chars_are_quoted_s1_4():
    result = utils.formataddr(('a, b', 'x@y.com'))
    assert result == '"a, b" <x@y.com>'

def test_formataddr_escapes_quotes_and_backslashes_s1_5():
    result = utils.formataddr(('a"b\\c', 'x@y.com'))
    assert result.startswith('"')
    assert result.endswith('" <x@y.com>')
    assert '\\"' in result
    assert '\\\\' in result

def test_formataddr_non_ascii_address_raises_s1_6():
    with pytest.raises(UnicodeEncodeError):
        utils.formataddr(('name', 'ü@example.com'))

def test_getaddresses_non_strict_returns_parsed_s1_7():
    result = utils.getaddresses(['Foo <foo@bar.com>'], strict=False)
    assert result == [('Foo', 'foo@bar.com')]

def test_getaddresses_strict_unbalanced_parens_returns_empty_s1_8():
    result = utils.getaddresses(['Foo (unbalanced <foo@bar.com>'])
    assert result == [('', '')]

def test_getaddresses_strict_bracket_in_address_returns_empty_s1_9():
    result = utils.getaddresses(['Foo <foo[bar]@baz.com>'])
    assert result == [('', '')]

def test_getaddresses_strict_count_mismatch_returns_empty_s1_10():
    result = utils.getaddresses(['a@b.com, c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_strict_quoted_comma_not_counted_s1_11():
    result = utils.getaddresses(['"a,b" <x@y.com>'])
    assert result == [('a,b', 'x@y.com')]

def test_getaddresses_empty_list_s1_12():
    assert utils.getaddresses([]) == []

def test_parseaddr_non_string_returns_empty_s1_13():
    assert utils.parseaddr(12345) == ('', '')

def test_parseaddr_list_input_uses_first_s1_14():
    assert utils.parseaddr(['a@b.com', 'c@d.com']) == ('', 'a@b.com')

def test_parseaddr_multiple_addresses_returns_empty_s1_15():
    assert utils.parseaddr('a@b.com, c@d.com') == ('', '')

def test_parseaddr_non_strict_multiple_returns_first_s1_16():
    assert utils.parseaddr('a@b.com, c@d.com', strict=False) == ('', 'a@b.com')

def test_parseaddr_non_strict_empty_returns_empty_s1_17():
    assert utils.parseaddr('', strict=False) == ('', '')

def test_parseaddr_strict_unbalanced_parens_s1_18():
    assert utils.parseaddr('Foo (bar <x@y.com>') == ('', '')

def test_unquote_single_char_unchanged_s1_19():
    assert utils.unquote('"') == '"'

def test_unquote_empty_string_s1_20():
    assert utils.unquote('') == ''

def test_unquote_angle_brackets_s1_21():
    assert utils.unquote('<a@b.com>') == 'a@b.com'

def test_unquote_quoted_with_escapes_s1_22():
    assert utils.unquote('"a\\"b"') == 'a"b'
    assert utils.unquote('"a\\\\b"') == 'a\\b'

def test_unquote_plain_string_unchanged_s1_23():
    assert utils.unquote('plain') == 'plain'

def test_decode_rfc2231_no_ticks_returns_none_none_s_s1_24():
    assert utils.decode_rfc2231('plain') == (None, None, 'plain')

def test_decode_rfc2231_single_tick_returns_none_none_s_s1_25():
    assert utils.decode_rfc2231("a'b") == (None, None, "a'b")

def test_decode_rfc2231_full_form_s1_26():
    assert utils.decode_rfc2231("utf-8'en'hello") == ['utf-8', 'en', 'hello']

def test_encode_rfc2231_no_charset_no_language_s1_27():
    assert utils.encode_rfc2231('abc') == 'abc'

def test_encode_rfc2231_charset_only_s1_28():
    result = utils.encode_rfc2231('abc', charset='utf-8')
    assert result == "utf-8''abc"

def test_encode_rfc2231_charset_and_language_s1_29():
    result = utils.encode_rfc2231('abc', charset='utf-8', language='en')
    assert result == "utf-8'en'abc"

def test_encode_rfc2231_quotes_special_chars_s1_30():
    result = utils.encode_rfc2231('a b', charset='utf-8')
    assert 'a%20b' in result

def test_decode_params_simple_s1_31():
    result = utils.decode_params([('text/plain', ''), ('charset', 'us-ascii')])
    assert result[0] == ('text/plain', '')
    assert ('charset', '"us-ascii"') in result

def test_decode_params_rfc2231_continuation_s1_32():
    params = [('text/plain', ''), ('name*0', 'foo'), ('name*1', 'bar')]
    result = utils.decode_params(params)
    assert ('name', '"foobar"') in result

def test_decode_params_rfc2231_extended_s1_33():
    params = [('text/plain', ''), ('name*', "utf-8'en'hello%20world")]
    result = utils.decode_params(params)
    assert ('name', ('utf-8', 'en', '"hello world"')) in result

def test_decode_params_continuation_without_zero_s1_34():
    params = [('text/plain', ''), ('name*1', 'b'), ('name*2', 'c')]
    result = utils.decode_params(params)
    assert ('name', '"bc"') in result

def test_collapse_rfc2231_value_non_tuple_s1_35():
    assert utils.collapse_rfc2231_value('plain') == 'plain'

def test_collapse_rfc2231_value_wrong_length_tuple_s1_36():
    assert utils.collapse_rfc2231_value(('a', 'b')) == ('a', 'b')

def test_collapse_rfc2231_value_none_charset_uses_fallback_s1_37():
    result = utils.collapse_rfc2231_value((None, '', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_unknown_charset_falls_back_s1_38():
    result = utils.collapse_rfc2231_value(('no-such-charset', '', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_errors_replace_s1_39():
    result = utils.collapse_rfc2231_value(('utf-8', '', 'ÿ'))
    assert isinstance(result, str)

def test_formatdate_usegmt_with_naive_timeval_s1_40():
    result = utils.formatdate(0, usegmt=True)
    assert result.endswith('GMT')

def test_formatdate_localtime_disables_usegmt_s1_41():
    result = utils.formatdate(0, localtime=True, usegmt=True)
    assert not result.endswith('GMT')

def test_formatdate_default_zone_is_neg_zero_s1_42():
    result = utils.formatdate(0)
    assert result.endswith('-0000')

def test_format_datetime_usegmt_requires_utc_s1_43():
    naive = datetime.datetime(2020, 1, 1, 0, 0, 0)
    with pytest.raises(ValueError):
        utils.format_datetime(naive, usegmt=True)

def test_format_datetime_usegmt_with_non_utc_tz_raises_s1_44():
    tz = datetime.timezone(datetime.timedelta(hours=1))
    aware = datetime.datetime(2020, 1, 1, tzinfo=tz)
    with pytest.raises(ValueError):
        utils.format_datetime(aware, usegmt=True)

def test_format_datetime_usegmt_with_utc_s1_45():
    aware = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    result = utils.format_datetime(aware, usegmt=True)
    assert result.endswith('GMT')

def test_format_datetime_naive_uses_neg_zero_s1_46():
    naive = datetime.datetime(2020, 1, 1)
    result = utils.format_datetime(naive)
    assert result.endswith('-0000')

def test_format_datetime_aware_uses_offset_s1_47():
    tz = datetime.timezone(datetime.timedelta(hours=2))
    aware = datetime.datetime(2020, 1, 1, tzinfo=tz)
    result = utils.format_datetime(aware)
    assert result.endswith('+0200')

def test_make_msgid_with_idstring_s1_48():
    msgid = utils.make_msgid(idstring='myid')
    assert '.myid@' in msgid
    assert msgid.startswith('<') and msgid.endswith('>')

def test_make_msgid_with_domain_s1_49():
    msgid = utils.make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')

def test_make_msgid_with_both_s1_50():
    msgid = utils.make_msgid(idstring='x', domain='d.com')
    assert '.x@d.com>' in msgid

def test_parsedate_to_datetime_invalid_raises_s1_51():
    with pytest.raises(ValueError):
        utils.parsedate_to_datetime('not a date')

def test_parsedate_to_datetime_no_tz_returns_naive_s1_52():
    dt = utils.parsedate_to_datetime('Mon, 01 Jan 2020 00:00:00')
    assert dt.tzinfo is None
    assert dt.year == 2020

def test_parsedate_to_datetime_with_tz_returns_aware_s1_53():
    dt = utils.parsedate_to_datetime('Mon, 01 Jan 2020 00:00:00 +0200')
    assert dt.tzinfo is not None
    assert dt.utcoffset() == datetime.timedelta(hours=2)

def test_localtime_returns_aware_datetime_s1_54():
    dt = utils.localtime()
    assert dt.tzinfo is not None

def test_localtime_with_naive_dt_s1_55():
    naive = datetime.datetime(2020, 1, 1, 12, 0, 0)
    result = utils.localtime(naive)
    assert result.tzinfo is not None

def test_localtime_isdst_deprecated_s1_56():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = utils.localtime(isdst=0)
    assert result.tzinfo is not None

def test_has_surrogates_plain_string_s1_57():
    assert utils._has_surrogates('hello') is False

def test_has_surrogates_with_surrogate_s1_58():
    assert utils._has_surrogates('\udcff') is True

def test_sanitize_replaces_surrogates_s1_59():
    result = utils._sanitize('a\udcffb')
    assert '\udcff' not in result
    assert result.startswith('a') and result.endswith('b')

def test_check_parenthesis_balanced_s1_60():
    assert utils._check_parenthesis('(a (b) c)') is True

def test_check_parenthesis_unbalanced_close_s1_61():
    assert utils._check_parenthesis('a)') is False

def test_check_parenthesis_unbalanced_open_s1_62():
    assert utils._check_parenthesis('(a') is False

def test_check_parenthesis_ignores_quoted_s1_63():
    assert utils._check_parenthesis('"("') is True

def test_strip_quoted_realnames_no_quotes_s1_64():
    assert utils._strip_quoted_realnames('abc') == 'abc'

def test_strip_quoted_realnames_removes_quoted_s1_65():
    assert utils._strip_quoted_realnames('a"b"c') == 'ac'

def test_strip_quoted_realnames_escaped_quote_s1_66():
    result = utils._strip_quoted_realnames('a"b\\"c"d')
    assert result == 'ad'

# === Segment 2 ===
import pytest
from email import utils

def test_getaddresses_quoted_backslash_in_name_s2_1():
    result = utils.getaddresses(['"a\\\\b" <user@example.com>'])
    assert result == [('a\\b', 'user@example.com')]

def test_getaddresses_quoted_escaped_quote_s2_2():
    result = utils.getaddresses(['"a\\"b" <user@example.com>'])
    assert result == [('a"b', 'user@example.com')]

# === Segment 3 ===
import pytest
from email import utils

def test_parseaddr_strict_false_returns_first_s3_1():
    result = utils.parseaddr('a@b.com, c@d.com', strict=False)
    assert result == ('', 'a@b.com')
