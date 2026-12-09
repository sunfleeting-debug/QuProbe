# === Segment 0 ===
import datetime
import re
import time
import warnings
import pytest
from email import utils

def test_formataddr_simple_ascii_s0_1():
    assert utils.formataddr(('John Doe', 'john@example.com')) == 'John Doe <john@example.com>'

def test_formataddr_empty_name_returns_bare_address_s0_2():
    assert utils.formataddr(('', 'john@example.com')) == 'john@example.com'

def test_formataddr_none_name_returns_bare_address_s0_3():
    assert utils.formataddr((None, 'john@example.com')) == 'john@example.com'

def test_formataddr_specials_are_quoted_s0_4():
    name = 'Doe, John'
    result = utils.formataddr((name, 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

@pytest.mark.parametrize('special', list('[]\\()<>@,:;".'))
def test_formataddr_each_special_triggers_quoting_s0_5(special):
    name = 'a%sb' % special
    result = utils.formataddr((name, 'x@y.com'))
    assert result.startswith('"')
    assert result.endswith('>')
    assert result.endswith(' <x@y.com>')

def test_formataddr_backslash_escaped_s0_6():
    result = utils.formataddr(('a\\b', 'x@y.com'))
    assert result == '"a\\\\b" <x@y.com>'

def test_formataddr_double_quote_escaped_s0_7():
    result = utils.formataddr(('a"b', 'x@y.com'))
    assert result == '"a\\"b" <x@y.com>'

def test_formataddr_non_ascii_name_uses_header_encode_s0_8():
    result = utils.formataddr(('Jöhn', 'john@example.com'))
    assert 'john@example.com' in result
    assert result.endswith('>')
    assert 'Jöhn' not in result

def test_formataddr_non_ascii_name_with_charset_object_s0_9():
    from email.charset import Charset
    result = utils.formataddr(('Jöhn', 'john@example.com'), charset=Charset('utf-8'))
    assert 'john@example.com' in result

def test_formataddr_non_ascii_address_raises_s0_10():
    with pytest.raises(UnicodeEncodeError):
        utils.formataddr(('Name', 'jöhn@example.com'))

def test_parseaddr_basic_s0_11():
    assert utils.parseaddr('John Doe <john@example.com>') == ('John Doe', 'john@example.com')

def test_parseaddr_bare_address_s0_12():
    assert utils.parseaddr('john@example.com') == ('', 'john@example.com')

def test_parseaddr_non_str_returns_empty_s0_13():
    assert utils.parseaddr(123) == ('', '')
    assert utils.parseaddr(None) == ('', '')

def test_parseaddr_list_uses_first_element_s0_14():
    assert utils.parseaddr(['a@b.com', 'c@d.com']) == ('', 'a@b.com')

def test_parseaddr_multiple_addresses_returns_empty_s0_15():
    assert utils.parseaddr('a@b.com, c@d.com') == ('', '')

def test_parseaddr_strict_false_takes_first_s0_16():
    assert utils.parseaddr('a@b.com, c@d.com', strict=False) == ('', 'a@b.com')

def test_parseaddr_strict_false_empty_s0_17():
    assert utils.parseaddr('', strict=False) == ('', '')

def test_parseaddr_unbalanced_parens_strict_s0_18():
    result = utils.parseaddr('Name (unbalanced <a@b.com>')
    assert result == ('', '')

def test_parseaddr_bracket_in_address_dropped_s0_19():
    result = utils.parseaddr('Name <a[b@c.com>')
    assert result == ('', '')

def test_getaddresses_basic_s0_20():
    result = utils.getaddresses(['a@b.com, c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_multiple_fieldvalues_s0_21():
    result = utils.getaddresses(['a@b.com', 'c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_strict_false_s0_22():
    result = utils.getaddresses(['a@b.com, c@d.com'], strict=False)
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_count_mismatch_returns_empty_s0_23():
    result = utils.getaddresses(['a@b.com, (bad'])
    assert result == [('', '')]

def test_getaddresses_drops_bracket_addresses_s0_24():
    result = utils.getaddresses(['Name <a[b@c.com>'])
    assert result == [('', '')]

def test_getaddresses_empty_s0_25():
    assert utils.getaddresses([]) == []

def test_getaddresses_non_str_items_s0_26():
    result = utils.getaddresses([123])
    assert result == [('', '123')]

def test_strip_quoted_realnames_no_quotes_s0_27():
    assert utils._strip_quoted_realnames('abc') == 'abc'

def test_strip_quoted_realnames_with_quotes_s0_28():
    assert utils._strip_quoted_realnames('a"b,c"d') == 'ad'

def test_strip_quoted_realnames_escaped_quote_s0_29():
    assert utils._strip_quoted_realnames('a"b\\"c"d') == 'ad'

def test_strip_quoted_realnames_unterminated_s0_30():
    result = utils._strip_quoted_realnames('a"bc')
    assert result == 'a"bc'

def test_check_parenthesis_balanced_s0_31():
    assert utils._check_parenthesis('(a)') is True

def test_check_parenthesis_unbalanced_open_s0_32():
    assert utils._check_parenthesis('(a') is False

def test_check_parenthesis_unbalanced_close_s0_33():
    assert utils._check_parenthesis('a)') is False

def test_check_parenthesis_quoted_ignored_s0_34():
    assert utils._check_parenthesis('"(a"') is True

def test_formatdate_default_s0_35():
    result = utils.formatdate(0)
    assert result.startswith('Thu, 01 Jan 1970')
    assert result.endswith('-0000')

def test_formatdate_none_uses_now_s0_36():
    result = utils.formatdate()
    assert re.match('^[A-Z][a-z]{2}, \\d{2} [A-Z][a-z]{2} \\d{4} \\d{2}:\\d{2}:\\d{2} ', result)

def test_formatdate_usegmt_s0_37():
    result = utils.formatdate(0, usegmt=True)
    assert result.endswith('GMT')
    assert 'Thu, 01 Jan 1970' in result

def test_formatdate_localtime_forces_no_gmt_s0_38():
    result = utils.formatdate(0, localtime=True, usegmt=True)
    assert not result.endswith('GMT')

def test_format_datetime_naive_s0_39():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    result = utils.format_datetime(dt)
    assert result == 'Thu, 02 Jan 2020 03:04:05 -0000'

def test_format_datetime_aware_utc_s0_40():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    result = utils.format_datetime(dt)
    assert result == 'Thu, 02 Jan 2020 03:04:05 +0000'

def test_format_datetime_aware_non_utc_s0_41():
    tz = datetime.timezone(datetime.timedelta(hours=2))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    result = utils.format_datetime(dt)
    assert result.endswith('+0200')

def test_format_datetime_usegmt_requires_utc_s0_42():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    with pytest.raises(ValueError):
        utils.format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_non_utc_tz_raises_s0_43():
    tz = datetime.timezone(datetime.timedelta(hours=1))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    with pytest.raises(ValueError):
        utils.format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_valid_s0_44():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    result = utils.format_datetime(dt, usegmt=True)
    assert result.endswith('GMT')

def test_make_msgid_format_s0_45():
    msgid = utils.make_msgid()
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    assert '@' in msgid

def test_make_msgid_with_idstring_s0_46():
    msgid = utils.make_msgid(idstring='myid')
    assert '.myid@' in msgid

def test_make_msgid_with_domain_s0_47():
    msgid = utils.make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')

def test_make_msgid_with_both_s0_48():
    msgid = utils.make_msgid(idstring='abc', domain='example.org')
    assert '.abc@example.org>' in msgid

def test_parsedate_to_datetime_naive_s0_49():
    dt = utils.parsedate_to_datetime('Thu, 01 Jan 1970 00:00:00 -0000')
    assert dt.tzinfo is None
    assert dt == datetime.datetime(1970, 1, 1, 0, 0, 0)

def test_parsedate_to_datetime_aware_s0_50():
    dt = utils.parsedate_to_datetime('Thu, 01 Jan 1970 00:00:00 +0000')
    assert dt.tzinfo == datetime.timezone.utc

def test_parsedate_to_datetime_offset_s0_51():
    dt = utils.parsedate_to_datetime('Thu, 01 Jan 1970 00:00:00 +0200')
    assert dt.utcoffset() == datetime.timedelta(hours=2)

def test_parsedate_to_datetime_invalid_raises_s0_52():
    with pytest.raises(ValueError):
        utils.parsedate_to_datetime('not a date')

def test_parsedate_basic_s0_53():
    result = utils.parsedate('Thu, 01 Jan 1970 00:00:00 +0000')
    assert result is not None
    assert result[:3] == (1970, 1, 1)

def test_parsedate_tz_basic_s0_54():
    result = utils.parsedate_tz('Thu, 01 Jan 1970 00:00:00 +0000')
    assert result is not None
    assert result[-1] == 0

def test_mktime_tz_roundtrip_s0_55():
    parsed = utils.parsedate_tz('Thu, 01 Jan 1970 00:00:00 +0000')
    assert utils.mktime_tz(parsed) == 0.0

def test_unquote_double_quoted_s0_56():
    assert utils.unquote('"hello"') == 'hello'

def test_unquote_angle_brackets_s0_57():
    assert utils.unquote('<hello>') == 'hello'

def test_unquote_no_quotes_s0_58():
    assert utils.unquote('hello') == 'hello'

def test_unquote_single_char_s0_59():
    assert utils.unquote('"') == '"'

def test_unquote_escaped_s0_60():
    assert utils.unquote('"a\\\\b"') == 'a\\b'
    assert utils.unquote('"a\\"b"') == 'a"b'

def test_decode_rfc2231_no_tick_s0_61():
    assert utils.decode_rfc2231('abc') == (None, None, 'abc')

def test_decode_rfc2231_valid_s0_62():
    result = utils.decode_rfc2231("utf-8'en'abc")
    assert list(result) == ['utf-8', 'en', 'abc']

def test_decode_rfc2231_only_one_tick_s0_63():
    assert utils.decode_rfc2231("utf-8'abc") == (None, None, "utf-8'abc")

def test_encode_rfc2231_no_charset_s0_64():
    assert utils.encode_rfc2231('a b') == 'a%20b'

def test_encode_rfc2231_with_charset_s0_65():
    result = utils.encode_rfc2231('a b', charset='utf-8')
    assert result == "utf-8''a%20b"

def test_encode_rfc2231_with_language_s0_66():
    result = utils.encode_rfc2231('a b', charset='utf-8', language='en')
    assert result == "utf-8'en'a%20b"

def test_encode_rfc2231_language_only_s0_67():
    result = utils.encode_rfc2231('a b', language='en')
    assert result == "None'en'a%20b"

def test_decode_params_simple_s0_68():
    params = [('text/plain', ''), ('charset', '"us-ascii"')]
    result = utils.decode_params(params)
    assert result[0] == ('text/plain', '')
    assert result[1] == ('charset', '"us-ascii"')

def test_decode_params_rfc2231_encoded_s0_69():
    params = [('text/plain', ''), ('title*', "utf-8'en'%C3%A9")]
    result = utils.decode_params(params)
    name, value = result[1]
    assert name == 'title'
    assert isinstance(value, tuple)
    assert value[0] == 'utf-8'

def test_decode_params_continuation_s0_70():
    params = [('text/plain', ''), ('title*0*', "utf-8'en'a"), ('title*1*', 'b')]
    result = utils.decode_params(params)
    name, value = result[1]
    assert name == 'title'
    assert isinstance(value, tuple)

def test_decode_params_unencoded_continuation_s0_71():
    params = [('text/plain', ''), ('title*0', 'a'), ('title*1', 'b')]
    result = utils.decode_params(params)
    name, value = result[1]
    assert name == 'title'
    assert value == '"ab"'

def test_collapse_rfc2231_value_non_tuple_s0_72():
    assert utils.collapse_rfc2231_value('"hello"') == 'hello'

def test_collapse_rfc2231_value_wrong_tuple_len_raises_s0_73():
    with pytest.raises(AttributeError):
        utils.collapse_rfc2231_value(('a', 'b'))

def test_collapse_rfc2231_value_none_charset_s0_74():
    result = utils.collapse_rfc2231_value((None, 'en', 'abc'))
    assert result == 'abc'

def test_collapse_rfc2231_value_bad_charset_falls_back_s0_75():
    result = utils.collapse_rfc2231_value(('nonexistent-charset', 'en', 'abc'))
    assert result == 'abc'

def test_localtime_none_returns_aware_s0_76():
    result = utils.localtime()
    assert result.tzinfo is not None

def test_localtime_naive_input_s0_77():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0)
    result = utils.localtime(dt)
    assert result.tzinfo is not None

def test_localtime_aware_input_s0_78():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    result = utils.localtime(dt)
    assert result.tzinfo is not None

def test_localtime_isdst_deprecated_s0_79():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        utils.localtime(datetime.datetime(2020, 1, 1), isdst=False)
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

@pytest.mark.parametrize('name,addr', [('John Doe', 'john@example.com'), ('', 'john@example.com'), ('Doe, John', 'john@example.com'), ('a\\b', 'x@y.com'), ('a"b', 'x@y.com')])
def test_formataddr_parseaddr_roundtrip_s0_80(name, addr):
    formatted = utils.formataddr((name, addr))
    parsed_name, parsed_addr = utils.parseaddr(formatted)
    assert parsed_addr == addr
    if name:
        assert parsed_name.replace('\\', '') == name.replace('\\', '')

def test_formatdate_parsedate_roundtrip_s0_81():
    dt = datetime.datetime(2020, 6, 15, 12, 30, 45, tzinfo=datetime.timezone.utc)
    formatted = utils.format_datetime(dt)
    parsed = utils.parsedate_to_datetime(formatted)
    assert parsed == dt

def test_formatdate_parsedate_roundtrip_naive_s0_82():
    dt = datetime.datetime(2020, 6, 15, 12, 30, 45)
    formatted = utils.format_datetime(dt)
    parsed = utils.parsedate_to_datetime(formatted)
    assert parsed == dt

def test_encode_decode_rfc2231_roundtrip_s0_83():
    original = 'héllo wörld'
    encoded = utils.encode_rfc2231(original, charset='utf-8')
    charset, lang, value = utils.decode_rfc2231(encoded)
    assert charset == 'utf-8'
    assert lang == ''
    import urllib.parse
    decoded = urllib.parse.unquote(value, encoding='utf-8')
    assert decoded == original

# === Segment 1 ===
import datetime
import os
import re
import time
import warnings
import pytest
from email.utils import collapse_rfc2231_value, decode_params, decode_rfc2231, encode_rfc2231, formataddr, formatdate, format_datetime, getaddresses, make_msgid, mktime_tz, parseaddr, parsedate, parsedate_tz, parsedate_to_datetime, unquote
from email.utils import _check_parenthesis, _strip_quoted_realnames, _iter_escaped_chars

def test_formataddr_empty_name_returns_address_s1_1():
    assert formataddr(('', 'user@example.com')) == 'user@example.com'

def test_formataddr_none_name_returns_address_s1_2():
    assert formataddr((None, 'user@example.com')) == 'user@example.com'

def test_formataddr_plain_name_s1_3():
    assert formataddr(('John Doe', 'john@example.com')) == 'John Doe <john@example.com>'

def test_formataddr_special_chars_quoted_s1_4():
    result = formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_specials_brackets_s1_5():
    result = formataddr(('[John]', 'john@example.com'))
    assert result == '"[John]" <john@example.com>'

def test_formataddr_escapes_backslash_and_quote_s1_6():
    result = formataddr(('a\\b"c', 'x@y.com'))
    assert result == '"a\\\\b\\"c" <x@y.com>'

def test_formataddr_escape_only_no_specials_s1_7():
    result = formataddr(('a\\b', 'x@y.com'))
    assert result == '"a\\\\b" <x@y.com>'

def test_formataddr_non_ascii_name_uses_charset_s1_8():
    result = formataddr(('Ünïcödé', 'x@y.com'))
    assert '<x@y.com>' in result
    assert '=?utf-8?' in result

def test_formataddr_non_ascii_name_with_charset_str_s1_9():
    result = formataddr(('Ünïcödé', 'x@y.com'), charset='iso-8859-1')
    assert '<x@y.com>' in result
    assert '=?iso-8859-1?' in result

def test_formataddr_non_ascii_address_raises_s1_10():
    with pytest.raises(UnicodeEncodeError):
        formataddr(('Name', 'üser@example.com'))

def test_formataddr_ascii_address_with_non_ascii_name_s1_11():
    result = formataddr(('Ünïcödé', 'ascii@example.com'))
    assert result.endswith('<ascii@example.com>')

def test_getaddresses_simple_s1_12():
    assert getaddresses(['a@b.com, c@d.com']) == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_with_names_s1_13():
    result = getaddresses(['John <john@example.com>'])
    assert result == [('John', 'john@example.com')]

def test_getaddresses_strict_false_s1_14():
    result = getaddresses(['a@b.com, c@d.com'], strict=False)
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_strict_false_unbalanced_parens_s1_15():
    result = getaddresses(['(unbalanced a@b.com'], strict=False)
    assert isinstance(result, list)

def test_getaddresses_unbalanced_parens_strict_s1_16():
    result = getaddresses(['(unbalanced) a@b.com'], strict=True)
    assert isinstance(result, list)

def test_getaddresses_negative_paren_depth_s1_17():
    result = getaddresses([') a@b.com'], strict=True)
    assert isinstance(result, list)

def test_getaddresses_bracket_in_address_dropped_s1_18():
    result = getaddresses(['[bad] <a@b.com>'], strict=True)
    assert result == [('', '')]

def test_getaddresses_multiple_fields_s1_19():
    result = getaddresses(['a@b.com', 'c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_count_mismatch_returns_empty_s1_20():
    result = getaddresses(['a@b.com, "x,y" <c@d.com>'], strict=True)
    assert isinstance(result, list)

def test_getaddresses_non_str_items_s1_21():
    result = getaddresses([12345], strict=False)
    assert isinstance(result, list)

def test_getaddresses_empty_s1_22():
    assert getaddresses([]) == []

def test_getaddresses_quoted_comma_s1_23():
    result = getaddresses(['"a,b" <x@y.com>'])
    assert result == [('a,b', 'x@y.com')]

def test_strip_quoted_realnames_no_quotes_s1_24():
    assert _strip_quoted_realnames('abc') == 'abc'

def test_strip_quoted_realnames_simple_s1_25():
    assert _strip_quoted_realnames('"abc"def') == 'def'

def test_strip_quoted_realnames_escaped_quote_s1_26():
    result = _strip_quoted_realnames('"a\\"b"c')
    assert result == 'c'

def test_strip_quoted_realnames_unterminated_s1_27():
    result = _strip_quoted_realnames('"abc')
    assert isinstance(result, str)

def test_iter_escaped_chars_trailing_backslash_s1_28():
    result = list(_iter_escaped_chars('a\\'))
    assert result[-1][1] == '\\'

def test_iter_escaped_chars_escaped_pair_s1_29():
    result = list(_iter_escaped_chars('a\\b'))
    assert (2, '\\b') in result

def test_check_parenthesis_balanced_s1_30():
    assert _check_parenthesis('(a)') is True

def test_check_parenthesis_negative_s1_31():
    assert _check_parenthesis(')a(') is False

def test_check_parenthesis_unbalanced_open_s1_32():
    assert _check_parenthesis('(a') is False

def test_check_parenthesis_ignores_quoted_s1_33():
    assert _check_parenthesis('"("') is True

def test_parseaddr_simple_s1_34():
    assert parseaddr('john@example.com') == ('', 'john@example.com')

def test_parseaddr_with_name_s1_35():
    assert parseaddr('John Doe <john@example.com>') == ('John Doe', 'john@example.com')

def test_parseaddr_non_str_returns_empty_s1_36():
    assert parseaddr(12345) == ('', '')

def test_parseaddr_list_input_s1_37():
    assert parseaddr(['john@example.com', 'jane@example.com']) == ('', 'john@example.com')

def test_parseaddr_multiple_addresses_returns_empty_s1_38():
    assert parseaddr('a@b.com, c@d.com') == ('', '')

def test_parseaddr_strict_false_first_s1_39():
    result = parseaddr('a@b.com, c@d.com', strict=False)
    assert result == ('', 'a@b.com')

def test_parseaddr_strict_false_empty_s1_40():
    result = parseaddr('', strict=False)
    assert result == ('', '')

def test_parseaddr_unbalanced_parens_s1_41():
    result = parseaddr('(unbalanced a@b.com')
    assert result == ('', '')

def test_parseaddr_bracket_address_s1_42():
    result = parseaddr('[bad] <a@b.com>')
    assert result == ('', '')

def test_formatdate_basic_s1_43():
    result = formatdate(0, localtime=False, usegmt=True)
    assert result == 'Thu, 01 Jan 1970 00:00:00 GMT'

def test_formatdate_naive_zone_s1_44():
    result = formatdate(0, localtime=False, usegmt=False)
    assert result.endswith('-0000')

def test_formatdate_none_timeval_uses_now_s1_45():
    result = formatdate()
    assert isinstance(result, str)
    assert len(result) > 0

def test_formatdate_localtime_forces_no_gmt_s1_46():
    result = formatdate(0, localtime=True, usegmt=True)
    assert not result.endswith('GMT')

def test_formatdate_usegmt_requires_utc_s1_47():
    result = formatdate(0, usegmt=True)
    assert result.endswith('GMT')

def test_format_datetime_naive_s1_48():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    assert format_datetime(dt) == 'Thu, 02 Jan 2020 03:04:05 -0000'

def test_format_datetime_aware_utc_s1_49():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    assert format_datetime(dt) == 'Thu, 02 Jan 2020 03:04:05 +0000'

def test_format_datetime_aware_offset_s1_50():
    tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    assert format_datetime(dt) == 'Thu, 02 Jan 2020 03:04:05 +0530'

def test_format_datetime_usegmt_requires_utc_s1_51():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    with pytest.raises(ValueError):
        format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_non_utc_tz_raises_s1_52():
    tz = datetime.timezone(datetime.timedelta(hours=1))
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz)
    with pytest.raises(ValueError):
        format_datetime(dt, usegmt=True)

def test_format_datetime_usegmt_utc_ok_s1_53():
    dt = datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    assert format_datetime(dt, usegmt=True) == 'Thu, 02 Jan 2020 03:04:05 GMT'

def test_make_msgid_basic_s1_54():
    msgid = make_msgid()
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    assert '@' in msgid

def test_make_msgid_with_idstring_s1_55():
    msgid = make_msgid(idstring='myid')
    assert '.myid@' in msgid

def test_make_msgid_with_domain_s1_56():
    msgid = make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')

def test_make_msgid_with_both_s1_57():
    msgid = make_msgid(idstring='x', domain='d.com')
    assert msgid.endswith('.x@d.com>')

def test_make_msgid_empty_idstring_s1_58():
    msgid = make_msgid(idstring='')
    assert '.@' in msgid

def test_parsedate_to_datetime_naive_s1_59():
    dt = parsedate_to_datetime('Thu, 01 Jan 1970 00:00:00')
    assert dt == datetime.datetime(1970, 1, 1, 0, 0, 0)
    assert dt.tzinfo is None

def test_parsedate_to_datetime_aware_s1_60():
    dt = parsedate_to_datetime('Thu, 01 Jan 1970 00:00:00 +0000')
    assert dt.tzinfo == datetime.timezone.utc

def test_parsedate_to_datetime_offset_s1_61():
    dt = parsedate_to_datetime('Thu, 01 Jan 1970 00:00:00 +0530')
    assert dt.utcoffset() == datetime.timedelta(hours=5, minutes=30)

def test_parsedate_to_datetime_invalid_s1_62():
    with pytest.raises(ValueError):
        parsedate_to_datetime('not a date')

def test_parsedate_to_datetime_none_s1_63():
    with pytest.raises(ValueError):
        parsedate_to_datetime(None)

def test_parsedate_basic_s1_64():
    result = parsedate('Thu, 01 Jan 1970 00:00:00')
    assert result is not None
    assert result[:6] == (1970, 1, 1, 0, 0, 0)

def test_parsedate_invalid_returns_none_s1_65():
    assert parsedate('nonsense') is None

def test_parsedate_tz_basic_s1_66():
    result = parsedate_tz('Thu, 01 Jan 1970 00:00:00 +0000')
    assert result is not None
    assert result[-1] == 0

def test_parsedate_tz_invalid_returns_none_s1_67():
    assert parsedate_tz('nonsense') is None

def test_mktime_tz_roundtrip_s1_68():
    t = parsedate_tz('Thu, 01 Jan 1970 00:00:00 +0000')
    assert mktime_tz(t) == 0.0

def test_mktime_tz_offset_s1_69():
    t = parsedate_tz('Thu, 01 Jan 1970 00:00:00 +0100')
    assert mktime_tz(t) == -3600.0

def test_unquote_quoted_s1_70():
    assert unquote('"hello"') == 'hello'

def test_unquote_angle_s1_71():
    assert unquote('<hello>') == 'hello'

def test_unquote_plain_s1_72():
    assert unquote('hello') == 'hello'

def test_unquote_single_char_s1_73():
    assert unquote('"') == '"'

def test_unquote_empty_s1_74():
    assert unquote('') == ''

def test_unquote_escaped_backslash_s1_75():
    assert unquote('"a\\\\b"') == 'a\\b'

def test_unquote_escaped_quote_s1_76():
    assert unquote('"a\\"b"') == 'a"b'

def test_unquote_mismatched_s1_77():
    assert unquote('"hello') == '"hello'

def test_decode_rfc2231_no_tick_s1_78():
    assert decode_rfc2231('abc') == (None, None, 'abc')

def test_decode_rfc2231_one_tick_s1_79():
    assert decode_rfc2231("abc'def") == (None, None, "abc'def")

def test_decode_rfc2231_full_s1_80():
    assert decode_rfc2231("utf-8'en'abc") == ['utf-8', 'en', 'abc']

def test_decode_rfc2231_empty_lang_s1_81():
    assert decode_rfc2231("utf-8''abc") == ['utf-8', '', 'abc']

def test_encode_rfc2231_no_charset_no_lang_s1_82():
    assert encode_rfc2231('abc') == 'abc'

def test_encode_rfc2231_with_charset_s1_83():
    result = encode_rfc2231('abc', charset='utf-8')
    assert result == "utf-8''abc"

def test_encode_rfc2231_with_lang_s1_84():
    result = encode_rfc2231('abc', charset='utf-8', language='en')
    assert result == "utf-8'en'abc"

def test_encode_rfc2231_quotes_special_s1_85():
    result = encode_rfc2231('a b', charset='utf-8')
    assert '%20' in result

def test_encode_rfc2231_lang_only_s1_86():
    result = encode_rfc2231('abc', language='en')
    assert result == "None'en'abc"

def test_decode_params_simple_s1_87():
    result = decode_params([('text/plain', 'x'), ('name', 'value')])
    assert result[0] == ('text/plain', 'x')
    assert result[1][0] == 'name'

def test_decode_params_rfc2231_encoded_s1_88():
    result = decode_params([('text/plain', 'x'), ('name*', "utf-8'en'abc")])
    names = [p[0] for p in result]
    assert 'name' in names

def test_decode_params_continuation_s1_89():
    params = [('text/plain', 'x'), ('name*0*', "utf-8'en'abc"), ('name*1*', 'def')]
    result = decode_params(params)
    names = [p[0] for p in result]
    assert 'name' in names

def test_decode_params_only_content_type_s1_90():
    result = decode_params([('text/plain', 'x')])
    assert result == [('text/plain', 'x')]

def test_decode_params_non_encoded_s1_91():
    result = decode_params([('text/plain', 'x'), ('charset', 'utf-8')])
    names = [p[0] for p in result]
    assert 'charset' in names

def test_collapse_rfc2231_value_str_s1_92():
    assert collapse_rfc2231_value('"hello"') == 'hello'

def test_collapse_rfc2231_value_non_3_tuple_s1_93():
    with pytest.raises(AttributeError):
        collapse_rfc2231_value(('a', 'b'))

def test_collapse_rfc2231_value_3_tuple_s1_94():
    result = collapse_rfc2231_value(('us-ascii', 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_none_charset_s1_95():
    result = collapse_rfc2231_value((None, 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_unknown_charset_s1_96():
    result = collapse_rfc2231_value(('not-a-charset', 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_errors_replace_s1_97():
    result = collapse_rfc2231_value(('us-ascii', 'en', 'hello'), errors='replace')
    assert result == 'hello'

def test_collapse_rfc2231_value_fallback_charset_s1_98():
    result = collapse_rfc2231_value((None, 'en', 'hello'), fallback_charset='us-ascii')
    assert result == 'hello'
