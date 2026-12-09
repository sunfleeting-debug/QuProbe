# === Segment 0 ===
import datetime
import re
import time
import pytest
from email.utils import collapse_rfc2231_value, decode_params, decode_rfc2231, encode_rfc2231, formataddr, formatdate, format_datetime, getaddresses, make_msgid, mktime_tz, parseaddr, parsedate, parsedate_tz, parsedate_to_datetime, unquote

def test_formataddr_plain_ascii_s0_1_s0_1_s0_1_s0_1_s0_1():
    assert formataddr(('John Doe', 'john@example.com')) == 'John Doe <john@example.com>'

def test_formataddr_no_name_s0_2_s0_2_s0_2_s0_2_s0_2():
    assert formataddr(('', 'john@example.com')) == 'john@example.com'

def test_formataddr_quotes_special_chars_s0_3_s0_3_s0_3_s0_3_s0_3():
    result = formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_escapes_quotes_s0_4_s0_4_s0_4_s0_4_s0_4():
    result = formataddr(('John "Johnny" Doe', 'john@example.com'))
    assert result == '"John \\"Johnny\\" Doe" <john@example.com>'

def test_formataddr_non_ascii_uses_charset_s0_5_s0_5_s0_5_s0_5_s0_5():
    result = formataddr(('Jöhn Döe', 'john@example.com'))
    assert 'john@example.com' in result
    assert '=?utf-8?' in result

def test_parseaddr_simple_s0_6_s0_6_s0_6_s0_6_s0_6():
    assert parseaddr('John Doe <john@example.com>') == ('John Doe', 'john@example.com')

def test_parseaddr_bare_address_s0_7_s0_7_s0_7_s0_7_s0_7():
    assert parseaddr('john@example.com') == ('', 'john@example.com')

def test_parseaddr_quoted_name_s0_8_s0_8_s0_8_s0_8_s0_8():
    assert parseaddr('"Doe, John" <john@example.com>') == ('Doe, John', 'john@example.com')

def test_parseaddr_empty_s0_9_s0_9_s0_9_s0_9_s0_9():
    assert parseaddr('') == ('', '')

def test_parseaddr_non_string_returns_empty_s0_10_s0_10_s0_10_s0_10_s0_10():
    assert parseaddr(None) == ('', '')

def test_parseaddr_multiple_returns_empty_s0_11_s0_11_s0_11_s0_11_s0_11():
    assert parseaddr('a@b.com, c@d.com') == ('', '')

def test_parseaddr_strict_false_s0_12_s0_12_s0_12_s0_12_s0_12():
    assert parseaddr('John Doe <john@example.com>', strict=False) == ('John Doe', 'john@example.com')

def test_getaddresses_single_s0_13_s0_13_s0_13_s0_13_s0_13():
    assert getaddresses(['John Doe <john@example.com>']) == [('John Doe', 'john@example.com')]

def test_getaddresses_multiple_s0_14_s0_14_s0_14_s0_14_s0_14():
    result = getaddresses(['a@b.com, c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_multiple_fields_s0_15_s0_15_s0_15_s0_15_s0_15():
    result = getaddresses(['a@b.com', 'c@d.com'])
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_getaddresses_strict_false_s0_16_s0_16_s0_16_s0_16_s0_16():
    result = getaddresses(['a@b.com, c@d.com'], strict=False)
    assert result == [('', 'a@b.com'), ('', 'c@d.com')]

def test_formatdate_known_timestamp_s0_17_s0_17_s0_17_s0_17_s0_17():
    result = formatdate(978307200, usegmt=True)
    assert result == 'Mon, 01 Jan 2001 00:00:00 GMT'

def test_formatdate_naive_zone_s0_18_s0_18_s0_18_s0_18_s0_18():
    result = formatdate(978307200)
    assert result == 'Mon, 01 Jan 2001 00:00:00 -0000'

def test_formatdate_localtime_s0_19_s0_19_s0_19_s0_19_s0_19():
    result = formatdate(978307200, localtime=True)
    assert result.endswith('GMT') is False
    assert re.search('[+-]\\d{4}$', result)

def test_format_datetime_naive_s0_20_s0_20_s0_20_s0_20_s0_20():
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0)
    assert format_datetime(dt) == 'Mon, 01 Jan 2001 00:00:00 -0000'

def test_format_datetime_utc_usegmt_s0_21_s0_21_s0_21_s0_21_s0_21():
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    assert format_datetime(dt, usegmt=True) == 'Mon, 01 Jan 2001 00:00:00 GMT'

def test_format_datetime_usegmt_requires_utc_s0_22_s0_22_s0_22_s0_22_s0_22():
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0)
    with pytest.raises(ValueError):
        format_datetime(dt, usegmt=True)

def test_format_datetime_with_offset_s0_23_s0_23_s0_23_s0_23_s0_23():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2001, 1, 1, 0, 0, 0, tzinfo=tz)
    assert format_datetime(dt) == 'Mon, 01 Jan 2001 00:00:00 -0500'

def test_make_msgid_format_s0_24_s0_24_s0_24_s0_24_s0_24():
    msgid = make_msgid()
    assert msgid.startswith('<')
    assert msgid.endswith('>')
    assert '@' in msgid

def test_make_msgid_idstring_s0_25_s0_25_s0_25_s0_25_s0_25():
    msgid = make_msgid(idstring='myid')
    assert '.myid@' in msgid

def test_make_msgid_domain_s0_26_s0_26_s0_26_s0_26_s0_26():
    msgid = make_msgid(domain='example.com')
    assert msgid.endswith('@example.com>')

def test_parsedate_basic_s0_27_s0_27_s0_27_s0_27_s0_27():
    result = parsedate('Mon, 01 Jan 2001 00:00:00 GMT')
    assert result[:6] == (2001, 1, 1, 0, 0, 0)

def test_parsedate_tz_basic_s0_28_s0_28_s0_28_s0_28_s0_28():
    result = parsedate_tz('Mon, 01 Jan 2001 00:00:00 GMT')
    assert result[:6] == (2001, 1, 1, 0, 0, 0)
    assert result[9] == 0

def test_parsedate_tz_offset_s0_29_s0_29_s0_29_s0_29_s0_29():
    result = parsedate_tz('Mon, 01 Jan 2001 00:00:00 -0500')
    assert result[9] == -5 * 3600

def test_parsedate_to_datetime_naive_s0_30_s0_30_s0_30_s0_30_s0_30():
    dt = parsedate_to_datetime('Mon, 01 Jan 2001 00:00:00 -0000')
    assert dt == datetime.datetime(2001, 1, 1, 0, 0, 0)

def test_parsedate_to_datetime_aware_s0_31_s0_31_s0_31_s0_31_s0_31():
    dt = parsedate_to_datetime('Mon, 01 Jan 2001 00:00:00 +0000')
    assert dt.tzinfo is not None
    assert dt.utcoffset() == datetime.timedelta(0)

def test_parsedate_to_datetime_invalid_s0_32_s0_32_s0_32_s0_32_s0_32():
    with pytest.raises(ValueError):
        parsedate_to_datetime('not a date')

def test_mktime_tz_utc_s0_33_s0_33_s0_33_s0_33_s0_33():
    parsed = parsedate_tz('Mon, 01 Jan 2001 00:00:00 +0000')
    assert mktime_tz(parsed) == 978307200

def test_mktime_tz_offset_s0_34_s0_34_s0_34_s0_34_s0_34():
    parsed = parsedate_tz('Mon, 01 Jan 2001 00:00:00 -0500')
    assert mktime_tz(parsed) == 978307200 + 5 * 3600

def test_unquote_double_quotes_s0_35_s0_35_s0_35_s0_35_s0_35():
    assert unquote('"hello"') == 'hello'

def test_unquote_angle_brackets_s0_36_s0_36_s0_36_s0_36_s0_36():
    assert unquote('<hello>') == 'hello'

def test_unquote_escaped_quotes_s0_37_s0_37_s0_37_s0_37_s0_37():
    assert unquote('"he said \\"hi\\""') == 'he said "hi"'

def test_unquote_no_quotes_s0_38_s0_38_s0_38_s0_38_s0_38():
    assert unquote('hello') == 'hello'

def test_unquote_single_char_s0_39_s0_39_s0_39_s0_39_s0_39():
    assert unquote('"') == '"'

def test_decode_rfc2231_full_s0_40_s0_40_s0_40_s0_40_s0_40():
    assert decode_rfc2231("utf-8'en'hello") == ['utf-8', 'en', 'hello']

def test_decode_rfc2231_no_charset_s0_41_s0_41_s0_41_s0_41_s0_41():
    assert decode_rfc2231('hello') == (None, None, 'hello')

def test_encode_rfc2231_plain_s0_42_s0_42_s0_42_s0_42_s0_42():
    assert encode_rfc2231('hello') == 'hello'

def test_encode_rfc2231_with_charset_s0_43_s0_43_s0_43_s0_43_s0_43():
    result = encode_rfc2231('hello', charset='utf-8')
    assert result == "utf-8''hello"

def test_encode_rfc2231_with_language_s0_44_s0_44_s0_44_s0_44_s0_44():
    result = encode_rfc2231('hello', charset='utf-8', language='en')
    assert result == "utf-8'en'hello"

def test_encode_rfc2231_quotes_special_s0_45_s0_45_s0_45_s0_45_s0_45():
    result = encode_rfc2231('a b', charset='utf-8')
    assert result == "utf-8''a%20b"

def test_decode_params_simple_s0_46_s0_46_s0_46_s0_46_s0_46():
    result = decode_params([('text/plain', ''), ('charset', 'utf-8')])
    assert result[0] == ('text/plain', '')
    assert ('charset', '"utf-8"') in result

def test_decode_params_rfc2231_continuation_s0_47_s0_47_s0_47_s0_47_s0_47():
    params = [('text/plain', ''), ('name*0', "utf-8'en'hello"), ('name*1', 'world')]
    result = decode_params(params)
    names = [p[0] for p in result]
    assert 'name' in names

def test_decode_params_extended_s0_48_s0_48_s0_48_s0_48_s0_48():
    params = [('text/plain', ''), ('name*', "utf-8'en'hello")]
    result = decode_params(params)
    name_entry = [p for p in result if p[0] == 'name'][0]
    assert name_entry[1][0] == 'utf-8'
    assert name_entry[1][1] == 'en'

def test_collapse_rfc2231_value_plain_s0_49_s0_49_s0_49_s0_49_s0_49():
    assert collapse_rfc2231_value('"hello"') == 'hello'

def test_collapse_rfc2231_value_tuple_s0_50_s0_50_s0_50_s0_50_s0_50():
    result = collapse_rfc2231_value(('utf-8', 'en', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_none_charset_s0_51_s0_51_s0_51_s0_51_s0_51():
    result = collapse_rfc2231_value((None, '', 'hello'))
    assert result == 'hello'

def test_collapse_rfc2231_value_unknown_charset_s0_52_s0_52_s0_52_s0_52_s0_52():
    result = collapse_rfc2231_value(('not-a-charset', '', 'hello'))
    assert result == 'hello'
import datetime
import re
import time
import warnings
import pytest
from email import utils

def test_formataddr_empty_name_returns_address_only_s1_1_s0_53_s0_53_s0_53_s0_53():
    assert utils.formataddr(('', 'user@example.com')) == 'user@example.com'

def test_formataddr_quotes_special_characters_s1_2_s0_54_s0_54_s0_54_s0_54():
    result = utils.formataddr(('Doe, John', 'john@example.com'))
    assert result == '"Doe, John" <john@example.com>'

def test_formataddr_escapes_quotes_and_backslashes_s1_3_s0_55_s0_55_s0_55_s0_55():
    result = utils.formataddr(('He said "hi" \\ there', 'x@y.com'))
    assert result.startswith('"')
    assert result.endswith(' <x@y.com>')
    assert '\\"' in result
    assert '\\\\' in result

def test_formataddr_non_ascii_uses_charset_s1_4_s0_56_s0_56_s0_56_s0_56():
    result = utils.formataddr(('José', 'jose@example.com'))
    assert 'jose@example.com' in result
    assert 'José' not in result

def test_formataddr_non_ascii_with_explicit_charset_object_s1_5_s0_57_s0_57_s0_57_s0_57():
    from email.charset import Charset
    cs = Charset('utf-8')
    result = utils.formataddr(('José', 'jose@example.com'), charset=cs)
    assert 'jose@example.com' in result

def test_formataddr_non_ascii_address_raises_s1_6_s0_58_s0_58_s0_58_s0_58():
    with pytest.raises(UnicodeEncodeError):
        utils.formataddr(('name', 'josé@example.com'))

def test_parseaddr_non_string_returns_empty_s1_7_s0_59_s0_59_s0_59_s0_59():
    assert utils.parseaddr(12345) == ('', '')
    assert utils.parseaddr(None) == ('', '')

def test_parseaddr_list_input_uses_first_element_s1_8_s0_60_s0_60_s0_60_s0_60():
    assert utils.parseaddr(['a@b.com', 'c@d.com']) == ('', 'a@b.com')

def test_parseaddr_multiple_addresses_returns_empty_s1_9_s0_61_s0_61_s0_61_s0_61():
    assert utils.parseaddr('a@b.com, c@d.com') == ('', '')

def test_parseaddr_unbalanced_parenthesis_returns_empty_s1_10_s0_62_s0_62_s0_62_s0_62():
    assert utils.parseaddr('(unbalanced <a@b.com>') == ('', '')

def test_parseaddr_bracket_in_address_returns_empty_s1_11_s0_63_s0_63_s0_63_s0_63():
    assert utils.parseaddr('name <a[b@c.com>') == ('', '')

def test_parseaddr_strict_false_returns_first_s1_12_s0_64_s0_64_s0_64_s0_64():
    result = utils.parseaddr('a@b.com, c@d.com', strict=False)
    assert result == ('', 'a@b.com')

def test_parseaddr_strict_false_empty_s1_13_s0_65_s0_65_s0_65_s0_65():
    assert utils.parseaddr('', strict=False) == ('', '')

def test_getaddresses_strict_false_returns_all_s1_14_s0_66_s0_66_s0_66_s0_66():
    result = utils.getaddresses(['a@b.com, c@d.com'], strict=False)
    assert ('', 'a@b.com') in result
    assert ('', 'c@d.com') in result

def test_getaddresses_unbalanced_parens_returns_empty_pair_s1_15_s0_67_s0_67_s0_67_s0_67():
    result = utils.getaddresses(['(bad <a@b.com>'])
    assert result == [('', '')]

def test_getaddresses_bracket_address_returns_empty_pair_s1_16_s0_68_s0_68_s0_68_s0_68():
    result = utils.getaddresses(['name <a[b@c.com>'])
    assert result == [('', '')]

def test_getaddresses_quoted_comma_not_split_s1_17_s0_69_s0_69_s0_69_s0_69():
    result = utils.getaddresses(['"Doe, John" <john@example.com>'])
    assert result == [('Doe, John', 'john@example.com')]

def test_formatdate_usegmt_with_naive_timeval_s1_18_s0_70_s0_70_s0_70_s0_70():
    result = utils.formatdate(0, usegmt=True)
    assert result.endswith('GMT')
    assert result.startswith('Thu, 01 Jan 1970')

def test_formatdate_localtime_disables_usegmt_s1_19_s0_71_s0_71_s0_71_s0_71():
    result = utils.formatdate(0, localtime=True, usegmt=True)
    assert not result.endswith('GMT')

def test_format_datetime_usegmt_requires_utc_s1_20_s0_72_s0_72_s0_72_s0_72():
    naive = datetime.datetime(2020, 1, 1, 12, 0, 0)
    with pytest.raises(ValueError):
        utils.format_datetime(naive, usegmt=True)

def test_format_datetime_usegmt_with_non_utc_tz_raises_s1_21_s0_73_s0_73_s0_73_s0_73():
    tz = datetime.timezone(datetime.timedelta(hours=5))
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    with pytest.raises(ValueError):
        utils.format_datetime(dt, usegmt=True)

def test_format_datetime_naive_uses_neg_zero_zone_s1_22_s0_74_s0_74_s0_74_s0_74():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0)
    result = utils.format_datetime(dt)
    assert result.endswith('-0000')

def test_format_datetime_utc_aware_uses_gmt_s1_23_s0_75_s0_75_s0_75_s0_75():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    result = utils.format_datetime(dt, usegmt=True)
    assert result.endswith('GMT')

def test_format_datetime_non_utc_aware_uses_offset_s1_24_s0_76_s0_76_s0_76_s0_76():
    tz = datetime.timezone(datetime.timedelta(hours=-5))
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    result = utils.format_datetime(dt)
    assert result.endswith('-0500')

def test_make_msgid_with_idstring_and_domain_s1_25_s0_77_s0_77_s0_77_s0_77():
    result = utils.make_msgid(idstring='abc', domain='example.com')
    assert result.startswith('<')
    assert result.endswith('@example.com>')
    assert '.abc@' in result

def test_make_msgid_default_domain_contains_at_s1_26_s0_78_s0_78_s0_78_s0_78():
    result = utils.make_msgid()
    assert result.startswith('<')
    assert result.endswith('>')
    assert '@' in result

def test_parsedate_to_datetime_invalid_raises_s1_27_s0_79_s0_79_s0_79_s0_79():
    with pytest.raises(ValueError):
        utils.parsedate_to_datetime('not a date')

def test_parsedate_to_datetime_naive_when_no_tz_s1_28_s0_80_s0_80_s0_80_s0_80():
    dt = utils.parsedate_to_datetime('01 Jan 2020 12:00:00')
    assert dt.tzinfo is None
    assert dt.year == 2020

def test_parsedate_to_datetime_with_tz_s1_29_s0_81_s0_81_s0_81_s0_81():
    dt = utils.parsedate_to_datetime('01 Jan 2020 12:00:00 +0000')
    assert dt.tzinfo is not None
    assert dt.utcoffset() == datetime.timedelta(0)

def test_unquote_short_string_unchanged_s1_30_s0_82_s0_82_s0_82_s0_82():
    assert utils.unquote('"') == '"'
    assert utils.unquote('') == ''

def test_unquote_angle_brackets_s1_31_s0_83_s0_83_s0_83_s0_83():
    assert utils.unquote('<abc>') == 'abc'

def test_unquote_escaped_quotes_s1_32_s0_84_s0_84_s0_84_s0_84():
    assert utils.unquote('"a\\"b"') == 'a"b'

def test_unquote_escaped_backslash_s1_33_s0_85_s0_85_s0_85_s0_85():
    assert utils.unquote('"a\\\\b"') == 'a\\b'

def test_unquote_no_quotes_unchanged_s1_34_s0_86_s0_86_s0_86_s0_86():
    assert utils.unquote('plain') == 'plain'

def test_decode_rfc2231_no_ticks_returns_none_none_s1_35_s0_87_s0_87_s0_87_s0_87():
    assert utils.decode_rfc2231('plain') == (None, None, 'plain')

def test_decode_rfc2231_full_s1_36_s0_88_s0_88_s0_88_s0_88():
    assert utils.decode_rfc2231("utf-8'en'hello") == ['utf-8', 'en', 'hello']

def test_encode_rfc2231_no_charset_no_language_s1_37_s0_89_s0_89_s0_89_s0_89():
    assert utils.encode_rfc2231('abc') == 'abc'

def test_encode_rfc2231_with_charset_only_s1_38_s0_90_s0_90_s0_90_s0_90():
    result = utils.encode_rfc2231('abc', charset='utf-8')
    assert result == "utf-8''abc"

def test_encode_rfc2231_with_charset_and_language_s1_39_s0_91_s0_91_s0_91_s0_91():
    result = utils.encode_rfc2231('abc', charset='utf-8', language='en')
    assert result == "utf-8'en'abc"

def test_encode_rfc2231_quotes_special_chars_s1_40_s0_92_s0_92_s0_92_s0_92():
    result = utils.encode_rfc2231('a b', charset='utf-8')
    assert 'a%20b' in result

def test_decode_params_simple_s1_41_s0_93_s0_93_s0_93_s0_93():
    result = utils.decode_params([('text/plain', ''), ('charset', 'utf-8')])
    assert result[0] == ('text/plain', '')
    assert ('charset', '"utf-8"') in result

def test_decode_params_continuation_s1_42_s0_94_s0_94_s0_94_s0_94():
    params = [('text/plain', ''), ('name*0', 'foo'), ('name*1', 'bar')]
    result = utils.decode_params(params)
    assert ('name', '"foobar"') in result

def test_decode_params_extended_continuation_s1_43_s0_95_s0_95_s0_95_s0_95():
    params = [('text/plain', ''), ('name*0*', "utf-8'en'foo"), ('name*1*', 'bar')]
    result = utils.decode_params(params)
    found = [v for k, v in result if k == 'name']
    assert found
    assert isinstance(found[0], tuple)
    assert len(found[0]) == 3

def test_decode_params_encoded_single_s1_44_s0_96_s0_96_s0_96_s0_96():
    params = [('text/plain', ''), ('name*', "utf-8'en'hello")]
    result = utils.decode_params(params)
    found = [v for k, v in result if k == 'name']
    assert found
    assert isinstance(found[0], tuple)

def test_collapse_rfc2231_value_non_tuple_s1_45_s0_97_s0_97_s0_97_s0_97():
    assert utils.collapse_rfc2231_value('"abc"') == 'abc'

def test_collapse_rfc2231_value_none_charset_uses_fallback_s1_46_s0_98_s0_98_s0_98_s0_98():
    result = utils.collapse_rfc2231_value((None, '', 'abc'))
    assert result == 'abc'

def test_collapse_rfc2231_value_unknown_charset_returns_unquoted_s1_47_s0_99_s0_99_s0_99_s0_99():
    result = utils.collapse_rfc2231_value(('no-such-charset', '', 'abc'))
    assert result == 'abc'

def test_localtime_returns_aware_datetime_s1_48_s0_100_s0_100_s0_100_s0_100():
    result = utils.localtime()
    assert result.tzinfo is not None

def test_localtime_with_naive_dt_s1_49_s0_101_s0_101_s0_101_s0_101():
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0)
    result = utils.localtime(dt)
    assert result.tzinfo is not None

def test_localtime_isdst_deprecated_s1_50_s0_102_s0_102_s0_102_s0_102():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = utils.localtime(isdst=0)
    assert result.tzinfo is not None

def test_has_surrogates_false_for_ascii_s1_51_s0_103_s0_103_s0_103_s0_103():
    assert utils._has_surrogates('abc') is False

def test_has_surrogates_true_for_surrogate_s1_52_s0_104_s0_104_s0_104_s0_104():
    assert utils._has_surrogates('\udcff') is True

def test_sanitize_replaces_surrogates_s1_53_s0_105_s0_105_s0_105_s0_105():
    result = utils._sanitize('a\udcffb')
    assert '\udcff' not in result
    assert result.startswith('a')
    assert result.endswith('b')

def test_check_parenthesis_balanced_s1_54_s0_106_s0_106_s0_106_s0_106():
    assert utils._check_parenthesis('(a)') is True

def test_check_parenthesis_unbalanced_close_s1_55_s0_107_s0_107_s0_107_s0_107():
    assert utils._check_parenthesis(')') is False

def test_check_parenthesis_unbalanced_open_s1_56_s0_108_s0_108_s0_108_s0_108():
    assert utils._check_parenthesis('(') is False

def test_check_parenthesis_ignores_quoted_s1_57_s0_109_s0_109_s0_109_s0_109():
    assert utils._check_parenthesis('"("') is True

def test_strip_quoted_realnames_no_quotes_s1_58_s0_110_s0_110_s0_110_s0_110():
    assert utils._strip_quoted_realnames('abc') == 'abc'

def test_strip_quoted_realnames_removes_quoted_s1_59_s0_111_s0_111_s0_111_s0_111():
    assert utils._strip_quoted_realnames('a"b"c') == 'ac'

def test_strip_quoted_realnames_escaped_quote_s1_60_s0_112_s0_112_s0_112_s0_112():
    result = utils._strip_quoted_realnames('"a\\"b"c')
    assert result == 'c'
import re
import email.utils as utils

def test_make_msgid_field_order_pid_before_randint_s1_1_s0_113_s0_113_s0_113():
    msgid = utils.make_msgid()
    assert msgid.startswith('<') and msgid.endswith('>')
    local = msgid[1:-1].split('@', 1)[0]
    parts = local.split('.')
    assert len(parts) >= 3
    timeval, pid, randint = (parts[0], parts[1], parts[2])
    assert timeval.isdigit()
    assert pid.isdigit()
    assert randint.isdigit()
    assert int(pid) < int(randint)

def test_make_msgid_pid_matches_os_getpid_s1_2_s0_114_s0_114_s0_114():
    import os
    msgid = utils.make_msgid()
    local = msgid[1:-1].split('@', 1)[0]
    parts = local.split('.')
    assert parts[1] == str(os.getpid())
import datetime
import email.utils as utils

def test_localtime_naive_dt_uses_local_timezone_not_utc_s1_1_s0_115_s0_115():
    dt = datetime.datetime(2020, 6, 15, 12, 0, 0)
    result = utils.localtime(dt)
    local_offset = datetime.datetime.now().astimezone().utcoffset()
    assert result.utcoffset() == local_offset

def test_localtime_aware_dt_converts_to_local_not_utc_s1_2_s0_116_s0_116():
    aware = datetime.datetime(2020, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc)
    result = utils.localtime(aware)
    local_offset = datetime.datetime.now().astimezone().utcoffset()
    assert result.utcoffset() == local_offset
import datetime
import email.utils as utils

def test_format_datetime_negative_offset_preserves_sign_and_digits_s1_1_s0_117():
    tz = datetime.timezone(datetime.timedelta(hours=-7))
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    result = utils.format_datetime(dt)
    assert result.endswith('-0700')

def test_format_datetime_offset_with_nonpalindromic_minutes_s1_2_s0_118():
    tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    result = utils.format_datetime(dt)
    assert result.endswith('+0530')

def test_format_datetime_negative_offset_with_nonpalindromic_minutes_s1_3_s0_119():
    tz = datetime.timezone(datetime.timedelta(hours=-3, minutes=-30))
    dt = datetime.datetime(2020, 1, 1, 12, 0, 0, tzinfo=tz)
    result = utils.format_datetime(dt)
    assert result.endswith('-0330')

# === Segment 1 ===
import datetime
import email.utils as utils

def test_parsedate_to_datetime_positive_offset_east_of_utc_s1_1():
    dt = utils.parsedate_to_datetime('Mon, 15 Jun 2020 12:00:00 +0200')
    assert dt.utcoffset() == datetime.timedelta(hours=2)
    assert dt == datetime.datetime(2020, 6, 15, 12, 0, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))

def test_parsedate_to_datetime_negative_offset_west_of_utc_s1_2():
    dt = utils.parsedate_to_datetime('Mon, 15 Jun 2020 12:00:00 -0500')
    assert dt.utcoffset() == datetime.timedelta(hours=-5)
    assert dt == datetime.datetime(2020, 6, 15, 12, 0, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))

def test_parsedate_to_datetime_utc_offset_zero_s1_3():
    dt = utils.parsedate_to_datetime('Mon, 15 Jun 2020 12:00:00 +0000')
    assert dt.utcoffset() == datetime.timedelta(0)
