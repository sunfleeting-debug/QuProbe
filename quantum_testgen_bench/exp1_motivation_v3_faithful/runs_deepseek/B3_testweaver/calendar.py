# === Segment 0 ===
import sys
import datetime
import pytest
from calendar import main, TextCalendar, HTMLCalendar, LocaleTextCalendar, LocaleHTMLCalendar, IllegalMonthError

def test_main_text_default_year_s0_1(monkeypatch, capsys):
    """Test main with no arguments (defaults to current year, text output)."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    main([])
    assert 'output' in captured
    assert str(datetime.date.today().year) in captured['output']

def test_main_text_specific_year_s0_2(monkeypatch, capsys):
    """Test main with a specific year."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    main(['2020'])
    assert '2020' in captured['output']

def test_main_text_specific_year_month_s0_3(monkeypatch, capsys):
    """Test main with a specific year and month."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    main(['2020', '6'])
    assert 'June' in captured['output']
    assert '2020' in captured['output']

def test_main_text_width_lines_s0_4(monkeypatch, capsys):
    """Test main with width and lines options."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    main(['-w', '4', '-l', '2', '2020'])
    assert '2020' in captured['output']

def test_main_text_spacing_months_s0_5(monkeypatch, capsys):
    """Test main with spacing and months options."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    main(['-s', '3', '-m', '2', '2020'])
    assert '2020' in captured['output']

def test_main_text_first_weekday_s0_6(monkeypatch, capsys):
    """Test main with first-weekday option."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    main(['-f', '6', '2020'])
    assert '2020' in captured['output']

def test_main_html_default_year_s0_7(monkeypatch, capsys):
    """Test main with html type and no year."""
    captured = {}

    def fake_write(b):
        captured['output'] = b
    monkeypatch.setattr(sys.stdout.buffer, 'write', fake_write)
    main(['-t', 'html'])
    assert 'output' in captured
    assert b'<html' in captured['output'] or b'<!DOCTYPE' in captured['output']

def test_main_html_specific_year_s0_8(monkeypatch, capsys):
    """Test main with html type and specific year."""
    captured = {}

    def fake_write(b):
        captured['output'] = b
    monkeypatch.setattr(sys.stdout.buffer, 'write', fake_write)
    main(['-t', 'html', '2020'])
    assert b'2020' in captured['output']

def test_main_html_css_option_s0_9(monkeypatch, capsys):
    """Test main with html type and custom CSS."""
    captured = {}

    def fake_write(b):
        captured['output'] = b
    monkeypatch.setattr(sys.stdout.buffer, 'write', fake_write)
    main(['-t', 'html', '-c', 'custom.css', '2020'])
    assert b'2020' in captured['output']

def test_main_invalid_month_s0_10(monkeypatch, capsys):
    """Test main with an invalid month raises IllegalMonthError."""
    captured = {}

    def fake_write(s):
        captured['output'] = s
    monkeypatch.setattr(sys.stdout, 'write', fake_write)
    with pytest.raises(IllegalMonthError):
        main(['2020', '13'])

# === Segment 1 ===
import sys
import calendar
from calendar import HTMLCalendar

def test_formatyearpage_returns_bytes_s1_1():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023)
    assert isinstance(result, bytes)

def test_formatyearpage_default_encoding_s1_2():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023)
    default_encoding = sys.getdefaultencoding()
    assert result.decode(default_encoding)

def test_formatyearpage_contains_year_title_s1_3():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023)
    text = result.decode('utf-8')
    assert '<title>Calendar for 2023</title>' in text

def test_formatyearpage_contains_xml_declaration_s1_4():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert text.startswith('<?xml version="1.0" encoding="utf-8"?>')

def test_formatyearpage_contains_doctype_s1_5():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN"' in text

def test_formatyearpage_contains_html_structure_s1_6():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert '<html>' in text
    assert '</html>' in text
    assert '<head>' in text
    assert '</head>' in text
    assert '<body>' in text
    assert '</body>' in text

def test_formatyearpage_contains_meta_charset_s1_7():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert '<meta http-equiv="Content-Type" content="text/html; charset=utf-8" />' in text

def test_formatyearpage_default_css_s1_8():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert '<link rel="stylesheet" type="text/css" href="calendar.css" />' in text

def test_formatyearpage_custom_css_s1_9():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, css='style.css', encoding='utf-8')
    text = result.decode('utf-8')
    assert '<link rel="stylesheet" type="text/css" href="style.css" />' in text

def test_formatyearpage_css_none_s1_10():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, css=None, encoding='utf-8')
    text = result.decode('utf-8')
    assert '<link rel="stylesheet"' not in text

def test_formatyearpage_custom_encoding_s1_11():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='ascii')
    text = result.decode('ascii')
    assert 'charset=ascii' in text
    assert 'encoding="ascii"' in text

def test_formatyearpage_width_parameter_s1_12():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, width=4, encoding='utf-8')
    text = result.decode('utf-8')
    assert '<title>Calendar for 2023</title>' in text
    assert '<body>' in text

def test_formatyearpage_contains_year_calendar_s1_13():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert 'January' in text
    assert 'December' in text

def test_formatyearpage_encoding_none_uses_default_s1_14():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding=None)
    default_encoding = sys.getdefaultencoding()
    text = result.decode(default_encoding)
    assert 'charset=%s' % default_encoding in text

def test_formatyearpage_returns_complete_page_s1_15():
    cal = HTMLCalendar()
    result = cal.formatyearpage(2023, encoding='utf-8')
    text = result.decode('utf-8')
    assert text.index('<?xml') < text.index('<!DOCTYPE')
    assert text.index('<!DOCTYPE') < text.index('<html>')
    assert text.index('<html>') < text.index('<head>')
    assert text.index('<head>') < text.index('<body>')
    assert text.index('<body>') < text.index('</body>')
    assert text.index('</body>') < text.index('</html>')

def test_formatyearpage_different_years_s1_16():
    cal = HTMLCalendar()
    for year in (1900, 2000, 2024, 2100):
        result = cal.formatyearpage(year, encoding='utf-8')
        text = result.decode('utf-8')
        assert '<title>Calendar for %d</title>' % year in text

# === Segment 2 ===
import calendar
from calendar import Calendar, monthrange, _prevmonth, _nextmonth, _monthlen

def test_itermonthdays3_normal_s2_1():
    cal = Calendar()
    result = list(cal.itermonthdays3(2023, 6))
    assert len(result) == 3 + 30 + 2
    assert result[0] == (2023, 5, 29)
    assert result[1] == (2023, 5, 30)
    assert result[2] == (2023, 5, 31)
    assert result[3] == (2023, 6, 1)
    assert result[3 + 29] == (2023, 6, 30)
    assert result[-2] == (2023, 7, 1)
    assert result[-1] == (2023, 7, 2)

def test_itermonthdays3_firstweekday_sunday_s2_2():
    cal = Calendar(firstweekday=6)
    result = list(cal.itermonthdays3(2023, 6))
    assert len(result) == 4 + 30 + 1
    assert result[0] == (2023, 5, 28)
    assert result[1] == (2023, 5, 29)
    assert result[2] == (2023, 5, 30)
    assert result[3] == (2023, 5, 31)
    assert result[4] == (2023, 6, 1)
    assert result[-1] == (2023, 7, 1)

def test_itermonthdays3_february_leap_s2_3():
    cal = Calendar()
    result = list(cal.itermonthdays3(2024, 2))
    assert len(result) == 3 + 29 + 3
    assert result[0] == (2024, 1, 29)
    assert result[1] == (2024, 1, 30)
    assert result[2] == (2024, 1, 31)
    assert result[3] == (2024, 2, 1)
    assert result[3 + 28] == (2024, 2, 29)
    assert result[-3] == (2024, 3, 1)
    assert result[-2] == (2024, 3, 2)
    assert result[-1] == (2024, 3, 3)

def test_itermonthdays3_february_non_leap_s2_4():
    cal = Calendar()
    result = list(cal.itermonthdays3(2023, 2))
    assert len(result) == 2 + 28 + 5
    assert result[0] == (2023, 1, 30)
    assert result[1] == (2023, 1, 31)
    assert result[2] == (2023, 2, 1)
    assert result[2 + 27] == (2023, 2, 28)
    assert result[-5] == (2023, 3, 1)
    assert result[-1] == (2023, 3, 5)

def test_itermonthdays3_year_boundary_s2_5():
    cal = Calendar()
    result = list(cal.itermonthdays3(2023, 1))
    assert len(result) == 6 + 31 + 5
    assert result[0] == (2022, 12, 26)
    assert result[5] == (2022, 12, 31)
    assert result[6] == (2023, 1, 1)
    assert result[6 + 30] == (2023, 1, 31)
    assert result[-5] == (2023, 2, 1)
    assert result[-1] == (2023, 2, 5)

def test_itermonthdays3_december_boundary_s2_6():
    cal = Calendar()
    result = list(cal.itermonthdays3(2023, 12))
    assert len(result) == 4 + 31 + 0
    assert result[0] == (2023, 11, 27)
    assert result[3] == (2023, 11, 30)
    assert result[4] == (2023, 12, 1)
    assert result[-1] == (2023, 12, 31)

def test_itermonthdays3_no_leading_or_trailing_s2_7():
    cal = Calendar()
    result = list(cal.itermonthdays3(2021, 2))
    assert len(result) == 28
    assert result[0] == (2021, 2, 1)
    assert result[-1] == (2021, 2, 28)

def test_itermonthdays3_returns_generator_s2_8():
    cal = Calendar()
    gen = cal.itermonthdays3(2023, 6)
    assert hasattr(gen, '__next__')
    first = next(gen)
    assert first == (2023, 5, 29)

def test_itermonthdays3_all_tuples_of_ints_s2_9():
    cal = Calendar()
    for tup in cal.itermonthdays3(2023, 6):
        assert isinstance(tup, tuple)
        assert len(tup) == 3
        for val in tup:
            assert isinstance(val, int)

def test_itermonthdays3_consistency_with_monthrange_s2_10():
    cal = Calendar()
    for year in (2020, 2021, 2022, 2023, 2024):
        for month in range(1, 13):
            result = list(cal.itermonthdays3(year, month))
            _, ndays = monthrange(year, month)
            target_days = [(year, month, d) for d in range(1, ndays + 1)]
            for td in target_days:
                assert td in result
            assert len(result) % 7 == 0
            for i in range(1, len(result)):
                y0, m0, d0 = result[i - 1]
                y1, m1, d1 = result[i]
                if d0 == _monthlen(y0, m0):
                    ny, nm = _nextmonth(y0, m0)
                    nd = 1
                else:
                    ny, nm, nd = (y0, m0, d0 + 1)
                assert (y1, m1, d1) == (ny, nm, nd)

# === Segment 3 ===
import calendar
from calendar import LocaleTextCalendar, TextCalendar
import locale
import pytest

def test_init_default_locale_s3_1():
    """Test that LocaleTextCalendar initializes with a default locale."""
    cal = LocaleTextCalendar()
    assert cal.locale is not None
    assert isinstance(cal.locale, str)
    assert cal.firstweekday == 0

def test_init_with_locale_s3_2():
    """Test that LocaleTextCalendar stores the provided locale."""
    cal = LocaleTextCalendar(locale='C')
    assert cal.locale == 'C'

def test_init_with_firstweekday_s3_3():
    """Test that firstweekday is passed through to TextCalendar."""
    cal = LocaleTextCalendar(firstweekday=6, locale='C')
    assert cal.firstweekday == 6

def test_formatweekday_returns_string_s3_4():
    """Test formatweekday returns a string of the requested width."""
    cal = LocaleTextCalendar(locale='C')
    for day in range(7):
        result = cal.formatweekday(day, 3)
        assert isinstance(result, str)
        assert len(result) == 3

def test_formatweekday_width_10_s3_5():
    """Test formatweekday with a wider width."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatweekday(0, 10)
    assert isinstance(result, str)
    assert len(result) == 10

def test_formatweekday_matches_textcalendar_in_C_locale_s3_6():
    """In the C locale, LocaleTextCalendar should match TextCalendar."""
    cal_locale = LocaleTextCalendar(locale='C')
    cal_text = TextCalendar()
    for day in range(7):
        assert cal_locale.formatweekday(day, 9) == cal_text.formatweekday(day, 9)

def test_formatmonthname_returns_string_s3_7():
    """Test formatmonthname returns a string of the requested width."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatmonthname(2023, 1, 20)
    assert isinstance(result, str)
    assert len(result) == 20

def test_formatmonthname_withyear_false_s3_8():
    """Test formatmonthname with withyear=False."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatmonthname(2023, 1, 20, withyear=False)
    assert isinstance(result, str)
    assert len(result) == 20

def test_formatmonthname_matches_textcalendar_in_C_locale_s3_9():
    """In the C locale, formatmonthname should match TextCalendar."""
    cal_locale = LocaleTextCalendar(locale='C')
    cal_text = TextCalendar()
    for month in range(1, 13):
        assert cal_locale.formatmonthname(2023, month, 20) == cal_text.formatmonthname(2023, month, 20)

def test_formatmonthname_contains_year_when_withyear_s3_10():
    """When withyear=True, the year should appear in the output."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatmonthname(2023, 1, 20, withyear=True)
    assert '2023' in result

def test_formatmonthname_no_year_when_withyear_false_s3_11():
    """When withyear=False, the year should not appear in the output."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatmonthname(2023, 1, 20, withyear=False)
    assert '2023' not in result

def test_formatmonth_uses_locale_s3_12():
    """Test that formatmonth works and returns a string."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatmonth(2023, 1)
    assert isinstance(result, str)
    assert 'January' in result

def test_formatyear_uses_locale_s3_13():
    """Test that formatyear works and returns a string."""
    cal = LocaleTextCalendar(locale='C')
    result = cal.formatyear(2023)
    assert isinstance(result, str)
    assert '2023' in result

def test_locale_restored_after_formatweekday_s3_14():
    """Test that the locale is restored after formatweekday."""
    original_locale = locale.setlocale(locale.LC_TIME)
    cal = LocaleTextCalendar(locale='C')
    cal.formatweekday(0, 9)
    assert locale.setlocale(locale.LC_TIME) == original_locale

def test_locale_restored_after_formatmonthname_s3_15():
    """Test that the locale is restored after formatmonthname."""
    original_locale = locale.setlocale(locale.LC_TIME)
    cal = LocaleTextCalendar(locale='C')
    cal.formatmonthname(2023, 1, 20)
    assert locale.setlocale(locale.LC_TIME) == original_locale

def test_invalid_locale_raises_error_s3_16():
    """Test that an invalid locale raises an error when used."""
    cal = LocaleTextCalendar(locale='this_is_not_a_valid_locale_xyz')
    with pytest.raises(locale.Error):
        cal.formatweekday(0, 9)

def test_invalid_locale_raises_error_formatmonthname_s3_17():
    """Test that an invalid locale raises an error in formatmonthname."""
    cal = LocaleTextCalendar(locale='this_is_not_a_valid_locale_xyz')
    with pytest.raises(locale.Error):
        cal.formatmonthname(2023, 1, 20)

def test_subclass_of_textcalendar_s3_18():
    """Test that LocaleTextCalendar is a subclass of TextCalendar."""
    assert issubclass(LocaleTextCalendar, TextCalendar)

def test_formatweekday_all_days_distinct_s3_19():
    """Test that all weekday names are distinct in the C locale."""
    cal = LocaleTextCalendar(locale='C')
    names = [cal.formatweekday(day, 9) for day in range(7)]
    assert len(set(names)) == 7

# === Segment 4 ===
import calendar
import locale
import re
import pytest

def test_locale_html_calendar_initialization_default_s4_1():
    cal = calendar.LocaleHTMLCalendar()
    assert cal.firstweekday == 0
    assert cal.locale is not None

def test_locale_html_calendar_initialization_custom_firstweekday_s4_2():
    cal = calendar.LocaleHTMLCalendar(firstweekday=6)
    assert cal.firstweekday == 6

def test_locale_html_calendar_initialization_custom_locale_s4_3():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    assert cal.locale == 'C'

def test_locale_html_calendar_formatweekday_returns_string_s4_4():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatweekday(0)
    assert isinstance(result, str)
    assert len(result) > 0

def test_locale_html_calendar_formatweekday_all_days_s4_5():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    for day in range(7):
        result = cal.formatweekday(day)
        assert isinstance(result, str)
        assert len(result) > 0

def test_locale_html_calendar_formatweekday_contains_abbr_s4_6():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatweekday(0)
    assert '<th' in result
    assert '</th>' in result

def test_locale_html_calendar_formatmonthname_returns_string_s4_7():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatmonthname(2023, 1)
    assert isinstance(result, str)
    assert len(result) > 0

def test_locale_html_calendar_formatmonthname_with_year_s4_8():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatmonthname(2023, 1, withyear=True)
    assert '2023' in result

def test_locale_html_calendar_formatmonthname_without_year_s4_9():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatmonthname(2023, 1, withyear=False)
    assert '2023' not in result

def test_locale_html_calendar_formatmonthname_all_months_s4_10():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    for month in range(1, 13):
        result = cal.formatmonthname(2023, month)
        assert isinstance(result, str)
        assert len(result) > 0

def test_locale_html_calendar_formatmonth_returns_string_s4_11():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatmonth(2023, 1)
    assert isinstance(result, str)
    assert len(result) > 0

def test_locale_html_calendar_formatyear_returns_string_s4_12():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatyear(2023)
    assert isinstance(result, str)
    assert len(result) > 0

def test_locale_html_calendar_inherits_htmlcalendar_s4_13():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    assert isinstance(cal, calendar.HTMLCalendar)

def test_locale_html_calendar_formatweekday_with_different_locale_s4_14():
    try:
        locale.setlocale(locale.LC_TIME, 'C')
    except locale.Error:
        pytest.skip("Locale 'C' not available")
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatweekday(0)
    assert isinstance(result, str)
    assert len(result) > 0

def test_locale_html_calendar_formatweekday_abbr_content_s4_15():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatweekday(0)
    match = re.search('<th[^>]*>([^<]+)</th>', result)
    assert match is not None
    assert len(match.group(1)) > 0

def test_locale_html_calendar_formatweekday_returns_abbr_tag_s4_16():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatweekday(0)
    assert '<th' in result
    assert '</th>' in result

# === Segment 5 ===
import calendar
import warnings
import pytest

def test_getattr_january_returns_1_with_deprecation_warning_s5_1():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = calendar.__getattr__('January')
    assert result == 1
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'January' in str(caught[0].message)
    assert 'JANUARY' in str(caught[0].message)

def test_getattr_february_returns_2_with_deprecation_warning_s5_2():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = calendar.__getattr__('February')
    assert result == 2
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'February' in str(caught[0].message)
    assert 'FEBRUARY' in str(caught[0].message)

def test_getattr_unknown_attribute_raises_attribute_error_s5_3():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(AttributeError) as exc_info:
            calendar.__getattr__('NotAMonth')
    assert len(caught) == 0
    assert 'NotAMonth' in str(exc_info.value)
    assert 'calendar' in str(exc_info.value)

def test_getattr_uppercase_january_raises_attribute_error_s5_4():
    with pytest.raises(AttributeError):
        calendar.__getattr__('JANUARY')

def test_getattr_empty_string_raises_attribute_error_s5_5():
    with pytest.raises(AttributeError):
        calendar.__getattr__('')

def test_getattr_warning_stacklevel_points_to_caller_s5_6():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        calendar.__getattr__('January')
    assert len(caught) == 1
    assert caught[0].filename == __file__

def test_getattr_does_not_warn_for_unknown_attribute_s5_7():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            calendar.__getattr__('March')
        except AttributeError:
            pass
    assert len(caught) == 0

# === Segment 6 ===
import calendar
import datetime
import pytest

def test_timegm_epoch_s6_1():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_one_second_after_epoch_s6_2():
    assert calendar.timegm((1970, 1, 1, 0, 0, 1)) == 1

def test_timegm_one_day_after_epoch_s6_3():
    assert calendar.timegm((1970, 1, 2, 0, 0, 0)) == 86400

def test_timegm_known_date_s6_4():
    assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_known_date_with_time_s6_5():
    expected = 946684800 + 12 * 3600 + 34 * 60 + 56
    assert calendar.timegm((2000, 1, 1, 12, 34, 56)) == expected

def test_timegm_before_epoch_s6_6():
    assert calendar.timegm((1969, 12, 31, 23, 59, 59)) == -1

def test_timegm_leap_year_s6_7():
    expected = calendar.timegm((2000, 3, 1, 0, 0, 0)) - 86400
    assert calendar.timegm((2000, 2, 29, 0, 0, 0)) == expected

def test_timegm_non_leap_year_s6_8():
    expected = calendar.timegm((1900, 3, 1, 0, 0, 0)) - 86400
    assert calendar.timegm((1900, 2, 28, 0, 0, 0)) == expected

def test_timegm_accepts_extra_elements_s6_9():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0, 123, 456)) == 0

def test_timegm_accepts_list_s6_10():
    assert calendar.timegm([1970, 1, 1, 0, 0, 0]) == 0

def test_timegm_consistency_with_datetime_s6_11():
    for dt in [datetime.datetime(1970, 1, 1, 0, 0, 0), datetime.datetime(1985, 6, 15, 8, 30, 45), datetime.datetime(2020, 12, 31, 23, 59, 59), datetime.datetime(1960, 2, 29, 12, 0, 0)]:
        expected = int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())
        assert calendar.timegm(dt.timetuple()) == expected

def test_timegm_end_of_year_s6_12():
    expected = calendar.timegm((2000, 1, 1, 0, 0, 0)) - 1
    assert calendar.timegm((1999, 12, 31, 23, 59, 59)) == expected

def test_timegm_invalid_date_does_not_raise_s6_13():
    expected = calendar.timegm((2021, 3, 2, 0, 0, 0))
    assert calendar.timegm((2021, 2, 30, 0, 0, 0)) == expected

# === Segment 7 ===
import pytest
from calendar import IllegalMonthError

def test_illegal_month_error_is_value_error_and_index_error_s7_1():
    err = IllegalMonthError(0)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_month_error_stores_month_attribute_s7_2():
    err = IllegalMonthError(13)
    assert err.month == 13

def test_illegal_month_error_str_message_s7_3():
    err = IllegalMonthError(0)
    assert str(err) == 'bad month number 0; must be 1-12'

def test_illegal_month_error_str_message_negative_s7_4():
    err = IllegalMonthError(-1)
    assert str(err) == 'bad month number -1; must be 1-12'

def test_illegal_month_error_str_message_large_s7_5():
    err = IllegalMonthError(100)
    assert str(err) == 'bad month number 100; must be 1-12'

def test_illegal_month_error_can_be_raised_and_caught_as_value_error_s7_6():
    with pytest.raises(ValueError) as exc_info:
        raise IllegalMonthError(13)
    assert exc_info.value.month == 13
    assert str(exc_info.value) == 'bad month number 13; must be 1-12'

def test_illegal_month_error_can_be_caught_as_index_error_s7_7():
    with pytest.raises(IndexError) as exc_info:
        raise IllegalMonthError(0)
    assert exc_info.value.month == 0

def test_illegal_month_error_can_be_caught_as_illegal_month_error_s7_8():
    with pytest.raises(IllegalMonthError) as exc_info:
        raise IllegalMonthError(12)
    assert exc_info.value.month == 12

def test_illegal_month_error_str_with_non_integer_month_s7_9():
    err = IllegalMonthError('foo')
    assert str(err) == "bad month number 'foo'; must be 1-12"

def test_illegal_month_error_str_with_none_month_s7_10():
    err = IllegalMonthError(None)
    assert str(err) == 'bad month number None; must be 1-12'

# === Segment 8 ===
import pytest
from calendar import IllegalWeekdayError

def test_illegal_weekday_error_is_value_error_subclass_s8_1():
    assert issubclass(IllegalWeekdayError, ValueError)

def test_illegal_weekday_error_stores_weekday_attribute_s8_2():
    err = IllegalWeekdayError(7)
    assert err.weekday == 7

def test_illegal_weekday_error_str_message_for_positive_out_of_range_s8_3():
    err = IllegalWeekdayError(7)
    assert str(err) == 'bad weekday number 7; must be 0 (Monday) to 6 (Sunday)'

def test_illegal_weekday_error_str_message_for_negative_weekday_s8_4():
    err = IllegalWeekdayError(-1)
    assert str(err) == 'bad weekday number -1; must be 0 (Monday) to 6 (Sunday)'

def test_illegal_weekday_error_str_message_for_none_s8_5():
    err = IllegalWeekdayError(None)
    assert str(err) == 'bad weekday number None; must be 0 (Monday) to 6 (Sunday)'

def test_illegal_weekday_error_str_message_for_string_weekday_s8_6():
    err = IllegalWeekdayError('Monday')
    assert str(err) == "bad weekday number 'Monday'; must be 0 (Monday) to 6 (Sunday)"

def test_illegal_weekday_error_can_be_raised_and_caught_as_value_error_s8_7():
    with pytest.raises(ValueError) as exc_info:
        raise IllegalWeekdayError(9)
    assert isinstance(exc_info.value, IllegalWeekdayError)
    assert exc_info.value.weekday == 9

def test_illegal_weekday_error_can_be_caught_as_illegal_weekday_error_s8_8():
    with pytest.raises(IllegalWeekdayError) as exc_info:
        raise IllegalWeekdayError(42)
    assert exc_info.value.weekday == 42
    assert '42' in str(exc_info.value)

def test_illegal_weekday_error_weekday_attribute_is_independent_per_instance_s8_9():
    err1 = IllegalWeekdayError(1)
    err2 = IllegalWeekdayError(2)
    assert err1.weekday == 1
    assert err2.weekday == 2
    assert err1.weekday != err2.weekday

# === Segment 9 ===
import calendar

def test_leapdays_normal_range_s9_1():
    assert calendar.leapdays(2000, 2010) == 3

def test_leapdays_empty_range_s9_2():
    assert calendar.leapdays(2000, 2000) == 0

def test_leapdays_single_year_leap_s9_3():
    assert calendar.leapdays(2000, 2001) == 1

def test_leapdays_single_year_non_leap_s9_4():
    assert calendar.leapdays(2001, 2002) == 0

def test_leapdays_century_non_leap_s9_5():
    assert calendar.leapdays(1900, 1901) == 0

def test_leapdays_century_leap_s9_6():
    assert calendar.leapdays(2000, 2001) == 1

def test_leapdays_across_centuries_s9_7():
    assert calendar.leapdays(1896, 1905) == 2

def test_leapdays_large_range_s9_8():
    assert calendar.leapdays(1, 2001) == 485

def test_leapdays_negative_years_s9_9():
    assert calendar.leapdays(-4, 5) == 3

def test_leapdays_y1_greater_than_y2_s9_10():
    assert calendar.leapdays(2010, 2000) == -3

def test_leapdays_boundary_400_s9_11():
    assert calendar.leapdays(400, 401) == 1

def test_leapdays_boundary_100_s9_12():
    assert calendar.leapdays(100, 101) == 0

def test_leapdays_boundary_4_s9_13():
    assert calendar.leapdays(4, 5) == 1

def test_leapdays_boundary_1_s9_14():
    assert calendar.leapdays(1, 2) == 0

# === Segment 10 ===
import pytest
from calendar import weekday, Day

def test_weekday_normal_inputs_s10_1():
    assert weekday(2024, 1, 1) == Day.MONDAY
    assert weekday(2024, 1, 7) == Day.SUNDAY
    assert weekday(2023, 12, 25) == Day.MONDAY
    assert weekday(2000, 1, 1) == Day.SATURDAY

def test_weekday_returns_day_enum_s10_2():
    result = weekday(2024, 6, 15)
    assert isinstance(result, Day)

def test_weekday_all_days_of_week_s10_3():
    expected = [Day.MONDAY, Day.TUESDAY, Day.WEDNESDAY, Day.THURSDAY, Day.FRIDAY, Day.SATURDAY, Day.SUNDAY]
    for i, day_enum in enumerate(expected):
        assert weekday(2024, 1, 1 + i) == day_enum

def test_weekday_year_out_of_range_positive_s10_4():
    assert weekday(10000, 1, 1) == weekday(2000, 1, 1)

def test_weekday_year_out_of_range_negative_s10_5():
    assert weekday(-1, 1, 1) == weekday(2399, 1, 1)

def test_weekday_year_out_of_range_consistency_s10_6():
    assert weekday(2400, 3, 15) == weekday(2800, 3, 15)

def test_weekday_leap_year_s10_7():
    assert weekday(2024, 2, 29) == Day.THURSDAY

def test_weekday_invalid_date_raises_s10_8():
    with pytest.raises(ValueError):
        weekday(2023, 2, 29)
    with pytest.raises(ValueError):
        weekday(2023, 13, 1)
    with pytest.raises(ValueError):
        weekday(2023, 0, 1)
    with pytest.raises(ValueError):
        weekday(2023, 1, 32)

def test_weekday_min_and_max_year_s10_9():
    assert isinstance(weekday(1, 1, 1), Day)
    assert isinstance(weekday(9999, 12, 31), Day)

# === Segment 11 ===
import calendar
import pytest
from calendar import setfirstweekday, IllegalWeekdayError, MONDAY, SUNDAY

def test_setfirstweekday_normal_values_s11_1():
    original = calendar.firstweekday()
    try:
        for day in range(MONDAY, SUNDAY + 1):
            setfirstweekday(day)
            assert calendar.firstweekday() == day
    finally:
        setfirstweekday(original)

def test_setfirstweekday_boundaries_s11_2():
    original = calendar.firstweekday()
    try:
        setfirstweekday(MONDAY)
        assert calendar.firstweekday() == MONDAY
        setfirstweekday(SUNDAY)
        assert calendar.firstweekday() == SUNDAY
    finally:
        setfirstweekday(original)

def test_setfirstweekday_invalid_low_s11_3():
    original = calendar.firstweekday()
    try:
        with pytest.raises(IllegalWeekdayError):
            setfirstweekday(MONDAY - 1)
        assert calendar.firstweekday() == original
    finally:
        setfirstweekday(original)

def test_setfirstweekday_invalid_high_s11_4():
    original = calendar.firstweekday()
    try:
        with pytest.raises(IllegalWeekdayError):
            setfirstweekday(SUNDAY + 1)
        assert calendar.firstweekday() == original
    finally:
        setfirstweekday(original)

def test_setfirstweekday_invalid_negative_s11_5():
    original = calendar.firstweekday()
    try:
        with pytest.raises(IllegalWeekdayError):
            setfirstweekday(-1)
        assert calendar.firstweekday() == original
    finally:
        setfirstweekday(original)

def test_setfirstweekday_invalid_large_s11_6():
    original = calendar.firstweekday()
    try:
        with pytest.raises(IllegalWeekdayError):
            setfirstweekday(100)
        assert calendar.firstweekday() == original
    finally:
        setfirstweekday(original)

def test_setfirstweekday_returns_none_s11_7():
    original = calendar.firstweekday()
    try:
        result = setfirstweekday(MONDAY)
        assert result is None
    finally:
        setfirstweekday(original)

# === Segment 12 ===
import datetime
import calendar
import pytest

def test_itermonthdates_returns_date_objects_s12_1():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    assert all((isinstance(d, datetime.date) for d in dates))

def test_itermonthdates_complete_weeks_s12_2():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    assert len(dates) % 7 == 0

def test_itermonthdates_contains_all_days_of_month_s12_3():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    month_dates = [d for d in dates if d.month == 1 and d.year == 2023]
    assert len(month_dates) == 31
    assert month_dates[0] == datetime.date(2023, 1, 1)
    assert month_dates[-1] == datetime.date(2023, 1, 31)

def test_itermonthdates_includes_outside_dates_s12_4():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    assert dates[0] == datetime.date(2022, 12, 26)
    assert dates[-1] == datetime.date(2023, 2, 5)

def test_itermonthdates_february_non_leap_s12_5():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 2))
    month_dates = [d for d in dates if d.month == 2 and d.year == 2023]
    assert len(month_dates) == 28

def test_itermonthdates_february_leap_s12_6():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2024, 2))
    month_dates = [d for d in dates if d.month == 2 and d.year == 2024]
    assert len(month_dates) == 29

def test_itermonthdates_december_year_boundary_s12_7():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 12))
    assert dates[-1] == datetime.date(2023, 12, 31)
    assert dates[0].month == 11
    assert dates[0].year == 2023

def test_itermonthdates_january_year_boundary_s12_8():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    assert dates[0].year == 2022
    assert dates[0].month == 12

def test_itermonthdates_is_iterator_s12_9():
    cal = calendar.Calendar()
    it = cal.itermonthdates(2023, 1)
    assert iter(it) is it
    first = next(it)
    assert isinstance(first, datetime.date)

def test_itermonthdates_consecutive_dates_s12_10():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 6))
    for i in range(1, len(dates)):
        assert dates[i] - dates[i - 1] == datetime.timedelta(days=1)

def test_itermonthdates_first_day_monday_s12_11():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 5))
    assert dates[0] == datetime.date(2023, 5, 1)
    assert dates[0].weekday() == 0

def test_itermonthdates_month_with_6_weeks_s12_12():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 10))
    assert len(dates) == 42

def test_itermonthdates_month_with_4_weeks_s12_13():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2021, 2))
    assert len(dates) == 28
    assert dates[0] == datetime.date(2021, 2, 1)
    assert dates[-1] == datetime.date(2021, 2, 28)

def test_itermonthdates_custom_firstweekday_s12_14():
    cal = calendar.Calendar(firstweekday=calendar.SUNDAY)
    dates = list(cal.itermonthdates(2023, 1))
    assert dates[0] == datetime.date(2023, 1, 1)
    assert dates[0].weekday() == 6

def test_itermonthdates_all_dates_are_dates_s12_15():
    cal = calendar.Calendar()
    for month in range(1, 13):
        dates = list(cal.itermonthdates(2023, month))
        assert all((isinstance(d, datetime.date) for d in dates))
        assert len(dates) % 7 == 0

# === Segment 13 ===
import calendar
import datetime
import pytest

class ConcreteCalendar(calendar.Calendar):
    """Concrete subclass of Calendar (Calendar is not abstract, but this
    makes the intent explicit and allows overriding firstweekday)."""
    pass

def test_itermonthdays4_returns_tuples_of_four_s13_1():
    cal = ConcreteCalendar()
    result = list(cal.itermonthdays4(2023, 1))
    assert len(result) > 0
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 4
        y, m, d, dow = item
        assert isinstance(y, int)
        assert isinstance(m, int)
        assert isinstance(d, int)
        assert isinstance(dow, int)
        assert 0 <= dow <= 6

def test_itermonthdays4_matches_itermonthdays3_s13_2():
    cal = ConcreteCalendar()
    days3 = list(cal.itermonthdays3(2023, 6))
    days4 = list(cal.itermonthdays4(2023, 6))
    assert len(days3) == len(days4)
    for (y3, m3, d3), (y4, m4, d4, dow) in zip(days3, days4):
        assert (y3, m3, d3) == (y4, m4, d4)

def test_itermonthdays4_day_of_week_correctness_s13_3():
    cal = ConcreteCalendar()
    for y, m, d, dow in cal.itermonthdays4(2023, 3):
        try:
            real = datetime.date(y, m, d)
        except ValueError:
            continue
        assert dow == real.weekday()

def test_itermonthdays4_firstweekday_effect_s13_4():
    cal0 = ConcreteCalendar()
    cal0.firstweekday = 0
    cal6 = ConcreteCalendar()
    cal6.firstweekday = 6
    res0 = list(cal0.itermonthdays4(2023, 5))
    res6 = list(cal6.itermonthdays4(2023, 5))
    assert res0[0][3] == 0
    assert res6[0][3] == 6
    for res, start in ((res0, 0), (res6, 6)):
        for i, (_, _, _, dow) in enumerate(res):
            assert dow == (start + i) % 7

def test_itermonthdays4_contains_all_month_days_s13_5():
    cal = ConcreteCalendar()
    result = list(cal.itermonthdays4(2023, 2))
    month_days = {(y, m, d) for y, m, d, _ in result if m == 2}
    assert len(month_days) == 28
    for day in range(1, 29):
        assert (2023, 2, day) in month_days

def test_itermonthdays4_out_of_range_dates_s13_6():
    """itermonthdays4 should work for years outside datetime.date range."""
    cal = ConcreteCalendar()
    result = list(cal.itermonthdays4(1, 1))
    assert len(result) > 0
    for y, m, d, dow in result:
        assert isinstance(y, int)
        assert isinstance(m, int)
        assert isinstance(d, int)
        assert 0 <= dow <= 6
    assert any((y == 1 and m == 1 for y, m, d, _ in result))

def test_itermonthdays4_negative_year_s13_7():
    cal = ConcreteCalendar()
    result = list(cal.itermonthdays4(-100, 6))
    assert len(result) > 0
    for y, m, d, dow in result:
        assert 0 <= dow <= 6

def test_itermonthdays4_december_year_boundary_s13_8():
    cal = ConcreteCalendar()
    result = list(cal.itermonthdays4(2023, 12))
    assert any((y == 2023 and m == 12 for y, m, d, _ in result))
    for y, m, d, dow in result:
        assert 0 <= dow <= 6

# === Segment 14 ===
import calendar
from datetime import date

def test_monthdatescalendar_returns_weeks_of_dates_s14_1():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2024, 1)
    assert isinstance(weeks, list)
    assert all((isinstance(week, list) for week in weeks))
    assert all((len(week) == 7 for week in weeks))
    assert all((isinstance(d, date) for week in weeks for d in week))

def test_monthdatescalendar_contains_all_days_of_month_s14_2():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2024, 1)
    flat = [d for week in weeks for d in week]
    month_days = [d for d in flat if d.year == 2024 and d.month == 1]
    assert len(month_days) == 31
    assert month_days[0] == date(2024, 1, 1)
    assert month_days[-1] == date(2024, 1, 31)

def test_monthdatescalendar_weeks_are_consecutive_s14_3():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2024, 1)
    flat = [d for week in weeks for d in week]
    for i in range(1, len(flat)):
        assert (flat[i] - flat[i - 1]).days == 1

def test_monthdatescalendar_first_week_starts_on_monday_s14_4():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2024, 1)
    assert weeks[0][0].weekday() == 0

def test_monthdatescalendar_february_leap_year_s14_5():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2024, 2)
    flat = [d for week in weeks for d in week]
    month_days = [d for d in flat if d.year == 2024 and d.month == 2]
    assert len(month_days) == 29
    assert month_days[0] == date(2024, 2, 1)
    assert month_days[-1] == date(2024, 2, 29)

def test_monthdatescalendar_february_non_leap_year_s14_6():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2023, 2)
    flat = [d for week in weeks for d in week]
    month_days = [d for d in flat if d.year == 2023 and d.month == 2]
    assert len(month_days) == 28

def test_monthdatescalendar_december_year_boundary_s14_7():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2023, 12)
    flat = [d for week in weeks for d in week]
    month_days = [d for d in flat if d.year == 2023 and d.month == 12]
    assert len(month_days) == 31
    assert month_days[0] == date(2023, 12, 1)
    assert month_days[-1] == date(2023, 12, 31)

def test_monthdatescalendar_january_year_boundary_s14_8():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2024, 1)
    flat = [d for week in weeks for d in week]
    month_days = [d for d in flat if d.year == 2024 and d.month == 1]
    assert month_days[0] == date(2024, 1, 1)
    assert month_days[-1] == date(2024, 1, 31)

def test_monthdatescalendar_week_count_range_s14_9():
    cal = calendar.Calendar()
    for year in range(2000, 2030):
        for month in range(1, 13):
            weeks = cal.monthdatescalendar(year, month)
            assert 4 <= len(weeks) <= 6
            assert all((len(week) == 7 for week in weeks))

def test_monthdatescalendar_matches_itermonthdates_s14_10():
    cal = calendar.Calendar()
    for year, month in [(2024, 1), (2023, 2), (2023, 12), (2000, 2), (1999, 12)]:
        weeks = cal.monthdatescalendar(year, month)
        flat = [d for week in weeks for d in week]
        expected = list(cal.itermonthdates(year, month))
        assert flat == expected

# === Segment 15 ===
import calendar
import pytest

def test_monthdayscalendar_returns_weeks_of_seven_s15_1():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    assert isinstance(result, list)
    assert all((isinstance(week, list) for week in result))
    assert all((len(week) == 7 for week in result))

def test_monthdayscalendar_january_2024_s15_2():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    assert result[0] == [1, 2, 3, 4, 5, 6, 7]
    flat = [d for week in result for d in week]
    assert flat.count(0) == len(flat) - 31
    assert max(flat) == 31

def test_monthdayscalendar_february_2024_leap_year_s15_3():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 2)
    flat = [d for week in result for d in week]
    assert max(flat) == 29
    assert flat.count(0) == len(flat) - 29

def test_monthdayscalendar_february_2023_non_leap_year_s15_4():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2023, 2)
    flat = [d for week in result for d in week]
    assert max(flat) == 28
    assert flat.count(0) == len(flat) - 28

def test_monthdayscalendar_zero_padding_outside_month_s15_5():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    for week in result:
        for day in week:
            assert day == 0 or 1 <= day <= 31

def test_monthdayscalendar_first_day_of_month_s15_6():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    flat = [d for week in result for d in week]
    first_nonzero = next((d for d in flat if d != 0))
    assert first_nonzero == 1

def test_monthdayscalendar_last_day_of_month_s15_7():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    flat = [d for week in result for d in week]
    last_nonzero = [d for d in flat if d != 0][-1]
    assert last_nonzero == 31

def test_monthdayscalendar_december_2023_s15_8():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2023, 12)
    flat = [d for week in result for d in week]
    assert max(flat) == 31
    assert flat.count(0) == len(flat) - 31

def test_monthdayscalendar_consistency_with_itermonthdays_s15_9():
    cal = calendar.Calendar()
    for year, month in [(2024, 1), (2024, 2), (2023, 12), (2000, 2), (1999, 11)]:
        expected = list(cal.itermonthdays(year, month))
        result = cal.monthdayscalendar(year, month)
        flat = [d for week in result for d in week]
        assert flat == expected

def test_monthdayscalendar_week_structure_s15_10():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    for week in result:
        assert len(week) == 7

def test_monthdayscalendar_returns_list_of_lists_s15_11():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    assert isinstance(result, list)
    for week in result:
        assert isinstance(week, list)

def test_monthdayscalendar_all_days_in_range_s15_12():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    flat = [d for week in result for d in week]
    for day in flat:
        assert 0 <= day <= 31

def test_monthdayscalendar_no_duplicate_days_s15_13():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    flat = [d for week in result for d in week if d != 0]
    assert len(flat) == len(set(flat))
    assert sorted(flat) == list(range(1, 32))

def test_monthdayscalendar_weekday_alignment_s15_14():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 1)
    assert result[0][0] == 1
    assert result[-1][2] == 31

# === Segment 16 ===
import calendar
from calendar import Calendar, Month
from datetime import date

def test_yeardatescalendar_structure_and_types_s16_1():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=3)
    assert isinstance(result, list)
    assert len(result) == 4
    for row in result:
        assert isinstance(row, list)
        assert 1 <= len(row) <= 3
        for month in row:
            assert isinstance(month, list)
            assert 4 <= len(month) <= 6
            for week in month:
                assert isinstance(week, list)
                assert 1 <= len(week) <= 7
                for day in week:
                    assert isinstance(day, date)

def test_yeardatescalendar_default_width_s16_2():
    cal = Calendar()
    result = cal.yeardatescalendar(2023)
    assert len(result) == 4
    assert all((len(row) <= 3 for row in result))

def test_yeardatescalendar_width_one_s16_3():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=1)
    assert len(result) == 12
    for row in result:
        assert len(row) == 1

def test_yeardatescalendar_width_twelve_s16_4():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=12)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardatescalendar_width_larger_than_months_s16_5():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=20)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardatescalendar_contains_all_days_of_year_s16_6():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=3)
    all_days = [day for row in result for month in row for week in month for day in week]
    year_days = {date(2023, 1, 1) + __import__('datetime').timedelta(days=i) for i in range(365)}
    assert year_days.issubset(set(all_days))

def test_yeardatescalendar_leap_year_s16_7():
    cal = Calendar()
    result = cal.yeardatescalendar(2024, width=3)
    all_days = [day for row in result for month in row for week in month for day in week]
    assert date(2024, 2, 29) in all_days

def test_yeardatescalendar_month_order_s16_8():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=3)
    months = [month for row in result for month in row]
    assert len(months) == 12
    for i, month in enumerate(months, start=1):
        first_of_month = date(2023, i, 1)
        flat = [day for week in month for day in week]
        assert first_of_month in flat

def test_yeardatescalendar_weeks_are_contiguous_s16_9():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=3)
    for row in result:
        for month in row:
            for week in month:
                for a, b in zip(week, week[1:]):
                    assert (b - a).days == 1

# === Segment 17 ===
import calendar
from calendar import Calendar, Month

def test_yeardayscalendar_structure_and_values_s17_1():
    cal = Calendar()
    result = cal.yeardayscalendar(2023, width=3)
    assert len(result) == 4
    for row in result:
        assert len(row) == 3
    for row in result:
        for month in row:
            assert isinstance(month, list)
            for week in month:
                assert len(week) == 7
                for day in week:
                    assert isinstance(day, int)
                    assert 0 <= day <= 31
    january = result[0][0]
    assert january[0] == [0, 0, 0, 0, 0, 0, 1]
    all_days = [d for week in january for d in week]
    assert 31 in all_days
    assert all_days.count(0) > 0

def test_yeardayscalendar_default_width_s17_2():
    cal = Calendar()
    result = cal.yeardayscalendar(2024)
    assert len(result) == 4
    assert all((len(row) == 3 for row in result))

def test_yeardayscalendar_width_one_s17_3():
    cal = Calendar()
    result = cal.yeardayscalendar(2024, width=1)
    assert len(result) == 12
    assert all((len(row) == 1 for row in result))

def test_yeardayscalendar_width_twelve_s17_4():
    cal = Calendar()
    result = cal.yeardayscalendar(2024, width=12)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardayscalendar_width_larger_than_months_s17_5():
    cal = Calendar()
    result = cal.yeardayscalendar(2024, width=20)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardayscalendar_matches_monthdayscalendar_s17_6():
    cal = Calendar()
    year = 2022
    result = cal.yeardayscalendar(year, width=4)
    flat_months = [m for row in result for m in row]
    assert len(flat_months) == 12
    for i, month_num in enumerate(Month):
        assert flat_months[i] == cal.monthdayscalendar(year, month_num)

def test_yeardayscalendar_leap_year_february_s17_7():
    cal = Calendar()
    result = cal.yeardayscalendar(2024, width=3)
    february = result[0][1]
    all_days = [d for week in february for d in week]
    assert 29 in all_days
    assert 30 not in all_days

def test_yeardayscalendar_non_leap_year_february_s17_8():
    cal = Calendar()
    result = cal.yeardayscalendar(2023, width=3)
    february = result[0][1]
    all_days = [d for week in february for d in week]
    assert 28 in all_days
    assert 29 not in all_days

# === Segment 18 ===
import calendar
import io
import contextlib
import pytest

def _capture_prmonth(cal, theyear, themonth, w=0, l=0):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.prmonth(theyear, themonth, w, l)
    return buf.getvalue()

def test_prmonth_returns_none_and_prints_s18_1():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.prmonth(2024, 1)
    assert result is None
    assert buf.getvalue() != ''

def test_prmonth_matches_formatmonth_s18_2():
    cal = calendar.TextCalendar()
    expected = cal.formatmonth(2024, 1)
    actual = _capture_prmonth(cal, 2024, 1)
    assert actual == expected

def test_prmonth_no_trailing_newline_added_s18_3():
    cal = calendar.TextCalendar()
    expected = cal.formatmonth(2024, 1)
    actual = _capture_prmonth(cal, 2024, 1)
    assert actual == expected
    assert not actual.endswith('\n\n')

def test_prmonth_contains_month_and_year_s18_4():
    cal = calendar.TextCalendar()
    out = _capture_prmonth(cal, 2024, 1)
    assert 'January 2024' in out

def test_prmonth_contains_weekday_headers_s18_5():
    cal = calendar.TextCalendar()
    out = _capture_prmonth(cal, 2024, 1)
    for day in ['Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su']:
        assert day in out

def test_prmonth_contains_all_days_s18_6():
    cal = calendar.TextCalendar()
    out = _capture_prmonth(cal, 2024, 2)
    for day in range(1, 30):
        assert str(day) in out

def test_prmonth_with_width_and_lines_s18_7():
    cal = calendar.TextCalendar()
    out = _capture_prmonth(cal, 2024, 1, w=3, l=2)
    expected = cal.formatmonth(2024, 1, 3, 2)
    assert out == expected

def test_prmonth_december_s18_8():
    cal = calendar.TextCalendar()
    out = _capture_prmonth(cal, 2023, 12)
    assert 'December 2023' in out
    assert '31' in out

def test_prmonth_january_starts_correctly_s18_9():
    cal = calendar.TextCalendar()
    out = _capture_prmonth(cal, 2024, 1)
    lines = out.splitlines()
    week_lines = [ln for ln in lines if any((ch.isdigit() for ch in ln)) and '2024' not in ln]
    assert week_lines
    first_week = week_lines[0]
    assert first_week.lstrip().startswith('1')

def test_prmonth_invalid_month_raises_s18_10():
    cal = calendar.TextCalendar()
    with pytest.raises(calendar.IllegalMonthError):
        cal.prmonth(2024, 13)

def test_prmonth_invalid_month_zero_raises_s18_11():
    cal = calendar.TextCalendar()
    with pytest.raises(calendar.IllegalMonthError):
        cal.prmonth(2024, 0)

def test_prmonth_subclass_of_calendar_s18_12():

    class MyCal(calendar.TextCalendar):
        pass
    cal = MyCal()
    out = _capture_prmonth(cal, 2024, 6)
    assert 'June 2024' in out

def test_prmonth_uses_firstweekday_s18_13():
    cal = calendar.TextCalendar(firstweekday=calendar.SUNDAY)
    out = _capture_prmonth(cal, 2024, 1)
    assert 'January 2024' in out

# === Segment 19 ===
import calendar
import io
import contextlib
import pytest

def _capture_pryear(cal, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.pryear(*args, **kwargs)
    return buf.getvalue()

def test_pryear_prints_formatyear_output_s19_1():
    cal = calendar.TextCalendar()
    out = _capture_pryear(cal, 2024)
    expected = cal.formatyear(2024, 0, 0, 6, 3)
    assert out == expected

def test_pryear_no_trailing_newline_added_s19_2():
    cal = calendar.TextCalendar()
    out = _capture_pryear(cal, 2024)
    assert out == cal.formatyear(2024, 0, 0, 6, 3)
    assert not out.endswith('\n\n')

def test_pryear_contains_year_and_month_names_s19_3():
    cal = calendar.TextCalendar()
    out = _capture_pryear(cal, 2024)
    assert '2024' in out
    for name in calendar.month_name[1:]:
        assert name in out

def test_pryear_custom_parameters_match_formatyear_s19_4():
    cal = calendar.TextCalendar()
    out = _capture_pryear(cal, 2023, 2, 1, 4, 2)
    expected = cal.formatyear(2023, 2, 1, 4, 2)
    assert out == expected

def test_pryear_returns_none_s19_5():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.pryear(2024)
    assert result is None

def test_pryear_leap_year_february_has_29_s19_6():
    cal = calendar.TextCalendar()
    out = _capture_pryear(cal, 2024)
    assert '29' in out

def test_pryear_non_leap_year_february_no_29_s19_7():
    cal = calendar.TextCalendar()
    out = _capture_pryear(cal, 2023)
    assert out == cal.formatyear(2023, 0, 0, 6, 3)

def test_pryear_uses_stdout_s19_8():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.pryear(2024)
    assert buf.getvalue() != ''

def test_pryear_subclass_override_formatyear_s19_9():

    class MyCal(calendar.TextCalendar):

        def formatyear(self, theyear, w=0, l=0, c=6, m=3):
            return f'YEAR:{theyear}'
    cal = MyCal()
    out = _capture_pryear(cal, 1999)
    assert out == 'YEAR:1999'

def test_pryear_multiple_calls_accumulate_output_s19_10():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.pryear(2024)
        cal.pryear(2025)
    out = buf.getvalue()
    assert out == cal.formatyear(2024, 0, 0, 6, 3) + cal.formatyear(2025, 0, 0, 6, 3)

# === Segment 20 ===
import calendar
import pytest

def test_format_basic_s20_1(capsys):
    cols = ['January', 'February', 'March']
    calendar.format(cols)
    captured = capsys.readouterr()
    expected = calendar.formatstring(cols)
    assert captured.out == expected + '\n'

def test_format_custom_colwidth_s20_2(capsys):
    cols = ['A', 'B', 'C']
    calendar.format(cols, colwidth=5)
    captured = capsys.readouterr()
    expected = calendar.formatstring(cols, colwidth=5)
    assert captured.out == expected + '\n'

def test_format_custom_spacing_s20_3(capsys):
    cols = ['A', 'B', 'C']
    calendar.format(cols, spacing=4)
    captured = capsys.readouterr()
    expected = calendar.formatstring(cols, spacing=4)
    assert captured.out == expected + '\n'

def test_format_empty_list_s20_4(capsys):
    calendar.format([])
    captured = capsys.readouterr()
    expected = calendar.formatstring([])
    assert captured.out == expected + '\n'

def test_format_single_column_s20_5(capsys):
    cols = ['Only']
    calendar.format(cols)
    captured = capsys.readouterr()
    expected = calendar.formatstring(cols)
    assert captured.out == expected + '\n'

def test_format_multiline_columns_s20_6(capsys):
    cols = ['Line1\nLine2', 'Other']
    calendar.format(cols)
    captured = capsys.readouterr()
    expected = calendar.formatstring(cols)
    assert captured.out == expected + '\n'

def test_format_returns_none_s20_7(capsys):
    result = calendar.format(['A', 'B'])
    assert result is None

# === Segment 21 ===
import calendar

def test_localized_month_len_s21_1():
    """Test that _localized_month.__len__ returns 13 (12 months + empty string)."""
    lm = calendar._localized_month('%B')
    assert len(lm) == 13
    lm_abbr = calendar._localized_month('%b')
    assert len(lm_abbr) == 13

# === Segment 22 ===
import calendar
import pytest

def test_localized_day_getitem_slice_s22_1():
    """
    Test _localized_day.__getitem__ with a slice argument to reach line 126:
        return [f(self.format) for f in funcs]
    
    The target line is only reached when `i` is a slice instance, because
    the preceding line `funcs = self._days[i]` returns a list of bound
    strftime methods when indexing with a slice, and the isinstance check
    must be True.
    """
    localized = calendar._localized_day('%A')
    result = localized[0:3]
    assert isinstance(result, list)
    assert len(result) == 3
    assert result == ['Monday', 'Tuesday', 'Wednesday']
    tail = localized[5:7]
    assert isinstance(tail, list)
    assert tail == ['Saturday', 'Sunday']
    all_days = localized[:]
    assert isinstance(all_days, list)
    assert len(all_days) == 7
    assert all_days == ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    assert calendar.day_name[0:2] == ['Monday', 'Tuesday']
    assert calendar.day_abbr[0:2] == ['Mon', 'Tue']
    assert calendar.day_name[6:7] == ['Sunday']
    assert calendar.day_abbr[:] == ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

# === Segment 23 ===
import calendar

def test_localized_day_len_returns_seven_s23_1():
    """Reach line 131: _localized_day.__len__ should return 7."""
    localized = calendar._localized_day('%A')
    result = len(localized)
    assert result == 7

def test_localized_day_len_abbreviated_format_s23_2():
    """Same target line, using abbreviated day-name format."""
    localized = calendar._localized_day('%a')
    assert len(localized) == 7

def test_localized_day_len_matches_indexable_days_s23_3():
    """Confirm the length matches the number of indexable day names."""
    localized = calendar._localized_day('%A')
    assert len(localized) == 7
    for i in range(7):
        assert isinstance(localized[i], str)
        assert localized[i]

# === Segment 24 ===
import calendar

def test_prweek_prints_formatted_week_s24_1(capsys):
    """Directly exercise TextCalendar.prweek to reach the print line."""
    cal = calendar.TextCalendar()
    theweek = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]
    width = 2
    expected = cal.formatweek(theweek, width)
    cal.prweek(theweek, width)
    captured = capsys.readouterr()
    assert captured.out == expected
    assert not captured.out.endswith('\n')

# === Segment 25 ===
import calendar
import pytest

def test_main_locale_without_encoding_s25_1(capsys):
    """Test that main() errors when --locale is given without --encoding.

    This exercises the branch at line 763-764:
        if options.locale and not options.encoding:
            parser.error("if --locale is specified --encoding is required")
    """
    with pytest.raises(SystemExit) as exc_info:
        calendar.main(['--locale', 'en_US'])
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert 'if --locale is specified --encoding is required' in captured.err

# === Segment 26 ===
import pytest
from unittest.mock import patch
import calendar

def test_main_locale_without_encoding_exits_1_s26_1():
    """
    Test that main() reaches line 765 (sys.exit(1)) when --locale is
    specified without --encoding.

    Strategy:
    1. Call calendar.main() with --locale but no --encoding so that
       options.locale is truthy and options.encoding is falsy, making
       the condition on line 763 True.
    2. Mock argparse.ArgumentParser.error so it does NOT call sys.exit(2)
       (which would otherwise terminate execution before line 765).
    3. Assert that sys.exit(1) is reached, raising SystemExit with code 1.
    """
    with patch('argparse.ArgumentParser.error') as mock_error:
        mock_error.return_value = None
        with pytest.raises(SystemExit) as exc_info:
            calendar.main(['--locale', 'en_US'])
        assert exc_info.value.code == 1
        mock_error.assert_called_once_with('if --locale is specified --encoding is required')

# === Segment 27 ===
import pytest
import calendar
import sys

def test_main_html_with_month_argument_s27_1(capsys):
    """
    Test that calendar.main() reaches the parser.error() call at line 771
    when --type html is combined with a month positional argument.
    
    The controlling conditions to reach line 771 are:
      1. options.type == "html"  (via -t html / --type html)
      2. options.month is truthy (a month positional argument is supplied)
    """
    with pytest.raises(SystemExit) as exc_info:
        calendar.main(['-t', 'html', '2024', '1'])
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert 'incorrect number of arguments' in captured.err

def test_main_html_with_month_long_option_s27_2(capsys):
    """
    Same target line reached using the long-form --type option and a
    different (year, month) pair to ensure the branch is robust.
    """
    with pytest.raises(SystemExit) as exc_info:
        calendar.main(['--type', 'html', '1999', '12'])
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert 'incorrect number of arguments' in captured.err

# === Segment 28 ===
import argparse
import calendar
import sys
import pytest
from unittest import mock

def test_main_html_with_month_reaches_sys_exit_1_s28_1():
    """
    Test that calendar.main() reaches the `sys.exit(1)` call at line 772
    when `--type html` is specified together with a month argument.

    Since `parser.error(...)` normally raises SystemExit(2) before the
    subsequent `sys.exit(1)` can execute, we patch `ArgumentParser.error`
    to a no-op so execution can continue to the target line.
    """
    with mock.patch.object(argparse.ArgumentParser, 'error') as mock_error:
        with pytest.raises(SystemExit) as exc_info:
            calendar.main(['-t', 'html', '2024', '1'])
        assert exc_info.value.code == 1
        mock_error.assert_called_once_with('incorrect number of arguments')

# === Segment 29 ===
import calendar
from unittest.mock import patch, MagicMock

def test_main_html_locale_reaches_line_774_s29_1():
    """
    Test that main() reaches line 774: cal = LocaleHTMLCalendar(locale=locale).

    To reach line 774, the following conditions must hold:
      1. options.locale is truthy AND options.encoding is truthy
         (otherwise parser.error is called and sys.exit(1) is invoked).
      2. options.type == "html" (to enter the html branch).
      3. options.month is falsy (otherwise parser.error is called).
      4. options.locale is truthy (to enter the LocaleHTMLCalendar branch).

    We patch LocaleHTMLCalendar so the real class is never instantiated
    (avoiding any system-locale dependency), and assert it was called
    with the expected locale tuple.
    """
    with patch.object(calendar, 'LocaleHTMLCalendar') as mock_locale_cal:
        mock_instance = MagicMock()
        mock_instance.formatyearpage.return_value = b'<html>test</html>'
        mock_locale_cal.return_value = mock_instance
        calendar.main(['-t', 'html', '-L', 'C', '-e', 'UTF-8', '2024'])
        mock_locale_cal.assert_called_once()
        args, kwargs = mock_locale_cal.call_args
        assert kwargs.get('locale') == ('C', 'UTF-8')
        assert mock_instance.formatyearpage.called

# === Segment 30 ===
def test_main_locale_text_s30_1():
    import calendar
    from unittest.mock import patch
    with patch('calendar._locale.setlocale') as mock_setlocale:
        mock_setlocale.return_value = 'C'
        with patch('sys.stdout'):
            calendar.main(['--locale', 'C', '--encoding', 'UTF-8', '2024'])
        calls = [call for call in mock_setlocale.call_args_list if call[0][1] == ('C', 'UTF-8')]
        assert len(calls) > 0
