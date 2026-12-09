# === Segment 0 ===
import calendar

def test_formatyear_defaults_and_output_s0_1():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024)
    assert isinstance(out, str)
    assert '2024' in out
    for name in calendar.month_name[1:]:
        assert name in out
    assert 'Mo' in out and 'Tu' in out and ('We' in out)
    assert ' 1' in out
    assert out.endswith('\n')

def test_formatyear_custom_params_s0_2():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2023, w=3, l=2, c=4, m=2)
    assert isinstance(out, str)
    assert '2023' in out
    for name in calendar.month_name[1:]:
        assert name in out
    assert '\n\n' in out

def test_formatyear_minimum_clamping_s0_3():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024, w=0, l=0, c=0, m=1)
    assert isinstance(out, str)
    assert '2024' in out
    for name in calendar.month_name[1:]:
        assert name in out

def test_formatyear_m_equals_12_s0_4():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024, m=12)
    assert isinstance(out, str)
    assert '2024' in out
    for name in calendar.month_name[1:]:
        assert name in out

def test_formatyear_m_equals_13_clamped_by_min_s0_5():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024, m=13)
    assert isinstance(out, str)
    assert '2024' in out
    for name in calendar.month_name[1:]:
        assert name in out

def test_formatyear_leap_year_february_s0_6():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024)
    assert '29' in out

def test_formatyear_non_leap_year_february_s0_7():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2023)
    assert '28' in out

def test_formatyear_firstweekday_sunday_s0_8():
    tc = calendar.TextCalendar(firstweekday=6)
    out = tc.formatyear(2024)
    assert isinstance(out, str)
    assert '2024' in out
    assert 'Su' in out

def test_formatyear_short_weeks_padding_s0_9():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024, m=3)
    assert isinstance(out, str)
    assert '2024' in out
    assert out.count('\n') > 0

def test_formatyear_returns_string_join_s0_10():
    tc = calendar.TextCalendar()
    out = tc.formatyear(2024)
    assert out == ''.join(out.splitlines(keepends=True))

# === Segment 1 ===
import sys
import calendar

def test_formatyearpage_default_encoding_and_css_s1_1():
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2024)
    assert isinstance(result, bytes)
    default_encoding = sys.getdefaultencoding()
    text = result.decode(default_encoding)
    assert text.startswith('<?xml version="1.0" encoding="%s"?>\n' % default_encoding)
    assert '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">\n' in text
    assert '<html>\n' in text
    assert '<head>\n' in text
    assert '<meta http-equiv="Content-Type" content="text/html; charset=%s" />\n' % default_encoding in text
    assert '<link rel="stylesheet" type="text/css" href="calendar.css" />\n' in text
    assert '<title>Calendar for 2024</title>\n' in text
    assert '</head>\n' in text
    assert '<body>\n' in text
    assert cal.formatyear(2024, 3) in text
    assert '</body>\n' in text
    assert '</html>\n' in text

def test_formatyearpage_explicit_encoding_and_css_s1_2():
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2023, width=2, css='style.css', encoding='utf-8')
    assert isinstance(result, bytes)
    text = result.decode('utf-8')
    assert text.startswith('<?xml version="1.0" encoding="utf-8"?>\n')
    assert '<meta http-equiv="Content-Type" content="text/html; charset=utf-8" />\n' in text
    assert '<link rel="stylesheet" type="text/css" href="style.css" />\n' in text
    assert '<title>Calendar for 2023</title>\n' in text
    assert cal.formatyear(2023, 2) in text

def test_formatyearpage_css_none_s1_3():
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2022, css=None, encoding='ascii')
    text = result.decode('ascii')
    assert '<link rel="stylesheet"' not in text
    assert '<title>Calendar for 2022</title>\n' in text
    assert cal.formatyear(2022, 3) in text

def test_formatyearpage_xmlcharrefreplace_s1_4():
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2021, encoding='ascii')
    text = result.decode('ascii')
    assert '<title>Calendar for 2021</title>\n' in text
    assert text.endswith('</html>\n')

# === Segment 2 ===
import calendar
import datetime
import pytest

def test_itermonthdays3_basic_s2_1():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays3(2023, 1))
    assert result[0] == (2022, 12, 26)
    assert result[5] == (2022, 12, 31)
    assert result[6] == (2023, 1, 1)
    assert result[36] == (2023, 1, 31)
    assert result[37] == (2023, 2, 1)
    assert result[-1] == (2023, 2, 5)
    assert len(result) == 6 + 31 + 5

def test_itermonthdays3_firstweekday_sunday_s2_2():
    cal = calendar.Calendar(firstweekday=6)
    result = list(cal.itermonthdays3(2023, 1))
    assert result[0] == (2023, 1, 1)
    assert result[30] == (2023, 1, 31)
    assert result[31] == (2023, 2, 1)
    assert result[-1] == (2023, 2, 4)
    assert len(result) == 31 + 4

def test_itermonthdays3_leap_february_s2_3():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays3(2024, 2))
    assert result[0] == (2024, 1, 29)
    assert result[2] == (2024, 1, 31)
    assert result[3] == (2024, 2, 1)
    assert result[31] == (2024, 2, 29)
    assert result[32] == (2024, 3, 1)
    assert result[-1] == (2024, 3, 3)
    assert len(result) == 3 + 29 + 3

def test_itermonthdays3_december_year_boundary_s2_4():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays3(2023, 12))
    assert result[0] == (2023, 11, 27)
    assert result[3] == (2023, 11, 30)
    assert result[4] == (2023, 12, 1)
    assert result[-1] == (2023, 12, 31)
    assert len(result) == 4 + 31 + 0

def test_itermonthdays3_january_year_boundary_s2_5():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays3(2023, 1))
    assert result[0][0] == 2022
    assert result[0][1] == 12

def test_itermonthdays3_all_weekdays_s2_6():
    for fw in range(7):
        cal = calendar.Calendar(firstweekday=fw)
        result = list(cal.itermonthdays3(2023, 6))
        day1 = 3
        ndays = 30
        days_before = (day1 - fw) % 7
        days_after = (fw - day1 - ndays) % 7
        assert len(result) == days_before + ndays + days_after
        if days_before > 0:
            assert result[0][0] == 2023
            assert result[0][1] == 5
        if days_after > 0:
            assert result[-1][0] == 2023
            assert result[-1][1] == 7
        june_days = [r for r in result if r[0] == 2023 and r[1] == 6]
        assert len(june_days) == 30
        assert june_days[0] == (2023, 6, 1)
        assert june_days[-1] == (2023, 6, 30)

def test_itermonthdays3_returns_generator_s2_7():
    cal = calendar.Calendar()
    gen = cal.itermonthdays3(2023, 1)
    assert hasattr(gen, '__next__')
    first = next(gen)
    assert first == (2022, 12, 26)
    rest = list(gen)
    assert len(rest) == 6 + 31 + 5 - 1

# === Segment 3 ===
import calendar

def test_formatmonth_default_parameters_s3_1():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 1)
    assert isinstance(result, str)
    assert result.startswith('    January 2024')
    assert 'Mo Tu We Th Fr Sa Su' in result
    assert ' 1  2  3  4  5  6  7' in result
    assert ' 8  9 10 11 12 13 14' in result
    assert '15 16 17 18 19 20 21' in result
    assert '22 23 24 25 26 27 28' in result
    assert '29 30 31' in result
    lines = result.split('\n')
    assert lines[0] == '    January 2024'
    assert lines[1] == 'Mo Tu We Th Fr Sa Su'
    assert lines[2] == ' 1  2  3  4  5  6  7'

def test_formatmonth_custom_w_and_l_s3_2():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 2, w=3, l=2)
    assert isinstance(result, str)
    assert result.startswith('       February 2024')
    assert 'Mon Tue Wed Thu Fri Sat Sun' in result
    assert '\n\n' in result
    lines = result.split('\n')
    assert lines[0] == '       February 2024'
    assert lines[1] == ''
    assert lines[2] == 'Mon Tue Wed Thu Fri Sat Sun'
    assert lines[3] == ''

def test_formatmonth_w_below_minimum_s3_3():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 3, w=1, l=0)
    assert isinstance(result, str)
    assert result.startswith('     March 2024')
    assert 'Mo Tu We Th Fr Sa Su' in result

def test_formatmonth_l_below_minimum_s3_4():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 4, w=2, l=-5)
    assert isinstance(result, str)
    lines = result.split('\n')
    assert lines[0] == '     April 2024'
    assert lines[1] == 'Mo Tu We Th Fr Sa Su'

def test_formatmonth_returns_trailing_newlines_s3_5():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 5, w=2, l=1)
    assert result.endswith('\n')
    assert not result.endswith('\n\n')

def test_formatmonth_multiple_trailing_newlines_s3_6():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 6, w=2, l=3)
    assert result.endswith('\n\n\n')
    assert not result.endswith('\n\n\n\n')

def test_formatmonth_firstweekday_variation_s3_7():
    cal = calendar.TextCalendar(firstweekday=6)
    result = cal.formatmonth(2024, 7, w=2, l=1)
    assert isinstance(result, str)
    assert 'Su Mo Tu We Th Fr Sa' in result
    assert ' 1  2  3  4  5  6' in result

def test_formatmonth_leap_year_february_s3_8():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 2, w=2, l=1)
    assert '29' in result
    assert 'February 2024' in result

def test_formatmonth_non_leap_year_february_s3_9():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2023, 2, w=2, l=1)
    assert '29' not in result
    assert 'February 2023' in result

def test_formatmonth_withyear_false_via_subclass_s3_10():

    class NoYearCalendar(calendar.TextCalendar):

        def formatmonthname(self, theyear, themonth, width, withyear=True):
            return super().formatmonthname(theyear, themonth, width, withyear=False)
    cal = NoYearCalendar()
    result = cal.formatmonth(2024, 8, w=2, l=1)
    assert 'August' in result
    assert '2024' not in result

def test_formatmonth_week_count_s3_11():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2024, 9, w=2, l=1)
    lines = [ln for ln in result.split('\n') if ln.strip()]
    week_lines = lines[2:]
    assert len(week_lines) >= 4
    assert len(week_lines) <= 6

# === Segment 4 ===
import sys
import warnings
import pytest
import calendar

def test_getattr_january_deprecated_s4_1():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        value = calendar.__getattr__('January')
    assert value == 1
    assert len(caught) == 1
    w = caught[0]
    assert issubclass(w.category, DeprecationWarning)
    assert 'January' in str(w.message)
    assert 'JANUARY' in str(w.message)

def test_getattr_february_deprecated_s4_2():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        value = calendar.__getattr__('February')
    assert value == 2
    assert len(caught) == 1
    w = caught[0]
    assert issubclass(w.category, DeprecationWarning)
    assert 'February' in str(w.message)
    assert 'FEBRUARY' in str(w.message)

def test_getattr_unknown_raises_attribute_error_s4_3():
    with pytest.raises(AttributeError) as excinfo:
        calendar.__getattr__('NotAMonth')
    assert "has no attribute 'NotAMonth'" in str(excinfo.value)

# === Segment 5 ===
import calendar
import datetime

def test_timegm_epoch_s5_1():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_values_s5_2():
    assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800
    assert calendar.timegm((2000, 1, 2, 3, 4, 5)) == 946684800 + 86400 + 3 * 3600 + 4 * 60 + 5

def test_timegm_extra_elements_ignored_s5_3():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0, 999, 123)) == 0

def test_timegm_roundtrip_with_datetime_s5_4():
    dt = datetime.datetime(2023, 6, 15, 12, 34, 56, tzinfo=datetime.timezone.utc)
    assert calendar.timegm(dt.utctimetuple()) == int(dt.timestamp())

def test_timegm_leap_day_s5_5():
    expected = int(datetime.datetime(2020, 2, 29, tzinfo=datetime.timezone.utc).timestamp())
    assert calendar.timegm((2020, 2, 29, 0, 0, 0)) == expected

def test_timegm_negative_timestamp_s5_6():
    assert calendar.timegm((1969, 12, 31, 23, 59, 59)) == -1

# === Segment 6 ===
import calendar

def test_formatmonthname_withyear_true_s6_1():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonthname(2023, 1, withyear=True)
    expected = '<tr><th colspan="7" class="%s">%s</th></tr>' % (cal.cssclass_month_head, 'January 2023')
    assert result == expected

def test_formatmonthname_withyear_false_s6_2():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonthname(2023, 1, withyear=False)
    expected = '<tr><th colspan="7" class="%s">%s</th></tr>' % (cal.cssclass_month_head, 'January')
    assert result == expected

def test_formatmonthname_default_withyear_s6_3():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonthname(1999, 12)
    expected = '<tr><th colspan="7" class="%s">%s</th></tr>' % (cal.cssclass_month_head, 'December 1999')
    assert result == expected

def test_formatmonthname_all_months_withyear_s6_4():
    cal = calendar.HTMLCalendar()
    for month in range(1, 13):
        result = cal.formatmonthname(2020, month, withyear=True)
        expected = '<tr><th colspan="7" class="%s">%s %s</th></tr>' % (cal.cssclass_month_head, calendar.month_name[month], 2020)
        assert result == expected

def test_formatmonthname_all_months_without_year_s6_5():
    cal = calendar.HTMLCalendar()
    for month in range(1, 13):
        result = cal.formatmonthname(2020, month, withyear=False)
        expected = '<tr><th colspan="7" class="%s">%s</th></tr>' % (cal.cssclass_month_head, calendar.month_name[month])
        assert result == expected

def test_formatmonthname_custom_cssclass_s6_6():
    cal = calendar.HTMLCalendar()
    cal.cssclass_month_head = 'custom-head'
    result = cal.formatmonthname(2021, 6, withyear=True)
    assert result == '<tr><th colspan="7" class="custom-head">June 2021</th></tr>'
    result = cal.formatmonthname(2021, 6, withyear=False)
    assert result == '<tr><th colspan="7" class="custom-head">June</th></tr>'

# === Segment 7 ===
import calendar

def test_formatweekday_wide_uses_full_day_name_s7_1():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 9)
    assert result == 'Monday'.center(9)
    assert result == '  Monday '
    assert len(result) == 9

def test_formatweekday_wide_uses_full_day_name_all_days_s7_2():
    cal = calendar.TextCalendar()
    for day in range(7):
        result = cal.formatweekday(day, 9)
        assert result == calendar.day_name[day].center(9)
        assert len(result) == 9

def test_formatweekday_wide_larger_width_s7_3():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(2, 12)
    assert result == 'Wednesday'.center(12)
    assert len(result) == 12

def test_formatweekday_narrow_uses_abbreviated_name_s7_4():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 3)
    assert result == 'Mon'
    assert result == calendar.day_abbr[0][:3].center(3)
    assert len(result) == 3

def test_formatweekday_narrow_all_days_s7_5():
    cal = calendar.TextCalendar()
    for day in range(7):
        result = cal.formatweekday(day, 3)
        assert result == calendar.day_abbr[day][:3].center(3)
        assert len(result) == 3

def test_formatweekday_boundary_width_eight_s7_6():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 8)
    assert result == calendar.day_abbr[0][:8].center(8)
    assert len(result) == 8

def test_formatweekday_boundary_width_nine_s7_7():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 9)
    assert result == calendar.day_name[0][:9].center(9)
    assert len(result) == 9

def test_formatweekday_truncation_s7_8():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 2)
    assert result == 'Mo'
    assert len(result) == 2

# === Segment 8 ===
import calendar

def test_localetextcalendar_init_with_explicit_locale_s8_1():
    cal = calendar.LocaleTextCalendar(firstweekday=2, locale='en_US')
    assert cal.getfirstweekday() == 2
    assert cal.locale == 'en_US'

def test_localetextcalendar_init_with_none_locale_uses_default_s8_2():
    cal = calendar.LocaleTextCalendar()
    assert cal.getfirstweekday() == 0
    assert cal.locale == calendar._get_default_locale()

def test_localetextcalendar_init_default_firstweekday_and_locale_s8_3():
    cal = calendar.LocaleTextCalendar(locale='C')
    assert cal.getfirstweekday() == 0
    assert cal.locale == 'C'

# === Segment 9 ===
import calendar

def test_locale_html_calendar_init_with_explicit_locale_s9_1():
    cal = calendar.LocaleHTMLCalendar(2, 'en_US')
    assert cal.firstweekday == 2
    assert cal.locale == 'en_US'

def test_locale_html_calendar_init_with_none_locale_uses_default_s9_2(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(calendar, '_get_default_locale', lambda: sentinel)
    cal = calendar.LocaleHTMLCalendar(3, None)
    assert cal.firstweekday == 3
    assert cal.locale is sentinel

def test_locale_html_calendar_init_default_arguments_s9_3(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(calendar, '_get_default_locale', lambda: sentinel)
    cal = calendar.LocaleHTMLCalendar()
    assert cal.firstweekday == 0
    assert cal.locale is sentinel

# === Segment 10 ===
import calendar

def test_leapdays_basic_s10_1():
    assert calendar.leapdays(2000, 2001) == 1
    assert calendar.leapdays(1900, 1901) == 0
    assert calendar.leapdays(2004, 2005) == 1

def test_leapdays_range_s10_2():
    assert calendar.leapdays(2000, 2005) == 2
    assert calendar.leapdays(1896, 1905) == 2
    assert calendar.leapdays(1900, 2000) == 24

def test_leapdays_empty_range_s10_3():
    assert calendar.leapdays(2000, 2000) == 0
    assert calendar.leapdays(1900, 1900) == 0

def test_leapdays_century_rules_s10_4():
    assert calendar.leapdays(1600, 1601) == 1
    assert calendar.leapdays(1700, 1701) == 0
    assert calendar.leapdays(1800, 1801) == 0
    assert calendar.leapdays(1900, 1901) == 0
    assert calendar.leapdays(2000, 2001) == 1
    assert calendar.leapdays(1600, 2000) == 97

def test_leapdays_negative_years_s10_5():
    assert calendar.leapdays(-4, -3) == 1
    assert calendar.leapdays(-3, -2) == 0
    assert calendar.leapdays(-100, -99) == 0
    assert calendar.leapdays(-400, -399) == 1
    assert calendar.leapdays(-4, 4) == 2

def test_leapdays_large_range_s10_6():
    assert calendar.leapdays(1, 10000) == 2424
    assert calendar.leapdays(0, 10000) == 2425

# === Segment 11 ===
import datetime
import pytest
from calendar import weekday, Day

def test_weekday_normal_s11_1():
    assert weekday(2024, 1, 1) == Day.MONDAY
    assert weekday(2024, 1, 1) == 0
    assert weekday(2024, 1, 7) == Day.SUNDAY
    assert weekday(2024, 1, 7) == 6

def test_weekday_year_below_minyear_s11_2():
    assert weekday(0, 1, 1) == Day.SATURDAY
    assert weekday(0, 1, 1) == 5

def test_weekday_year_above_maxyear_s11_3():
    assert weekday(10000, 1, 1) == Day.SATURDAY
    assert weekday(10000, 1, 1) == 5

def test_weekday_year_mod_400_nonzero_s11_4():
    assert weekday(1, 1, 1) == Day.MONDAY
    assert weekday(1, 1, 1) == 0

def test_weekday_negative_year_s11_5():
    expected = datetime.date(2399, 1, 1).weekday()
    assert weekday(-1, 1, 1) == Day(expected)
    assert weekday(-1, 1, 1) == expected

def test_weekday_boundary_minyear_s11_6():
    assert weekday(datetime.MINYEAR, 1, 1) == Day(datetime.date(datetime.MINYEAR, 1, 1).weekday())

def test_weekday_boundary_maxyear_s11_7():
    assert weekday(datetime.MAXYEAR, 12, 31) == Day(datetime.date(datetime.MAXYEAR, 12, 31).weekday())

# === Segment 12 ===
import calendar
import pytest

def test_setfirstweekday_valid_values_s12_1():
    original = calendar.Calendar().getfirstweekday()
    try:
        for wd in range(7):
            calendar.setfirstweekday(wd)
            assert calendar.firstweekday() == wd
    finally:
        calendar.setfirstweekday(original)

def test_setfirstweekday_invalid_values_s12_2():
    original = calendar.Calendar().getfirstweekday()
    try:
        for bad in (-1, 7, 100, -100):
            with pytest.raises(calendar.IllegalWeekdayError):
                calendar.setfirstweekday(bad)
        assert calendar.firstweekday() == original
    finally:
        calendar.setfirstweekday(original)

def test_setfirstweekday_boundary_values_s12_3():
    original = calendar.Calendar().getfirstweekday()
    try:
        calendar.setfirstweekday(calendar.MONDAY)
        assert calendar.firstweekday() == calendar.MONDAY
        calendar.setfirstweekday(calendar.SUNDAY)
        assert calendar.firstweekday() == calendar.SUNDAY
    finally:
        calendar.setfirstweekday(original)

# === Segment 13 ===
import datetime
import calendar

def test_itermonthdates_yields_dates_s13_1():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    assert all((isinstance(d, datetime.date) for d in dates))
    assert dates[0] == datetime.date(2022, 12, 26)
    assert dates[-1] == datetime.date(2023, 2, 5)
    assert datetime.date(2023, 1, 1) in dates
    assert len(dates) % 7 == 0

def test_itermonthdates_firstweekday_sunday_s13_2():
    cal = calendar.Calendar(firstweekday=6)
    dates = list(cal.itermonthdates(2023, 1))
    assert dates[0] == datetime.date(2023, 1, 1)
    assert dates[-1] == datetime.date(2023, 2, 4)
    assert len(dates) % 7 == 0

def test_itermonthdates_february_leap_s13_3():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2024, 2))
    assert datetime.date(2024, 2, 29) in dates
    assert all((isinstance(d, datetime.date) for d in dates))
    assert len(dates) % 7 == 0

def test_itermonthdates_is_iterator_s13_4():
    cal = calendar.Calendar()
    it = cal.itermonthdates(2023, 6)
    assert iter(it) is it
    first = next(it)
    assert isinstance(first, datetime.date)
    rest = list(it)
    assert all((isinstance(d, datetime.date) for d in rest))
    assert len(rest) + 1 == len(list(cal.itermonthdates(2023, 6)))

# === Segment 14 ===
import calendar
import datetime

def test_itermonthdays4_basic_s14_1():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays4(2023, 1))
    assert result[0] == (2022, 12, 26, 0)
    assert result[1] == (2022, 12, 27, 1)
    assert result[2] == (2022, 12, 28, 2)
    assert result[3] == (2022, 12, 29, 3)
    assert result[4] == (2022, 12, 30, 4)
    assert result[5] == (2022, 12, 31, 5)
    assert result[6] == (2023, 1, 1, 6)
    assert result[-1] == (2023, 2, 5, 6)
    for y, m, d, wd in result:
        assert 0 <= wd <= 6
        assert isinstance(y, int) and isinstance(m, int) and isinstance(d, int)

def test_itermonthdays4_firstweekday_sunday_s14_2():
    cal = calendar.Calendar(firstweekday=6)
    result = list(cal.itermonthdays4(2023, 1))
    assert result[0] == (2023, 1, 1, 6)
    assert result[1] == (2023, 1, 2, 0)
    assert result[2] == (2023, 1, 3, 1)
    assert result[-1] == (2023, 2, 4, 5)

def test_itermonthdays4_matches_itermonthdays3_s14_3():
    cal = calendar.Calendar()
    days3 = list(cal.itermonthdays3(2023, 3))
    days4 = list(cal.itermonthdays4(2023, 3))
    assert len(days3) == len(days4)
    for i, ((y, m, d), (y2, m2, d2, wd)) in enumerate(zip(days3, days4)):
        assert (y, m, d) == (y2, m2, d2)
        assert wd == (cal.firstweekday + i) % 7

def test_itermonthdays4_february_leap_year_s14_4():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays4(2024, 2))
    assert (2024, 2, 29, 3) in result

def test_itermonthdays4_out_of_range_year_s14_5():
    cal = calendar.Calendar()
    result = list(cal.itermonthdays4(1, 1))
    assert result[0][0] == 1
    assert result[0][1] == 1
    assert result[0][2] == 1
    assert result[0][3] == 0
    result2 = list(cal.itermonthdays4(9999, 12))
    assert result2[-1][0] in (9999, 10000)
    assert result2[-1][1] in (12, 1)
    assert 0 <= result2[-1][3] <= 6

# === Segment 15 ===
import datetime
from calendar import Calendar

def test_monthdatescalendar_returns_weeks_of_dates_s15_1():
    cal = Calendar()
    result = cal.monthdatescalendar(2024, 2)
    assert isinstance(result, list)
    assert len(result) == 5
    assert all((isinstance(week, list) for week in result))
    assert all((len(week) == 7 for week in result))
    assert all((isinstance(d, datetime.date) for week in result for d in week))
    assert result[0][0] == datetime.date(2024, 1, 29)
    assert result[-1][-1] == datetime.date(2024, 3, 3)
    flat = [d for week in result for d in week]
    assert flat == [flat[0] + datetime.timedelta(days=i) for i in range(len(flat))]
    feb_dates = {datetime.date(2024, 2, day) for day in range(1, 30)}
    assert feb_dates.issubset(set(flat))

def test_monthdatescalendar_firstweekday_sunday_s15_2():
    cal = Calendar(firstweekday=6)
    result = cal.monthdatescalendar(2024, 2)
    assert len(result) == 5
    assert all((len(week) == 7 for week in result))
    assert result[0][0] == datetime.date(2024, 1, 28)
    assert result[-1][-1] == datetime.date(2024, 3, 2)

def test_monthdatescalendar_single_week_month_s15_3():
    cal = Calendar()
    result = cal.monthdatescalendar(2021, 2)
    assert len(result) == 4
    assert all((len(week) == 7 for week in result))
    assert result[0][0] == datetime.date(2021, 2, 1)
    assert result[-1][-1] == datetime.date(2021, 2, 28)
    assert all((d.month == 2 for week in result for d in week))

# === Segment 16 ===
import calendar

def test_monthdayscalendar_basic_s16_1():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 2)
    assert result == [[0, 0, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24, 25], [26, 27, 28, 29, 0, 0, 0]]

def test_monthdayscalendar_firstweekday_sunday_s16_2():
    cal = calendar.Calendar(firstweekday=6)
    result = cal.monthdayscalendar(2024, 2)
    assert result == [[0, 0, 0, 0, 1, 2, 3], [4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16, 17], [18, 19, 20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 0, 0]]

def test_monthdayscalendar_returns_list_of_lists_s16_3():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2023, 1)
    assert isinstance(result, list)
    assert all((isinstance(week, list) for week in result))
    assert all((len(week) == 7 for week in result))
    assert result[0] == [0, 0, 0, 0, 0, 0, 1]
    assert result[-1] == [30, 31, 0, 0, 0, 0, 0]

def test_monthdayscalendar_matches_itermonthdays_s16_4():
    cal = calendar.Calendar()
    for year, month in [(2020, 1), (2021, 6), (2022, 12), (2023, 3), (2024, 9)]:
        days = list(cal.itermonthdays(year, month))
        expected = [days[i:i + 7] for i in range(0, len(days), 7)]
        assert cal.monthdayscalendar(year, month) == expected

def test_monthdayscalendar_zero_padding_s16_5():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 9)
    assert result[0] == [0, 0, 0, 0, 0, 0, 1]
    assert result[-1] == [30, 0, 0, 0, 0, 0, 0]
    flat = [d for week in result for d in week]
    assert flat.count(0) == 12
    assert sorted((d for d in flat if d != 0)) == list(range(1, 31))

# === Segment 17 ===
import datetime
from calendar import Calendar, Month

def test_yeardatescalendar_default_width_s17_1():
    cal = Calendar()
    result = cal.yeardatescalendar(2023)
    assert len(result) == 4
    for row in result:
        assert len(row) == 3
    for row in result:
        for month in row:
            assert isinstance(month, list)
            assert 4 <= len(month) <= 6
            for week in month:
                assert isinstance(week, list)
                assert 1 <= len(week) <= 7
                for day in week:
                    assert isinstance(day, datetime.date)

def test_yeardatescalendar_custom_width_s17_2():
    cal = Calendar()
    result = cal.yeardatescalendar(2023, width=4)
    assert len(result) == 3
    assert [len(row) for row in result] == [4, 4, 4]
    result = cal.yeardatescalendar(2023, width=5)
    assert len(result) == 3
    assert [len(row) for row in result] == [5, 5, 2]
    result = cal.yeardatescalendar(2023, width=12)
    assert len(result) == 1
    assert len(result[0]) == 12
    result = cal.yeardatescalendar(2023, width=1)
    assert len(result) == 12
    for row in result:
        assert len(row) == 1

def test_yeardatescalendar_content_matches_monthdatescalendar_s17_3():
    cal = Calendar()
    year = 2024
    result = cal.yeardatescalendar(year, width=3)
    flat = [month for row in result for month in row]
    assert len(flat) == 12
    for m in Month:
        expected = cal.monthdatescalendar(year, m)
        assert flat[m - 1] == expected

def test_yeardatescalendar_firstweekday_effect_s17_4():
    cal = Calendar(firstweekday=6)
    result = cal.yeardatescalendar(2023, width=3)
    first_day = result[0][0][0][0]
    assert first_day.weekday() == 6
    assert first_day == datetime.date(2023, 1, 1)

# === Segment 18 ===
import calendar
from calendar import Calendar, Month

def test_yeardayscalendar_default_width_s18_1():
    cal = Calendar()
    result = cal.yeardayscalendar(2023)
    assert len(result) == 4
    assert all((len(row) == 3 for row in result))
    for row in result:
        for month in row:
            assert isinstance(month, list)
            for week in month:
                assert len(week) == 7
                for day in week:
                    assert isinstance(day, int)
                    assert 0 <= day <= 31

def test_yeardayscalendar_custom_width_s18_2():
    cal = Calendar()
    result = cal.yeardayscalendar(2023, width=4)
    assert len(result) == 3
    assert all((len(row) == 4 for row in result))

def test_yeardayscalendar_width_one_s18_3():
    cal = Calendar()
    result = cal.yeardayscalendar(2023, width=1)
    assert len(result) == 12
    assert all((len(row) == 1 for row in result))

def test_yeardayscalendar_width_twelve_s18_4():
    cal = Calendar()
    result = cal.yeardayscalendar(2023, width=12)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardayscalendar_matches_monthdayscalendar_s18_5():
    cal = Calendar()
    result = cal.yeardayscalendar(2023, width=3)
    flat = [month for row in result for month in row]
    assert len(flat) == 12
    for i, m in enumerate(Month):
        assert flat[i] == cal.monthdayscalendar(2023, m)

def test_yeardayscalendar_leap_year_s18_6():
    cal = Calendar()
    result = cal.yeardayscalendar(2024, width=3)
    flat = [month for row in result for month in row]
    feb_days = [d for week in flat[1] for d in week if d != 0]
    assert max(feb_days) == 29

def test_yeardayscalendar_firstweekday_effect_s18_7():
    cal = Calendar(firstweekday=6)
    result = cal.yeardayscalendar(2023, width=3)
    flat = [month for row in result for month in row]
    for i, m in enumerate(Month):
        assert flat[i] == cal.monthdayscalendar(2023, m)

# === Segment 19 ===
import calendar
import pytest

def test_localetextcalendar_formatmonthname_withyear_true_s19_1():
    cal = calendar.LocaleTextCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 1, 20, withyear=True)
    assert isinstance(result, str)
    assert '2024' in result
    assert 'January' in result
    assert result == result.center(20).rstrip() or result.strip() == result.strip()

def test_localetextcalendar_formatmonthname_withyear_false_s19_2():
    cal = calendar.LocaleTextCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 1, 20, withyear=False)
    assert isinstance(result, str)
    assert '2024' not in result
    assert 'January' in result

def test_localetextcalendar_formatmonthname_default_withyear_s19_3():
    cal = calendar.LocaleTextCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 12, 20)
    assert isinstance(result, str)
    assert '2024' in result
    assert 'December' in result

def test_localetextcalendar_formatmonthname_uses_locale_context_s19_4():
    cal = calendar.LocaleTextCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 6, 20, withyear=True)
    assert isinstance(result, str)
    assert 'June' in result
    assert '2024' in result

def test_localetextcalendar_formatmonthname_matches_textcalendar_s19_5():
    cal = calendar.LocaleTextCalendar(locale='en_US.UTF-8')
    base = calendar.TextCalendar()
    result = cal.formatmonthname(2024, 3, 20, withyear=True)
    expected = base.formatmonthname(2024, 3, 20, withyear=True)
    assert result == expected

def test_localetextcalendar_formatmonthname_withyear_false_matches_textcalendar_s19_6():
    cal = calendar.LocaleTextCalendar(locale='en_US.UTF-8')
    base = calendar.TextCalendar()
    result = cal.formatmonthname(2024, 3, 20, withyear=False)
    expected = base.formatmonthname(2024, 3, 20, withyear=False)
    assert result == expected

# === Segment 20 ===
import calendar
import pytest

def test_locale_html_calendar_formatweekday_covers_lines_642_643_s20_1():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatweekday(0)
    assert isinstance(result, str)
    assert result.startswith('<th')
    assert result.endswith('</th>')
    assert 'Mon' in result
    result_sun = cal.formatweekday(6)
    assert isinstance(result_sun, str)
    assert result_sun.startswith('<th')
    assert result_sun.endswith('</th>')
    assert 'Sun' in result_sun

def test_locale_html_calendar_formatweekday_default_locale_s20_2():
    cal = calendar.LocaleHTMLCalendar()
    result = cal.formatweekday(3)
    assert isinstance(result, str)
    assert result.startswith('<th')
    assert result.endswith('</th>')

# === Segment 21 ===
import calendar
import pytest

def test_locale_html_calendar_formatmonthname_withyear_true_s21_1():
    cal = calendar.LocaleHTMLCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 1, withyear=True)
    assert isinstance(result, str)
    assert '2024' in result
    assert 'January' in result

def test_locale_html_calendar_formatmonthname_withyear_false_s21_2():
    cal = calendar.LocaleHTMLCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 1, withyear=False)
    assert isinstance(result, str)
    assert '2024' not in result
    assert 'January' in result

def test_locale_html_calendar_formatmonthname_default_withyear_s21_3():
    cal = calendar.LocaleHTMLCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 12)
    assert isinstance(result, str)
    assert '2024' in result
    assert 'December' in result

def test_locale_html_calendar_formatmonthname_uses_locale_s21_4():
    cal = calendar.LocaleHTMLCalendar(locale='en_US.UTF-8')
    result = cal.formatmonthname(2024, 3, withyear=True)
    assert 'March' in result
    assert '2024' in result

def test_locale_html_calendar_formatmonthname_restores_locale_s21_5():
    import locale as _locale
    original = _locale.setlocale(_locale.LC_TIME)
    cal = calendar.LocaleHTMLCalendar(locale='en_US.UTF-8')
    cal.formatmonthname(2024, 5, withyear=True)
    after = _locale.setlocale(_locale.LC_TIME)
    assert after == original

# === Segment 22 ===
import calendar

def test_illegal_month_error_init_sets_month_s22_1():
    err = calendar.IllegalMonthError(13)
    assert err.month == 13
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_month_error_init_with_zero_s22_2():
    err = calendar.IllegalMonthError(0)
    assert err.month == 0

def test_illegal_month_error_init_with_negative_s22_3():
    err = calendar.IllegalMonthError(-1)
    assert err.month == -1

def test_illegal_month_error_raised_by_monthrange_s22_4():
    try:
        calendar.monthrange(2020, 13)
    except calendar.IllegalMonthError as e:
        assert e.month == 13
    else:
        raise AssertionError('IllegalMonthError not raised')

# === Segment 23 ===
import calendar

def test_illegal_month_error_str_s23_1():
    err = calendar.IllegalMonthError(13)
    assert str(err) == 'bad month number 13; must be 1-12'
    assert err.month == 13

def test_illegal_month_error_str_zero_s23_2():
    err = calendar.IllegalMonthError(0)
    assert str(err) == 'bad month number 0; must be 1-12'

def test_illegal_month_error_str_negative_s23_3():
    err = calendar.IllegalMonthError(-1)
    assert str(err) == 'bad month number -1; must be 1-12'

def test_illegal_month_error_is_valueerror_and_indexerror_s23_4():
    err = calendar.IllegalMonthError(13)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

# === Segment 24 ===
import calendar

def test_illegal_weekday_error_str_s24_1():
    err = calendar.IllegalWeekdayError(7)
    assert str(err) == 'bad weekday number 7; must be 0 (Monday) to 6 (Sunday)'
    assert err.weekday == 7

def test_illegal_weekday_error_str_negative_s24_2():
    err = calendar.IllegalWeekdayError(-1)
    assert str(err) == 'bad weekday number -1; must be 0 (Monday) to 6 (Sunday)'
    assert err.weekday == -1

def test_illegal_weekday_error_str_zero_s24_3():
    err = calendar.IllegalWeekdayError(0)
    assert str(err) == 'bad weekday number 0; must be 0 (Monday) to 6 (Sunday)'
    assert err.weekday == 0

def test_illegal_weekday_error_is_valueerror_s24_4():
    err = calendar.IllegalWeekdayError(3)
    assert isinstance(err, ValueError)
    assert str(err) == 'bad weekday number 3; must be 0 (Monday) to 6 (Sunday)'

# === Segment 25 ===
import calendar

def test_prweek_prints_formatted_week_without_newline_s25_1(capsys):
    cal = calendar.TextCalendar()
    week = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]
    width = 2
    expected = cal.formatweek(week, width)
    cal.prweek(week, width)
    captured = capsys.readouterr()
    assert captured.out == expected
    assert not captured.out.endswith('\n')
    assert captured.err == ''

def test_prweek_uses_formatweek_output_s25_2(capsys):
    cal = calendar.TextCalendar()
    week = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)]
    width = 3
    cal.prweek(week, width)
    captured = capsys.readouterr()
    assert captured.out == cal.formatweek(week, width)
    assert captured.out != ''
    assert captured.err == ''

# === Segment 26 ===
import calendar
import io
import contextlib

def test_prmonth_prints_formatted_month_s26_1():
    cal = calendar.TextCalendar()
    expected = cal.formatmonth(2024, 2, 0, 0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.prmonth(2024, 2, 0, 0)
    assert result is None
    assert buf.getvalue() == expected
    assert 'February 2024' in buf.getvalue()

def test_prmonth_custom_width_and_line_spacing_s26_2():
    cal = calendar.TextCalendar()
    expected = cal.formatmonth(2023, 12, 3, 2)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.prmonth(2023, 12, 3, 2)
    assert buf.getvalue() == expected
    assert 'December 2023' in buf.getvalue()

def test_prmonth_uses_end_empty_string_s26_3():
    cal = calendar.TextCalendar()
    expected = cal.formatmonth(2021, 1)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.prmonth(2021, 1)
    out = buf.getvalue()
    assert out == expected
    assert out.endswith('\n')
    assert not out.endswith('\n\n')

# === Segment 27 ===
import calendar
import io
import contextlib

def test_pryear_prints_formatted_year_s27_1():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.pryear(2024)
    assert result is None
    output = buf.getvalue()
    assert output == cal.formatyear(2024, 0, 0, 6, 3)
    assert output.endswith('\n') is False or output == cal.formatyear(2024, 0, 0, 6, 3)
    assert '2024' in output
    assert 'January' in output
    assert 'December' in output

def test_pryear_custom_parameters_s27_2():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.pryear(2000, w=2, l=1, c=6, m=3)
    output = buf.getvalue()
    assert output == cal.formatyear(2000, 2, 1, 6, 3)
    assert '2000' in output

def test_pryear_no_trailing_newline_added_s27_3():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.pryear(1999)
    output = buf.getvalue()
    expected = cal.formatyear(1999, 0, 0, 6, 3)
    assert output == expected
    assert output.count('\n') == expected.count('\n')

# === Segment 28 ===
import calendar
import io
import contextlib

def test_format_prints_formatted_string_s28_1():
    cols = ['a', 'b', 'c']
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        calendar.format(cols)
    expected = calendar.formatstring(cols)
    assert buf.getvalue() == expected + '\n'

def test_format_custom_colwidth_and_spacing_s28_2():
    cols = ['one', 'two', 'three']
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        calendar.format(cols, colwidth=5, spacing=2)
    expected = calendar.formatstring(cols, 5, 2)
    assert buf.getvalue() == expected + '\n'

def test_format_empty_cols_s28_3():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        calendar.format([])
    expected = calendar.formatstring([])
    assert buf.getvalue() == expected + '\n'

# === Segment 29 ===
import calendar

def test_localized_day_getitem_slice_s29_1():
    ld = calendar._localized_day('%A')
    result = ld[0:3]
    assert isinstance(result, list)
    assert len(result) == 3
    assert all((isinstance(name, str) for name in result))
    assert result == [ld[0], ld[1], ld[2]]

def test_localized_day_getitem_slice_full_s29_2():
    ld = calendar._localized_day('%A')
    full = ld[:]
    assert isinstance(full, list)
    assert len(full) == 7
    assert full == [ld[i] for i in range(7)]

def test_localized_day_getitem_slice_step_s29_3():
    ld = calendar._localized_day('%A')
    stepped = ld[::2]
    assert isinstance(stepped, list)
    assert len(stepped) == 4
    assert stepped == [ld[0], ld[2], ld[4], ld[6]]

def test_localized_day_getitem_int_s29_4():
    ld = calendar._localized_day('%A')
    name = ld[0]
    assert isinstance(name, str)
    assert name == ld._days[0](ld.format)

# === Segment 30 ===
import calendar

def test_localized_month_len_s30_1():
    lm = calendar._localized_month('%B')
    assert len(lm) == 13
    assert lm.__len__() == 13
    assert isinstance(len(lm), int)

# === Segment 31 ===
import calendar

def test_localized_day_len_returns_seven_s31_1():
    ld = calendar._localized_day('%A')
    assert len(ld) == 7
    assert ld.__len__() == 7
    assert isinstance(len(ld), int)
    assert len(ld) == 7

# === Segment 32 ===
import sys
import datetime
import pytest
import calendar

def _run_main(monkeypatch, argv):
    """Run calendar.main with given argv, capturing stdout and SystemExit."""
    captured = {}

    class FakeStdout:

        def __init__(self):
            self.text = []
            self.buffer = self

        def write(self, data):
            if isinstance(data, bytes):
                self.text.append(data.decode('utf-8', 'replace'))
            else:
                self.text.append(data)

        def getvalue(self):
            return ''.join(self.text)
    fake = FakeStdout()
    monkeypatch.setattr(sys, 'stdout', fake)
    monkeypatch.setattr(sys, 'argv', ['calendar'] + argv)
    try:
        calendar.main(argv)
    except SystemExit as e:
        captured['exit'] = e.code
    except calendar.IllegalMonthError as e:
        captured['illegal_month'] = e
    captured['output'] = fake.getvalue()
    return captured

def test_main_text_default_year_s32_1(monkeypatch):
    """Cover text path with no year/month, default options."""
    res = _run_main(monkeypatch, [])
    assert 'exit' not in res
    assert str(datetime.date.today().year) in res['output']

def test_main_text_specific_year_s32_2(monkeypatch):
    """Cover text path with explicit year."""
    res = _run_main(monkeypatch, ['2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_specific_year_month_s32_3(monkeypatch):
    """Cover text path with explicit year and month."""
    res = _run_main(monkeypatch, ['2020', '5'])
    assert 'exit' not in res
    assert 'May' in res['output'] or '2020' in res['output']

def test_main_text_with_options_s32_4(monkeypatch):
    """Cover text path with width, lines, spacing, months options."""
    res = _run_main(monkeypatch, ['-w', '3', '-l', '2', '-s', '4', '-m', '2', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_locale_s32_5(monkeypatch):
    """Cover text path with locale and encoding."""
    res = _run_main(monkeypatch, ['-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_encoding_s32_6(monkeypatch):
    """Cover text path with encoding only."""
    res = _run_main(monkeypatch, ['-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_first_weekday_s32_7(monkeypatch):
    """Cover text path with first-weekday option."""
    res = _run_main(monkeypatch, ['-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_default_year_s32_8(monkeypatch):
    """Cover html path with no year, default options."""
    res = _run_main(monkeypatch, ['-t', 'html'])
    assert 'exit' not in res
    assert '<html' in res['output'].lower() or 'html' in res['output'].lower()

def test_main_html_specific_year_s32_9(monkeypatch):
    """Cover html path with explicit year."""
    res = _run_main(monkeypatch, ['-t', 'html', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_with_css_s32_10(monkeypatch):
    """Cover html path with css option."""
    res = _run_main(monkeypatch, ['-t', 'html', '-c', 'style.css', '2020'])
    assert 'exit' not in res
    assert 'style.css' in res['output']

def test_main_html_locale_s32_11(monkeypatch):
    """Cover html path with locale and encoding."""
    res = _run_main(monkeypatch, ['-t', 'html', '-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_encoding_s32_12(monkeypatch):
    """Cover html path with encoding only."""
    res = _run_main(monkeypatch, ['-t', 'html', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_first_weekday_s32_13(monkeypatch):
    """Cover html path with first-weekday option."""
    res = _run_main(monkeypatch, ['-t', 'html', '-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_month_error_s32_14(monkeypatch):
    """Cover html path with month argument -> error."""
    res = _run_main(monkeypatch, ['-t', 'html', '2020', '5'])
    assert res.get('exit') in (1, 2)

def test_main_locale_without_encoding_error_s32_15(monkeypatch):
    """Cover locale without encoding -> error."""
    res = _run_main(monkeypatch, ['-L', 'en_US.UTF-8', '2020'])
    assert res.get('exit') in (1, 2)

def test_main_text_invalid_month_s32_16(monkeypatch):
    """Cover text path with invalid month -> error."""
    res = _run_main(monkeypatch, ['2020', '13'])
    assert res.get('exit') in (1, 2) or 'illegal_month' in res

def test_main_text_month_zero_s32_17(monkeypatch):
    """Cover text path with month 0 -> error."""
    res = _run_main(monkeypatch, ['2020', '0'])
    assert res.get('exit') in (1, 2) or 'illegal_month' in res

def test_main_text_negative_month_s32_18(monkeypatch):
    """Cover text path with negative month -> error."""
    res = _run_main(monkeypatch, ['2020', '-1'])
    assert res.get('exit') in (1, 2) or 'illegal_month' in res

def test_main_text_year_only_with_spacing_months_s32_19(monkeypatch):
    """Cover text path with year only and spacing/months options."""
    res = _run_main(monkeypatch, ['-s', '3', '-m', '4', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_month_with_width_lines_s32_20(monkeypatch):
    """Cover text path with month and width/lines options."""
    res = _run_main(monkeypatch, ['-w', '4', '-l', '3', '2020', '6'])
    assert 'exit' not in res
    assert 'June' in res['output'] or '2020' in res['output']

def test_main_text_locale_encoding_month_s32_21(monkeypatch):
    """Cover text path with locale, encoding, and month."""
    res = _run_main(monkeypatch, ['-L', 'en_US.UTF-8', '-e', 'utf-8', '2020', '6'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_locale_encoding_year_s32_22(monkeypatch):
    """Cover html path with locale, encoding, and year."""
    res = _run_main(monkeypatch, ['-t', 'html', '-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_css_encoding_s32_23(monkeypatch):
    """Cover html path with css and encoding."""
    res = _run_main(monkeypatch, ['-t', 'html', '-c', 'my.css', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert 'my.css' in res['output']

def test_main_text_default_year_with_options_s32_24(monkeypatch):
    """Cover text path with no year but options."""
    res = _run_main(monkeypatch, ['-w', '3', '-l', '2', '-s', '5', '-m', '2'])
    assert 'exit' not in res
    assert str(datetime.date.today().year) in res['output']

def test_main_html_default_year_with_css_s32_25(monkeypatch):
    """Cover html path with no year but css option."""
    res = _run_main(monkeypatch, ['-t', 'html', '-c', 'style.css'])
    assert 'exit' not in res
    assert 'style.css' in res['output']

def test_main_text_encoding_month_s32_26(monkeypatch):
    """Cover text path with encoding and month."""
    res = _run_main(monkeypatch, ['-e', 'utf-8', '2020', '6'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_encoding_year_s32_27(monkeypatch):
    """Cover html path with encoding and year."""
    res = _run_main(monkeypatch, ['-t', 'html', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_first_weekday_month_s32_28(monkeypatch):
    """Cover text path with first-weekday and month."""
    res = _run_main(monkeypatch, ['-f', '6', '2020', '6'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_first_weekday_year_s32_29(monkeypatch):
    """Cover html path with first-weekday and year."""
    res = _run_main(monkeypatch, ['-t', 'html', '-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_locale_encoding_year_only_s32_30(monkeypatch):
    """Cover text path with locale, encoding, and year only."""
    res = _run_main(monkeypatch, ['-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_locale_encoding_year_only_s32_31(monkeypatch):
    """Cover html path with locale, encoding, and year only."""
    res = _run_main(monkeypatch, ['-t', 'html', '-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_all_options_s32_32(monkeypatch):
    """Cover text path with all options."""
    res = _run_main(monkeypatch, ['-w', '3', '-l', '2', '-s', '4', '-m', '2', '-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_all_options_s32_33(monkeypatch):
    """Cover html path with all options."""
    res = _run_main(monkeypatch, ['-t', 'html', '-c', 'style.css', '-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_text_locale_encoding_all_options_s32_34(monkeypatch):
    """Cover text path with locale, encoding, and all options."""
    res = _run_main(monkeypatch, ['-L', 'en_US.UTF-8', '-e', 'utf-8', '-w', '3', '-l', '2', '-s', '4', '-m', '2', '-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']

def test_main_html_locale_encoding_all_options_s32_35(monkeypatch):
    """Cover html path with locale, encoding, and all options."""
    res = _run_main(monkeypatch, ['-t', 'html', '-L', 'en_US.UTF-8', '-e', 'utf-8', '-c', 'style.css', '-f', '6', '2020'])
    assert 'exit' not in res
    assert '2020' in res['output']
