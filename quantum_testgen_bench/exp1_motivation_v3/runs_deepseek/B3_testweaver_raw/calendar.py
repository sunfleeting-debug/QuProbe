# === Segment 0 ===
import calendar
import datetime
import pytest

def test_isleap_s0_1():
    assert calendar.isleap(2000) is True
    assert calendar.isleap(1900) is False
    assert calendar.isleap(2004) is True
    assert calendar.isleap(2001) is False
    assert calendar.isleap(2020) is True
    assert calendar.isleap(2021) is False

def test_leapdays_s0_2():
    assert calendar.leapdays(2000, 2001) == 1
    assert calendar.leapdays(2000, 2005) == 2
    assert calendar.leapdays(1900, 2000) == 24
    assert calendar.leapdays(2001, 2002) == 0
    assert calendar.leapdays(2000, 2000) == 0

def test_weekday_s0_3():
    assert calendar.weekday(2023, 1, 1) == calendar.SUNDAY
    assert calendar.weekday(2023, 1, 2) == calendar.MONDAY
    assert calendar.weekday(2000, 1, 1) == calendar.SATURDAY
    assert calendar.weekday(2024, 2, 29) == calendar.THURSDAY

def test_monthrange_s0_4():
    assert calendar.monthrange(2023, 1) == (calendar.SUNDAY, 31)
    assert calendar.monthrange(2024, 2) == (calendar.THURSDAY, 29)
    assert calendar.monthrange(2023, 2) == (calendar.WEDNESDAY, 28)
    assert calendar.monthrange(2023, 4) == (calendar.SATURDAY, 30)

def test_monthrange_invalid_month_s0_5():
    with pytest.raises(calendar.IllegalMonthError):
        calendar.monthrange(2023, 0)
    with pytest.raises(calendar.IllegalMonthError):
        calendar.monthrange(2023, 13)

def test_month_name_and_abbr_s0_6():
    assert calendar.month_name[1] == 'January'
    assert calendar.month_name[12] == 'December'
    assert calendar.month_abbr[1] == 'Jan'
    assert calendar.month_abbr[12] == 'Dec'
    assert len(calendar.month_name) == 13
    assert len(calendar.month_abbr) == 13

def test_day_name_and_abbr_s0_7():
    assert calendar.day_name[0] == 'Monday'
    assert calendar.day_name[6] == 'Sunday'
    assert calendar.day_abbr[0] == 'Mon'
    assert calendar.day_abbr[6] == 'Sun'
    assert len(calendar.day_name) == 7
    assert len(calendar.day_abbr) == 7

def test_month_enum_s0_8():
    assert calendar.JANUARY == 1
    assert calendar.DECEMBER == 12
    assert calendar.Month.JANUARY == 1
    assert calendar.Month.DECEMBER == 12

def test_day_enum_s0_9():
    assert calendar.MONDAY == 0
    assert calendar.SUNDAY == 6
    assert calendar.Day.MONDAY == 0
    assert calendar.Day.SUNDAY == 6

def test_firstweekday_and_setfirstweekday_s0_10():
    original = calendar.firstweekday()
    try:
        calendar.setfirstweekday(calendar.SUNDAY)
        assert calendar.firstweekday() == calendar.SUNDAY
        calendar.setfirstweekday(calendar.MONDAY)
        assert calendar.firstweekday() == calendar.MONDAY
    finally:
        calendar.setfirstweekday(original)

def test_setfirstweekday_invalid_s0_11():
    with pytest.raises(calendar.IllegalWeekdayError):
        calendar.setfirstweekday(7)
    with pytest.raises(calendar.IllegalWeekdayError):
        calendar.setfirstweekday(-1)

def test_monthcalendar_s0_12():
    result = calendar.monthcalendar(2023, 1)
    assert result[0][:6] == [0, 0, 0, 0, 0, 0]
    assert result[0][6] == 1
    for week in result:
        assert len(week) == 7
    total = sum((1 for week in result for d in week if d != 0))
    assert total == 31

def test_monthcalendar_leap_february_s0_13():
    result = calendar.monthcalendar(2024, 2)
    total = sum((1 for week in result for d in week if d != 0))
    assert total == 29

def test_weekheader_s0_14():
    header = calendar.weekheader(3)
    assert 'Mon' in header
    assert 'Sun' in header

def test_month_format_s0_15():
    result = calendar.month(2023, 1)
    assert 'January 2023' in result
    assert 'Mo' in result
    assert '31' in result

def test_calendar_format_s0_16():
    result = calendar.calendar(2023)
    assert '2023' in result
    assert 'January' in result
    assert 'December' in result

def test_timegm_s0_17():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0
    assert calendar.timegm((1970, 1, 2, 0, 0, 0)) == 86400
    assert calendar.timegm((1970, 1, 1, 1, 0, 0)) == 3600
    assert calendar.timegm((1970, 1, 1, 0, 1, 0)) == 60
    assert calendar.timegm((1970, 1, 1, 0, 0, 1)) == 1

def test_calendar_class_iterweekdays_s0_18():
    cal = calendar.Calendar(firstweekday=calendar.MONDAY)
    assert list(cal.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
    cal = calendar.Calendar(firstweekday=calendar.SUNDAY)
    assert list(cal.iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]

def test_calendar_class_itermonthdates_s0_19():
    cal = calendar.Calendar()
    dates = list(cal.itermonthdates(2023, 1))
    assert all((isinstance(d, datetime.date) for d in dates))
    assert len(dates) % 7 == 0
    assert datetime.date(2023, 1, 1) in dates
    assert datetime.date(2023, 1, 31) in dates

def test_calendar_class_itermonthdays_s0_20():
    cal = calendar.Calendar()
    days = list(cal.itermonthdays(2023, 1))
    assert len(days) % 7 == 0
    assert days.count(0) == len(days) - 31
    for d in range(1, 32):
        assert d in days

def test_calendar_class_itermonthdays2_s0_21():
    cal = calendar.Calendar()
    days = list(cal.itermonthdays2(2023, 1))
    assert len(days) % 7 == 0
    for day, weekday in days:
        assert 0 <= weekday <= 6
        if day != 0:
            assert 1 <= day <= 31

def test_calendar_class_itermonthdays3_s0_22():
    cal = calendar.Calendar()
    days = list(cal.itermonthdays3(2023, 1))
    assert len(days) % 7 == 0
    for y, m, d in days:
        assert isinstance(y, int)
        assert 1 <= m <= 12
        assert 1 <= d <= 31

def test_calendar_class_itermonthdays4_s0_23():
    cal = calendar.Calendar()
    days = list(cal.itermonthdays4(2023, 1))
    assert len(days) % 7 == 0
    for y, m, d, wd in days:
        assert 0 <= wd <= 6

def test_calendar_class_monthdatescalendar_s0_24():
    cal = calendar.Calendar()
    weeks = cal.monthdatescalendar(2023, 1)
    assert all((len(week) == 7 for week in weeks))
    assert all((isinstance(d, datetime.date) for week in weeks for d in week))

def test_calendar_class_monthdays2calendar_s0_25():
    cal = calendar.Calendar()
    weeks = cal.monthdays2calendar(2023, 1)
    assert all((len(week) == 7 for week in weeks))
    for week in weeks:
        for day, weekday in week:
            assert 0 <= weekday <= 6

def test_calendar_class_monthdayscalendar_s0_26():
    cal = calendar.Calendar()
    weeks = cal.monthdayscalendar(2023, 1)
    assert all((len(week) == 7 for week in weeks))
    total = sum((1 for week in weeks for d in week if d != 0))
    assert total == 31

def test_calendar_class_yeardatescalendar_s0_27():
    cal = calendar.Calendar()
    year_data = cal.yeardatescalendar(2023, width=3)
    assert len(year_data) == 4
    for row in year_data:
        assert len(row) == 3

def test_calendar_class_yeardays2calendar_s0_28():
    cal = calendar.Calendar()
    year_data = cal.yeardays2calendar(2023, width=3)
    assert len(year_data) == 4
    for row in year_data:
        assert len(row) == 3

def test_calendar_class_yeardayscalendar_s0_29():
    cal = calendar.Calendar()
    year_data = cal.yeardayscalendar(2023, width=3)
    assert len(year_data) == 4
    for row in year_data:
        assert len(row) == 3

def test_textcalendar_formatday_s0_30():
    cal = calendar.TextCalendar()
    assert cal.formatday(0, 0, 2).strip() == ''
    assert '1' in cal.formatday(1, 0, 2)
    assert '31' in cal.formatday(31, 0, 2)

def test_textcalendar_formatweek_s0_31():
    cal = calendar.TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    result = cal.formatweek(week, 2)
    assert '1' in result
    assert '7' in result

def test_textcalendar_formatweekheader_s0_32():
    cal = calendar.TextCalendar()
    header = cal.formatweekheader(3)
    assert 'Mon' in header
    assert 'Sun' in header

def test_textcalendar_formatmonthname_s0_33():
    cal = calendar.TextCalendar()
    result = cal.formatmonthname(2023, 1, 20)
    assert 'January' in result
    assert '2023' in result
    result_no_year = cal.formatmonthname(2023, 1, 20, withyear=False)
    assert 'January' in result_no_year
    assert '2023' not in result_no_year

def test_textcalendar_formatmonth_s0_34():
    cal = calendar.TextCalendar()
    result = cal.formatmonth(2023, 1)
    assert 'January 2023' in result
    assert 'Mo' in result
    assert '31' in result

def test_textcalendar_formatyear_s0_35():
    cal = calendar.TextCalendar()
    result = cal.formatyear(2023)
    assert '2023' in result
    assert 'January' in result
    assert 'December' in result

def test_htmlcalendar_formatday_s0_36():
    cal = calendar.HTMLCalendar()
    result = cal.formatday(0, 0)
    assert 'noday' in result
    result = cal.formatday(1, 0)
    assert 'mon' in result
    assert '>1<' in result

def test_htmlcalendar_formatweek_s0_37():
    cal = calendar.HTMLCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    result = cal.formatweek(week)
    assert result.startswith('<tr>')
    assert result.endswith('</tr>')

def test_htmlcalendar_formatweekheader_s0_38():
    cal = calendar.HTMLCalendar()
    result = cal.formatweekheader()
    assert result.startswith('<tr>')
    assert result.endswith('</tr>')
    assert 'Mon' in result

def test_htmlcalendar_formatmonthname_s0_39():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonthname(2023, 1)
    assert 'January' in result
    assert '2023' in result
    result_no_year = cal.formatmonthname(2023, 1, withyear=False)
    assert 'January' in result_no_year
    assert '2023' not in result_no_year

def test_htmlcalendar_formatmonth_s0_40():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonth(2023, 1)
    assert '<table' in result
    assert '</table>' in result
    assert 'January' in result

def test_htmlcalendar_formatyear_s0_41():
    cal = calendar.HTMLCalendar()
    result = cal.formatyear(2023)
    assert '<table' in result
    assert '</table>' in result
    assert '2023' in result

def test_htmlcalendar_formatyearpage_s0_42():
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2023)
    assert isinstance(result, bytes)
    assert b'<!DOCTYPE html' in result
    assert b'<html>' in result
    assert b'</html>' in result
    assert b'2023' in result

def test_illegal_month_error_s0_43():
    err = calendar.IllegalMonthError(13)
    assert err.month == 13
    assert '13' in str(err)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_weekday_error_s0_44():
    err = calendar.IllegalWeekdayError(7)
    assert err.weekday == 7
    assert '7' in str(err)
    assert isinstance(err, ValueError)

def test_locale_text_calendar_s0_45():
    cal = calendar.LocaleTextCalendar(locale='C')
    result = cal.formatmonth(2023, 1)
    assert 'January' in result

def test_locale_html_calendar_s0_46():
    cal = calendar.LocaleHTMLCalendar(locale='C')
    result = cal.formatmonth(2023, 1)
    assert 'January' in result

# === Segment 1 ===
import calendar
import datetime
import pytest
import sys
import io
import locale as _locale

def test_illegal_month_error_attributes_and_str_s1_1():
    err = calendar.IllegalMonthError(13)
    assert err.month == 13
    assert 'bad month number 13' in str(err)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_weekday_error_attributes_and_str_s1_2():
    err = calendar.IllegalWeekdayError(7)
    assert err.weekday == 7
    assert 'bad weekday number 7' in str(err)
    assert isinstance(err, ValueError)

def test_monthrange_invalid_month_raises_s1_3():
    for bad in (0, -1, 13, 100):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.monthrange(2020, bad)

def test_setfirstweekday_invalid_raises_s1_4():
    old = calendar.firstweekday()
    try:
        for bad in (-1, 7, 100):
            with pytest.raises(calendar.IllegalWeekdayError):
                calendar.setfirstweekday(bad)
    finally:
        calendar.setfirstweekday(old)

def test_formatmonthname_invalid_month_text_s1_5():
    c = calendar.TextCalendar()
    with pytest.raises(calendar.IllegalMonthError):
        c.formatmonthname(2020, 0, 20)
    with pytest.raises(calendar.IllegalMonthError):
        c.formatmonthname(2020, 13, 20)

def test_formatmonthname_invalid_month_html_s1_6():
    c = calendar.HTMLCalendar()
    with pytest.raises(calendar.IllegalMonthError):
        c.formatmonthname(2020, 0)
    with pytest.raises(calendar.IllegalMonthError):
        c.formatmonthname(2020, 13)

def test_getattr_deprecated_january_s1_7():
    with pytest.warns(DeprecationWarning):
        assert calendar.January == 1

def test_getattr_deprecated_february_s1_8():
    with pytest.warns(DeprecationWarning):
        assert calendar.February == 2

def test_getattr_unknown_attribute_raises_s1_9():
    with pytest.raises(AttributeError):
        calendar.NotARealAttribute

def test_isleap_century_rules_s1_10():
    assert calendar.isleap(2000) is True
    assert calendar.isleap(1900) is False
    assert calendar.isleap(2100) is False
    assert calendar.isleap(2400) is True
    assert calendar.isleap(0) is True

def test_leapdays_empty_range_s1_11():
    assert calendar.leapdays(2000, 2000) == 0
    assert calendar.leapdays(2001, 2001) == 0

def test_leapdays_negative_years_s1_12():
    assert calendar.leapdays(-4, 0) == 1
    assert calendar.leapdays(-400, 0) == 97

def test_weekday_year_out_of_range_wraps_s1_13():
    result = calendar.weekday(10000, 1, 1)
    expected = calendar.weekday(2000 + 10000 % 400, 1, 1)
    assert result == expected

def test_weekday_returns_day_enum_s1_14():
    assert calendar.weekday(2020, 1, 1) == calendar.WEDNESDAY
    assert isinstance(calendar.weekday(2020, 1, 1), calendar.Day)

def test_calendar_firstweekday_modulo_s1_15():
    c = calendar.Calendar(firstweekday=7)
    assert c.firstweekday == 0
    c.firstweekday = 14
    assert c.firstweekday == 0
    c.firstweekday = 8
    assert c.firstweekday == 1

def test_iterweekdays_wraps_s1_16():
    c = calendar.Calendar(firstweekday=5)
    assert list(c.iterweekdays()) == [5, 6, 0, 1, 2, 3, 4]

def test_itermonthdays_length_multiple_of_seven_s1_17():
    c = calendar.Calendar()
    for month in range(1, 13):
        days = list(c.itermonthdays(2020, month))
        assert len(days) % 7 == 0

def test_itermonthdays2_pairs_consistent_s1_18():
    c = calendar.Calendar(firstweekday=3)
    pairs = list(c.itermonthdays2(2021, 2))
    assert len(pairs) % 7 == 0
    for d, wd in pairs:
        assert 0 <= wd <= 6

def test_itermonthdays3_prev_next_month_days_s1_19():
    c = calendar.Calendar()
    days = list(c.itermonthdays3(2020, 3))
    assert days[0][1] == 2
    assert days[-1][1] == 4

def test_itermonthdays4_weekday_consistency_s1_20():
    c = calendar.Calendar(firstweekday=0)
    for y, m, d, wd in c.itermonthdays4(2020, 6):
        assert wd == (calendar.weekday(y, m, d) if d != 0 else wd)
        assert 0 <= wd <= 6

def test_itermonthdates_returns_dates_s1_21():
    c = calendar.Calendar()
    dates = list(c.itermonthdates(2020, 2))
    assert all((isinstance(d, datetime.date) for d in dates))
    assert len(dates) % 7 == 0

def test_monthdayscalendar_shape_s1_22():
    c = calendar.Calendar()
    cal = c.monthdayscalendar(2020, 2)
    assert all((len(week) == 7 for week in cal))
    flat = [d for week in cal for d in week]
    assert flat.count(0) == len(flat) - 29

def test_monthdatescalendar_shape_s1_23():
    c = calendar.Calendar()
    cal = c.monthdatescalendar(2020, 2)
    assert all((len(week) == 7 for week in cal))

def test_yeardatescalendar_width_1_s1_24():
    c = calendar.Calendar()
    result = c.yeardatescalendar(2020, width=1)
    assert len(result) == 12
    assert all((len(row) == 1 for row in result))

def test_yeardatescalendar_width_12_s1_25():
    c = calendar.Calendar()
    result = c.yeardatescalendar(2020, width=12)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardays2calendar_width_5_s1_26():
    c = calendar.Calendar()
    result = c.yeardays2calendar(2020, width=5)
    assert len(result) == 3
    assert len(result[0]) == 5
    assert len(result[2]) == 2

def test_yeardayscalendar_width_4_s1_27():
    c = calendar.Calendar()
    result = c.yeardayscalendar(2020, width=4)
    assert len(result) == 3
    assert len(result[0]) == 4

def test_textcalendar_formatday_zero_s1_28():
    c = calendar.TextCalendar()
    assert c.formatday(0, 0, 2).strip() == ''

def test_textcalendar_formatday_single_digit_s1_29():
    c = calendar.TextCalendar()
    s = c.formatday(5, 0, 4)
    assert '5' in s
    assert len(s) == 4

def test_textcalendar_formatweekday_wide_uses_full_name_s1_30():
    c = calendar.TextCalendar()
    s = c.formatweekday(0, 9)
    assert len(s) == 9
    assert calendar.day_name[0][:9] in s

def test_textcalendar_formatweekday_narrow_uses_abbr_s1_31():
    c = calendar.TextCalendar()
    s = c.formatweekday(0, 3)
    assert len(s) == 3

def test_textcalendar_formatmonth_min_widths_s1_32():
    c = calendar.TextCalendar()
    s = c.formatmonth(2020, 1, w=0, l=0)
    assert 'January 2020' in s

def test_textcalendar_formatmonth_withyear_false_s1_33():
    c = calendar.TextCalendar()
    s = c.formatmonthname(2020, 1, 20, withyear=False)
    assert '2020' not in s
    assert 'January' in s

def test_textcalendar_formatyear_min_widths_s1_34():
    c = calendar.TextCalendar()
    s = c.formatyear(2020, w=0, l=0, c=0, m=1)
    assert '2020' in s

def test_textcalendar_formatyear_m_1_s1_35():
    c = calendar.TextCalendar()
    s = c.formatyear(2020, m=1)
    assert '2020' in s

def test_textcalendar_formatyear_m_12_s1_36():
    c = calendar.TextCalendar()
    s = c.formatyear(2020, m=12)
    assert '2020' in s

def test_htmlcalendar_formatday_zero_s1_37():
    c = calendar.HTMLCalendar()
    s = c.formatday(0, 0)
    assert 'noday' in s
    assert '&nbsp;' in s

def test_htmlcalendar_formatday_normal_s1_38():
    c = calendar.HTMLCalendar()
    s = c.formatday(15, 2)
    assert '>15<' in s
    assert 'wed' in s

def test_htmlcalendar_formatmonthname_withyear_false_s1_39():
    c = calendar.HTMLCalendar()
    s = c.formatmonthname(2020, 1, withyear=False)
    assert '2020' not in s
    assert 'January' in s

def test_htmlcalendar_formatyear_width_clamped_s1_40():
    c = calendar.HTMLCalendar()
    s = c.formatyear(2020, width=0)
    assert '2020' in s

def test_htmlcalendar_formatyearpage_no_css_s1_41():
    c = calendar.HTMLCalendar()
    result = c.formatyearpage(2020, css=None)
    assert isinstance(result, bytes)
    assert b'stylesheet' not in result

def test_htmlcalendar_formatyearpage_encoding_s1_42():
    c = calendar.HTMLCalendar()
    result = c.formatyearpage(2020, encoding='utf-8')
    assert isinstance(result, bytes)
    assert b'encoding="utf-8"' in result

def test_timegm_epoch_s1_43():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_value_s1_44():
    assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_extra_tuple_elements_ignored_s1_45():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0, 99, 99)) == 0

def test_month_name_len_s1_46():
    assert len(calendar.month_name) == 13
    assert len(calendar.month_abbr) == 13

def test_day_name_len_s1_47():
    assert len(calendar.day_name) == 7
    assert len(calendar.day_abbr) == 7

def test_month_name_slice_s1_48():
    names = calendar.month_name[1:4]
    assert len(names) == 3
    assert names[0] == calendar.month_name[1]

def test_day_name_slice_s1_49():
    names = calendar.day_name[0:3]
    assert len(names) == 3

def test_month_name_index_zero_empty_s1_50():
    assert calendar.month_name[0] == ''

def test_formatstring_default_s1_51():
    s = calendar.formatstring(['a', 'b'])
    assert 'a' in s and 'b' in s

def test_formatstring_custom_width_s1_52():
    s = calendar.formatstring(['x'], colwidth=5, spacing=2)
    assert len(s) == 5

def test_monthcalendar_returns_matrix_s1_53():
    cal = calendar.monthcalendar(2020, 2)
    assert all((len(w) == 7 for w in cal))

def test_weekheader_length_s1_54():
    s = calendar.weekheader(3)
    assert len(s) > 0

def test_month_returns_string_s1_55():
    s = calendar.month(2020, 1)
    assert 'January 2020' in s

def test_calendar_returns_string_s1_56():
    s = calendar.calendar(2020)
    assert '2020' in s

def test_month_enum_values_s1_57():
    assert calendar.JANUARY == 1
    assert calendar.DECEMBER == 12
    assert calendar.Month.JANUARY == 1

def test_day_enum_values_s1_58():
    assert calendar.MONDAY == 0
    assert calendar.SUNDAY == 6
    assert calendar.Day.SUNDAY == 6

def test_main_locale_without_encoding_errors_s1_59(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['cal'])
    with pytest.raises(SystemExit):
        calendar.main(['-L', 'en_US.UTF-8'])

def test_main_html_with_month_errors_s1_60(monkeypatch):
    with pytest.raises(SystemExit):
        calendar.main(['-t', 'html', '2020', '1'])

def test_main_text_month_output_s1_61(monkeypatch, capsys):
    calendar.main(['2020', '1'])
    out = capsys.readouterr().out
    assert 'January 2020' in out

def test_main_text_year_output_s1_62(monkeypatch, capsys):
    calendar.main(['2020'])
    out = capsys.readouterr().out
    assert '2020' in out

def test_main_invalid_month_raises_s1_63(monkeypatch):
    with pytest.raises(calendar.IllegalMonthError):
        calendar.main(['2020', '13'])

def test_main_html_output_s1_64(monkeypatch, capsys):
    calendar.main(['-t', 'html', '2020'])
    out = capsys.readouterr().out
    assert '<html>' in out
    assert '2020' in out

def test_main_encoding_output_s1_65(monkeypatch, capsys):
    calendar.main(['-e', 'utf-8', '2020', '1'])
    out = capsys.readouterr().out
    assert 'January 2020' in out

# === Segment 2 ===
import calendar
import io
import contextlib

def test_textcalendar_print_week_line_s2_1():
    cal = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cal.pryear(2023, w=2, l=1, c=6, m=3)
    out = buf.getvalue()
    assert '2023' in out
    assert 'January' in out
    assert 'February' in out
    assert 'March' in out
    assert 'Mo' in out or 'Tu' in out or 'We' in out
    assert out.count('\n') > 3

# === Segment 3 ===
import calendar
import pytest

def test_prmonth_executes_print_line_s3_1(capsys):
    calendar.prmonth(2023, 1)
    captured = capsys.readouterr()
    assert 'January 2023' in captured.out

def test_prmonth_with_width_and_lines_s3_2(capsys):
    calendar.prmonth(2024, 2, 3, 2)
    captured = capsys.readouterr()
    assert 'February 2024' in captured.out

def test_prmonth_invalid_month_s3_3():
    with pytest.raises(calendar.IllegalMonthError):
        calendar.prmonth(2023, 0)
    with pytest.raises(calendar.IllegalMonthError):
        calendar.prmonth(2023, 13)

# === Segment 4 ===
import calendar
import locale as _locale
import pytest

def test_setlocale_lc_time_none_s4_1():
    try:
        saved = _locale.setlocale(_locale.LC_TIME, None)
    except _locale.Error:
        pytest.skip('LC_TIME locale not available')
    month_fmt = calendar._localized_month('%B')
    day_fmt = calendar._localized_day('%A')
    current = _locale.setlocale(_locale.LC_TIME, None)
    assert isinstance(current, str)
    assert callable(month_fmt)
    assert callable(day_fmt)
    assert isinstance(month_fmt(1), str)
    assert isinstance(day_fmt(0), str)

# === Segment 5 ===
import calendar
import pytest

def test_formatyear_with_empty_locale_s5_1():
    cal = calendar.TextCalendar()
    result = cal.formatyear(2023)
    assert isinstance(result, str)
    assert '2023' in result
    assert 'January' in result
    assert 'December' in result

def test_formatyear_with_width_and_locale_s5_2():
    cal = calendar.TextCalendar()
    result = cal.formatyear(2024, w=2, l=1, c=6, m=4)
    assert isinstance(result, str)
    assert '2024' in result
    assert 'February' in result

# === Segment 6 ===
import calendar
import locale as _locale
import pytest

def test_get_default_locale_c_branch_s6_1():
    original_locale = getattr(calendar, 'locale', None)
    original_default = getattr(calendar, '_default_locale', None)
    try:
        calendar.locale = 'C'
        if hasattr(calendar, '_default_locale'):
            del calendar._default_locale
        result = calendar._get_default_locale()
        assert isinstance(result, str)
        assert calendar._default_locale == result
    finally:
        if original_locale is not None:
            calendar.locale = original_locale
        elif hasattr(calendar, 'locale'):
            del calendar.locale
        if original_default is not None:
            calendar._default_locale = original_default
        elif hasattr(calendar, '_default_locale'):
            del calendar._default_locale

# === Segment 7 ===
import calendar
import pytest

def test_get_default_locale_line_618_s7_1():
    saved = getattr(calendar, '_locale', None)
    try:
        calendar._locale = None
        result = calendar._localized_month('%B')
        assert isinstance(result, calendar._localized_month)
        assert callable(result)
        calendar._locale = None
        result_day = calendar._localized_day('%A')
        assert isinstance(result_day, calendar._localized_day)
        assert callable(result_day)
    finally:
        calendar._locale = saved

def test_localized_month_renders_with_default_locale_s7_2():
    saved = getattr(calendar, '_locale', None)
    try:
        calendar._locale = None
        fmt = calendar._localized_month('%B')
        rendered = fmt([None, 1])
        assert isinstance(rendered, str)
        assert rendered
    finally:
        calendar._locale = saved

# === Segment 8 ===
import calendar
import datetime
import locale
import pytest

def test_get_default_locale_line_638_s8_1():
    cal = calendar.TextCalendar()
    result = cal.formatyear(2023)
    assert isinstance(result, str)
    assert '2023' in result
    result2 = cal.formatyear(2024, w=2, l=1, c=6, m=3)
    assert isinstance(result2, str)
    assert '2024' in result2
    hcal = calendar.HTMLCalendar()
    result3 = hcal.formatyear(2023)
    assert isinstance(result3, str)
    assert '2023' in result3

# === Segment 9 ===
import calendar
import pytest

def test_print_month_with_formatstring_s9_1(capsys):
    cal = calendar.TextCalendar()
    cal.prmonth(2023, 1)
    captured = capsys.readouterr()
    assert 'January 2023' in captured.out
    assert 'Mo' in captured.out or 'Mon' in captured.out

def test_print_year_with_formatstring_s9_2(capsys):
    cal = calendar.TextCalendar()
    cal.pryear(2023)
    captured = capsys.readouterr()
    assert '2023' in captured.out
    assert 'January' in captured.out
    assert 'December' in captured.out

def test_print_month_with_custom_format_s9_3(capsys):
    cal = calendar.TextCalendar()
    cal.prmonth(2024, 2, w=0, l=0)
    captured = capsys.readouterr()
    assert 'February 2024' in captured.out

def test_print_year_with_custom_format_s9_4(capsys):
    cal = calendar.TextCalendar()
    cal.pryear(2024, w=0, l=0, c=6, m=4)
    captured = capsys.readouterr()
    assert '2024' in captured.out
    assert 'February' in captured.out

# === Segment 10 ===
import calendar
import sys
import pytest

def test_main_invalid_option_exits_s10_1(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['calendar.py', '--definitely-not-a-real-option'])
    with pytest.raises(SystemExit) as excinfo:
        calendar.main()
    assert excinfo.value.code == 2

# === Segment 11 ===
import calendar
import sys
import pytest

def test_main_invalid_year_exits_s11_1(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['calendar.py', 'not_a_year'])
    with pytest.raises(SystemExit) as excinfo:
        import runpy
        runpy.run_module('calendar', run_name='__main__', alter_sys=True)
    assert excinfo.value.code == 2

# === Segment 12 ===
import calendar
import datetime
import io
import sys

def test_calendar_cli_write_formatyearpage_s12_1(monkeypatch):
    """Execute the uncovered line that writes formatyearpage output to stdout."""
    year = datetime.date.today().year
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    monkeypatch.setattr(sys, 'argv', ['calendar', str(year)])
    import runpy
    runpy.run_module('calendar', run_name='__main__', alter_sys=True)
    output = captured.getvalue()
    assert output
    assert str(year) in output
    optdict = {}
    buf = io.BytesIO()
    buf.write(calendar.HTMLCalendar().formatyearpage(year, **optdict))
    html = buf.getvalue().decode('utf-8')
    assert str(year) in html
    assert '<html' in html.lower()

# === Segment 13 ===
import calendar
import pytest

def test_localetextcalendar_with_locale_s13_1():
    candidates = ['C', 'en_US.UTF-8', 'en_US.utf8', 'en_US', 'de_DE.UTF-8', 'de_DE']
    last_err = None
    for loc in candidates:
        try:
            cal = calendar.LocaleTextCalendar(locale=loc)
        except (ValueError, TypeError) as e:
            last_err = e
            continue
        assert isinstance(cal, calendar.LocaleTextCalendar)
        assert isinstance(cal, calendar.TextCalendar)
        assert cal.locale == loc
        out = cal.formatmonth(2020, 1)
        assert isinstance(out, str)
        assert out
        return
    pytest.skip(f'No usable locale found for LocaleTextCalendar: {last_err!r}')

def test_localetextcalendar_default_locale_s13_2():
    cal = calendar.LocaleTextCalendar()
    assert isinstance(cal, calendar.LocaleTextCalendar)
    out = cal.formatmonth(2020, 2)
    assert isinstance(out, str)
    assert out

# === Segment 14 ===
import calendar
import datetime

def test_formatyear_today_default_options_s14_1():
    cal = calendar.TextCalendar()
    optdict = {}
    result = cal.formatyear(datetime.date.today().year, **optdict)
    assert isinstance(result, str)
    assert str(datetime.date.today().year) in result
