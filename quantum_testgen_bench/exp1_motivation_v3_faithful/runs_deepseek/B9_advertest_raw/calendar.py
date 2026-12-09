# === Segment 0 ===
import pytest
import datetime
import sys
import calendar
from calendar import IllegalMonthError, IllegalWeekdayError, setfirstweekday, firstweekday, isleap, leapdays, weekday, monthrange, monthcalendar, prmonth, month, prcal, calendar as calendar_func, timegm, month_name, month_abbr, day_name, day_abbr, Calendar, TextCalendar, HTMLCalendar, LocaleTextCalendar, LocaleHTMLCalendar, weekheader, Day, Month, JANUARY, FEBRUARY, MARCH, APRIL, MAY, JUNE, JULY, AUGUST, SEPTEMBER, OCTOBER, NOVEMBER, DECEMBER, MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY, SATURDAY, SUNDAY

def test_illegal_month_error_str_s0_1():
    err = IllegalMonthError(13)
    assert err.month == 13
    assert 'bad month number 13' in str(err)
    assert 'must be 1-12' in str(err)

def test_illegal_month_error_is_value_and_index_error_s0_2():
    err = IllegalMonthError(0)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_weekday_error_str_s0_3():
    err = IllegalWeekdayError(7)
    assert err.weekday == 7
    assert 'bad weekday number 7' in str(err)
    assert '0 (Monday) to 6 (Sunday)' in str(err)

def test_illegal_weekday_error_is_value_error_s0_4():
    err = IllegalWeekdayError(-1)
    assert isinstance(err, ValueError)

def test_getattr_january_deprecated_s0_5():
    with pytest.warns(DeprecationWarning):
        assert calendar.January == 1

def test_getattr_february_deprecated_s0_6():
    with pytest.warns(DeprecationWarning):
        assert calendar.February == 2

def test_getattr_unknown_raises_attribute_error_s0_7():
    with pytest.raises(AttributeError):
        calendar.NonExistentAttribute

def test_month_enum_values_s0_8():
    assert Month.JANUARY == 1
    assert Month.DECEMBER == 12
    assert int(Month.JUNE) == 6

def test_day_enum_values_s0_9():
    assert Day.MONDAY == 0
    assert Day.SUNDAY == 6
    assert int(Day.WEDNESDAY) == 2

def test_month_global_enum_constants_s0_10():
    assert JANUARY == 1
    assert DECEMBER == 12
    assert FEBRUARY == 2

def test_day_global_enum_constants_s0_11():
    assert MONDAY == 0
    assert SUNDAY == 6
    assert FRIDAY == 4

def test_isleap_regular_leap_year_s0_12():
    assert isleap(2020) is True
    assert isleap(2024) is True

def test_isleap_non_leap_year_s0_13():
    assert isleap(2019) is False
    assert isleap(2021) is False

def test_isleap_century_not_leap_s0_14():
    assert isleap(1900) is False
    assert isleap(2100) is False

def test_isleap_century_divisible_by_400_s0_15():
    assert isleap(2000) is True
    assert isleap(1600) is True

def test_isleap_year_zero_s0_16():
    assert isleap(0) is True

def test_leapdays_same_year_s0_17():
    assert leapdays(2020, 2020) == 0

def test_leapdays_simple_range_s0_18():
    assert leapdays(2000, 2001) == 1
    assert leapdays(2001, 2002) == 0

def test_leapdays_century_range_s0_19():
    assert leapdays(1900, 2001) == 25

def test_leapdays_large_range_s0_20():
    assert leapdays(1, 2001) == 485

def test_weekday_known_date_s0_21():
    assert weekday(2024, 1, 1) == MONDAY

def test_weekday_sunday_s0_22():
    assert weekday(2024, 1, 7) == SUNDAY

def test_weekday_returns_day_enum_s0_23():
    result = weekday(2024, 1, 1)
    assert isinstance(result, Day)

def test_weekday_out_of_range_year_wraps_s0_24():
    result = weekday(10000, 1, 1)
    assert 0 <= result <= 6

def test_weekday_invalid_date_raises_s0_25():
    with pytest.raises(ValueError):
        weekday(2024, 2, 30)

def test_monthrange_january_s0_26():
    day1, ndays = monthrange(2024, 1)
    assert day1 == MONDAY
    assert ndays == 31

def test_monthrange_february_leap_s0_27():
    day1, ndays = monthrange(2024, 2)
    assert ndays == 29

def test_monthrange_february_non_leap_s0_28():
    day1, ndays = monthrange(2023, 2)
    assert ndays == 28

def test_monthrange_april_s0_29():
    day1, ndays = monthrange(2024, 4)
    assert ndays == 30

def test_monthrange_invalid_month_zero_s0_30():
    with pytest.raises(IllegalMonthError):
        monthrange(2024, 0)

def test_monthrange_invalid_month_thirteen_s0_31():
    with pytest.raises(IllegalMonthError):
        monthrange(2024, 13)

def test_calendar_default_firstweekday_s0_32():
    c = Calendar()
    assert c.firstweekday == 0

def test_calendar_set_firstweekday_s0_33():
    c = Calendar()
    c.firstweekday = 6
    assert c.firstweekday == 6

def test_calendar_firstweekday_modulo_s0_34():
    c = Calendar()
    c.firstweekday = 7
    assert c.firstweekday == 0
    c.firstweekday = 13
    assert c.firstweekday == 6

def test_calendar_iterweekdays_default_s0_35():
    c = Calendar()
    assert list(c.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]

def test_calendar_iterweekdays_sunday_start_s0_36():
    c = Calendar(6)
    assert list(c.iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]

def test_calendar_itermonthdates_january_2024_s0_37():
    c = Calendar()
    dates = list(c.itermonthdates(2024, 1))
    assert dates[0] == datetime.date(2024, 1, 1)
    assert dates[-1] == datetime.date(2024, 2, 4)
    assert all((isinstance(d, datetime.date) for d in dates))

def test_calendar_itermonthdays_january_2024_s0_38():
    c = Calendar()
    days = list(c.itermonthdays(2024, 1))
    assert days[0] == 1
    assert days[-1] == 0
    assert 31 in days

def test_calendar_itermonthdays2_january_2024_s0_39():
    c = Calendar()
    days = list(c.itermonthdays2(2024, 1))
    assert days[0] == (1, 0)
    assert all((isinstance(d, tuple) and len(d) == 2 for d in days))

def test_calendar_itermonthdays3_january_2024_s0_40():
    c = Calendar()
    days = list(c.itermonthdays3(2024, 1))
    assert days[0] == (2024, 1, 1)
    assert all((len(d) == 3 for d in days))

def test_calendar_itermonthdays4_january_2024_s0_41():
    c = Calendar()
    days = list(c.itermonthdays4(2024, 1))
    assert days[0] == (2024, 1, 1, 0)
    assert all((len(d) == 4 for d in days))

def test_calendar_monthdatescalendar_january_2024_s0_42():
    c = Calendar()
    weeks = c.monthdatescalendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == datetime.date(2024, 1, 1)

def test_calendar_monthdays2calendar_january_2024_s0_43():
    c = Calendar()
    weeks = c.monthdays2calendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == (1, 0)

def test_calendar_monthdayscalendar_january_2024_s0_44():
    c = Calendar()
    weeks = c.monthdayscalendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == 1

def test_calendar_yeardatescalendar_s0_45():
    c = Calendar()
    year = c.yeardatescalendar(2024, width=3)
    assert len(year) == 4
    assert all((len(row) == 3 for row in year))

def test_calendar_yeardays2calendar_s0_46():
    c = Calendar()
    year = c.yeardays2calendar(2024, width=4)
    assert len(year) == 3
    assert len(year[0]) == 4

def test_calendar_yeardayscalendar_s0_47():
    c = Calendar()
    year = c.yeardayscalendar(2024, width=6)
    assert len(year) == 2
    assert len(year[0]) == 6

def test_textcalendar_formatday_zero_s0_48():
    c = TextCalendar()
    assert c.formatday(0, 0, 2) == '  '

def test_textcalendar_formatday_single_digit_s0_49():
    c = TextCalendar()
    result = c.formatday(5, 0, 2)
    assert result == ' 5'

def test_textcalendar_formatday_double_digit_s0_50():
    c = TextCalendar()
    result = c.formatday(15, 0, 2)
    assert result == '15'

def test_textcalendar_formatweek_s0_51():
    c = TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    result = c.formatweek(week, 2)
    assert ' 1' in result
    assert ' 7' in result

def test_textcalendar_formatweekday_short_s0_52():
    c = TextCalendar()
    result = c.formatweekday(0, 2)
    assert len(result) == 2

def test_textcalendar_formatweekday_long_s0_53():
    c = TextCalendar()
    result = c.formatweekday(0, 9)
    assert len(result) == 9

def test_textcalendar_formatweekheader_s0_54():
    c = TextCalendar()
    header = c.formatweekheader(2)
    assert len(header) > 0

def test_textcalendar_formatmonthname_with_year_s0_55():
    c = TextCalendar()
    result = c.formatmonthname(2024, 1, 20, withyear=True)
    assert '2024' in result
    assert 'January' in result

def test_textcalendar_formatmonthname_without_year_s0_56():
    c = TextCalendar()
    result = c.formatmonthname(2024, 1, 20, withyear=False)
    assert '2024' not in result
    assert 'January' in result

def test_textcalendar_formatmonthname_invalid_month_s0_57():
    c = TextCalendar()
    with pytest.raises(IllegalMonthError):
        c.formatmonthname(2024, 13, 20)

def test_textcalendar_formatmonth_s0_58():
    c = TextCalendar()
    result = c.formatmonth(2024, 1)
    assert 'January' in result
    assert '2024' in result

def test_textcalendar_formatmonth_min_width_s0_59():
    c = TextCalendar()
    result = c.formatmonth(2024, 1, w=0, l=0)
    assert 'January' in result

def test_textcalendar_formatyear_s0_60():
    c = TextCalendar()
    result = c.formatyear(2024)
    assert '2024' in result
    assert 'January' in result
    assert 'December' in result

def test_textcalendar_formatyear_custom_width_s0_61():
    c = TextCalendar()
    result = c.formatyear(2024, w=3, l=2, c=4, m=2)
    assert '2024' in result

def test_textcalendar_prmonth_s0_62(capsys):
    c = TextCalendar()
    c.prmonth(2024, 1)
    captured = capsys.readouterr()
    assert 'January' in captured.out

def test_textcalendar_pryear_s0_63(capsys):
    c = TextCalendar()
    c.pryear(2024)
    captured = capsys.readouterr()
    assert '2024' in captured.out

def test_textcalendar_prweek_s0_64(capsys):
    c = TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    c.prweek(week, 2)
    captured = capsys.readouterr()
    assert '1' in captured.out

def test_htmlcalendar_formatday_zero_s0_65():
    c = HTMLCalendar()
    result = c.formatday(0, 0)
    assert 'noday' in result
    assert '&nbsp;' in result

def test_htmlcalendar_formatday_normal_s0_66():
    c = HTMLCalendar()
    result = c.formatday(15, 0)
    assert 'mon' in result
    assert '15' in result

def test_htmlcalendar_formatweek_s0_67():
    c = HTMLCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    result = c.formatweek(week)
    assert result.startswith('<tr>')
    assert result.endswith('</tr>')

def test_htmlcalendar_formatweekday_s0_68():
    c = HTMLCalendar()
    result = c.formatweekday(0)
    assert '<th' in result
    assert 'mon' in result

def test_htmlcalendar_formatweekheader_s0_69():
    c = HTMLCalendar()
    result = c.formatweekheader()
    assert result.startswith('<tr>')
    assert result.endswith('</tr>')

def test_htmlcalendar_formatmonthname_with_year_s0_70():
    c = HTMLCalendar()
    result = c.formatmonthname(2024, 1, withyear=True)
    assert 'January' in result
    assert '2024' in result

def test_htmlcalendar_formatmonthname_without_year_s0_71():
    c = HTMLCalendar()
    result = c.formatmonthname(2024, 1, withyear=False)
    assert 'January' in result
    assert '2024' not in result

def test_htmlcalendar_formatmonthname_invalid_s0_72():
    c = HTMLCalendar()
    with pytest.raises(IllegalMonthError):
        c.formatmonthname(2024, 0)

def test_htmlcalendar_formatmonth_s0_73():
    c = HTMLCalendar()
    result = c.formatmonth(2024, 1)
    assert '<table' in result
    assert '</table>' in result
    assert 'January' in result

def test_htmlcalendar_formatyear_s0_74():
    c = HTMLCalendar()
    result = c.formatyear(2024)
    assert '<table' in result
    assert '2024' in result

def test_htmlcalendar_formatyear_width_s0_75():
    c = HTMLCalendar()
    result = c.formatyear(2024, width=1)
    assert '<table' in result

def test_htmlcalendar_formatyearpage_s0_76():
    c = HTMLCalendar()
    result = c.formatyearpage(2024)
    assert isinstance(result, bytes)
    assert b'<?xml' in result
    assert b'2024' in result

def test_htmlcalendar_formatyearpage_no_css_s0_77():
    c = HTMLCalendar()
    result = c.formatyearpage(2024, css=None)
    assert b'stylesheet' not in result

def test_htmlcalendar_formatyearpage_encoding_s0_78():
    c = HTMLCalendar()
    result = c.formatyearpage(2024, encoding='utf-8')
    assert b'utf-8' in result

def test_localetextcalendar_init_s0_79():
    c = LocaleTextCalendar(locale='C')
    assert c.locale == 'C'

def test_localetextcalendar_formatmonthname_s0_80():
    c = LocaleTextCalendar(locale='C')
    result = c.formatmonthname(2024, 1, 20)
    assert 'January' in result

def test_localetextcalendar_formatweekday_s0_81():
    c = LocaleTextCalendar(locale='C')
    result = c.formatweekday(0, 2)
    assert len(result) == 2

def test_localehtmlcalendar_init_s0_82():
    c = LocaleHTMLCalendar(locale='C')
    assert c.locale == 'C'

def test_localehtmlcalendar_formatmonthname_s0_83():
    c = LocaleHTMLCalendar(locale='C')
    result = c.formatmonthname(2024, 1)
    assert 'January' in result

def test_localehtmlcalendar_formatweekday_s0_84():
    c = LocaleHTMLCalendar(locale='C')
    result = c.formatweekday(0)
    assert '<th' in result

def test_setfirstweekday_valid_s0_85():
    setfirstweekday(6)
    assert firstweekday() == 6
    setfirstweekday(0)
    assert firstweekday() == 0

def test_setfirstweekday_invalid_negative_s0_86():
    with pytest.raises(IllegalWeekdayError):
        setfirstweekday(-1)

def test_setfirstweekday_invalid_too_large_s0_87():
    with pytest.raises(IllegalWeekdayError):
        setfirstweekday(7)

def test_monthcalendar_function_s0_88():
    result = monthcalendar(2024, 1)
    assert all((len(w) == 7 for w in result))

def test_month_function_s0_89():
    result = month(2024, 1)
    assert 'January' in result

def test_calendar_function_s0_90():
    result = calendar_func(2024)
    assert '2024' in result

def test_weekheader_function_s0_91():
    result = weekheader(2)
    assert len(result) > 0

def test_timegm_epoch_s0_92():
    assert timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_value_s0_93():
    assert timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_with_time_s0_94():
    assert timegm((1970, 1, 2, 0, 0, 0)) == 86400

def test_timegm_with_hours_minutes_seconds_s0_95():
    assert timegm((1970, 1, 1, 1, 1, 1)) == 3661

def test_main_invalid_month_s0_96(capsys):
    with pytest.raises(IllegalMonthError):
        calendar.main(['2024', '13'])

def test_main_text_year_s0_97(capsys):
    calendar.main(['2024'])
    captured = capsys.readouterr()
    assert '2024' in captured.out

def test_main_text_month_s0_98(capsys):
    calendar.main(['2024', '1'])
    captured = capsys.readouterr()
    assert 'January' in captured.out

def test_main_html_year_s0_99(capsys):
    calendar.main(['-t', 'html', '2024'])
    captured = capsys.readouterr()
    assert '2024' in captured.out

def test_main_html_with_month_errors_s0_100(capsys):
    with pytest.raises(SystemExit):
        calendar.main(['-t', 'html', '2024', '1'])

def test_main_locale_without_encoding_errors_s0_101(capsys):
    with pytest.raises(SystemExit):
        calendar.main(['-L', 'C', '2024'])

def test_main_first_weekday_s0_102(capsys):
    calendar.main(['-f', '6', '2024', '1'])
    captured = capsys.readouterr()
    assert 'January' in captured.out

def test_main_encoding_s0_103(capsys):
    calendar.main(['-e', 'utf-8', '2024', '1'])
    captured = capsys.readouterr()
    assert 'January' in captured.out

# === Segment 1 ===
import calendar

def test_monthrange_february_leap_year_s1_1():
    _, ndays = calendar.monthrange(2024, 2)
    assert ndays == 29

# === Segment 2 ===
import calendar

def test_prevmonth_january_wraps_to_december_s2_1():
    assert calendar._prevmonth(2024, 1) == (2023, 12)

# === Segment 3 ===
import calendar

def test_itermonthdays_days_before_with_nonzero_firstweekday_s3_1():
    c = calendar.Calendar(firstweekday=6)
    days = list(c.itermonthdays(2024, 1))
    leading_zeros = 0
    for d in days:
        if d == 0:
            leading_zeros += 1
        else:
            break
    assert leading_zeros == 1

# === Segment 4 ===
import calendar

def test_itermonthdays2_weekday_alignment_with_nonzero_firstweekday_s4_1():
    c = calendar.Calendar(firstweekday=6)
    pairs = list(c.itermonthdays2(2024, 1))
    for day, wd in pairs:
        if day == 1:
            assert wd == 0
            break
    else:
        raise AssertionError('day 1 not found')

# === Segment 5 ===
import calendar

def test_itermonthdays2_weekday_modulo_seven_s5_1():
    c = calendar.Calendar(firstweekday=6)
    pairs = list(c.itermonthdays2(2024, 1))
    weekdays = [wd for day, wd in pairs if day != 0]
    assert 6 in weekdays

# === Segment 6 ===
import calendar

def test_itermonthdays_leading_zeros_exact_count_s6_1():
    c = calendar.Calendar(firstweekday=0)
    days = list(c.itermonthdays(2024, 1))
    assert days[:5] == [1, 2, 3, 4, 5]
    assert days[-5:] == [31, 0, 0, 0, 0]
    assert days.count(0) == 4
    assert len(days) == 35
    assert all((d >= 0 for d in days))

# === Segment 7 ===
import calendar

def test_prmonth_width_boundary_nine_s7_1():
    import io
    import contextlib
    c = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c.prmonth(2024, 1, w=9, l=1)
    output = buf.getvalue()
    assert 'Mon' in output
    assert 'Mo ' not in output.split('\n')[0]

# === Segment 8 ===
import calendar

def test_prmonth_width_boundary_two_s8_1():
    import io
    import contextlib
    c = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c.prmonth(2024, 1, w=1, l=1)
    output = buf.getvalue()
    lines = output.split('\n')
    header = next((line for line in lines if 'Mo' in line or 'M ' in line))
    assert 'Mo' in header
    assert 'M ' not in header

# === Segment 9 ===
import calendar

def test_prmonth_width_zero_clamped_to_one_s9_1():
    import io
    import contextlib
    c = calendar.TextCalendar()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c.prmonth(2024, 1, w=0, l=1)
    output = buf.getvalue()
    lines = output.split('\n')
    header_lines = [line for line in lines if 'M' in line and 'T' in line]
    assert header_lines, f'No day-name header found in output:\n{output}'
    header = header_lines[0]
    assert 'M' in header
    assert 'T' in header

# === Segment 10 ===
import calendar

def test_localized_month_slice_order_s10_1():
    names = calendar.month_name[1:4]
    assert names == [calendar.month_name[1], calendar.month_name[2], calendar.month_name[3]]
    assert names[0] == calendar.month_name[1]
    assert names[0] != calendar.month_name[3]

# === Segment 11 ===
import calendar

def test_localized_month_slice_length_and_content_s11_1():
    names = calendar.month_name[1:4]
    assert len(names) == 3
    assert names == [calendar.month_name[1], calendar.month_name[2], calendar.month_name[3]]
    all_months = calendar.month_name[1:13]
    assert len(all_months) == 12
    assert all_months[0] == calendar.month_name[1]
    assert all_months[-1] == calendar.month_name[12]

# === Segment 12 ===
import calendar

def test_localized_day_slice_keeps_all_elements_s12_1():
    names = calendar.day_name[0:7]
    assert len(names) == 7
    assert names == [calendar.day_name[i] for i in range(7)]
    assert names[-1] == calendar.day_name[6]
    assert names[-1] != calendar.day_name[5]

# === Segment 13 ===
import calendar

def test_localized_month_len_is_thirteen_s13_1():
    assert len(calendar.month_name) == 13
    assert len(calendar.month_abbr) == 13
    assert calendar.month_name[0] == ''
    assert calendar.month_abbr[0] == ''
    assert calendar.month_name[12] == calendar.month_name[12]
    assert len(calendar.month_name[1:13]) == 12

# === Segment 14 ===
import calendar

def test_localized_month_len_is_thirteen_not_fourteen_s14_1():
    assert len(calendar.month_name) == 13
    assert len(calendar.month_abbr) == 13
    assert calendar.month_name[0] == ''
    assert calendar.month_abbr[0] == ''
    assert len(calendar.month_name[1:13]) == 12
    assert len(calendar.month_name) != 14
    assert len(calendar.month_abbr) != 14

# === Segment 15 ===
import calendar

def test_localized_month_len_is_thirteen_not_zero_s15_1():
    assert len(calendar.month_name) == 13
    assert len(calendar.month_abbr) == 13
    assert len(calendar.month_name) != 0
    assert len(calendar.month_abbr) != 0
    assert calendar.month_name[0] == ''
    assert calendar.month_abbr[0] == ''
    assert len(calendar.month_name[1:13]) == 12

# === Segment 16 ===
import calendar

def test_localized_day_slice_keeps_last_element_s16_1():
    names = calendar.day_name[0:7]
    assert len(names) == 7
    assert names[-1] == calendar.day_name[6]
    tail = calendar.day_name[5:7]
    assert len(tail) == 2
    assert tail == [calendar.day_name[5], calendar.day_name[6]]
    assert tail[-1] == calendar.day_name[6]

# === Segment 17 ===
import calendar

def test_localized_day_slice_keeps_all_elements_including_last_s17_1():
    names = calendar.day_name[0:7]
    assert len(names) == 7
    assert names[0] == calendar.day_name[0]
    assert names[-1] == calendar.day_name[6]
    assert names[0] != calendar.day_name[1]
    head = calendar.day_name[0:3]
    assert len(head) == 3
    assert head[0] == calendar.day_name[0]
    assert head == [calendar.day_name[0], calendar.day_name[1], calendar.day_name[2]]

# === Segment 18 ===
import calendar

def test_localized_day_slice_order_is_preserved_s18_1():
    names = calendar.day_name[0:7]
    assert len(names) == 7
    assert names[0] == calendar.day_name[0]
    assert names[1] == calendar.day_name[1]
    assert names[6] == calendar.day_name[6]
    assert names != list(reversed(names))
    head = calendar.day_name[0:3]
    assert head == [calendar.day_name[0], calendar.day_name[1], calendar.day_name[2]]
    assert head != [calendar.day_name[2], calendar.day_name[1], calendar.day_name[0]]

# === Segment 19 ===
import calendar

def test_localized_day_len_is_seven_not_six_s19_1():
    assert len(calendar.day_name) == 7
    assert len(calendar.day_abbr) == 7
    assert len(calendar.day_name) != 6
    assert len(calendar.day_abbr) != 6
    assert len(calendar.day_name[0:7]) == 7
    assert calendar.day_name[6] == calendar.day_name[6]

# === Segment 20 ===
import calendar

def test_localized_day_len_is_seven_not_eight_s20_1():
    assert len(calendar.day_name) == 7
    assert len(calendar.day_abbr) == 7
    assert len(calendar.day_name) != 8
    assert len(calendar.day_abbr) != 8
    assert len(calendar.day_name) == len(calendar.day_name[0:7])

# === Segment 21 ===
import calendar

def test_localized_day_len_is_seven_not_zero_s21_1():
    assert len(calendar.day_name) == 7
    assert len(calendar.day_abbr) == 7
    assert len(calendar.day_name) != 0
    assert len(calendar.day_abbr) != 0
    assert len(calendar.day_name) == len(calendar.day_name[0:7])
    assert bool(calendar.day_name)
    assert bool(calendar.day_abbr)

# === Segment 22 ===
import calendar

def test_monthlen_february_leap_year_is_29_s22_1():
    assert calendar._monthlen(2024, 2) == 29
    assert calendar._monthlen(2024, 2) != 27
    assert calendar._monthlen(2023, 2) == 28
    _, ndays = calendar.monthrange(2024, 2)
    assert ndays == 29
    assert ndays == calendar._monthlen(2024, 2)

# === Segment 23 ===
import calendar

def test_monthlen_february_leap_year_is_29_not_27_s23_1():
    assert calendar._monthlen(2024, 2) == 29
    assert calendar._monthlen(2024, 2) != 28
    assert calendar._monthlen(2023, 2) == 28
    _, ndays = calendar.monthrange(2024, 2)
    assert ndays == 29
    assert ndays == calendar._monthlen(2024, 2)

# === Segment 24 ===
import calendar

def test_itermonthdays4_weekday_wraps_modulo_seven_s24_1():
    cal = calendar.Calendar(firstweekday=6)
    tuples = list(cal.itermonthdays4(2024, 1))
    weekdays = [t[3] for t in tuples]
    assert all((0 <= wd <= 6 for wd in weekdays))
    assert tuples[0][3] == 6
    assert tuples[0][3] != 0
    assert 6 in weekdays

# === Segment 25 ===
import calendar

def test_itermonthdays4_weekday_modulo_eight_never_yields_seven_s25_1():
    cal = calendar.Calendar(firstweekday=6)
    tuples = list(cal.itermonthdays4(2024, 1))
    weekdays = [t[3] for t in tuples]
    assert all((0 <= wd <= 6 for wd in weekdays))
    assert 7 not in weekdays
    assert tuples[0][3] == 6
    assert tuples[1][3] == 0
    assert tuples[1][3] != 7

# === Segment 26 ===
import calendar

def test_itermonthdays4_weekday_uses_addition_not_subtraction_s26_1():
    cal = calendar.Calendar(firstweekday=0)
    tuples = list(cal.itermonthdays4(2024, 1))
    assert tuples[0][3] == 0
    assert tuples[1][3] == 1
    assert tuples[1][3] != 6
    assert tuples[2][3] == 2
    assert tuples[2][3] != 5
    weekdays = [t[3] for t in tuples]
    for a, b in zip(weekdays, weekdays[1:]):
        assert b == (a + 1) % 7

# === Segment 27 ===
import calendar

def test_itermonthdays_negative_day_placeholder_is_zero_s27_1():
    cal = calendar.Calendar(firstweekday=0)
    days = list(cal.itermonthdays(2024, 1))
    days = list(cal.itermonthdays(2024, 2))
    leading = days[:days.index(1)]
    assert leading, 'expected leading placeholder days'
    assert all((d == 0 for d in leading))
    ndays = calendar.monthrange(2024, 2)[1]
    real_days = [d for d in days if d != 0]
    assert real_days == list(range(1, ndays + 1))
    trailing = days[len(leading) + ndays:]
    assert all((d == 0 for d in trailing))
    assert all((d == 0 for d in days if d <= 0))
    assert 0 in days
    assert min(days) == 0

# === Segment 28 ===
import calendar

def test_formatweek_width_boundary_9_s28_1():

    class LongDayAbbr:

        def __getitem__(self, i):
            if isinstance(i, slice):
                return [self[j] for j in range(*i.indices(7))]
            return 'Day%02dXXXX' % i
    original = calendar.day_abbr
    calendar.day_abbr = LongDayAbbr()
    try:
        cal = calendar.TextCalendar(firstweekday=0)
        theweek = [(0, wd) for wd in range(7)]
        result = cal.formatweek(theweek=theweek, width=9)
    finally:
        calendar.day_abbr = original
    expected_original = ' '.join((('Day%02dXXXX' % i).ljust(9) for i in range(7)))
    expected_mutant = ' '.join((('Day%02dXXXX' % i)[:8] for i in range(7)))
    assert expected_original != expected_mutant
    assert result == expected_original
    assert result != expected_mutant

# === Segment 29 ===
import calendar

def test_formatweek_width_zero_boundary_s29_1():

    class LongDayAbbr:

        def __getitem__(self, i):
            if isinstance(i, slice):
                return [self[j] for j in range(*i.indices(7))]
            return 'Day%02dXXXX' % i
    original = calendar.day_abbr
    calendar.day_abbr = LongDayAbbr()
    try:
        cal = calendar.TextCalendar(firstweekday=0)
        theweek = [(0, wd) for wd in range(7)]
        result = cal.formatweek(theweek=theweek, width=0)
    finally:
        calendar.day_abbr = original
    expected_original = ' '.join(('' for _ in range(7)))
    expected_mutant = ' '.join((('Day%02dXXXX' % i)[:-1] for i in range(7)))
    assert expected_original != expected_mutant
    assert result == expected_original
    assert result != expected_mutant

# === Segment 30 ===
import calendar

def test_formatyear_default_is_multicolumn_s30_1():
    cal = calendar.TextCalendar(firstweekday=0)
    result = cal.formatyear(2024)
    second_line = result.splitlines()[1]
    assert 'January' in second_line
    assert 'February' in second_line
    assert 'March' in second_line

# === Segment 31 ===
import calendar

def test_formatyear_locale_c_branch_s31_1():
    cal = calendar.TextCalendar(firstweekday=0)
    result = cal.formatyear(2024)
    lines = result.splitlines()
    assert '2024' in lines[0]
    for name in ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'):
        assert name in result
    second_line = lines[1]
    assert 'January' in second_line
    assert 'February' in second_line
    assert 'March' in second_line

# === Segment 32 ===
def test_formatyear_calls_setlocale_s32_1():
    import calendar
    original_setlocale = calendar._locale.setlocale
    calls = []

    def tracking_setlocale(*args, **kwargs):
        calls.append(args)
        return original_setlocale(*args, **kwargs)
    calendar._locale.setlocale = tracking_setlocale
    try:
        calendar.TextCalendar(firstweekday=0).formatyear(2024)
        calendar.LocaleTextCalendar(firstweekday=0).formatyear(2024)
    finally:
        calendar._locale.setlocale = original_setlocale
    assert any((args[0] == calendar._locale.LC_TIME for args in calls))

# === Segment 33 ===
import calendar

def test_itermonthdays_negative_day_placeholder_s346_1_s33_1():
    cal = calendar.TextCalendar(firstweekday=0)
    theweek = [(-1, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]
    result = cal.formatweek(theweek=theweek, width=2)
    assert '-1' in result
    assert result.split() == ['-1', '1', '2', '3', '4', '5', '6']

# === Segment 34 ===
import calendar

def test_formatweek_width_nine_boundary_s362_1_s34_1():

    class LongDayAbbr:

        def __getitem__(self, i):
            if isinstance(i, slice):
                return [self[j] for j in range(*i.indices(7))]
            return 'Day%02dXXXXX' % i
    original = calendar.day_abbr
    calendar.day_abbr = LongDayAbbr()
    try:
        cal = calendar.TextCalendar(firstweekday=0)
        theweek = [(0, wd) for wd in range(7)]
        result = cal.formatweek(theweek=theweek, width=9)
    finally:
        calendar.day_abbr = original
    expected_original = ' '.join((('Day%02dXXXXX' % i)[:9] for i in range(7)))
    expected_mutant = ' '.join(('Day%02dXXXXX' % i for i in range(7)))
    assert expected_original != expected_mutant
    assert result == expected_original
    assert result != expected_mutant

# === Segment 35 ===
import calendar

def test_formatweek_width_less_than_nine_s362_1_s35_1():

    class LongDayAbbr:

        def __getitem__(self, i):
            if isinstance(i, slice):
                return [self[j] for j in range(*i.indices(7))]
            return 'Day%02dXXXXX' % i
    original = calendar.day_abbr
    calendar.day_abbr = LongDayAbbr()
    try:
        cal = calendar.TextCalendar(firstweekday=0)
        theweek = [(0, wd) for wd in range(7)]
        result = cal.formatweek(theweek=theweek, width=5)
    finally:
        calendar.day_abbr = original
    expected_original = ' '.join(('Day%02dXXXXX' % i for i in range(7)))
    expected_mutant = ' '.join((('Day%02dXXXXX' % i)[:5] for i in range(7)))
    assert expected_original != expected_mutant
    assert result == expected_original
    assert result != expected_mutant

# === Segment 36 ===
import calendar

def test_formatweek_width_greater_than_nine_s362_1_s36_1():

    class LongDayAbbr:

        def __getitem__(self, i):
            if isinstance(i, slice):
                return [self[j] for j in range(*i.indices(7))]
            return 'Day%02dXXXXX' % i
    original = calendar.day_abbr
    calendar.day_abbr = LongDayAbbr()
    try:
        cal = calendar.TextCalendar(firstweekday=0)
        theweek = [(0, wd) for wd in range(7)]
        result = cal.formatweek(theweek=theweek, width=12)
    finally:
        calendar.day_abbr = original
    expected_original = ' '.join((('Day%02dXXXXX' % i)[:9] for i in range(7)))
    expected_mutant = ' '.join(('Day%02dXXXXX' % i for i in range(7)))
    assert expected_original != expected_mutant
    assert result.strip() == expected_original
    assert result.strip() != expected_mutant

# === Segment 37 ===
import calendar

def test_formatmonth_width_zero_s544_1_s37_1():
    cal = calendar.TextCalendar(firstweekday=0)
    result_zero = cal.formatmonth(2024, 1, w=0)
    result_one = cal.formatmonth(2024, 1, w=1)
    assert result_zero == result_one

# === Segment 38 ===
import calendar

def test_formatyear_s601_1_s38_1():
    cal = calendar.TextCalendar(firstweekday=0)
    result = cal.formatyear(2024)
    assert '2024' in result
    for name in ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'):
        assert name in result, name
    header = [ln for ln in result.splitlines() if '2024' in ln][0]
    assert header.strip() == '2024'

# === Segment 39 ===
import calendar

def test_formatyear_exact_output_s601_s39_1():
    cal = calendar.TextCalendar(firstweekday=0)
    result = cal.formatyear(2024)
    assert result is not None
    assert isinstance(result, str)
    for month in ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'):
        assert month in result, f'Missing {month}'
    assert '2024' in result

# === Segment 40 ===
import calendar

def test_formatyear_uses_c_locale_month_names_s601_s40_1():

    class FakeMonthName:

        def __getitem__(self, i):
            if isinstance(i, slice):
                return [self[j] for j in range(*i.indices(13))]
            return 'ZZMONTH%02d' % i

        def __len__(self):
            return 13
    original_month_name = calendar.month_name
    calendar.month_name = FakeMonthName()
    try:
        cal = calendar.TextCalendar(firstweekday=0)
        result = cal.formatyear(2024)
    finally:
        calendar.month_name = original_month_name
    assert 'ZZMONTH01' in result
    assert 'ZZMONTH12' in result

# === Segment 41 ===
import calendar
import io
import contextlib

def test_pryear_prints_calendar_s41_1():
    cal = calendar.TextCalendar(firstweekday=0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.pryear(2024)
    output = buf.getvalue()
    assert result is None
    assert '2024' in output
    assert 'January' in output
    assert 'December' in output

# === Segment 42 ===
import calendar
import io
import contextlib

def test_pryear_prints_and_returns_none_s42_1():
    cal = calendar.TextCalendar(firstweekday=0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.pryear(2024)
    output = buf.getvalue()
    assert result is None
    assert '2024' in output
    assert 'January' in output
    assert 'December' in output
    assert output == cal.formatyear(2024)

# === Segment 43 ===
import calendar
import io
import contextlib

def test_pryear_prints_exact_formatyear_output_and_returns_none_s43_1():
    cal = calendar.TextCalendar(firstweekday=0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = cal.pryear(2024)
    output = buf.getvalue()
    assert result is None
    assert output == cal.formatyear(2024)
    assert output.strip() != ''
    assert '2024' in output

# === Segment 44 ===
import calendar

def test_formatyear_locale_branch_uses_locale_calendar_s44_1():
    cal = calendar.LocaleTextCalendar(firstweekday=0, locale='en_US.UTF-8')
    result = cal.formatyear(2024)
    assert '2024' in result
    assert 'January' in result
    assert 'December' in result

# === Segment 45 ===
import calendar

def test_formatyear_locale_branch_constructs_locale_calendar_s45_1():
    cal = calendar.LocaleTextCalendar(firstweekday=0, locale='en_US.UTF-8')
    result = cal.formatyear(2024)
    assert isinstance(result, str)
    assert '2024' in result
    assert 'January' in result
    assert 'December' in result
