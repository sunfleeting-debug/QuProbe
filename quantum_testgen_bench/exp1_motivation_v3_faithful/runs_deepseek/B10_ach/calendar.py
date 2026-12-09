# === Segment 0 ===
import datetime
import pytest
import calendar

def test_isleap_regular_leap_s0_1_s0_1():
    assert calendar.isleap(2000) is True
    assert calendar.isleap(2020) is True
    assert calendar.isleap(2024) is True

def test_isleap_non_leap_s0_2_s0_2():
    assert calendar.isleap(1900) is False
    assert calendar.isleap(2021) is False
    assert calendar.isleap(2023) is False

def test_isleap_century_rules_s0_3_s0_3():
    assert calendar.isleap(1600) is True
    assert calendar.isleap(1700) is False
    assert calendar.isleap(1800) is False
    assert calendar.isleap(2100) is False
    assert calendar.isleap(2400) is True

def test_leapdays_basic_s0_4_s0_4():
    assert calendar.leapdays(2000, 2001) == 1
    assert calendar.leapdays(2000, 2005) == 2
    assert calendar.leapdays(2001, 2001) == 0

def test_leapdays_century_s0_5_s0_5():
    assert calendar.leapdays(1900, 2001) == 25

def test_weekday_known_dates_s0_6_s0_6():
    assert calendar.weekday(2024, 1, 1) == 0
    assert calendar.weekday(2024, 1, 7) == 6
    assert calendar.weekday(2000, 1, 1) == 5

def test_weekday_returns_day_enum_s0_7_s0_7():
    result = calendar.weekday(2024, 1, 1)
    assert result == calendar.MONDAY
    assert int(result) == 0

def test_monthrange_january_2024_s0_8_s0_8():
    assert calendar.monthrange(2024, 1) == (0, 31)

def test_monthrange_february_leap_s0_9_s0_9():
    assert calendar.monthrange(2024, 2) == (3, 29)

def test_monthrange_february_non_leap_s0_10_s0_10():
    assert calendar.monthrange(2023, 2) == (2, 28)

def test_monthrange_invalid_month_s0_11_s0_11():
    with pytest.raises(calendar.IllegalMonthError):
        calendar.monthrange(2024, 0)
    with pytest.raises(calendar.IllegalMonthError):
        calendar.monthrange(2024, 13)

def test_month_name_indexing_s0_12_s0_12():
    assert calendar.month_name[1] == 'January'
    assert calendar.month_name[12] == 'December'
    assert calendar.month_name[0] == ''

def test_month_abbr_indexing_s0_13_s0_13():
    assert calendar.month_abbr[1] == 'Jan'
    assert calendar.month_abbr[12] == 'Dec'

def test_day_name_indexing_s0_14_s0_14():
    assert calendar.day_name[0] == 'Monday'
    assert calendar.day_name[6] == 'Sunday'

def test_day_abbr_indexing_s0_15_s0_15():
    assert calendar.day_abbr[0] == 'Mon'
    assert calendar.day_abbr[6] == 'Sun'

def test_month_name_slice_s0_16_s0_16():
    names = calendar.month_name[1:4]
    assert names == ['January', 'February', 'March']

def test_calendar_default_firstweekday_s0_17_s0_17():
    c = calendar.Calendar()
    assert c.firstweekday == 0

def test_calendar_set_firstweekday_s0_18_s0_18():
    c = calendar.Calendar()
    c.firstweekday = 6
    assert c.firstweekday == 6

def test_calendar_firstweekday_modulo_s0_19_s0_19():
    c = calendar.Calendar()
    c.firstweekday = 7
    assert c.firstweekday == 0
    c.firstweekday = 8
    assert c.firstweekday == 1

def test_iterweekdays_default_s0_20_s0_20():
    c = calendar.Calendar()
    assert list(c.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]

def test_iterweekdays_sunday_start_s0_21_s0_21():
    c = calendar.Calendar(firstweekday=6)
    assert list(c.iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]

def test_itermonthdays_january_2024_s0_22_s0_22():
    c = calendar.Calendar()
    days = list(c.itermonthdays(2024, 1))
    assert days[0] == 1
    assert days[30] == 31
    assert len(days) % 7 == 0

def test_itermonthdays2_january_2024_s0_23_s0_23():
    c = calendar.Calendar()
    days = list(c.itermonthdays2(2024, 1))
    assert days[0] == (1, 0)
    assert days[6] == (7, 6)

def test_itermonthdates_january_2024_s0_24_s0_24():
    c = calendar.Calendar()
    dates = list(c.itermonthdates(2024, 1))
    assert dates[0] == datetime.date(2024, 1, 1)
    assert all((isinstance(d, datetime.date) for d in dates))
    assert len(dates) % 7 == 0

def test_itermonthdays3_january_2024_s0_25_s0_25():
    c = calendar.Calendar()
    days = list(c.itermonthdays3(2024, 1))
    assert days[0] == (2024, 1, 1)
    assert all((len(t) == 3 for t in days))

def test_itermonthdays4_january_2024_s0_26_s0_26():
    c = calendar.Calendar()
    days = list(c.itermonthdays4(2024, 1))
    assert days[0] == (2024, 1, 1, 0)
    assert all((len(t) == 4 for t in days))

def test_monthdayscalendar_january_2024_s0_27_s0_27():
    c = calendar.Calendar()
    weeks = c.monthdayscalendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == 1

def test_monthdays2calendar_january_2024_s0_28_s0_28():
    c = calendar.Calendar()
    weeks = c.monthdays2calendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == (1, 0)

def test_monthdatescalendar_january_2024_s0_29_s0_29():
    c = calendar.Calendar()
    weeks = c.monthdatescalendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == datetime.date(2024, 1, 1)

def test_yeardayscalendar_2024_s0_30_s0_30():
    c = calendar.Calendar()
    year = c.yeardayscalendar(2024, width=3)
    assert len(year) == 4
    assert all((len(row) == 3 for row in year))

def test_yeardays2calendar_2024_s0_31_s0_31():
    c = calendar.Calendar()
    year = c.yeardays2calendar(2024, width=4)
    assert len(year) == 3

def test_yeardatescalendar_2024_s0_32_s0_32():
    c = calendar.Calendar()
    year = c.yeardatescalendar(2024, width=3)
    assert len(year) == 4

def test_textcalendar_formatday_s0_33_s0_33():
    c = calendar.TextCalendar()
    assert c.formatday(0, 0, 2).strip() == ''
    assert '1' in c.formatday(1, 0, 2)

def test_textcalendar_formatweek_s0_34_s0_34():
    c = calendar.TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    s = c.formatweek(week, 2)
    assert '1' in s and '7' in s

def test_textcalendar_formatweekheader_s0_35_s0_35():
    c = calendar.TextCalendar()
    header = c.formatweekheader(2)
    assert 'Mo' in header
    assert 'Su' in header

def test_textcalendar_formatmonthname_s0_36_s0_36():
    c = calendar.TextCalendar()
    name = c.formatmonthname(2024, 1, 20)
    assert 'January' in name
    assert '2024' in name

def test_textcalendar_formatmonthname_no_year_s0_37_s0_37():
    c = calendar.TextCalendar()
    name = c.formatmonthname(2024, 1, 20, withyear=False)
    assert 'January' in name
    assert '2024' not in name

def test_textcalendar_formatmonth_s0_38_s0_38():
    c = calendar.TextCalendar()
    s = c.formatmonth(2024, 1)
    assert 'January 2024' in s
    assert 'Mo' in s

def test_textcalendar_formatyear_s0_39_s0_39():
    c = calendar.TextCalendar()
    s = c.formatyear(2024)
    assert '2024' in s
    assert 'January' in s
    assert 'December' in s

def test_textcalendar_prmonth_s0_40_s0_40(capsys):
    c = calendar.TextCalendar()
    c.prmonth(2024, 1)
    out = capsys.readouterr().out
    assert 'January 2024' in out

def test_textcalendar_pryear_s0_41_s0_41(capsys):
    c = calendar.TextCalendar()
    c.pryear(2024)
    out = capsys.readouterr().out
    assert '2024' in out

def test_htmlcalendar_formatday_s0_42_s0_42():
    c = calendar.HTMLCalendar()
    assert 'noday' in c.formatday(0, 0)
    assert '>1<' in c.formatday(1, 0)

def test_htmlcalendar_formatweek_s0_43_s0_43():
    c = calendar.HTMLCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    s = c.formatweek(week)
    assert s.startswith('<tr>')
    assert s.endswith('</tr>')

def test_htmlcalendar_formatweekheader_s0_44_s0_44():
    c = calendar.HTMLCalendar()
    s = c.formatweekheader()
    assert s.startswith('<tr>')
    assert s.endswith('</tr>')

def test_htmlcalendar_formatmonthname_s0_45_s0_45():
    c = calendar.HTMLCalendar()
    s = c.formatmonthname(2024, 1)
    assert 'January 2024' in s
    assert '<tr>' in s

def test_htmlcalendar_formatmonth_s0_46_s0_46():
    c = calendar.HTMLCalendar()
    s = c.formatmonth(2024, 1)
    assert '<table' in s
    assert '</table>' in s
    assert 'January 2024' in s

def test_htmlcalendar_formatyear_s0_47_s0_47():
    c = calendar.HTMLCalendar()
    s = c.formatyear(2024)
    assert '<table' in s
    assert '2024' in s

def test_htmlcalendar_formatyearpage_s0_48_s0_48():
    c = calendar.HTMLCalendar()
    b = c.formatyearpage(2024)
    assert isinstance(b, bytes)
    assert b'<html>' in b
    assert b'2024' in b

def test_module_monthcalendar_s0_49_s0_49():
    weeks = calendar.monthcalendar(2024, 1)
    assert all((len(w) == 7 for w in weeks))
    assert weeks[0][0] == 1

def test_module_month_s0_50_s0_50():
    s = calendar.month(2024, 1)
    assert 'January 2024' in s

def test_module_calendar_s0_51_s0_51():
    s = calendar.calendar(2024)
    assert '2024' in s

def test_module_prmonth_s0_52_s0_52(capsys):
    calendar.prmonth(2024, 1)
    out = capsys.readouterr().out
    assert 'January 2024' in out

def test_module_prcal_s0_53_s0_53(capsys):
    calendar.prcal(2024)
    out = capsys.readouterr().out
    assert '2024' in out

def test_module_weekheader_s0_54_s0_54():
    header = calendar.weekheader(2)
    assert 'Mo' in header

def test_module_week_s0_55_s0_55():
    c = calendar.TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    s = calendar.week(week, 2)
    assert '1' in s

def test_setfirstweekday_and_get_s0_56_s0_56():
    original = calendar.firstweekday()
    try:
        calendar.setfirstweekday(calendar.SUNDAY)
        assert calendar.firstweekday() == 6
        calendar.setfirstweekday(calendar.MONDAY)
        assert calendar.firstweekday() == 0
    finally:
        calendar.setfirstweekday(original)

def test_setfirstweekday_invalid_s0_57_s0_57():
    with pytest.raises(calendar.IllegalWeekdayError):
        calendar.setfirstweekday(7)
    with pytest.raises(calendar.IllegalWeekdayError):
        calendar.setfirstweekday(-1)

def test_timegm_epoch_s0_58_s0_58():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_value_s0_59_s0_59():
    assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_with_time_s0_60_s0_60():
    assert calendar.timegm((1970, 1, 2, 0, 0, 0)) == 86400
    assert calendar.timegm((1970, 1, 1, 1, 0, 0)) == 3600

def test_month_enum_values_s0_61_s0_61():
    assert calendar.JANUARY == 1
    assert calendar.DECEMBER == 12
    assert calendar.Month.JANUARY == 1

def test_day_enum_values_s0_62_s0_62():
    assert calendar.MONDAY == 0
    assert calendar.SUNDAY == 6
    assert calendar.Day.MONDAY == 0

def test_illegal_month_error_message_s0_63_s0_63():
    err = calendar.IllegalMonthError(13)
    assert '13' in str(err)
    assert err.month == 13

def test_illegal_weekday_error_message_s0_64_s0_64():
    err = calendar.IllegalWeekdayError(9)
    assert '9' in str(err)
    assert err.weekday == 9

def test_localetextcalendar_construct_s0_65_s0_65():
    c = calendar.LocaleTextCalendar()
    assert c.firstweekday == 0

def test_localehtmlcalendar_construct_s0_66_s0_66():
    c = calendar.LocaleHTMLCalendar()
    assert c.firstweekday == 0

def test_localetextcalendar_formatmonth_s0_67_s0_67():
    c = calendar.LocaleTextCalendar()
    s = c.formatmonth(2024, 1)
    assert '2024' in s

def test_localehtmlcalendar_formatmonth_s0_68_s0_68():
    c = calendar.LocaleHTMLCalendar()
    s = c.formatmonth(2024, 1)
    assert '<table' in s
import datetime
import io
import sys
import warnings
import pytest
import calendar as cal

def test_illegal_month_error_attributes_and_str_s1_1_s0_69():
    err = cal.IllegalMonthError(13)
    assert err.month == 13
    assert '13' in str(err)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_weekday_error_attributes_and_str_s1_2_s0_70():
    err = cal.IllegalWeekdayError(7)
    assert err.weekday == 7
    assert '7' in str(err)
    assert isinstance(err, ValueError)

def test_validate_month_raises_for_zero_and_negative_s1_3_s0_71():
    with pytest.raises(cal.IllegalMonthError):
        cal.monthrange(2020, 0)
    with pytest.raises(cal.IllegalMonthError):
        cal.monthrange(2020, -1)
    with pytest.raises(cal.IllegalMonthError):
        cal.monthrange(2020, 13)

def test_isleap_century_rules_s1_4_s0_72():
    assert cal.isleap(2000) is True
    assert cal.isleap(1900) is False
    assert cal.isleap(2100) is False
    assert cal.isleap(2400) is True
    assert cal.isleap(0) is True

def test_leapdays_empty_range_s1_5_s0_73():
    assert cal.leapdays(2000, 2000) == 0
    assert cal.leapdays(2001, 2001) == 0

def test_leapdays_single_year_s1_6_s0_74():
    assert cal.leapdays(2000, 2001) == 1
    assert cal.leapdays(1900, 1901) == 0

def test_leapdays_across_century_s1_7_s0_75():
    assert cal.leapdays(1896, 1905) == 2

def test_weekday_year_out_of_range_wraps_s1_8_s0_76():
    assert cal.weekday(0, 1, 1) == cal.weekday(2000, 1, 1)

def test_weekday_returns_day_enum_s1_9_s0_77():
    assert cal.weekday(2020, 1, 1) == cal.Day.WEDNESDAY
    assert isinstance(cal.weekday(2020, 1, 1), cal.Day)

def test_monthrange_february_leap_and_nonleap_s1_10_s0_78():
    assert cal.monthrange(2020, 2)[1] == 29
    assert cal.monthrange(2019, 2)[1] == 28
    assert cal.monthrange(1900, 2)[1] == 28
    assert cal.monthrange(2000, 2)[1] == 29

def test_monthrange_returns_weekday_and_days_s1_11_s0_79():
    wd, ndays = cal.monthrange(2021, 4)
    assert ndays == 30
    assert 0 <= wd <= 6

def test_firstweekday_modulo_s1_12_s0_80():
    c = cal.Calendar(firstweekday=7)
    assert c.firstweekday == 0
    c.firstweekday = 8
    assert c.firstweekday == 1
    c.firstweekday = -1
    assert c.firstweekday == 6

def test_iterweekdays_wraps_s1_13_s0_81():
    c = cal.Calendar(firstweekday=5)
    assert list(c.iterweekdays()) == [5, 6, 0, 1, 2, 3, 4]

def test_itermonthdays_length_multiple_of_seven_s1_14_s0_82():
    c = cal.Calendar()
    for m in range(1, 13):
        days = list(c.itermonthdays(2021, m))
        assert len(days) % 7 == 0

def test_itermonthdays2_pairs_weekday_s1_15_s0_83():
    c = cal.Calendar()
    pairs = list(c.itermonthdays2(2021, 1))
    for d, wd in pairs:
        assert 0 <= wd <= 6
        if d != 0:
            assert 1 <= d <= 31

def test_itermonthdays3_contains_adjacent_months_s1_16_s0_84():
    c = cal.Calendar()
    triples = list(c.itermonthdays3(2021, 1))
    months = {m for _, m, _ in triples}
    assert 1 in months
    assert 12 in months

def test_itermonthdays4_weekday_consistency_s1_17_s0_85():
    c = cal.Calendar(firstweekday=0)
    for y, m, d, wd in c.itermonthdays4(2021, 6):
        assert wd == datetime.date(y, m, d).weekday()

def test_itermonthdates_are_dates_s1_18_s0_86():
    c = cal.Calendar()
    for d in c.itermonthdates(2021, 3):
        assert isinstance(d, datetime.date)

def test_monthdatescalendar_shape_s1_19_s0_87():
    c = cal.Calendar()
    weeks = c.monthdatescalendar(2021, 2)
    for week in weeks:
        assert len(week) == 7
        for d in week:
            assert isinstance(d, datetime.date)

def test_monthdays2calendar_shape_s1_20_s0_88():
    c = cal.Calendar()
    weeks = c.monthdays2calendar(2021, 2)
    for week in weeks:
        assert len(week) == 7

def test_monthdayscalendar_shape_s1_21_s0_89():
    c = cal.Calendar()
    weeks = c.monthdayscalendar(2021, 2)
    for week in weeks:
        assert len(week) == 7

def test_yeardatescalendar_width_1_s1_22_s0_90():
    c = cal.Calendar()
    rows = c.yeardatescalendar(2021, width=1)
    assert len(rows) == 12
    for row in rows:
        assert len(row) == 1

def test_yeardatescalendar_width_12_s1_23_s0_91():
    c = cal.Calendar()
    rows = c.yeardatescalendar(2021, width=12)
    assert len(rows) == 1
    assert len(rows[0]) == 12

def test_yeardays2calendar_width_5_s1_24_s0_92():
    c = cal.Calendar()
    rows = c.yeardays2calendar(2021, width=5)
    assert len(rows) == 3
    assert len(rows[0]) == 5
    assert len(rows[1]) == 5
    assert len(rows[2]) == 2

def test_yeardayscalendar_width_4_s1_25_s0_93():
    c = cal.Calendar()
    rows = c.yeardayscalendar(2021, width=4)
    assert len(rows) == 3

def test_textcalendar_formatday_zero_is_blank_s1_26_s0_94():
    tc = cal.TextCalendar()
    s = tc.formatday(0, 0, 2)
    assert s.strip() == ''

def test_textcalendar_formatday_single_digit_right_aligned_s1_27_s0_95():
    tc = cal.TextCalendar()
    s = tc.formatday(5, 0, 4)
    assert '5' in s
    assert len(s) == 4

def test_textcalendar_formatweekday_short_and_long_s1_28_s0_96():
    tc = cal.TextCalendar()
    short = tc.formatweekday(0, 3)
    long = tc.formatweekday(0, 9)
    assert len(short) == 3
    assert len(long) == 9

def test_textcalendar_formatmonthname_with_and_without_year_s1_29_s0_97():
    tc = cal.TextCalendar()
    with_year = tc.formatmonthname(2021, 1, 20, withyear=True)
    without_year = tc.formatmonthname(2021, 1, 20, withyear=False)
    assert '2021' in with_year
    assert '2021' not in without_year

def test_textcalendar_formatmonthname_invalid_month_s1_30_s0_98():
    tc = cal.TextCalendar()
    with pytest.raises(cal.IllegalMonthError):
        tc.formatmonthname(2021, 0, 20)

def test_textcalendar_formatmonth_min_widths_s1_31_s0_99():
    tc = cal.TextCalendar()
    s = tc.formatmonth(2021, 1, w=0, l=0)
    assert 'January' in s
    assert '2021' in s

def test_textcalendar_formatyear_contains_all_months_s1_32_s0_100():
    tc = cal.TextCalendar()
    s = tc.formatyear(2021)
    for name in ('January', 'December', 'June'):
        assert name in s

def test_textcalendar_formatyear_custom_widths_s1_33_s0_101():
    tc = cal.TextCalendar()
    s = tc.formatyear(2021, w=3, l=2, c=4, m=4)
    assert '2021' in s

def test_textcalendar_prmonth_writes_to_stdout_s1_34_s0_102(capsys):
    tc = cal.TextCalendar()
    tc.prmonth(2021, 1)
    out = capsys.readouterr().out
    assert 'January' in out

def test_textcalendar_pryear_writes_to_stdout_s1_35_s0_103(capsys):
    tc = cal.TextCalendar()
    tc.pryear(2021)
    out = capsys.readouterr().out
    assert '2021' in out

def test_textcalendar_prweek_writes_to_stdout_s1_36_s0_104(capsys):
    tc = cal.TextCalendar()
    week = tc.monthdays2calendar(2021, 1)[0]
    tc.prweek(week, 2)
    out = capsys.readouterr().out
    assert out != ''

def test_htmlcalendar_formatday_zero_uses_noday_class_s1_37_s0_105():
    hc = cal.HTMLCalendar()
    s = hc.formatday(0, 0)
    assert hc.cssclass_noday in s
    assert '&nbsp;' in s

def test_htmlcalendar_formatday_normal_s1_38_s0_106():
    hc = cal.HTMLCalendar()
    s = hc.formatday(15, 2)
    assert '>15<' in s
    assert hc.cssclasses[2] in s

def test_htmlcalendar_formatweek_structure_s1_39_s0_107():
    hc = cal.HTMLCalendar()
    week = hc.monthdays2calendar(2021, 1)[0]
    s = hc.formatweek(week)
    assert s.startswith('<tr>')
    assert s.endswith('</tr>')

def test_htmlcalendar_formatmonthname_with_and_without_year_s1_40_s0_108():
    hc = cal.HTMLCalendar()
    with_year = hc.formatmonthname(2021, 1, withyear=True)
    without_year = hc.formatmonthname(2021, 1, withyear=False)
    assert '2021' in with_year
    assert '2021' not in without_year

def test_htmlcalendar_formatmonthname_invalid_month_s1_41_s0_109():
    hc = cal.HTMLCalendar()
    with pytest.raises(cal.IllegalMonthError):
        hc.formatmonthname(2021, 13)

def test_htmlcalendar_formatmonth_contains_table_s1_42_s0_110():
    hc = cal.HTMLCalendar()
    s = hc.formatmonth(2021, 1)
    assert '<table' in s
    assert '</table>' in s
    assert 'January' in s

def test_htmlcalendar_formatyear_width_clamped_s1_43_s0_111():
    hc = cal.HTMLCalendar()
    s = hc.formatyear(2021, width=0)
    assert '2021' in s
    assert '<table' in s

def test_htmlcalendar_formatyearpage_default_encoding_s1_44_s0_112():
    hc = cal.HTMLCalendar()
    data = hc.formatyearpage(2021)
    assert isinstance(data, bytes)
    assert b'<html>' in data
    assert b'Calendar for 2021' in data

def test_htmlcalendar_formatyearpage_no_css_s1_45_s0_113():
    hc = cal.HTMLCalendar()
    data = hc.formatyearpage(2021, css=None)
    assert b'stylesheet' not in data

def test_htmlcalendar_formatyearpage_custom_encoding_s1_46_s0_114():
    hc = cal.HTMLCalendar()
    data = hc.formatyearpage(2021, encoding='utf-8')
    assert b'encoding="utf-8"' in data

def test_formatstring_centers_columns_s1_47_s0_115():
    s = cal.formatstring(['a', 'b'], colwidth=5, spacing=1)
    assert 'a' in s and 'b' in s
    assert len(s) == 5 + 1 + 5

def test_timegm_epoch_s1_48_s0_116():
    assert cal.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_value_s1_49_s0_117():
    assert cal.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_with_time_components_s1_50_s0_118():
    assert cal.timegm((1970, 1, 1, 1, 1, 1)) == 3600 + 60 + 1

def test_month_name_length_and_indexing_s1_51_s0_119():
    assert len(cal.month_name) == 13
    assert cal.month_name[0] == ''
    assert cal.month_name[1] != ''

def test_month_abbr_slice_s1_52_s0_120():
    result = cal.month_abbr[1:4]
    assert isinstance(result, list)
    assert len(result) == 3

def test_day_name_length_and_indexing_s1_53_s0_121():
    assert len(cal.day_name) == 7
    assert cal.day_name[0] != ''

def test_day_abbr_slice_s1_54_s0_122():
    result = cal.day_abbr[0:3]
    assert isinstance(result, list)
    assert len(result) == 3

def test_deprecated_january_attribute_s1_55_s0_123():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        val = cal.January
        assert val == 1
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_deprecated_february_attribute_s1_56_s0_124():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        val = cal.February
        assert val == 2
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_unknown_attribute_raises_s1_57_s0_125():
    with pytest.raises(AttributeError):
        cal.NotARealAttribute

def test_module_setfirstweekday_invalid_s1_58_s0_126():
    with pytest.raises(cal.IllegalWeekdayError):
        cal.setfirstweekday(7)
    with pytest.raises(cal.IllegalWeekdayError):
        cal.setfirstweekday(-1)

def test_module_setfirstweekday_valid_roundtrip_s1_59_s0_127():
    original = cal.firstweekday()
    try:
        cal.setfirstweekday(cal.SUNDAY)
        assert cal.firstweekday() == cal.SUNDAY
    finally:
        cal.setfirstweekday(original)

def test_month_enum_values_s1_60_s0_128():
    assert cal.JANUARY == 1
    assert cal.DECEMBER == 12
    assert cal.Month.JANUARY is cal.Month(1)

def test_day_enum_values_s1_61_s0_129():
    assert cal.MONDAY == 0
    assert cal.SUNDAY == 6
    assert cal.Day.SUNDAY is cal.Day(6)

def test_main_html_with_month_errors_s1_62_s0_130():
    with pytest.raises(SystemExit):
        cal.main(['-t', 'html', '2021', '1'])

def test_main_locale_without_encoding_errors_s1_63_s0_131():
    with pytest.raises(SystemExit):
        cal.main(['-L', 'en_US', '2021'])

def test_main_text_month_output_s1_64_s0_132(capsys):
    cal.main(['2021', '1'])
    out = capsys.readouterr().out
    assert 'January' in out

def test_main_text_year_output_s1_65_s0_133(capsys):
    cal.main(['2021'])
    out = capsys.readouterr().out
    assert '2021' in out

def test_main_invalid_month_errors_s1_66_s0_134():
    with pytest.raises(cal.IllegalMonthError):
        cal.main(['2021', '13'])

def test_main_html_year_output_s1_67_s0_135(capsys):
    cal.main(['-t', 'html', '2021'])
    out = capsys.readouterr().out
    assert '<html>' in out
    assert '2021' in out

def test_main_first_weekday_option_s1_68_s0_136(capsys):
    cal.main(['-f', '6', '2021', '1'])
    out = capsys.readouterr().out
    assert 'January' in out

# === Segment 1 ===
import calendar as cal

def test_formatyear_includes_december_s1_1():
    html = cal.HTMLCalendar().formatyear(2021)
    assert 'December' in html
    assert '>Dec<' in html or 'Dec' in html
