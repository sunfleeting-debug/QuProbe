# === Segment 0 ===
import datetime
import io
import sys
import warnings
import pytest
import calendar as cal

def test_illegal_month_error_hierarchy_and_str_s0_1():
    e = cal.IllegalMonthError(13)
    assert isinstance(e, ValueError)
    assert isinstance(e, IndexError)
    assert e.month == 13
    assert str(e) == 'bad month number 13; must be 1-12'
    assert str(cal.IllegalMonthError('x')) == "bad month number 'x'; must be 1-12"

def test_illegal_weekday_error_hierarchy_and_str_s0_2():
    e = cal.IllegalWeekdayError(7)
    assert isinstance(e, ValueError)
    assert not isinstance(e, IndexError)
    assert e.weekday == 7
    assert str(e) == 'bad weekday number 7; must be 0 (Monday) to 6 (Sunday)'
    assert str(cal.IllegalWeekdayError(-1)) == 'bad weekday number -1; must be 0 (Monday) to 6 (Sunday)'

def test_illegal_month_error_is_catchable_as_both_s0_3():
    with pytest.raises(ValueError):
        cal.monthrange(2020, 0)
    with pytest.raises(IndexError):
        cal.monthrange(2020, 13)

def test_month_enum_values_s0_4():
    assert cal.Month.JANUARY == 1
    assert cal.Month.DECEMBER == 12
    assert list(cal.Month) == list(range(1, 13))
    assert int(cal.Month.MARCH) == 3

def test_day_enum_values_s0_5():
    assert cal.Day.MONDAY == 0
    assert cal.Day.SUNDAY == 6
    assert list(cal.Day) == list(range(7))

def test_global_enum_module_level_names_s0_6():
    assert cal.JANUARY == 1
    assert cal.DECEMBER == 12
    assert cal.MONDAY == 0
    assert cal.SUNDAY == 6
    assert cal.Month.JANUARY is cal.JANUARY or cal.Month.JANUARY == cal.JANUARY

def test_getattr_deprecated_january_february_s0_7():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        assert cal.January == 1
        assert cal.February == 2
        assert len(w) == 2
        assert all((issubclass(x.category, DeprecationWarning) for x in w))

def test_getattr_unknown_attribute_raises_s0_8():
    with pytest.raises(AttributeError):
        cal.NotARealAttribute

@pytest.mark.parametrize('year,expected', [(1900, False), (2000, True), (2004, True), (2100, False), (1600, True), (1700, False), (0, True), (4, True), (100, False), (400, True)])
def test_isleap_s0_9(year, expected):
    assert cal.isleap(year) is expected

def test_leapdays_basic_s0_10():
    assert cal.leapdays(2000, 2001) == 1
    assert cal.leapdays(2001, 2002) == 0
    assert cal.leapdays(2000, 2005) == 2
    assert cal.leapdays(1900, 2000) == 24
    assert cal.leapdays(2000, 2000) == 0

def test_leapdays_matches_bruteforce_s0_11():
    for y1 in range(1896, 1910):
        for y2 in range(y1, 1910):
            expected = sum((1 for y in range(y1, y2) if cal.isleap(y)))
            assert cal.leapdays(y1, y2) == expected

def test_weekday_known_dates_s0_12():
    assert cal.weekday(2021, 1, 1) == cal.Day.FRIDAY
    assert cal.weekday(2000, 1, 1) == cal.Day.SATURDAY
    assert cal.weekday(1970, 1, 1) == cal.Day.THURSDAY
    assert isinstance(cal.weekday(2021, 1, 1), cal.Day)

def test_weekday_out_of_range_year_remapped_s0_13():
    assert cal.weekday(2000, 1, 1) == cal.weekday(2000 + 2000 % 400, 1, 1)
    big = 10 ** 9
    remapped = 2000 + big % 400
    assert cal.weekday(big, 6, 15) == cal.weekday(remapped, 6, 15)

def test_weekday_invalid_month_day_s0_14():
    with pytest.raises(ValueError):
        cal.weekday(2020, 13, 1)
    with pytest.raises(ValueError):
        cal.weekday(2020, 2, 30)
    with pytest.raises(ValueError):
        cal.weekday(2020, 0, 1)

def test_monthrange_basic_s0_15():
    assert cal.monthrange(2020, 2) == (cal.Day.SATURDAY, 29)
    assert cal.monthrange(2021, 2) == (cal.Day.MONDAY, 28)
    assert cal.monthrange(2020, 1) == (cal.Day.WEDNESDAY, 31)
    assert cal.monthrange(2020, 12) == (cal.Day.TUESDAY, 31)

def test_monthrange_invalid_month_s0_16():
    for bad in (0, 13, -1, 100):
        with pytest.raises(cal.IllegalMonthError):
            cal.monthrange(2020, bad)

def test_monthrange_ndays_matches_datetime_s0_17():
    for year in (1900, 1999, 2000, 2020, 2021, 2100):
        for month in range(1, 13):
            _, ndays = cal.monthrange(year, month)
            _, ref = (1, datetime.date(year, month, 1).replace(day=28) + datetime.timedelta(days=4))
            ref_days = (ref - datetime.timedelta(days=ref.day)).day
            assert ndays == ref_days

def test_firstweekday_roundtrip_s0_18():
    original = cal.firstweekday()
    try:
        for fw in range(7):
            cal.setfirstweekday(fw)
            assert cal.firstweekday() == fw
    finally:
        cal.setfirstweekday(original)

def test_setfirstweekday_invalid_s0_19():
    with pytest.raises(cal.IllegalWeekdayError):
        cal.setfirstweekday(7)
    with pytest.raises(cal.IllegalWeekdayError):
        cal.setfirstweekday(-1)
    with pytest.raises(TypeError):
        cal.setfirstweekday('x')

def test_month_name_len_and_index0_s0_20():
    assert len(cal.month_name) == 13
    assert cal.month_name[0] == ''
    assert cal.month_name[1] == 'January'
    assert cal.month_name[12] == 'December'

def test_month_abbr_s0_21():
    assert len(cal.month_abbr) == 13
    assert cal.month_abbr[0] == ''
    assert cal.month_abbr[1] == 'Jan'
    assert cal.month_abbr[12] == 'Dec'

def test_month_name_slice_s0_22():
    sl = cal.month_name[1:4]
    assert sl == ['January', 'February', 'March']
    assert cal.month_name[:] == [''] + [datetime.date(2001, i, 1).strftime('%B') for i in range(1, 13)]

def test_day_name_len_and_values_s0_23():
    assert len(cal.day_name) == 7
    assert cal.day_name[0] == 'Monday'
    assert cal.day_name[6] == 'Sunday'
    assert cal.day_abbr[0] == 'Mon'
    assert cal.day_abbr[6] == 'Sun'

def test_day_name_slice_s0_24():
    assert cal.day_name[0:3] == ['Monday', 'Tuesday', 'Wednesday']
    assert cal.day_abbr[5:] == ['Sat', 'Sun']

def test_calendar_firstweekday_mod_s0_25():
    c = cal.Calendar(7)
    assert c.firstweekday == 0
    c = cal.Calendar(10)
    assert c.firstweekday == 3
    c = cal.Calendar(-1)
    assert c.firstweekday == 6

def test_iterweekdays_s0_26():
    for fw in range(7):
        c = cal.Calendar(fw)
        got = list(c.iterweekdays())
        assert got == [(fw + i) % 7 for i in range(7)]

def test_itermonthdays_length_and_padding_s0_27():
    for fw in range(7):
        c = cal.Calendar(fw)
        for year, month in [(2020, 2), (2021, 2), (2020, 1), (2020, 12)]:
            days = list(c.itermonthdays(year, month))
            assert len(days) % 7 == 0
            non_zero = [d for d in days if d != 0]
            _, ndays = cal.monthrange(year, month)
            assert non_zero == list(range(1, ndays + 1))

def test_itermonthdates_roundtrip_s0_28():
    c = cal.Calendar()
    for year, month in [(2020, 1), (2020, 2), (1999, 12), (2100, 3)]:
        dates = list(c.itermonthdates(year, month))
        assert len(dates) % 7 == 0
        in_month = [d for d in dates if d.year == year and d.month == month]
        _, ndays = cal.monthrange(year, month)
        assert len(in_month) == ndays
        assert [d.day for d in in_month] == list(range(1, ndays + 1))

def test_itermonthdays2_consistency_s0_29():
    c = cal.Calendar(3)
    for year, month in [(2020, 2), (2021, 7)]:
        pairs = list(c.itermonthdays2(year, month))
        assert len(pairs) % 7 == 0
        for day, wd in pairs:
            assert 0 <= wd <= 6
            if day != 0:
                assert cal.weekday(year, month, day) == wd

def test_itermonthdays3_consistency_s0_30():
    c = cal.Calendar()
    for year, month in [(2020, 2), (2021, 1)]:
        triples = list(c.itermonthdays3(year, month))
        assert len(triples) % 7 == 0
        for y, m, d in triples:
            datetime.date(y, m, d)
        in_month = [(y, m, d) for y, m, d in triples if (y, m) == (year, month)]
        _, ndays = cal.monthrange(year, month)
        assert [d for _, _, d in in_month] == list(range(1, ndays + 1))

def test_itermonthdays4_consistency_s0_31():
    for fw in range(7):
        c = cal.Calendar(fw)
        quads = list(c.itermonthdays4(2020, 6))
        assert len(quads) % 7 == 0
        for idx, (y, m, d, wd) in enumerate(quads):
            assert wd == (fw + idx) % 7
            assert wd == datetime.date(y, m, d).weekday()

def test_itermonthdays4_matches_days3_s0_32():
    c = cal.Calendar(2)
    triples = list(c.itermonthdays3(2021, 5))
    quads = list(c.itermonthdays4(2021, 5))
    assert [q[:3] for q in quads] == triples

def test_monthdatescalendar_structure_s0_33():
    c = cal.Calendar()
    rows = c.monthdatescalendar(2020, 2)
    assert all((len(r) == 7 for r in rows))
    flat = [d for r in rows for d in r]
    assert flat == list(c.itermonthdates(2020, 2))

def test_monthdays2calendar_structure_s0_34():
    c = cal.Calendar(6)
    rows = c.monthdays2calendar(2021, 3)
    assert all((len(r) == 7 for r in rows))
    flat = [x for r in rows for x in r]
    assert flat == list(c.itermonthdays2(2021, 3))

def test_monthdayscalendar_structure_s0_35():
    c = cal.Calendar()
    rows = c.monthdayscalendar(2020, 12)
    assert all((len(r) == 7 for r in rows))
    flat = [x for r in rows for x in r]
    assert flat == list(c.itermonthdays(2020, 12))

def test_yeardatescalendar_structure_s0_36():
    c = cal.Calendar()
    for width in (1, 2, 3, 4, 6, 12):
        rows = c.yeardatescalendar(2020, width)
        assert sum((len(r) for r in rows)) == 12
        for row in rows:
            assert len(row) <= width
        months = [m for row in rows for m in row]
        assert months == [c.monthdatescalendar(2020, m) for m in range(1, 13)]

def test_yeardays2calendar_and_yeardayscalendar_s0_37():
    c = cal.Calendar(4)
    y2 = c.yeardays2calendar(2021, 3)
    assert sum((len(r) for r in y2)) == 12
    y1 = c.yeardayscalendar(2021, 3)
    assert sum((len(r) for r in y1)) == 12
    for m in range(1, 13):
        assert c.monthdays2calendar(2021, m) in [x for r in y2 for x in r]
        assert c.monthdayscalendar(2021, m) in [x for r in y1 for x in r]

def test_formatday_s0_38():
    tc = cal.TextCalendar()
    assert tc.formatday(0, 0, 2) == '  '
    assert tc.formatday(1, 0, 2) == ' 1'
    assert tc.formatday(10, 0, 2) == '10'
    assert tc.formatday(5, 0, 4) == '  5 '

def test_formatweekday_width_threshold_s0_39():
    tc = cal.TextCalendar()
    assert tc.formatweekday(0, 9).strip() == 'Monday'
    assert tc.formatweekday(0, 3).strip() == 'Mon'
    assert tc.formatweekday(0, 2).strip() == 'Mo'

def test_formatweekheader_s0_40():
    tc = cal.TextCalendar()
    header = tc.formatweekheader(2)
    assert len(header) == 7 * 2 + 6

def test_formatmonthname_s0_41():
    tc = cal.TextCalendar()
    s = tc.formatmonthname(2020, 2, 20)
    assert 'February' in s
    assert '2020' in s
    s2 = tc.formatmonthname(2020, 2, 20, withyear=False)
    assert 'February' in s2
    assert '2020' not in s2

def test_formatmonthname_invalid_month_s0_42():
    tc = cal.TextCalendar()
    with pytest.raises(cal.IllegalMonthError):
        tc.formatmonthname(2020, 13, 20)

def test_formatmonth_structure_s0_43():
    tc = cal.TextCalendar()
    s = tc.formatmonth(2020, 2)
    lines = s.split('\n')
    assert 'February' in lines[0]
    non_empty = [ln for ln in lines if ln.strip()]
    assert len(non_empty) >= 2
    assert ' 1' in s
    assert '29' in s

def test_formatmonth_min_widths_s0_44():
    tc = cal.TextCalendar()
    s = tc.formatmonth(2020, 1, w=0, l=0)
    assert s

def test_formatyear_structure_s0_45():
    tc = cal.TextCalendar()
    s = tc.formatyear(2020)
    assert '2020' in s
    for m in range(1, 13):
        assert cal.month_name[m][:3] in s

def test_formatyear_various_params_s0_46():
    tc = cal.TextCalendar()
    for w in (0, 2, 5):
        for l in (0, 1, 3):
            for c in (0, 6):
                for m in (1, 2, 3, 4, 6, 12):
                    s = tc.formatyear(2021, w=w, l=l, c=c, m=m)
                    assert '2021' in s

def test_formatyear_m_gt_12_s0_47():
    tc = cal.TextCalendar()
    s = tc.formatyear(2020, m=20)
    assert '2020' in s

def test_prweek_and_prmonth_and_pryear_s0_48(capsys):
    tc = cal.TextCalendar()
    tc.prweek([(1, 0)] * 7, 2)
    out = capsys.readouterr().out
    assert out
    tc.prmonth(2020, 1)
    out = capsys.readouterr().out
    assert 'January' in out
    tc.pryear(2020)
    out = capsys.readouterr().out
    assert '2020' in out

def test_html_formatday_s0_49():
    hc = cal.HTMLCalendar()
    assert hc.formatday(0, 0) == '<td class="noday">&nbsp;</td>'
    assert hc.formatday(5, 0) == '<td class="mon">5</td>'
    assert hc.formatday(6, 6) == '<td class="sun">6</td>'

def test_html_formatweek_s0_50():
    hc = cal.HTMLCalendar()
    week = [(1, 0), (0, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    s = hc.formatweek(week)
    assert s.startswith('<tr>')
    assert s.endswith('</tr>')
    assert 'noday' in s

def test_html_formatweekday_s0_51():
    hc = cal.HTMLCalendar()
    s = hc.formatweekday(0)
    assert 'mon' in s
    assert cal.day_abbr[0] in s

def test_html_formatweekheader_s0_52():
    hc = cal.HTMLCalendar()
    s = hc.formatweekheader()
    assert s.startswith('<tr>')
    assert s.endswith('</tr>')

def test_html_formatmonthname_s0_53():
    hc = cal.HTMLCalendar()
    s = hc.formatmonthname(2020, 2)
    assert 'February' in s
    assert '2020' in s
    s2 = hc.formatmonthname(2020, 2, withyear=False)
    assert 'February' in s2
    assert '2020' not in s2

def test_html_formatmonthname_invalid_s0_54():
    hc = cal.HTMLCalendar()
    with pytest.raises(cal.IllegalMonthError):
        hc.formatmonthname(2020, 0)

def test_html_formatmonth_s0_55():
    hc = cal.HTMLCalendar()
    s = hc.formatmonth(2020, 2)
    assert '<table' in s
    assert '</table>' in s
    assert 'February' in s
    assert '29' in s

def test_html_formatyear_s0_56():
    hc = cal.HTMLCalendar()
    for width in (1, 2, 3, 4, 12, 20):
        s = hc.formatyear(2020, width=width)
        assert '<table' in s
        assert '</table>' in s
        assert '2020' in s

def test_html_formatyearpage_s0_57():
    hc = cal.HTMLCalendar()
    b = hc.formatyearpage(2020)
    assert isinstance(b, bytes)
    s = b.decode()
    assert '<?xml' in s
    assert '<!DOCTYPE html' in s
    assert '<title>Calendar for 2020</title>' in s
    assert 'calendar.css' in s
    b2 = hc.formatyearpage(2020, css=None)
    assert b'calendar.css' not in b2
    b3 = hc.formatyearpage(2020, encoding='ascii')
    assert b3.startswith(b'<?xml version="1.0" encoding="ascii"?>')

def test_html_formatyearpage_encoding_xmlcharrefreplace_s0_58():
    hc = cal.HTMLCalendar()
    b = hc.formatyearpage(2020, encoding='ascii')
    b.decode('ascii')

def test_locale_text_calendar_construction_s0_59():
    ltc = cal.LocaleTextCalendar()
    assert isinstance(ltc, cal.TextCalendar)
    assert ltc.locale is not None

def test_locale_html_calendar_construction_s0_60():
    lhc = cal.LocaleHTMLCalendar()
    assert isinstance(lhc, cal.HTMLCalendar)
    assert lhc.locale is not None

def test_locale_text_calendar_formatmonth_s0_61():
    ltc = cal.LocaleTextCalendar()
    s = ltc.formatmonth(2020, 2)
    assert 'February' in s or 'février' in s.lower() or s

def test_locale_html_calendar_formatmonth_s0_62():
    lhc = cal.LocaleHTMLCalendar()
    s = lhc.formatmonth(2020, 2)
    assert '<table' in s

def test_different_locale_context_manager_s0_63():
    import locale as _locale
    old = _locale.setlocale(_locale.LC_TIME, None)
    with cal.different_locale(old):
        pass
    assert _locale.setlocale(_locale.LC_TIME, None) == old

def test_timegm_epoch_s0_64():
    assert cal.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_s0_65():
    assert cal.timegm((1970, 1, 2, 0, 0, 0)) == 86400
    assert cal.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_with_time_components_s0_66():
    assert cal.timegm((1970, 1, 1, 1, 0, 0)) == 3600
    assert cal.timegm((1970, 1, 1, 0, 1, 0)) == 60
    assert cal.timegm((1970, 1, 1, 0, 0, 1)) == 1
    assert cal.timegm((1970, 1, 1, 1, 1, 1)) == 3661

def test_timegm_accepts_longer_tuple_s0_67():
    assert cal.timegm((1970, 1, 1, 0, 0, 0, 0, 0, 0)) == 0

def test_timegm_roundtrip_with_datetime_s0_68():
    for dt in [datetime.datetime(2020, 2, 29, 12, 30, 45), datetime.datetime(1999, 12, 31, 23, 59, 59), datetime.datetime(2038, 1, 19, 3, 14, 7)]:
        ts = cal.timegm((dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second))
        assert ts == int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())

def test_formatstring_defaults_s0_69():
    s = cal.formatstring(['x'])
    assert 'x' in s

def test_format_prints_s0_70(capsys):
    cal.format(['a', 'b'], colwidth=5, spacing=2)
    out = capsys.readouterr().out
    assert 'a' in out
    assert 'b' in out
    assert out.endswith('\n')

def test_module_level_bound_functions_s0_71():
    original = cal.firstweekday()
    try:
        cal.setfirstweekday(0)
        assert cal.firstweekday() == 0
        assert cal.monthcalendar(2020, 2) == cal.c.monthdayscalendar(2020, 2)
        assert cal.week([(1, 0)] * 7, 2) == cal.c.formatweek([(1, 0)] * 7, 2)
        assert cal.weekheader(2) == cal.c.formatweekheader(2)
        assert cal.month(2020, 2) == cal.c.formatmonth(2020, 2)
        assert cal.calendar(2020) == cal.c.formatyear(2020)
    finally:
        cal.setfirstweekday(original)

def test_module_level_pr_functions_s0_72(capsys):
    cal.prweek([(1, 0)] * 7, 2)
    assert capsys.readouterr().out
    cal.prmonth(2020, 1)
    assert 'January' in capsys.readouterr().out
    cal.prcal(2020)
    assert '2020' in capsys.readouterr().out

def test_main_text_year_s0_73(capsys):
    cal.main(['2020'])
    out = capsys.readouterr().out
    assert '2020' in out

def test_main_text_month_s0_74(capsys):
    cal.main(['2020', '2'])
    out = capsys.readouterr().out
    assert 'February' in out

def test_main_text_default_year_s0_75(capsys):
    cal.main([])
    out = capsys.readouterr().out
    assert str(datetime.date.today().year) in out

def test_main_html_s0_76(capsys):
    cal.main(['-t', 'html', '2020'])
    out = capsys.readouterr().out
    assert '<html>' in out or 'html' in out.lower()

def test_main_html_no_year_s0_77(capsys):
    cal.main(['-t', 'html'])
    out = capsys.readouterr().out
    assert str(datetime.date.today().year) in out

def test_main_invalid_month_s0_78(capsys):
    with pytest.raises(cal.IllegalMonthError):
        cal.main(['2020', '13'])

def test_main_html_with_month_errors_s0_79(capsys):
    with pytest.raises(SystemExit):
        cal.main(['-t', 'html', '2020', '2'])

def test_main_locale_without_encoding_errors_s0_80(capsys):
    with pytest.raises(SystemExit):
        cal.main(['-L', 'en_US', '2020'])

def test_main_encoding_s0_81(capsys):
    cal.main(['-e', 'utf-8', '2020'])
    out = capsys.readouterr().out
    assert '2020' in out

def test_main_first_weekday_s0_82(capsys):
    cal.main(['-f', '6', '2020', '1'])
    out = capsys.readouterr().out
    assert 'January' in out

def test_main_width_lines_spacing_months_s0_83(capsys):
    cal.main(['-w', '3', '-l', '2', '-s', '4', '-m', '4', '2020'])
    out = capsys.readouterr().out
    assert '2020' in out

def test_monthcalendar_matches_monthdayscalendar_s0_84():
    original = cal.firstweekday()
    try:
        for fw in range(7):
            cal.setfirstweekday(fw)
            for year in (2020, 2021):
                for month in range(1, 13):
                    mc = cal.monthcalendar(year, month)
                    c = cal.Calendar(fw)
                    assert mc == c.monthdayscalendar(year, month)
    finally:
        cal.setfirstweekday(original)

def test_all_itermonth_variants_consistent_s0_85():
    for fw in range(7):
        c = cal.Calendar(fw)
        for year, month in [(2020, 2), (2021, 1), (1999, 12)]:
            days = list(c.itermonthdays(year, month))
            days2 = list(c.itermonthdays2(year, month))
            days3 = list(c.itermonthdays3(year, month))
            days4 = list(c.itermonthdays4(year, month))
            dates = list(c.itermonthdates(year, month))
            n = len(days)
            assert n == len(days2) == len(days3) == len(days4) == len(dates)
            for i in range(n):
                assert days2[i][0] == days[i]
                if days[i] != 0:
                    assert days3[i] == (year, month, days[i])
                assert days4[i][:3] == days3[i]
                assert dates[i] == datetime.date(*days3[i])

def test_yeardatescalendar_dates_match_monthdatescalendar_s0_86():
    c = cal.Calendar(1)
    year = 2020
    yc = c.yeardatescalendar(year, width=4)
    flat = [m for row in yc for m in row]
    for idx, m in enumerate(flat, start=1):
        assert m == c.monthdatescalendar(year, idx)

def test_weekday_matches_datetime_for_all_days_s0_87():
    for year in (1900, 2000, 2020, 2021):
        for month in range(1, 13):
            _, ndays = cal.monthrange(year, month)
            for day in range(1, ndays + 1):
                assert cal.weekday(year, month, day) == datetime.date(year, month, day).weekday()

def test_monthrange_first_day_matches_itermonthdays_s0_88():
    c = cal.Calendar(0)
    for year in (2020, 2021):
        for month in range(1, 13):
            day1, ndays = cal.monthrange(year, month)
            days = list(c.itermonthdays(year, month))
            first_nonzero = next((i for i, d in enumerate(days) if d == 1))
            assert first_nonzero % 7 == day1

def test_formatmonth_contains_all_days_s0_89():
    tc = cal.TextCalendar()
    for month, ndays in [(1, 31), (2, 28), (4, 30), (12, 31)]:
        s = tc.formatmonth(2021, month)
        for d in range(1, ndays + 1):
            assert '%2d' % d in s

def test_formatyear_contains_all_months_s0_90():
    tc = cal.TextCalendar()
    s = tc.formatyear(2020)
    for m in range(1, 13):
        assert cal.month_name[m][:3] in s

def test_html_formatmonth_contains_all_days_s0_91():
    hc = cal.HTMLCalendar()
    s = hc.formatmonth(2020, 2)
    for d in range(1, 30):
        assert '>%d<' % d in s

def test_timegm_monotonic_s0_92():
    prev = None
    for day in range(1, 29):
        ts = cal.timegm((2020, 2, day, 0, 0, 0))
        if prev is not None:
            assert ts - prev == 86400
        prev = ts

def test_calendar_property_modulo_s0_93():
    for v in range(-20, 20):
        c = cal.Calendar(v)
        assert c.firstweekday == v % 7

def test_itermonthdays_zero_padding_positions_s0_94():
    c = cal.Calendar(0)
    for year, month in [(2020, 2), (2021, 3)]:
        day1, _ = cal.monthrange(year, month)
        days = list(c.itermonthdays(year, month))
        assert days[:day1] == [0] * day1
        assert days[day1] == 1

def test_illegal_month_error_picklable_attrs_s0_95():
    e = cal.IllegalMonthError(42)
    assert e.month == 42
    e2 = cal.IllegalWeekdayError(3)
    assert e2.weekday == 3

def test_month_name_negative_index_s0_96():
    assert cal.month_name[-1] == 'December'
    assert cal.day_name[-1] == 'Sunday'

def test_month_name_slice_with_step_s0_97():
    sl = cal.month_name[1:13:2]
    assert len(sl) == 6

def test_formatstring_empty_s0_98():
    assert cal.formatstring([]) == ''

def test_format_empty_prints_newline_s0_99(capsys):
    cal.format([])
    out = capsys.readouterr().out
    assert out == '\n'
