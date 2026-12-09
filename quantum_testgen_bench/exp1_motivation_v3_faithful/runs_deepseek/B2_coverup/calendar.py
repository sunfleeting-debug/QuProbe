# === Segment 0 ===
import sys
import datetime
import calendar
import pytest

class _FakeBuffer:

    def __init__(self, sink):
        self._sink = sink

    def write(self, b):
        self._sink.append(b)

class _FakeStdout:

    def __init__(self, sink):
        self._sink = sink
        self.buffer = _FakeBuffer(sink)

    def write(self, s):
        self._sink.append(s)

def _patch_stdout(monkeypatch, sink):
    monkeypatch.setattr(sys, 'stdout', _FakeStdout(sink))

def test_main_text_default_year_s0_1(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main([])
    assert written
    assert str(datetime.date.today().year) in written[0]

def test_main_text_year_s0_2(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['2020'])
    assert written
    assert '2020' in written[0]

def test_main_text_year_month_s0_3(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['2020', '5'])
    assert written
    assert 'May 2020' in written[0]

def test_main_text_encoding_s0_4(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['-e', 'utf-8', '2020'])
    assert written
    assert isinstance(written[0], bytes)

def test_main_text_locale_s0_5(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert written

def test_main_text_locale_requires_encoding_s0_6(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['cal'])
    with pytest.raises(SystemExit):
        calendar.main(['-L', 'en_US.UTF-8'])

def test_main_html_default_year_s0_7(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['-t', 'html'])
    assert written
    assert str(datetime.date.today().year).encode() in written[0]

def test_main_html_year_s0_8(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['-t', 'html', '2020'])
    assert written
    assert b'2020' in written[0]

def test_main_html_locale_s0_9(monkeypatch):
    written = []
    _patch_stdout(monkeypatch, written)
    calendar.main(['-t', 'html', '-L', 'en_US.UTF-8', '-e', 'utf-8', '2020'])
    assert written

def test_main_html_month_error_s0_10(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['cal'])
    with pytest.raises(SystemExit):
        calendar.main(['-t', 'html', '2020', '5'])

def test_main_text_invalid_month_s0_11(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['cal'])
    with pytest.raises(ValueError):
        calendar.main(['2020', '13'])

# === Segment 1 ===
import calendar
import sys

def test_formatyearpage_default_encoding_and_no_css_s1_1(monkeypatch):
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2024, css=None, encoding=None)
    assert isinstance(result, bytes)
    default_enc = sys.getdefaultencoding()
    assert ('encoding="%s"' % default_enc).encode(default_enc) in result
    assert b'<link rel="stylesheet"' not in result
    assert b'<title>Calendar for 2024</title>' in result
    assert result.startswith(b'<?xml version="1.0"')
    assert result.rstrip().endswith(b'</html>')

def test_formatyearpage_default_encoding_with_css_s1_2(monkeypatch):
    cal = calendar.HTMLCalendar()
    result = cal.formatyearpage(2024, css='style.css', encoding=None)
    assert isinstance(result, bytes)
    default_enc = sys.getdefaultencoding()
    assert ('encoding="%s"' % default_enc).encode(default_enc) in result
    assert b'<link rel="stylesheet" type="text/css" href="style.css" />' in result
    assert b'<title>Calendar for 2024</title>' in result

# === Segment 2 ===
import calendar
import pytest

def test_itermonthdays3_full_coverage_s2_1(monkeypatch):
    cal = calendar.Calendar()
    cal.firstweekday = 6
    result = list(cal.itermonthdays3(2023, 3))
    assert result[0] == (2023, 2, 26)
    assert result[1] == (2023, 2, 27)
    assert result[2] == (2023, 2, 28)
    assert result[3] == (2023, 3, 1)
    assert result[-1] == (2023, 4, 1)
    assert len(result) == 3 + 31 + 1

def test_itermonthdays3_no_leading_or_trailing_s2_2(monkeypatch):
    cal = calendar.Calendar()
    cal.firstweekday = 0
    result = list(cal.itermonthdays3(2021, 2))
    assert result[0] == (2021, 2, 1)
    assert result[-1] == (2021, 2, 28)
    assert len(result) == 28

def test_itermonthdays3_year_boundary_s2_3(monkeypatch):
    cal = calendar.Calendar()
    cal.firstweekday = 6
    result = list(cal.itermonthdays3(2023, 1))
    assert result[0] == (2023, 1, 1)
    assert result[-1] == (2023, 2, 4)
    assert len(result) == 31 + 4

def test_itermonthdays3_december_boundary_s2_4(monkeypatch):
    cal = calendar.Calendar()
    cal.firstweekday = 6
    result = list(cal.itermonthdays3(2023, 12))
    assert result[0] == (2023, 11, 26)
    assert result[-1] == (2024, 1, 6)
    assert len(result) == 5 + 31 + 6

# === Segment 3 ===
import calendar

def test_locale_text_calendar_default_locale_s3_1(monkeypatch):
    sentinel = 'en_US.UTF-8'
    calls = []

    def fake_get_default_locale():
        calls.append(True)
        return sentinel
    monkeypatch.setattr(calendar, '_get_default_locale', fake_get_default_locale)
    cal = calendar.LocaleTextCalendar()
    assert cal.locale == sentinel
    assert calls == [True]

def test_locale_text_calendar_explicit_locale_s3_2(monkeypatch):

    def fail_get_default_locale():
        raise AssertionError('_get_default_locale should not be called')
    monkeypatch.setattr(calendar, '_get_default_locale', fail_get_default_locale)
    cal = calendar.LocaleTextCalendar(locale='C')
    assert cal.locale == 'C'

# === Segment 4 ===
import calendar
import pytest

def test_locale_html_calendar_default_locale_s4_1(monkeypatch):
    sentinel = 'xx_XX.UTF-8'
    monkeypatch.setattr(calendar, '_get_default_locale', lambda: sentinel)
    cal = calendar.LocaleHTMLCalendar()
    assert cal.locale == sentinel

def test_locale_html_calendar_explicit_locale_s4_2(monkeypatch):

    def boom():
        raise AssertionError('_get_default_locale should not be called')
    monkeypatch.setattr(calendar, '_get_default_locale', boom)
    cal = calendar.LocaleHTMLCalendar(locale='en_US.UTF-8')
    assert cal.locale == 'en_US.UTF-8'

# === Segment 5 ===
import warnings
import pytest
import calendar

def test_getattr_january_deprecated_s5_1():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = calendar.January
    assert result == 1
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'January' in str(caught[0].message)
    assert 'JANUARY' in str(caught[0].message)

def test_getattr_february_deprecated_s5_2():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = calendar.February
    assert result == 2
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'February' in str(caught[0].message)
    assert 'FEBRUARY' in str(caught[0].message)

def test_getattr_unknown_attribute_s5_3():
    with pytest.raises(AttributeError) as excinfo:
        calendar.NonExistentAttribute
    assert 'NonExistentAttribute' in str(excinfo.value)
    assert calendar.__name__ in str(excinfo.value)

# === Segment 6 ===
import calendar
import pytest

def test_formatmonthname_withyear_true_s6_1():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonthname(2023, 5, withyear=True)
    assert result == '<tr><th colspan="7" class="%s">%s</th></tr>' % (cal.cssclass_month_head, 'May 2023')

def test_formatmonthname_withyear_false_s6_2():
    cal = calendar.HTMLCalendar()
    result = cal.formatmonthname(2023, 5, withyear=False)
    assert result == '<tr><th colspan="7" class="%s">%s</th></tr>' % (cal.cssclass_month_head, 'May')

def test_formatmonthname_invalid_month_s6_3():
    cal = calendar.HTMLCalendar()
    with pytest.raises(calendar.IllegalMonthError):
        cal.formatmonthname(2023, 13, withyear=True)

# === Segment 7 ===
import calendar
import pytest

def test_formatweekday_width_ge_9_uses_full_day_name_s7_1(monkeypatch):
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 9)
    assert result == calendar.day_name[0][:9].center(9)
    assert result == 'Monday'.center(9)
    result2 = cal.formatweekday(2, 12)
    assert result2 == calendar.day_name[2][:12].center(12)
    assert result2 == 'Wednesday'.center(12)

def test_formatweekday_width_lt_9_uses_abbreviated_name_s7_2():
    cal = calendar.TextCalendar()
    result = cal.formatweekday(0, 3)
    assert result == calendar.day_abbr[0][:3].center(3)
    assert result == 'Mon'.center(3)

def test_formatweekday_uses_module_level_names_s7_3(monkeypatch):
    cal = calendar.TextCalendar()
    fake_names = ['Xday', 'Yday', 'Zday', 'Aday', 'Bday', 'Cday', 'Dday']
    monkeypatch.setattr(calendar, 'day_name', fake_names)
    result = cal.formatweekday(1, 9)
    assert result == fake_names[1][:9].center(9)
    assert result == 'Yday'.center(9)

# === Segment 8 ===
import calendar
import datetime

def test_timegm_epoch_s8_1():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

def test_timegm_known_value_s8_2():
    assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

def test_timegm_with_time_components_s8_3():
    expected = 946684800 + 24 * 3600 + 3 * 3600 + 4 * 60 + 5
    assert calendar.timegm((2000, 1, 2, 3, 4, 5)) == expected

def test_timegm_extra_tuple_elements_ignored_s8_4():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0, 999, 'extra')) == 0

def test_timegm_matches_datetime_s8_5():
    dt = datetime.datetime(2021, 6, 15, 12, 30, 45, tzinfo=datetime.timezone.utc)
    expected = int(dt.timestamp())
    assert calendar.timegm((2021, 6, 15, 12, 30, 45)) == expected

# === Segment 9 ===
import datetime
import calendar
import pytest

def test_weekday_year_out_of_range_low_s9_1(monkeypatch):
    captured = {}
    real_date = datetime.date

    class FakeDate:

        def __init__(self, year, month, day):
            captured['year'] = year
            captured['month'] = month
            captured['day'] = day
            self._d = real_date(year, month, day)

        def weekday(self):
            return self._d.weekday()
    monkeypatch.setattr(calendar.datetime, 'date', FakeDate)
    result = calendar.weekday(datetime.MINYEAR - 1, 1, 1)
    expected_year = 2000 + (datetime.MINYEAR - 1) % 400
    assert captured['year'] == expected_year
    assert captured['month'] == 1
    assert captured['day'] == 1
    assert result == real_date(expected_year, 1, 1).weekday()

def test_weekday_year_out_of_range_high_s9_2(monkeypatch):
    captured = {}
    real_date = datetime.date

    class FakeDate:

        def __init__(self, year, month, day):
            captured['year'] = year
            captured['month'] = month
            captured['day'] = day
            self._d = real_date(year, month, day)

        def weekday(self):
            return self._d.weekday()
    monkeypatch.setattr(calendar.datetime, 'date', FakeDate)
    result = calendar.weekday(datetime.MAXYEAR + 1, 6, 15)
    expected_year = 2000 + (datetime.MAXYEAR + 1) % 400
    assert captured['year'] == expected_year
    assert captured['month'] == 6
    assert captured['day'] == 15
    assert result == real_date(expected_year, 6, 15).weekday()

def test_weekday_year_in_range_s9_3(monkeypatch):
    captured = {}
    real_date = datetime.date

    class FakeDate:

        def __init__(self, year, month, day):
            captured['year'] = year
            captured['month'] = month
            captured['day'] = day
            self._d = real_date(year, month, day)

        def weekday(self):
            return self._d.weekday()
    monkeypatch.setattr(calendar.datetime, 'date', FakeDate)
    result = calendar.weekday(2023, 3, 14)
    assert captured['year'] == 2023
    assert captured['month'] == 3
    assert captured['day'] == 14
    assert result == real_date(2023, 3, 14).weekday()

# === Segment 10 ===
import calendar
import pytest

def test_setfirstweekday_valid_s10_1(monkeypatch):
    original = calendar.firstweekday()
    try:
        calendar.setfirstweekday(calendar.SUNDAY)
        assert calendar.firstweekday() == calendar.SUNDAY
        calendar.setfirstweekday(calendar.MONDAY)
        assert calendar.firstweekday() == calendar.MONDAY
    finally:
        calendar.setfirstweekday(original)

def test_setfirstweekday_invalid_raises_s10_2(monkeypatch):
    original = calendar.firstweekday()
    try:
        with pytest.raises(calendar.IllegalWeekdayError) as excinfo:
            calendar.setfirstweekday(calendar.SUNDAY + 1)
        assert excinfo.value.weekday == calendar.SUNDAY + 1
        assert calendar.firstweekday() == original
        with pytest.raises(calendar.IllegalWeekdayError) as excinfo:
            calendar.setfirstweekday(calendar.MONDAY - 1)
        assert excinfo.value.weekday == calendar.MONDAY - 1
        assert calendar.firstweekday() == original
    finally:
        calendar.setfirstweekday(original)

# === Segment 11 ===
import calendar
import pytest

def test_illegal_month_error_str_s11_1():
    err = calendar.IllegalMonthError(13)
    assert err.month == 13
    assert str(err) == 'bad month number 13; must be 1-12'
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)

def test_illegal_month_error_str_negative_s11_2():
    err = calendar.IllegalMonthError(-1)
    assert str(err) == 'bad month number -1; must be 1-12'

# === Segment 12 ===
import pytest
import calendar

def test_illegal_weekday_error_str_s12_1():
    err = calendar.IllegalWeekdayError(7)
    assert err.weekday == 7
    assert str(err) == 'bad weekday number 7; must be 0 (Monday) to 6 (Sunday)'

def test_illegal_weekday_error_str_negative_s12_2():
    err = calendar.IllegalWeekdayError(-1)
    assert str(err) == 'bad weekday number -1; must be 0 (Monday) to 6 (Sunday)'

# === Segment 13 ===
import datetime
import calendar

def test_itermonthdates_yields_dates_s13_1():
    cal = calendar.Calendar()
    result = list(cal.itermonthdates(2023, 6))
    assert all((isinstance(d, datetime.date) for d in result))
    assert datetime.date(2023, 6, 1) in result
    assert datetime.date(2023, 6, 30) in result
    assert len(result) % 7 == 0
    assert result[0] == datetime.date(2023, 5, 29)
    assert result[-1] == datetime.date(2023, 7, 2)

def test_itermonthdates_matches_itermonthdays3_s13_2():
    cal = calendar.Calendar()
    expected = [datetime.date(y, m, d) for y, m, d in cal.itermonthdays3(2024, 2)]
    assert list(cal.itermonthdates(2024, 2)) == expected

def test_itermonthdates_custom_firstweekday_s13_3(monkeypatch):
    cal = calendar.Calendar()
    monkeypatch.setattr(cal, 'firstweekday', 6)
    result = list(cal.itermonthdates(2023, 6))
    assert all((isinstance(d, datetime.date) for d in result))
    assert len(result) % 7 == 0
    assert result[0] == datetime.date(2023, 5, 28)
    assert result[-1] == datetime.date(2023, 7, 1)

# === Segment 14 ===
import calendar
import pytest

def test_itermonthdays4_yields_day_of_week_s14_1(monkeypatch):
    cal = calendar.Calendar(firstweekday=calendar.MONDAY)
    fake_days = [(2023, 1, 30), (2023, 1, 31), (2023, 2, 1), (2023, 2, 2), (2023, 2, 3), (2023, 2, 4), (2023, 2, 5)]

    def fake_itermonthdays3(year, month):
        assert (year, month) == (2023, 2)
        return iter(fake_days)
    monkeypatch.setattr(cal, 'itermonthdays3', fake_itermonthdays3)
    result = list(cal.itermonthdays4(2023, 2))
    expected = [(y, m, d, (calendar.MONDAY + i) % 7) for i, (y, m, d) in enumerate(fake_days)]
    assert result == expected
    assert result[0][3] == calendar.MONDAY
    assert result[1][3] == calendar.TUESDAY
    assert result[-1][3] == calendar.SUNDAY

def test_itermonthdays4_default_firstweekday_s14_2(monkeypatch):
    cal = calendar.Calendar()
    fake_days = [(2024, 3, 1), (2024, 3, 2)]

    def fake_itermonthdays3(year, month):
        return iter(fake_days)
    monkeypatch.setattr(cal, 'itermonthdays3', fake_itermonthdays3)
    result = list(cal.itermonthdays4(2024, 3))
    assert result == [(2024, 3, 1, calendar.MONDAY), (2024, 3, 2, calendar.TUESDAY)]

def test_itermonthdays4_real_dates_s14_3():
    cal = calendar.Calendar(firstweekday=calendar.SUNDAY)
    result = list(cal.itermonthdays4(2023, 2))
    for y, m, d, dow in result:
        assert 0 <= dow <= 6
    assert result[0][3] == calendar.SUNDAY
    for i in range(1, len(result)):
        assert result[i][3] == (result[i - 1][3] + 1) % 7

# === Segment 15 ===
import calendar

def test_leapdays_executes_missing_lines_s15_1():
    result = calendar.leapdays(2000, 2005)
    assert result == 2

def test_leapdays_boundary_and_century_s15_2():
    assert calendar.leapdays(1896, 1904) == 1
    assert calendar.leapdays(1996, 2004) == 2
    assert calendar.leapdays(2000, 2001) == 1
    assert calendar.leapdays(2001, 2002) == 0

# === Segment 16 ===
import calendar
import datetime

def test_monthdatescalendar_returns_weeks_of_dates_s16_1():
    cal = calendar.Calendar()
    result = cal.monthdatescalendar(2023, 1)
    assert all((len(week) == 7 for week in result))
    assert all((isinstance(day, datetime.date) for week in result for day in week))
    dates = list(cal.itermonthdates(2023, 1))
    assert result == [dates[i:i + 7] for i in range(0, len(dates), 7)]
    assert result[0][0] == datetime.date(2022, 12, 26)
    assert datetime.date(2023, 1, 1) in result[0]
    month_days = {d for week in result for d in week if d.month == 1 and d.year == 2023}
    assert len(month_days) == 31

def test_monthdatescalendar_february_leap_year_s16_2():
    cal = calendar.Calendar()
    result = cal.monthdatescalendar(2024, 2)
    assert all((len(week) == 7 for week in result))
    dates = list(cal.itermonthdates(2024, 2))
    assert result == [dates[i:i + 7] for i in range(0, len(dates), 7)]
    month_days = {d for week in result for d in week if d.month == 2 and d.year == 2024}
    assert len(month_days) == 29

# === Segment 17 ===
import calendar

def test_monthdayscalendar_returns_weeks_of_seven_s17_1():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2023, 1)
    assert result == [[0, 0, 0, 0, 0, 0, 1], [2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21, 22], [23, 24, 25, 26, 27, 28, 29], [30, 31, 0, 0, 0, 0, 0]]
    assert all((len(week) == 7 for week in result))

def test_monthdayscalendar_february_non_leap_s17_2():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2023, 2)
    assert result == [[0, 0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19], [20, 21, 22, 23, 24, 25, 26], [27, 28, 0, 0, 0, 0, 0]]
    assert all((len(week) == 7 for week in result))

def test_monthdayscalendar_february_leap_s17_3():
    cal = calendar.Calendar()
    result = cal.monthdayscalendar(2024, 2)
    assert result == [[0, 0, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24, 25], [26, 27, 28, 29, 0, 0, 0]]
    assert all((len(week) == 7 for week in result))

def test_monthdayscalendar_with_firstweekday_s17_4():
    cal = calendar.Calendar(firstweekday=calendar.MONDAY)
    result = cal.monthdayscalendar(2023, 1)
    assert result == [[0, 0, 0, 0, 0, 0, 1], [2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21, 22], [23, 24, 25, 26, 27, 28, 29], [30, 31, 0, 0, 0, 0, 0]]
    assert all((len(week) == 7 for week in result))

# === Segment 18 ===
import calendar
import datetime

def test_yeardatescalendar_default_width_s18_1():
    cal = calendar.Calendar()
    result = cal.yeardatescalendar(2023)
    assert len(result) == 4
    assert all((len(row) == 3 for row in result))
    months = [m for row in result for m in row]
    assert len(months) == 12
    for month in months:
        assert 4 <= len(month) <= 6
        for week in month:
            assert 1 <= len(week) <= 7
            for day in week:
                assert isinstance(day, datetime.date)

def test_yeardatescalendar_custom_width_s18_2():
    cal = calendar.Calendar()
    result = cal.yeardatescalendar(2023, width=5)
    assert len(result) == 3
    assert [len(row) for row in result] == [5, 5, 2]
    months = [m for row in result for m in row]
    assert len(months) == 12

def test_yeardatescalendar_width_one_s18_3():
    cal = calendar.Calendar()
    result = cal.yeardatescalendar(2023, width=1)
    assert len(result) == 12
    assert all((len(row) == 1 for row in result))

def test_yeardatescalendar_width_larger_than_year_s18_4():
    cal = calendar.Calendar()
    result = cal.yeardatescalendar(2023, width=20)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardatescalendar_matches_monthdatescalendar_s18_5():
    cal = calendar.Calendar()
    year = 2024
    result = cal.yeardatescalendar(year, width=4)
    months = [m for row in result for m in row]
    expected = [cal.monthdatescalendar(year, m) for m in calendar.Month]
    assert months == expected

# === Segment 19 ===
import calendar
import pytest

def test_yeardayscalendar_default_width_s19_1():
    cal = calendar.Calendar()
    result = cal.yeardayscalendar(2023)
    assert len(result) == 4
    assert all((len(row) == 3 for row in result))
    for row in result:
        for month in row:
            for week in month:
                assert len(week) == 7
                for day in week:
                    assert isinstance(day, int)
                    assert 0 <= day <= 31

def test_yeardayscalendar_custom_width_s19_2():
    cal = calendar.Calendar()
    result = cal.yeardayscalendar(2023, width=4)
    assert len(result) == 3
    assert all((len(row) == 4 for row in result))

def test_yeardayscalendar_width_one_s19_3():
    cal = calendar.Calendar()
    result = cal.yeardayscalendar(2023, width=1)
    assert len(result) == 12
    assert all((len(row) == 1 for row in result))

def test_yeardayscalendar_width_larger_than_months_s19_4():
    cal = calendar.Calendar()
    result = cal.yeardayscalendar(2023, width=12)
    assert len(result) == 1
    assert len(result[0]) == 12

def test_yeardayscalendar_matches_monthdayscalendar_s19_5():
    cal = calendar.Calendar()
    year = 2024
    result = cal.yeardayscalendar(year, width=3)
    flat = [month for row in result for month in row]
    expected = [cal.monthdayscalendar(year, m) for m in range(1, 13)]
    assert flat == expected

def test_yeardayscalendar_firstweekday_s19_6():
    cal = calendar.Calendar(firstweekday=calendar.SUNDAY)
    result = cal.yeardayscalendar(2023, width=6)
    assert len(result) == 2
    assert all((len(row) == 6 for row in result))
    flat = [month for row in result for month in row]
    expected = [cal.monthdayscalendar(2023, m) for m in range(1, 13)]
    assert flat == expected

# === Segment 20 ===
import calendar
import pytest

def test_prweek_prints_formatted_week_without_newline_s20_1(monkeypatch):
    cal = calendar.TextCalendar()
    theweek = [(0, 0)] * 7
    width = 2
    captured = []

    def fake_print(*args, **kwargs):
        captured.append((args, kwargs))
    monkeypatch.setattr('builtins.print', fake_print)
    result = cal.prweek(theweek, width)
    assert result is None
    assert len(captured) == 1
    args, kwargs = captured[0]
    assert args == (cal.formatweek(theweek, width),)
    assert kwargs == {'end': ''}

# === Segment 21 ===
import calendar
import io
import sys

def test_prmonth_prints_formatted_month_s21_1(monkeypatch):
    cal = calendar.TextCalendar()
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    cal.prmonth(2023, 5)
    output = captured.getvalue()
    expected = cal.formatmonth(2023, 5, 0, 0)
    assert output == expected
    assert 'May 2023' in output
    assert output.endswith('\n')

def test_prmonth_with_custom_width_and_lines_s21_2(monkeypatch):
    cal = calendar.TextCalendar()
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    cal.prmonth(2024, 2, w=3, l=2)
    output = captured.getvalue()
    expected = cal.formatmonth(2024, 2, 3, 2)
    assert output == expected
    assert 'February 2024' in output
    assert output.endswith('\n\n')

def test_prmonth_no_trailing_newline_s21_3(monkeypatch):
    cal = calendar.TextCalendar()
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    cal.prmonth(2000, 1)
    output = captured.getvalue()
    assert output == cal.formatmonth(2000, 1, 0, 0)
    assert not output.endswith('\n\n')

# === Segment 22 ===
import calendar
import pytest

def test_textcalendar_pryear_prints_year_s22_1(monkeypatch):
    tc = calendar.TextCalendar()
    captured = []

    def fake_print(*args, **kwargs):
        captured.append((args, kwargs))
    monkeypatch.setattr('builtins.print', fake_print)
    tc.pryear(2024)
    assert len(captured) == 1
    args, kwargs = captured[0]
    assert args == (tc.formatyear(2024, 0, 0, 6, 3),)
    assert kwargs == {'end': ''}

def test_textcalendar_pryear_custom_params_s22_2(monkeypatch):
    tc = calendar.TextCalendar()
    captured = []

    def fake_print(*args, **kwargs):
        captured.append((args, kwargs))
    monkeypatch.setattr('builtins.print', fake_print)
    tc.pryear(2023, w=2, l=1, c=4, m=2)
    assert len(captured) == 1
    args, kwargs = captured[0]
    assert args == (tc.formatyear(2023, 2, 1, 4, 2),)
    assert kwargs == {'end': ''}

# === Segment 23 ===
import calendar
import io
import contextlib

def test_format_prints_centered_columns_s23_1():
    """Calling calendar.format executes line 676 (the print statement)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        calendar.format(['a', 'b', 'c'])
    printed = buf.getvalue()
    assert printed != ''
    expected = calendar.formatstring(['a', 'b', 'c'])
    assert printed == expected + '\n'

def test_format_with_custom_colwidth_and_spacing_s23_2():
    """calendar.format with explicit colwidth and spacing."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        calendar.format(['x', 'y'], colwidth=5, spacing=2)
    printed = buf.getvalue()
    expected = calendar.formatstring(['x', 'y'], 5, 2)
    assert printed == expected + '\n'

def test_format_defaults_match_module_constants_s23_3():
    """calendar.format defaults use _colwidth and _spacing."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        calendar.format(['foo'])
    printed = buf.getvalue()
    expected = calendar.formatstring(['foo'], calendar._colwidth, calendar._spacing)
    assert printed == expected + '\n'

# === Segment 24 ===
import datetime
import calendar

def test_localized_month_slice_s24_1():
    lm = calendar._localized_month('%B')
    result = lm[0:3]
    assert isinstance(result, list)
    assert len(result) == 3
    assert result[0] == ''
    assert result[1] == datetime.date(2001, 1, 1).strftime('%B')
    assert result[2] == datetime.date(2001, 2, 1).strftime('%B')

def test_localized_month_len_s24_2():
    lm = calendar._localized_month('%B')
    assert len(lm) == 13

# === Segment 25 ===
import datetime
import calendar

def test_localized_day_slice_and_len_s25_1():
    day = calendar._localized_day('%A')
    result = day[0:3]
    assert isinstance(result, list)
    assert len(result) == 3
    assert result == [datetime.date(2001, 1, i + 1).strftime('%A') for i in range(3)]
    assert len(day) == 7
    assert day[0] == datetime.date(2001, 1, 1).strftime('%A')

# === Segment 26 ===
import calendar
import locale as _locale

def test_get_default_locale_c_branch_s26_1(monkeypatch):
    """Force the 'C' locale so lines 600-606 all execute."""
    real_setlocale = _locale.setlocale
    calls = {'n': 0}

    def fake_setlocale(category, loc=None):
        if category == _locale.LC_TIME and loc is None:
            calls['n'] += 1
            if calls['n'] == 1:
                return 'C'
            return 'en_US.UTF-8'
        return real_setlocale(category, loc)
    monkeypatch.setattr(_locale, 'setlocale', fake_setlocale)
    result = calendar._get_default_locale()
    assert result == 'en_US.UTF-8'
    assert calls['n'] == 3

def test_get_default_locale_non_c_branch_s26_2(monkeypatch):
    """When the locale is not 'C', the branch is skipped."""
    real_setlocale = _locale.setlocale
    calls = {'n': 0}

    def fake_setlocale(category, loc=None):
        if category == _locale.LC_TIME and loc is None:
            calls['n'] += 1
            return 'fr_FR.UTF-8'
        return real_setlocale(category, loc)
    monkeypatch.setattr(_locale, 'setlocale', fake_setlocale)
    result = calendar._get_default_locale()
    assert result == 'fr_FR.UTF-8'
    assert calls['n'] == 1

# === Segment 27 ===
import sys
import argparse
import pytest
import calendar

def test_locale_without_encoding_reaches_sys_exit_s27_1(monkeypatch):
    monkeypatch.setattr(argparse.ArgumentParser, 'error', lambda self, msg: None)
    with pytest.raises(SystemExit) as excinfo:
        calendar.main(['--locale', 'en_US'])
    assert excinfo.value.code == 1

def test_html_with_month_reaches_sys_exit_s27_2(monkeypatch):
    monkeypatch.setattr(argparse.ArgumentParser, 'error', lambda self, msg: None)
    with pytest.raises(SystemExit) as excinfo:
        calendar.main(['--type', 'html', '2020', '5'])
    assert excinfo.value.code == 1
