"""Comprehensive, deterministic pytest suite for the stdlib `calendar` module."""

import datetime
import locale as _locale

import pytest

import calendar


class TestIsLeap:
    @pytest.mark.parametrize("year", [1600, 1904, 1992, 2000, 2004, 2020, 2024, 2400])
    def test_leap_years(self, year):
        assert calendar.isleap(year) is True

    @pytest.mark.parametrize("year", [1800, 1900, 1999, 2001, 2019, 2021, 2023, 2100, 2200])
    def test_non_leap_years(self, year):
        assert calendar.isleap(year) is False


class TestLeapDays:
    def test_empty_range(self):
        assert calendar.leapdays(2000, 2000) == 0

    def test_simple_range(self):
        assert calendar.leapdays(2000, 2005) == 2

    def test_century_range(self):
        assert calendar.leapdays(1900, 2000) == 24

    def test_matches_bruteforce(self):
        for y1 in (1970, 1999, 2000):
            for y2 in (2000, 2020, 2400):
                expected = sum(1 for y in range(y1, y2) if calendar.isleap(y))
                assert calendar.leapdays(y1, y2) == expected

    def test_additive(self):
        a = calendar.leapdays(1990, 2000)
        b = calendar.leapdays(2000, 2010)
        assert calendar.leapdays(1990, 2010) == a + b


class TestWeekday:
    def test_returns_day_enum(self):
        result = calendar.weekday(2020, 1, 1)
        assert isinstance(result, calendar.Day)
        assert result == calendar.WEDNESDAY

    @pytest.mark.parametrize("y,m,d,expected", [
        (2001, 1, 1, calendar.MONDAY),
        (2001, 1, 7, calendar.SUNDAY),
        (2024, 1, 1, calendar.MONDAY),
        (2023, 12, 31, calendar.SUNDAY),
        (2000, 1, 1, calendar.SATURDAY),
        (2023, 2, 14, calendar.TUESDAY),
    ])
    def test_known_dates(self, y, m, d, expected):
        assert calendar.weekday(y, m, d) == expected

    def test_agrees_with_datetime(self):
        for (y, m, d) in [(1999, 3, 5), (2016, 2, 29), (2100, 7, 4)]:
            assert calendar.weekday(y, m, d) == datetime.date(y, m, d).weekday()

    def test_year_out_of_range_wrapped(self):
        assert calendar.weekday(0, 1, 1) == calendar.weekday(2000, 1, 1)
        assert calendar.weekday(10000, 6, 15) == calendar.weekday(10000 % 400 + 2000, 6, 15)

    def test_invalid_month(self):
        with pytest.raises(ValueError):
            calendar.weekday(2023, 13, 1)

    def test_invalid_day(self):
        with pytest.raises(ValueError):
            calendar.weekday(2023, 2, 30)


class TestMonthRange:
    def test_february_non_leap(self):
        day1, ndays = calendar.monthrange(2023, 2)
        assert ndays == 28
        assert day1 == calendar.weekday(2023, 2, 1)

    def test_february_leap(self):
        _, ndays = calendar.monthrange(2024, 2)
        assert ndays == 29

    @pytest.mark.parametrize("month,expected", [
        (1, 31), (3, 31), (4, 30), (5, 31), (6, 30),
        (7, 31), (8, 31), (9, 30), (10, 31), (11, 30), (12, 31),
    ])
    def test_month_lengths(self, month, expected):
        assert calendar.monthrange(2023, month)[1] == expected

    def test_day1_matches_date(self):
        for m in range(1, 13):
            assert calendar.monthrange(2020, m)[0] == datetime.date(2020, m, 1).weekday()

    @pytest.mark.parametrize("bad", [0, 13, -1, 100])
    def test_illegal_month_raises(self, bad):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.monthrange(2023, bad)

    def test_illegal_month_is_also_index_error(self):
        with pytest.raises(IndexError):
            calendar.monthrange(2023, 13)


class TestErrors:
    def test_illegal_month_error_attributes(self):
        err = calendar.IllegalMonthError(13)
        assert err.month == 13
        assert str(err) == "bad month number 13; must be 1-12"
        assert isinstance(err, ValueError)
        assert isinstance(err, IndexError)

    def test_illegal_weekday_error_attributes(self):
        err = calendar.IllegalWeekdayError(9)
        assert err.weekday == 9
        assert str(err) == "bad weekday number 9; must be 0 (Monday) to 6 (Sunday)"
        assert isinstance(err, ValueError)

    def test_module_error_alias(self):
        assert calendar.error is ValueError


class TestModuleGetAttr:
    def test_deprecated_january(self):
        with pytest.warns(DeprecationWarning):
            assert calendar.January == 1

    def test_deprecated_february(self):
        with pytest.warns(DeprecationWarning):
            assert calendar.February == 2

    def test_missing_attribute_raises(self):
        with pytest.raises(AttributeError):
            calendar.DoesNotExist


class TestEnums:
    def test_month_members(self):
        assert calendar.Month.JANUARY == 1
        assert calendar.Month.DECEMBER == 12
        assert int(calendar.Month.MAY) == 5

    def test_day_members(self):
        assert calendar.Day.MONDAY == 0
        assert calendar.Day.SUNDAY == 6

    def test_global_month_constants(self):
        names = ("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST "
                 "SEPTEMBER OCTOBER NOVEMBER DECEMBER").split()
        for i, name in enumerate(names, start=1):
            assert getattr(calendar, name) == i

    def test_global_day_constants(self):
        names = "MONDAY TUESDAY WEDNESDAY THURSDAY FRIDAY SATURDAY SUNDAY".split()
        for i, name in enumerate(names):
            assert getattr(calendar, name) == i

    def test_mdays(self):
        assert calendar.mdays[0] == 0
        assert calendar.mdays[2] == 28
        assert len(calendar.mdays) == 13


class TestLocalizedNames:
    def test_lengths(self):
        assert len(calendar.month_name) == 13
        assert len(calendar.month_abbr) == 13
        assert len(calendar.day_name) == 7
        assert len(calendar.day_abbr) == 7

    def test_index_zero_blank(self):
        assert calendar.month_name[0] == ""
        assert calendar.month_abbr[0] == ""

    def test_english_names(self):
        assert calendar.month_name[1] == "January"
        assert calendar.month_name[12] == "December"
        assert calendar.month_abbr[1] == "Jan"
        assert calendar.day_name[0] == "Monday"
        assert calendar.day_abbr[6] == "Sun"

    def test_slices(self):
        assert calendar.month_name[1:3] == ["January", "February"]
        assert calendar.day_name[:] == [
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"]

    def test_slice_returns_list(self):
        assert isinstance(calendar.month_name[0:2], list)
        assert isinstance(calendar.day_name[0:2], list)


class TestCalendarBase:
    def test_firstweekday_default(self):
        assert calendar.Calendar().firstweekday == 0

    def test_firstweekday_modulo(self):
        c = calendar.Calendar(8)
        assert c.firstweekday == 1
        c.firstweekday = 14
        assert c.firstweekday == 0

    def test_iterweekdays(self):
        c = calendar.Calendar(0)
        assert list(c.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
        c.firstweekday = 6
        assert list(c.iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]

    def test_itermonthdates_complete_weeks(self):
        c = calendar.Calendar()
        dates = list(c.itermonthdates(2023, 2))
        assert len(dates) % 7 == 0
        assert all(isinstance(d, datetime.date) for d in dates)
        assert datetime.date(2023, 2, 1) in dates
        assert datetime.date(2023, 2, 28) in dates

    def test_itermonthdays_full_weeks(self):
        c = calendar.Calendar()
        days = list(c.itermonthdays(2023, 2))
        assert len(days) % 7 == 0
        assert max(days) == 28
        assert days.count(0) == len(days) - 28

    def test_itermonthdays2_weekday_alignment(self):
        c = calendar.Calendar()
        pairs = list(c.itermonthdays2(2023, 2))
        assert all(isinstance(wd, int) and 0 <= wd <= 6 for _, wd in pairs)
        assert pairs[0][1] == c.firstweekday
        for (_, wd1), (_, wd2) in zip(pairs, pairs[1:]):
            assert wd2 == (wd1 + 1) % 7

    def test_itermonthdays3_matches_dates(self):
        c = calendar.Calendar()
        triples = list(c.itermonthdays3(2023, 2))
        dates = list(c.itermonthdates(2023, 2))
        assert [datetime.date(*t) for t in triples] == dates

    def test_itermonthdays4_weekday_correct(self):
        c = calendar.Calendar()
        quads = list(c.itermonthdays4(2023, 2))
        for y, m, d, wd in quads:
            assert 0 <= wd <= 6
            assert datetime.date(y, m, d).weekday() == wd

    def test_monthdatescalendar(self):
        c = calendar.Calendar()
        cal = c.monthdatescalendar(2023, 2)
        assert all(len(w) == 7 for w in cal)
        assert all(isinstance(d, datetime.date) for w in cal for d in w)

    def test_monthdayscalendar(self):
        c = calendar.Calendar()
        cal = c.monthdayscalendar(2023, 2)
        assert all(len(w) == 7 for w in cal)
        flat = [d for w in cal for d in w]
        assert sum(1 for d in flat if d) == 28
        assert max(flat) == 28

    def test_monthdays2calendar(self):
        c = calendar.Calendar()
        cal = c.monthdays2calendar(2023, 2)
        assert all(len(w) == 7 for w in cal)
        assert all(isinstance(t, tuple) and len(t) == 2 for w in cal for t in w)

    @pytest.mark.parametrize("method", ["yeardatescalendar",
                                        "yeardays2calendar",
                                        "yeardayscalendar"])
    def test_yearcalendars_default_width(self, method):
        data = getattr(calendar.Calendar(), method)(2023, 3)
        assert len(data) == 4
        assert sum(len(row) for row in data) == 12
        assert all(len(row) <= 3 for row in data)

    def test_yeardatescalendar_width1(self):
        data = calendar.Calendar().yeardatescalendar(2024, 1)
        assert len(data) == 12
        assert all(len(row) == 1 for row in data)

    def test_yeardayscalendar_width12(self):
        data = calendar.Calendar().yeardayscalendar(2023, 12)
        assert len(data) == 1
        assert len(data[0]) == 12

    def test_itermonthdays3_outside_datetime_range(self):
        c = calendar.Calendar()
        triples = list(c.itermonthdays3(1, 1))
        assert all(isinstance(t, tuple) and len(t) == 3 for t in triples)


class TestModuleLevelFirstWeekday:
    def test_set_and_restore(self):
        old = calendar.firstweekday()
        try:
            calendar.setfirstweekday(calendar.SUNDAY)
            assert calendar.firstweekday() == calendar.SUNDAY
        finally:
            calendar.setfirstweekday(old)

    def test_invalid_raises(self):
        with pytest.raises(calendar.IllegalWeekdayError):
            calendar.setfirstweekday(7)
        with pytest.raises(calendar.IllegalWeekdayError):
            calendar.setfirstweekday(-1)


class TestTextCalendar:
    def test_formatday(self):
        c = calendar.TextCalendar()
        assert c.formatday(0, 0, 3) == "   "
        assert c.formatday(5, 0, 3) == "  5"
        assert c.formatday(10, 0, 3) == " 10"

    def test_formatweekday_width(self):
        c = calendar.TextCalendar()
        assert c.formatweekday(0, 2) == "Mo"
        assert c.formatweekday(0, 9) == "  Monday "
        assert len(c.formatweekday(0, 9)) == 9

    def test_formatweekheader(self):
        assert calendar.TextCalendar().formatweekheader(2) == "Mo Tu We Th Fr Sa Su"

    def test_formatweek(self):
        c = calendar.TextCalendar()
        week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
        assert c.formatweek(week, 2) == " 1  2  3  4  5  6  7"

    def test_formatmonthname_with_year(self):
        s = calendar.TextCalendar().formatmonthname(2023, 2, 20, withyear=True)
        assert "February" in s and "2023" in s

    def test_formatmonthname_without_year(self):
        s = calendar.TextCalendar().formatmonthname(2023, 2, 20, withyear=False)
        assert "February" in s and "2023" not in s

    def test_formatmonthname_bad_month(self):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.TextCalendar().formatmonthname(2023, 13, 20)

    def test_formatmonth_exact(self):
        expected = (
            "   February 2023\n"
            "Mo Tu We Th Fr Sa Su\n"
            "       1  2  3  4  5\n"
            " 6  7  8  9 10 11 12\n"
            "13 14 15 16 17 18 19\n"
            "20 21 22 23 24 25 26\n"
            "27 28\n"
        )
        assert calendar.TextCalendar().formatmonth(2023, 2) == expected

    def test_formatmonth_ends_with_newline(self):
        s = calendar.TextCalendar().formatmonth(2023, 2)
        assert s.endswith("\n")

    def test_formatmonth_width_parameter(self):
        c = calendar.TextCalendar()
        s = c.formatmonth(2023, 2, w=4)
        assert "February 2023" in s
        assert s != c.formatmonth(2023, 2, w=2)

    def test_formatyear_contains_all_months(self):
        s = calendar.TextCalendar().formatyear(2023)
        for name in calendar.month_name[1:]:
            assert name in s
        assert "2023" in s

    @pytest.mark.parametrize("m", [1, 2, 6])
    def test_formatyear_various_months_per_row(self, m):
        s = calendar.TextCalendar().formatyear(2023, m=m)
        assert "January" in s and "December" in s

    def test_prmonth(self, capsys):
        calendar.TextCalendar().prmonth(2023, 2)
        out = capsys.readouterr().out
        assert "February 2023" in out

    def test_prweek(self, capsys):
        calendar.TextCalendar().prweek([(1, 0), (2, 1)], 2)
        out = capsys.readouterr().out
        assert out == " 1  2"

    def test_pryear(self, capsys):
        calendar.TextCalendar().pryear(2023)
        out = capsys.readouterr().out
        assert "2023" in out

    def test_module_level_month(self):
        assert calendar.month(2023, 2) == calendar.TextCalendar().formatmonth(2023, 2)

    def test_module_level_calendar(self):
        assert calendar.calendar(2023) == calendar.TextCalendar().formatyear(2023)

    def test_module_level_weekheader(self):
        assert calendar.weekheader(2) == "Mo Tu We Th Fr Sa Su"

    def test_module_level_monthcalendar(self):
        assert calendar.monthcalendar(2023, 2) == calendar.Calendar().monthdayscalendar(2023, 2)

    def test_week_is_formatweek(self):
        assert calendar.week([(1, 0)], 2) == calendar.TextCalendar().formatweek([(1, 0)], 2)


class TestHTMLCalendar:
    def test_formatday(self):
        c = calendar.HTMLCalendar()
        assert c.formatday(0, 0) == '<td class="noday">&nbsp;</td>'
        assert c.formatday(5, 2) == '<td class="wed">5</td>'

    def test_formatweek(self):
        c = calendar.HTMLCalendar()
        week = [(1, 0), (2, 1)]
        assert c.formatweek(week) == (
            '<tr><td class="mon">1</td><td class="tue">2</td></tr>')

    def test_formatweekday(self):
        assert calendar.HTMLCalendar().formatweekday(0) == '<th class="mon">Mon</th>'

    def test_formatweekheader(self):
        header = calendar.HTMLCalendar().formatweekheader()
        assert header.startswith("<tr>") and header.endswith("</tr>")
        assert header.count("<th") == 7
        assert "Mon" in header and "Sun" in header

    def test_formatmonthname(self):
        c = calendar.HTMLCalendar()
        s = c.formatmonthname(2023, 2)
        assert "February 2023" in s
        assert 'colspan="7"' in s
        s2 = c.formatmonthname(2023, 2, withyear=False)
        assert "2023" not in s2

    def test_formatmonthname_bad_month(self):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.HTMLCalendar().formatmonthname(2023, 0)

    def test_formatmonth(self):
        s = calendar.HTMLCalendar().formatmonth(2023, 2)
        assert s.startswith('<table')
        assert s.rstrip().endswith("</table>")
        assert "February 2023" in s

    def test_formatmonth_without_year(self):
        s = calendar.HTMLCalendar().formatmonth(2023, 2, withyear=False)
        assert "2023" not in s

    def test_formatyear(self):
        s = calendar.HTMLCalendar().formatyear(2023)
        assert s.startswith("<table")
        assert s.rstrip().endswith("</table>")
        assert "<title" not in s
        assert s.count("<tr>") >= 12

    def test_formatyear_width(self):
        s = calendar.HTMLCalendar().formatyear(2023, width=2)
        assert s.startswith("<table")

    def test_formatyearpage(self):
        page = calendar.HTMLCalendar().formatyearpage(2023)
        assert isinstance(page, bytes)
        assert b"<!DOCTYPE html" in page
        assert b"<title>Calendar for 2023</title>" in page
        assert b"calendar.css" in page

    def test_formatyearpage_no_css(self):
        page = calendar.HTMLCalendar().formatyearpage(2023, css=None)
        assert b"stylesheet" not in page

    def test_formatyearpage_encoding(self):
        page = calendar.HTMLCalendar().formatyearpage(2023, encoding="utf-8")
        assert b'encoding="utf-8"' in page
        assert b"charset=utf-8" in page

    def test_css_classes(self):
        assert calendar.HTMLCalendar.cssclasses[0] == "mon"
        assert calendar.HTMLCalendar.cssclass_noday == "noday"
        assert calendar.HTMLCalendar.cssclasses_weekday_head is calendar.HTMLCalendar.cssclasses


class TestLocaleCalendars:
    def test_locale_text_calendar_explicit(self):
        c = calendar.LocaleTextCalendar(locale="C")
        assert c.locale == "C"
        assert "February" in c.formatmonth(2023, 2)

    def test_locale_text_calendar_default(self):
        c = calendar.LocaleTextCalendar()
        assert isinstance(c.locale, str)

    def test_locale_html_calendar_explicit(self):
        c = calendar.LocaleHTMLCalendar(locale="C")
        assert "February" in c.formatmonth(2023, 2)

    def test_locale_html_calendar_default(self):
        assert isinstance(calendar.LocaleHTMLCalendar().locale, str)

    def test_locale_calendars_subclass(self):
        assert issubclass(calendar.LocaleTextCalendar, calendar.TextCalendar)
        assert issubclass(calendar.LocaleHTMLCalendar, calendar.HTMLCalendar)

    def test_locale_formatweekday_returns_str(self):
        c = calendar.LocaleTextCalendar(locale="C")
        assert isinstance(c.formatweekday(0, 2), str)


class TestDifferentLocale:
    def test_context_manager_restores_locale(self):
        import calendar as cal
        before = _locale.setlocale(_locale.LC_TIME, None)
        with cal.different_locale("C"):
            pass
        assert _locale.setlocale(_locale.LC_TIME, None) == before


class TestFormatString:
    def test_basic(self):
        assert calendar.formatstring(["a", "b"], colwidth=3, spacing=1) == " a   b "

    def test_defaults(self):
        assert calendar.formatstring(["x"]) == "x".center(calendar._colwidth)


class TestTimegm:
    def test_epoch(self):
        assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

    def test_known_value(self):
        assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

    def test_extra_elements_ignored(self):
        assert calendar.timegm((1970, 1, 1, 0, 0, 0, 99, 123)) == 0

    def test_seconds_and_days(self):
        assert calendar.timegm((1970, 1, 1, 0, 0, 30)) == 30
        assert calendar.timegm((1970, 1, 2, 0, 0, 0)) == 86400

    def test_hours_minutes(self):
        assert calendar.timegm((1970, 1, 1, 1, 0, 0)) == 3600
        assert calendar.timegm((1970, 1, 1, 0, 1, 0)) == 60

    def test_agrees_with_datetime_utc(self):
        for t in [(2020, 5, 17, 12, 30, 45), (1999, 12, 31, 23, 59, 59)]:
            dt = datetime.datetime(*t, tzinfo=datetime.timezone.utc)
            assert calendar.timegm(t) == int(dt.timestamp())


class TestConstants:
    def test_epoch(self):
        assert calendar.EPOCH == 1970

    def test_spacing_defaults(self):
        assert calendar._colwidth == 7 * 3 - 1
        assert calendar._spacing == 6


class TestAll:
    def test_all_names_exist(self):
        for name in calendar.__all__:
            assert hasattr(calendar, name), name


class TestRefinement:
    """Extra edge-case and invariant checks."""

    def test_itermonthdays_firstweekday_shift(self):
        for fw in range(7):
            days = list(calendar.Calendar(fw).itermonthdays(2023, 2))
            assert len(days) % 7 == 0
            # first non-zero day must align with weekday of Feb 1
            first_idx = next(i for i, d in enumerate(days) if d == 1)
            assert first_idx == (calendar.weekday(2023, 2, 1) - fw) % 7

    def test_monthdays2calendar_weekday_column(self):
        c = calendar.Calendar(calendar.SUNDAY)
        cal = c.monthdays2calendar(2023, 2)
        # every row's first column weekday == firstweekday
        for row in cal:
            assert row[0][1] == calendar.SUNDAY

    def test_monthdatescalendar_all_week_lengths_7(self):
        for month in calendar.Calendar().yeardatescalendar(2023):
            for weekcal in month:
                assert 4 <= len(weekcal) <= 6
                for week in weekcal:
                    assert len(week) == 7

    def test_itermonthdates_min_year(self):
        c = calendar.Calendar()
        dates = list(c.itermonthdates(datetime.MINYEAR, 1))
        assert all(isinstance(d, datetime.date) for d in dates)

    def test_formatday_negative_width_like(self):
        c = calendar.TextCalendar()
        # width is used as-is for centering
        assert c.formatday(1, 0, 1) == " 1"

    def test_module_level_aliases(self):
        c = calendar.TextCalendar()
        assert calendar.week([(1, 0)], 2) == c.formatweek([(1, 0)], 2)

    def test_firstweekday_is_bound_method_of_c(self):
        old = calendar.firstweekday()
        try:
            calendar.setfirstweekday(3)
            assert calendar.firstweekday() == 3
        finally:
            calendar.setfirstweekday(old)

    def test_timegm_tuple_slicing(self):
        # only first 6 elements are used
        assert calendar.timegm([1970, 1, 1, 0, 0, 5, 999]) == 5

    def test_monthrange_day1_type(self):
        day1, ndays = calendar.monthrange(2023, 2)
        assert isinstance(day1, (int, calendar.Day))
        assert isinstance(ndays, int)

    def test_calendar_firstweekday_property_setter(self):
        c = calendar.Calendar()
        c.firstweekday = 5
        assert c.firstweekday == 5
        assert list(c.iterweekdays())[0] == 5

    def test_html_formatyear_width_one(self):
        s = calendar.HTMLCalendar().formatyear(2023, width=1)
        assert s.count("<table") == 1 + 12  # outer + 12 month tables

    def test_locale_html_formatmonthname(self):
        c = calendar.LocaleHTMLCalendar(locale="C")
        assert "February" in c.formatmonthname(2023, 2)
        assert "2023" not in c.formatmonthname(2023, 2, withyear=False)


class TestMain:
    def test_main_text_month(self, capsys):
        calendar.main(["2023", "2"])
        out = capsys.readouterr().out
        assert "February 2023" in out

    def test_main_text_year(self, capsys):
        calendar.main(["2023"])
        out = capsys.readouterr().out
        assert "January" in out and "December" in out

    def test_main_html_year(self, capsys):
        calendar.main(["-t", "html", "2023"])
        out = capsys.readouterr().out
        assert "DOCTYPE html" in out
        assert "<title>Calendar for 2023</title>" in out

    def test_main_locale_without_encoding_errors(self, capsys):
        with pytest.raises(SystemExit):
            calendar.main(["-L", "C", "2023"])

    def test_main_bad_month(self):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.main(["2023", "13"])


class TestEnumGuards:
    def test_month_enum_iteration(self):
        assert list(calendar.Month) == list(range(1, 13))

    def test_day_enum_iteration(self):
        assert list(calendar.Day) == list(range(7))

    def test_global_enum_exports_are_ints(self):
        assert isinstance(calendar.JANUARY, int)
        assert isinstance(calendar.MONDAY, int)
