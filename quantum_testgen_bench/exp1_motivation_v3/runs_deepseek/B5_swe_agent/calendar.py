"""Deterministic pytest suite for the stdlib ``calendar`` module."""

import datetime
import io
import sys
import warnings

import pytest

import calendar
from calendar import (
    Calendar, TextCalendar, HTMLCalendar,
    LocaleTextCalendar, LocaleHTMLCalendar,
    IllegalMonthError, IllegalWeekdayError,
    Month, Day,
    JANUARY, FEBRUARY, DECEMBER,
    MONDAY, SUNDAY,
)


# --------------------------------------------------------------------------
# isleap / leapdays
# --------------------------------------------------------------------------
class TestIsleap:
    @pytest.mark.parametrize("year", [2000, 2004, 2008, 1996, 1600, 2400])
    def test_leap_years(self, year):
        assert calendar.isleap(year) is True

    @pytest.mark.parametrize("year", [1900, 2100, 2200, 1800, 2001, 2002, 2003])
    def test_non_leap_years(self, year):
        assert calendar.isleap(year) is False

    def test_century_rule(self):
        assert calendar.isleap(1900) is False
        assert calendar.isleap(2000) is True


class TestLeapdays:
    def test_empty_range(self):
        assert calendar.leapdays(2000, 2000) == 0

    def test_single_year(self):
        assert calendar.leapdays(2000, 2001) == 1
        assert calendar.leapdays(2001, 2002) == 0

    def test_known_range(self):
        # 2000 is leap, 2004 is leap -> [2000, 2005) contains 2000, 2004
        assert calendar.leapdays(2000, 2005) == 2

    def test_century(self):
        # [1900, 2000) -> 1904..1996 step 4 = 24 leap years (1900 not leap)
        assert calendar.leapdays(1900, 2000) == 24

    def test_matches_bruteforce(self):
        for y1 in range(1990, 2010):
            for y2 in range(y1, 2010):
                expected = sum(calendar.isleap(y) for y in range(y1, y2))
                assert calendar.leapdays(y1, y2) == expected


# --------------------------------------------------------------------------
# weekday / monthrange
# --------------------------------------------------------------------------
class TestWeekday:
    def test_known_dates(self):
        # 2001-01-01 was a Monday
        assert calendar.weekday(2001, 1, 1) == MONDAY
        assert calendar.weekday(2000, 1, 1) == calendar.SATURDAY
        assert calendar.weekday(2024, 2, 29) == calendar.THURSDAY

    def test_returns_day_enum(self):
        assert isinstance(calendar.weekday(2020, 5, 5), Day)

    def test_out_of_range_year_wraps(self):
        # years outside datetime range are mapped into 2000..2399
        assert calendar.weekday(10000, 1, 1) == calendar.weekday(2000, 1, 1)
        assert calendar.weekday(0, 1, 1) == calendar.weekday(2000, 1, 1)

    def test_invalid_date_raises(self):
        with pytest.raises(ValueError):
            calendar.weekday(2021, 2, 30)


class TestMonthrange:
    def test_february_leap(self):
        assert calendar.monthrange(2000, 2) == (calendar.TUESDAY, 29)
        assert calendar.monthrange(2001, 2) == (calendar.THURSDAY, 28)

    def test_31_day_months(self):
        for m in (1, 3, 5, 7, 8, 10, 12):
            assert calendar.monthrange(2021, m)[1] == 31

    def test_30_day_months(self):
        for m in (4, 6, 9, 11):
            assert calendar.monthrange(2021, m)[1] == 30

    @pytest.mark.parametrize("bad", [0, 13, -1, 100])
    def test_bad_month(self, bad):
        with pytest.raises(IllegalMonthError):
            calendar.monthrange(2021, bad)

    def test_illegal_month_is_index_error(self):
        with pytest.raises(IndexError):
            calendar.monthrange(2021, 0)


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class TestExceptions:
    def test_illegal_month_error(self):
        e = IllegalMonthError(13)
        assert e.month == 13
        assert "13" in str(e)
        assert isinstance(e, ValueError)
        assert isinstance(e, IndexError)

    def test_illegal_weekday_error(self):
        e = IllegalWeekdayError(9)
        assert e.weekday == 9
        assert "9" in str(e)
        assert isinstance(e, ValueError)


# --------------------------------------------------------------------------
# Module-level constants / enums
# --------------------------------------------------------------------------
class TestConstants:
    def test_month_enum(self):
        assert Month.JANUARY == 1
        assert Month.DECEMBER == 12
        assert JANUARY == 1
        assert FEBRUARY == 2
        assert DECEMBER == 12

    def test_day_enum(self):
        assert Day.MONDAY == 0
        assert Day.SUNDAY == 6
        assert MONDAY == 0
        assert SUNDAY == 6

    def test_mdays(self):
        assert calendar.mdays[0] == 0
        assert calendar.mdays[2] == 28
        assert len(calendar.mdays) == 13

    def test_deprecated_january(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert calendar.January == 1
            assert calendar.February == 2
            assert any(issubclass(x.category, DeprecationWarning) for x in w)

    def test_unknown_attribute(self):
        with pytest.raises(AttributeError):
            calendar.NoSuchAttribute


# --------------------------------------------------------------------------
# Localized name tables
# --------------------------------------------------------------------------
class TestLocalizedNames:
    def test_month_name_len(self):
        assert len(calendar.month_name) == 13
        assert len(calendar.month_abbr) == 13

    def test_month_name_index0_empty(self):
        assert calendar.month_name[0] == ""
        assert calendar.month_abbr[0] == ""

    def test_month_names(self):
        assert calendar.month_name[1] == "January"
        assert calendar.month_name[12] == "December"
        assert calendar.month_abbr[1] == "Jan"

    def test_month_name_slice(self):
        names = calendar.month_name[1:4]
        assert names == ["January", "February", "March"]

    def test_day_name_len(self):
        assert len(calendar.day_name) == 7
        assert len(calendar.day_abbr) == 7

    def test_day_names(self):
        assert calendar.day_name[0] == "Monday"
        assert calendar.day_name[6] == "Sunday"
        assert calendar.day_abbr[0] == "Mon"

    def test_day_name_slice(self):
        assert calendar.day_name[0:2] == ["Monday", "Tuesday"]


# --------------------------------------------------------------------------
# Calendar base class
# --------------------------------------------------------------------------
class TestCalendar:
    def test_default_firstweekday(self):
        assert Calendar().firstweekday == 0

    def test_set_firstweekday(self):
        c = Calendar()
        c.setfirstweekday(6)
        assert c.firstweekday == 6

    def test_firstweekday_modulo(self):
        c = Calendar()
        c.setfirstweekday(8)
        assert c.firstweekday == 1

    def test_iterweekdays(self):
        c = Calendar()
        assert list(c.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
        c.setfirstweekday(3)
        assert list(c.iterweekdays()) == [3, 4, 5, 6, 0, 1, 2]

    def test_itermonthdays_length_multiple_of_7(self):
        c = Calendar()
        for m in range(1, 13):
            days = list(c.itermonthdays(2021, m))
            assert len(days) % 7 == 0

    def test_itermonthdays_content(self):
        c = Calendar()
        days = list(c.itermonthdays(2021, 1))
        # Jan 1 2021 is a Friday; firstweekday Monday -> 4 leading zeros
        assert days[:4] == [0, 0, 0, 0]
        assert days[4:35] == list(range(1, 32))

    def test_itermonthdays2(self):
        c = Calendar()
        pairs = list(c.itermonthdays2(2021, 1))
        assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)
        # first real day is Friday (weekday 4)
        real = [p for p in pairs if p[0] != 0]
        assert real[0] == (1, 4)

    def test_itermonthdates(self):
        c = Calendar()
        dates = list(c.itermonthdates(2021, 1))
        assert all(isinstance(d, datetime.date) for d in dates)
        assert datetime.date(2021, 1, 1) in dates
        assert len(dates) % 7 == 0

    def test_itermonthdays3(self):
        c = Calendar()
        triples = list(c.itermonthdays3(2021, 1))
        assert all(len(t) == 3 for t in triples)
        assert (2021, 1, 1) in triples

    def test_itermonthdays4(self):
        c = Calendar()
        quads = list(c.itermonthdays4(2021, 1))
        assert all(len(q) == 4 for q in quads)
        for y, m, d, wd in quads:
            assert 0 <= wd <= 6

    def test_monthdayscalendar(self):
        c = Calendar()
        cal = c.monthdayscalendar(2021, 1)
        assert all(len(week) == 7 for week in cal)
        assert 1 in cal[0]

    def test_monthdays2calendar(self):
        c = Calendar()
        cal = c.monthdays2calendar(2021, 1)
        assert all(len(week) == 7 for week in cal)

    def test_monthdatescalendar(self):
        c = Calendar()
        cal = c.monthdatescalendar(2021, 1)
        assert all(len(week) == 7 for week in cal)
        assert all(isinstance(d, datetime.date) for week in cal for d in week)

    def test_yeardatescalendar(self):
        c = Calendar()
        yc = c.yeardatescalendar(2021, width=3)
        assert len(yc) == 4
        assert all(len(row) == 3 for row in yc)

    def test_yeardayscalendar(self):
        c = Calendar()
        yc = c.yeardayscalendar(2021, width=4)
        assert len(yc) == 3
        assert all(len(row) == 4 for row in yc)

    def test_yeardays2calendar(self):
        c = Calendar()
        yc = c.yeardays2calendar(2021, width=6)
        assert len(yc) == 2
        assert all(len(row) == 6 for row in yc)

    def test_firstweekday_affects_layout(self):
        c0 = Calendar(0)
        c6 = Calendar(6)
        assert list(c0.itermonthdays(2021, 1)) != list(c6.itermonthdays(2021, 1))


# --------------------------------------------------------------------------
# TextCalendar
# --------------------------------------------------------------------------
class TestTextCalendar:
    def test_formatday(self):
        c = TextCalendar()
        assert c.formatday(0, 0, 2) == "  "
        assert c.formatday(5, 0, 2) == " 5"
        assert c.formatday(15, 0, 2) == "15"

    def test_formatweek(self):
        c = TextCalendar()
        week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
        s = c.formatweek(week, 2)
        assert " 1" in s and " 7" in s

    def test_formatweekday_short(self):
        c = TextCalendar()
        assert c.formatweekday(0, 2).strip() == "Mo"

    def test_formatweekday_long(self):
        c = TextCalendar()
        assert c.formatweekday(0, 9).strip() == "Monday"

    def test_formatweekheader(self):
        c = TextCalendar()
        header = c.formatweekheader(2)
        assert "Mo" in header and "Su" in header

    def test_formatmonthname(self):
        c = TextCalendar()
        s = c.formatmonthname(2021, 1, 20)
        assert "January" in s and "2021" in s

    def test_formatmonthname_no_year(self):
        c = TextCalendar()
        s = c.formatmonthname(2021, 1, 20, withyear=False)
        assert "January" in s and "2021" not in s

    def test_formatmonthname_bad_month(self):
        c = TextCalendar()
        with pytest.raises(IllegalMonthError):
            c.formatmonthname(2021, 13, 20)

    def test_formatmonth(self):
        c = TextCalendar()
        s = c.formatmonth(2021, 1)
        assert "January 2021" in s
        assert s.endswith("\n")

    def test_formatmonth_min_width(self):
        c = TextCalendar()
        # w and l are clamped to minimums
        assert c.formatmonth(2021, 1, w=0, l=0) == c.formatmonth(2021, 1, w=2, l=1)

    def test_formatyear(self):
        c = TextCalendar()
        s = c.formatyear(2021)
        assert "2021" in s
        assert "January" in s and "December" in s

    def test_formatyear_width(self):
        c = TextCalendar()
        s = c.formatyear(2021, m=1)
        assert "January" in s

    def test_prmonth(self, capsys):
        c = TextCalendar()
        c.prmonth(2021, 1)
        out = capsys.readouterr().out
        assert "January 2021" in out

    def test_pryear(self, capsys):
        c = TextCalendar()
        c.pryear(2021)
        out = capsys.readouterr().out
        assert "2021" in out

    def test_prweek(self, capsys):
        c = TextCalendar()
        c.prweek([(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)], 2)
        out = capsys.readouterr().out
        assert "1" in out


# --------------------------------------------------------------------------
# HTMLCalendar
# --------------------------------------------------------------------------
class TestHTMLCalendar:
    def test_formatday(self):
        c = HTMLCalendar()
        assert c.formatday(0, 0) == '<td class="noday">&nbsp;</td>'
        assert c.formatday(1, 0) == '<td class="mon">1</td>'

    def test_formatweek(self):
        c = HTMLCalendar()
        week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
        s = c.formatweek(week)
        assert s.startswith("<tr>") and s.endswith("</tr>")

    def test_formatweekday(self):
        c = HTMLCalendar()
        s = c.formatweekday(0)
        assert "mon" in s and "Mon" in s

    def test_formatweekheader(self):
        c = HTMLCalendar()
        s = c.formatweekheader()
        assert s.startswith("<tr>") and s.endswith("</tr>")

    def test_formatmonthname(self):
        c = HTMLCalendar()
        s = c.formatmonthname(2021, 1)
        assert "January 2021" in s

    def test_formatmonthname_no_year(self):
        c = HTMLCalendar()
        s = c.formatmonthname(2021, 1, withyear=False)
        assert "January" in s and "2021" not in s

    def test_formatmonthname_bad_month(self):
        c = HTMLCalendar()
        with pytest.raises(IllegalMonthError):
            c.formatmonthname(2021, 0)

    def test_formatmonth(self):
        c = HTMLCalendar()
        s = c.formatmonth(2021, 1)
        assert s.startswith("<table")
        assert s.rstrip().endswith("</table>")

    def test_formatyear(self):
        c = HTMLCalendar()
        s = c.formatyear(2021)
        assert s.startswith("<table")
        assert s.endswith("</table>")

    def test_formatyear_width_clamped(self):
        c = HTMLCalendar()
        s = c.formatyear(2021, width=0)
        assert "2021" in s

    def test_formatyearpage(self):
        c = HTMLCalendar()
        page = c.formatyearpage(2021)
        assert isinstance(page, bytes)
        assert b"<html>" in page
        assert b"Calendar for 2021" in page

    def test_formatyearpage_no_css(self):
        c = HTMLCalendar()
        page = c.formatyearpage(2021, css=None)
        assert b"stylesheet" not in page

    def test_formatyearpage_encoding(self):
        c = HTMLCalendar()
        page = c.formatyearpage(2021, encoding="utf-8")
        assert b'encoding="utf-8"' in page


# --------------------------------------------------------------------------
# Locale calendars
# --------------------------------------------------------------------------
class TestLocaleCalendars:
    def test_locale_text_default(self):
        c = LocaleTextCalendar()
        assert c.locale is not None

    def test_locale_text_explicit(self):
        c = LocaleTextCalendar(locale="C")
        assert c.locale == "C"
        s = c.formatmonth(2021, 1)
        assert "January 2021" in s

    def test_locale_html_explicit(self):
        c = LocaleHTMLCalendar(locale="C")
        assert c.locale == "C"
        s = c.formatmonth(2021, 1)
        assert "January" in s


# --------------------------------------------------------------------------
# Module-level interface
# --------------------------------------------------------------------------
class TestModuleInterface:
    def test_firstweekday(self):
        old = calendar.firstweekday()
        try:
            calendar.setfirstweekday(6)
            assert calendar.firstweekday() == 6
        finally:
            calendar.setfirstweekday(old)

    def test_setfirstweekday_invalid(self):
        with pytest.raises(IllegalWeekdayError):
            calendar.setfirstweekday(7)
        with pytest.raises(IllegalWeekdayError):
            calendar.setfirstweekday(-1)

    def test_monthcalendar(self):
        cal = calendar.monthcalendar(2021, 1)
        assert all(len(w) == 7 for w in cal)

    def test_month(self):
        s = calendar.month(2021, 1)
        assert "January 2021" in s

    def test_calendar(self):
        s = calendar.calendar(2021)
        assert "2021" in s

    def test_weekheader(self):
        assert "Mo" in calendar.weekheader(2)

    def test_week(self):
        s = calendar.week([(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)], 2)
        assert "1" in s

    def test_prmonth(self, capsys):
        calendar.prmonth(2021, 1)
        assert "January 2021" in capsys.readouterr().out

    def test_prcal(self, capsys):
        calendar.prcal(2021)
        assert "2021" in capsys.readouterr().out


# --------------------------------------------------------------------------
# formatstring / format
# --------------------------------------------------------------------------
class TestFormatString:
    def test_formatstring(self):
        s = calendar.formatstring(["a", "b"], colwidth=3, spacing=1)
        assert s == " a   b "

    def test_formatstring_defaults(self):
        s = calendar.formatstring(["x"])
        assert "x" in s

    def test_format(self, capsys):
        calendar.format(["a", "b"])
        out = capsys.readouterr().out
        assert "a" in out and "b" in out


# --------------------------------------------------------------------------
# timegm
# --------------------------------------------------------------------------
class TestTimegm:
    def test_epoch(self):
        assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0

    def test_known_value(self):
        # 2000-01-01 00:00:00 UTC
        assert calendar.timegm((2000, 1, 1, 0, 0, 0)) == 946684800

    def test_with_time(self):
        assert calendar.timegm((1970, 1, 1, 1, 0, 0)) == 3600
        assert calendar.timegm((1970, 1, 2, 0, 0, 0)) == 86400

    def test_extra_elements_ignored(self):
        assert calendar.timegm((1970, 1, 1, 0, 0, 0, 99, 99)) == 0

    def test_matches_datetime(self):
        dt = datetime.datetime(2021, 6, 15, 12, 30, 45)
        expected = int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())
        assert calendar.timegm(dt.timetuple()) == expected


# --------------------------------------------------------------------------
# main()
# --------------------------------------------------------------------------
class TestMain:
    def test_text_year(self, capsys):
        calendar.main(["2021"])
        out = capsys.readouterr().out
        assert "2021" in out

    def test_text_month(self, capsys):
        calendar.main(["2021", "1"])
        out = capsys.readouterr().out
        assert "January 2021" in out

    def test_html_year(self, capsys):
        calendar.main(["-t", "html", "2021"])
        out = capsys.readouterr().out
        assert "<html>" in out

    def test_html_with_month_errors(self):
        with pytest.raises(SystemExit):
            calendar.main(["-t", "html", "2021", "1"])

    def test_locale_without_encoding_errors(self):
        with pytest.raises(SystemExit):
            calendar.main(["-L", "C", "2021"])

    def test_bad_month_errors(self):
        with pytest.raises(IllegalMonthError):
            calendar.main(["2021", "13"])

    def test_encoding(self, capsys):
        calendar.main(["-e", "utf-8", "2021"])
        out = capsys.readouterr().out
        assert "2021" in out


# --------------------------------------------------------------------------
# Additional edge cases and invariants
# --------------------------------------------------------------------------
class TestIterMonthInvariants:
    def test_itermonthdays3_crosses_year_boundary(self):
        c = Calendar()
        triples = list(c.itermonthdays3(2021, 1))
        assert triples[0] == (2020, 12, 28)
        triples_dec = list(c.itermonthdays3(2021, 12))
        assert triples_dec[-1][0] == 2022

    def test_itermonthdays4_weekday_matches_date(self):
        c = Calendar()
        for y, m, d, wd in c.itermonthdays4(2021, 6):
            assert wd == datetime.date(y, m, d).weekday()

    def test_itermonthdays2_weekday_matches(self):
        c = Calendar()
        for d, wd in c.itermonthdays2(2021, 6):
            if d != 0:
                assert wd == datetime.date(2021, 6, d).weekday()

    def test_itermonthdates_equals_days3(self):
        c = Calendar()
        dates = list(c.itermonthdates(2021, 3))
        triples = list(c.itermonthdays3(2021, 3))
        assert [datetime.date(*t) for t in triples] == dates

    def test_monthdayscalendar_zeros_outside(self):
        c = Calendar()
        cal = c.monthdayscalendar(2021, 2)
        flat = [d for week in cal for d in week]
        assert flat.count(0) == len(flat) - 28

    def test_all_firstweekdays_consistent_length(self):
        for fw in range(7):
            c = Calendar(fw)
            for m in range(1, 13):
                days = list(c.itermonthdays(2021, m))
                assert len(days) % 7 == 0
                assert days.count(0) == len(days) - calendar.monthrange(2021, m)[1]

    def test_yeardatescalendar_flat_count(self):
        c = Calendar()
        yc = c.yeardatescalendar(2021, width=3)
        total = sum(len(week) for row in yc for month in row for week in month)
        # every week has 7 days
        assert total % 7 == 0

    def test_yeardayscalendar_width_1(self):
        c = Calendar()
        yc = c.yeardayscalendar(2021, width=1)
        assert len(yc) == 12
        assert all(len(row) == 1 for row in yc)


class TestTextCalendarMore:
    def test_formatmonth_ends_with_newline(self):
        c = TextCalendar()
        assert c.formatmonth(2021, 1).endswith("\n")

    def test_formatyear_contains_all_months(self):
        c = TextCalendar()
        s = c.formatyear(2021)
        for name in ("January", "June", "December"):
            assert name in s

    def test_formatyear_m_4(self):
        c = TextCalendar()
        s = c.formatyear(2021, m=4)
        assert "2021" in s

    def test_formatweekday_width_truncation(self):
        c = TextCalendar()
        # width 1 -> first letter only
        assert c.formatweekday(0, 1).strip() == "M"

    def test_formatday_centered(self):
        c = TextCalendar()
        assert c.formatday(1, 0, 4) == "  1 "


class TestHTMLCalendarMore:
    def test_formatday_weekday_class(self):
        c = HTMLCalendar()
        assert 'class="sun"' in c.formatday(1, 6)

    def test_formatmonth_contains_weekheader(self):
        c = HTMLCalendar()
        s = c.formatmonth(2021, 1)
        assert "Mon" in s

    def test_formatyearpage_default_encoding(self):
        c = HTMLCalendar()
        page = c.formatyearpage(2021)
        assert b"<?xml" in page

    def test_cssclasses_length(self):
        assert len(HTMLCalendar.cssclasses) == 7

    def test_formatyearpage_custom_css(self):
        c = HTMLCalendar()
        page = c.formatyearpage(2021, css="style.css")
        assert b"style.css" in page


class TestTimegmMore:
    def test_negative_before_epoch(self):
        assert calendar.timegm((1969, 12, 31, 23, 59, 59)) == -1

    def test_leap_day(self):
        # 2000-02-29 00:00:00 UTC
        assert calendar.timegm((2000, 2, 29, 0, 0, 0)) == 951782400


class TestModuleInterfaceMore:
    def test_setfirstweekday_roundtrip(self):
        old = calendar.firstweekday()
        try:
            for fw in range(7):
                calendar.setfirstweekday(fw)
                assert calendar.firstweekday() == fw
        finally:
            calendar.setfirstweekday(old)

    def test_monthcalendar_matches_class(self):
        assert calendar.monthcalendar(2021, 5) == Calendar().monthdayscalendar(2021, 5)

    def test_c_is_textcalendar(self):
        assert isinstance(calendar.c, TextCalendar)

    def test_epoch_constant(self):
        assert calendar.EPOCH == 1970


class TestFinalEdgeCases:
    def test_main_no_args_uses_current_year(self, capsys):
        calendar.main([])
        out = capsys.readouterr().out
        assert str(datetime.date.today().year) in out

    def test_main_html_no_year(self, capsys):
        calendar.main(["-t", "html"])
        out = capsys.readouterr().out
        assert "<html>" in out

    def test_main_first_weekday_option(self, capsys):
        calendar.main(["-f", "6", "2021", "1"])
        out = capsys.readouterr().out
        assert "January 2021" in out

    def test_main_spacing_and_months(self, capsys):
        calendar.main(["-s", "2", "-m", "2", "2021"])
        out = capsys.readouterr().out
        assert "2021" in out

    def test_formatyearpage_width_1(self):
        page = HTMLCalendar().formatyearpage(2021, width=1)
        assert b"2021" in page

    def test_prev_next_month_via_iter(self):
        c = Calendar()
        # January iteration should include December of previous year
        triples = list(c.itermonthdays3(2021, 1))
        assert any(t[0] == 2020 and t[1] == 12 for t in triples)
        # December iteration should include January of next year
        triples = list(c.itermonthdays3(2021, 12))
        assert any(t[0] == 2022 and t[1] == 1 for t in triples)

    def test_formatweekday_long_name_width9(self):
        c = TextCalendar()
        assert c.formatweekday(6, 9).strip() == "Sunday"

    def test_locale_text_default_locale_used(self):
        c = LocaleTextCalendar()
        # default locale resolves to a non-empty string
        assert isinstance(c.locale, str) and c.locale

    def test_locale_html_default_locale_used(self):
        c = LocaleHTMLCalendar()
        assert isinstance(c.locale, str) and c.locale

    def test_monthrange_returns_day_enum(self):
        day1, ndays = calendar.monthrange(2021, 1)
        assert isinstance(day1, Day)
        assert isinstance(ndays, int)

    def test_isleap_returns_bool(self):
        assert isinstance(calendar.isleap(2020), bool)
        assert isinstance(calendar.isleap(2021), bool)

    def test_weekheader_length(self):
        header = calendar.weekheader(2)
        assert len(header.split()) == 7

    def test_formatstring_spacing_zero(self):
        assert calendar.formatstring(["a", "b"], colwidth=1, spacing=0) == "ab"
