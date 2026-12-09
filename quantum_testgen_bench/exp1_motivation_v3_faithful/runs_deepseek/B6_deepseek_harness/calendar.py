"""Comprehensive, deterministic pytest suite for the installed ``calendar`` module.

All symbols are imported from the real installed package (never from
``target_source_readonly``).  Tests are self-contained and fix the LC_TIME
locale to ``C`` so that name formatting is deterministic; the previous locale
and the module-level default calendar's first weekday are always restored.
"""

import datetime
import locale
import sys
import time

import pytest

import calendar


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #

@pytest.fixture(autouse=True)
def restore_module_state():
    """Restore the module-global default calendar and LC_TIME after each test."""
    old_first = calendar.firstweekday()
    try:
        old_locale = locale.setlocale(locale.LC_TIME, None)
    except locale.Error:  # pragma: no cover - defensive
        old_locale = None
    try:
        locale.setlocale(locale.LC_TIME, "C")
    except locale.Error:  # pragma: no cover - defensive
        pass
    yield
    calendar.setfirstweekday(old_first)
    if old_locale is not None:
        try:
            locale.setlocale(locale.LC_TIME, old_locale)
        except locale.Error:  # pragma: no cover - defensive
            pass


def real_weekday(year, month, day):
    """Independent reference implementation based on datetime."""
    return datetime.date(year, month, day).weekday()


def reference_monthdays(year, month):
    return [d if m == month else 0
            for (y, m, d) in calendar.Calendar().itermonthdays3(year, month)]


WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                 "Saturday", "Sunday"]
WEEKDAY_ABBRS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
MONTH_ABBRS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
               "Oct", "Nov", "Dec"]


# --------------------------------------------------------------------------- #
# Module metadata, constants and exceptions
# --------------------------------------------------------------------------- #

def test_error_alias_is_valueerror():
    assert calendar.error is ValueError


def test_all_exports_exist():
    for name in calendar.__all__:
        assert hasattr(calendar, name), name


def test_all_contains_expected_public_names():
    expected = {
        "IllegalMonthError", "IllegalWeekdayError", "setfirstweekday",
        "firstweekday", "isleap", "leapdays", "weekday", "monthrange",
        "monthcalendar", "prmonth", "month", "prcal", "calendar", "timegm",
        "month_name", "month_abbr", "day_name", "day_abbr", "Calendar",
        "TextCalendar", "HTMLCalendar", "LocaleTextCalendar",
        "LocaleHTMLCalendar", "weekheader", "Day", "Month",
        "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
        "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
        "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY",
        "SUNDAY",
    }
    assert set(calendar.__all__) == expected


def test_mdays_table():
    assert calendar.mdays == [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


class TestIllegalMonthError:
    def test_is_value_and_index_error(self):
        assert issubclass(calendar.IllegalMonthError, ValueError)
        assert issubclass(calendar.IllegalMonthError, IndexError)

    @pytest.mark.parametrize("bad", [0, 13, -1, 100, 12.5, "1"])
    def test_message_and_attribute(self, bad):
        exc = calendar.IllegalMonthError(bad)
        assert exc.month == bad
        assert str(exc) == "bad month number %r; must be 1-12" % bad

    def test_catch_as_index_error(self):
        with pytest.raises(IndexError):
            raise calendar.IllegalMonthError(0)


class TestIllegalWeekdayError:
    def test_is_value_error(self):
        assert issubclass(calendar.IllegalWeekdayError, ValueError)
        assert not issubclass(calendar.IllegalWeekdayError, IndexError)

    @pytest.mark.parametrize("bad", [-1, 7, 100, "0", 3.5])
    def test_message_and_attribute(self, bad):
        exc = calendar.IllegalWeekdayError(bad)
        assert exc.weekday == bad
        assert str(exc) == (
            "bad weekday number %r; must be 0 (Monday) to 6 (Sunday)" % bad)


class TestDeprecatedAttributes:
    def test_january_warns_and_returns_one(self):
        with pytest.warns(DeprecationWarning) as record:
            value = calendar.January
        assert value == 1
        assert "January" in str(record.list[0].message)

    def test_february_warns_and_returns_two(self):
        with pytest.warns(DeprecationWarning):
            assert calendar.February == 2

    def test_unknown_attribute_raises_attribute_error(self):
        with pytest.raises(AttributeError) as info:
            calendar.definitely_not_a_real_attribute
        assert "has no attribute" in str(info.value)

    def test_getattr_directly(self):
        with pytest.warns(DeprecationWarning):
            assert getattr(calendar, "January") == 1  # noqa: B009


# --------------------------------------------------------------------------- #
# Month / Day enums
# --------------------------------------------------------------------------- #

class TestMonthEnum:
    def test_is_int_enum(self):
        assert issubclass(calendar.Month, int)
        assert calendar.Month.JANUARY == 1
        assert calendar.Month.DECEMBER == 12

    def test_full_ordering(self):
        assert [int(m) for m in calendar.Month] == list(range(1, 13))

    @pytest.mark.parametrize("index, name", list(enumerate(MONTH_NAMES, start=1)))
    def test_named_members(self, index, name):
        member = getattr(calendar.Month, name.upper())
        assert member == index
        assert member.name == name.upper()

    def test_global_enum_reexports(self):
        for index, name in enumerate(MONTH_NAMES, start=1):
            assert getattr(calendar, name.upper()) is getattr(calendar.Month,
                                                              name.upper())


class TestDayEnum:
    def test_is_int_enum(self):
        assert issubclass(calendar.Day, int)
        assert calendar.Day.MONDAY == 0
        assert calendar.Day.SUNDAY == 6

    def test_full_ordering(self):
        assert [int(d) for d in calendar.Day] == list(range(7))

    @pytest.mark.parametrize("index, name", list(enumerate(WEEKDAY_NAMES)))
    def test_named_members(self, index, name):
        member = getattr(calendar.Day, name.upper())
        assert member == index
        assert member.name == name.upper()

    def test_global_enum_reexports(self):
        for index, name in enumerate(WEEKDAY_NAMES):
            assert getattr(calendar, name.upper()) is getattr(calendar.Day,
                                                              name.upper())


# --------------------------------------------------------------------------- #
# Localized name tables
# --------------------------------------------------------------------------- #

class TestLocalizedNames:
    def test_month_name_length_and_index_zero(self):
        assert len(calendar.month_name) == 13
        assert calendar.month_name[0] == ""
        assert calendar.month_name[1] == "January"
        assert calendar.month_name[12] == "December"

    def test_month_abbr(self):
        assert len(calendar.month_abbr) == 13
        assert calendar.month_abbr[0] == ""
        assert [calendar.month_abbr[i] for i in range(1, 13)] == MONTH_ABBRS

    def test_month_name_slice(self):
        assert calendar.month_name[1:4] == ["January", "February", "March"]
        assert calendar.month_name[1:20] == MONTH_NAMES

    def test_day_name_length(self):
        assert len(calendar.day_name) == 7
        assert [calendar.day_name[i] for i in range(7)] == WEEKDAY_NAMES

    def test_day_abbr(self):
        assert len(calendar.day_abbr) == 7
        assert [calendar.day_abbr[i] for i in range(7)] == WEEKDAY_ABBRS

    def test_day_name_slice(self):
        assert calendar.day_name[:3] == ["Monday", "Tuesday", "Wednesday"]

    def test_out_of_range_indexing(self):
        with pytest.raises(IndexError):
            calendar.month_name[13]
        with pytest.raises(IndexError):
            calendar.day_name[7]


class TestDifferentLocale:
    def test_context_manager_restores_locale(self):
        before = locale.setlocale(locale.LC_TIME, None)
        with calendar.different_locale("C"):
            assert locale.setlocale(locale.LC_TIME, None) == "C"
        assert locale.setlocale(locale.LC_TIME, None) == before

    def test_exception_propagates_and_restores(self):
        before = locale.setlocale(locale.LC_TIME, None)
        with pytest.raises(RuntimeError):
            with calendar.different_locale("C"):
                raise RuntimeError("boom")
        assert locale.setlocale(locale.LC_TIME, None) == before

    def test_invalid_locale_raises_locale_error(self):
        with pytest.raises(locale.Error):
            with calendar.different_locale("this-locale-does-not-exist"):
                pass
        # Even though __enter__ failed, _enter_ partially set oldlocale; the
        # module must still be usable with the default locale afterwards.
        assert isinstance(locale.setlocale(locale.LC_TIME, None), str)


# --------------------------------------------------------------------------- #
# isleap / leapdays
# --------------------------------------------------------------------------- #

class TestIsLeap:
    @pytest.mark.parametrize("year, expected", [
        (2024, True),
        (2023, False),
        (2000, True),
        (1900, False),
        (2100, False),
        (2400, True),
        (1996, True),
        (1999, False),
        (4, True),
        (100, False),
        (400, True),
        (0, True),
    ])
    def test_known_years(self, year, expected):
        assert calendar.isleap(year) is expected

    def test_matches_reference_rule(self):
        for year in range(1890, 2420):
            expected = (year % 4 == 0 and
                        (year % 100 != 0 or year % 400 == 0))
            assert calendar.isleap(year) == expected


class TestLeapDays:
    @pytest.mark.parametrize("y1, y2, expected", [
        (2000, 2001, 1),
        (2000, 2005, 2),
        (1900, 2000, 24),
        (2000, 2020, 5),
        (2024, 2024, 0),
        (2023, 2024, 0),
        (2024, 2025, 1),
        (1, 1, 0),
    ])
    def test_known_ranges(self, y1, y2, expected):
        assert calendar.leapdays(y1, y2) == expected

    def test_matches_bruteforce(self):
        for y1, y2 in [(1970, 2030), (1890, 1910), (1995, 2005)]:
            expected = sum(1 for y in range(y1, y2) if calendar.isleap(y))
            assert calendar.leapdays(y1, y2) == expected

    def test_is_additive_over_split(self):
        assert (calendar.leapdays(1900, 1950)
                + calendar.leapdays(1950, 2000)) == calendar.leapdays(1900, 2000)


# --------------------------------------------------------------------------- #
# weekday / monthrange
# --------------------------------------------------------------------------- #

class TestWeekday:
    @pytest.mark.parametrize("date, expected", [
        ((2001, 1, 1), 0),      # Monday
        ((1970, 1, 1), 3),      # Thursday
        ((2024, 2, 29), 3),     # Thursday (leap day)
        ((2000, 1, 1), 5),      # Saturday
        ((2023, 12, 25), 0),    # Monday
    ])
    def test_known_dates(self, date, expected):
        assert calendar.weekday(*date) == expected

    def test_returns_day_enum(self):
        result = calendar.weekday(2024, 1, 1)
        assert isinstance(result, calendar.Day)
        assert result is calendar.Day.MONDAY

    def test_matches_datetime_reference(self):
        for year in (1900, 1999, 2000, 2024, 2025):
            for month in range(1, 13):
                for day in (1, 15, 28):
                    assert calendar.weekday(year, month, day) == \
                        real_weekday(year, month, day)

    @pytest.mark.parametrize("year", [0, -1, 10000, 99999, -400])
    def test_out_of_range_years_are_normalized(self, year):
        normalized = 2000 + year % 400
        for month, day in [(1, 1), (6, 15), (12, 31)]:
            assert calendar.weekday(year, month, day) == \
                calendar.weekday(normalized, month, day)

    def test_invalid_dates_raise_value_error(self):
        with pytest.raises(ValueError):
            calendar.weekday(2023, 2, 29)
        with pytest.raises(ValueError):
            calendar.weekday(2023, 13, 1)
        with pytest.raises(ValueError):
            calendar.weekday(2023, 0, 1)
        with pytest.raises(ValueError):
            calendar.weekday(2023, 1, 32)


class TestMonthRange:
    @pytest.mark.parametrize("year, month, ndays", [
        (2024, 1, 31),
        (2024, 2, 29),
        (2023, 2, 28),
        (2000, 2, 29),
        (1900, 2, 28),
        (2024, 4, 30),
        (2024, 12, 31),
    ])
    def test_day_counts(self, year, month, ndays):
        _, result = calendar.monthrange(year, month)
        assert result == ndays

    def test_first_weekday_matches_datetime(self):
        for month in range(1, 13):
            day1, _ = calendar.monthrange(2024, month)
            assert day1 == real_weekday(2024, month, 1)
            assert isinstance(day1, calendar.Day)

    @pytest.mark.parametrize("bad", [0, 13, -1, 100])
    def test_invalid_month(self, bad):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.monthrange(2024, bad)
        with pytest.raises(ValueError):
            calendar.monthrange(2024, bad)
        with pytest.raises(IndexError):
            calendar.monthrange(2024, bad)

    def test_accepts_month_enum(self):
        assert calendar.monthrange(2024, calendar.FEBRUARY) == (3, 29)


# --------------------------------------------------------------------------- #
# Calendar base class
# --------------------------------------------------------------------------- #

class TestCalendarFirstWeekday:
    def test_default_is_monday(self):
        assert calendar.Calendar().firstweekday == 0

    @pytest.mark.parametrize("value, expected", [
        (0, 0), (6, 6), (7, 0), (8, 1), (-1, 6), (-7, 0), (13, 6),
    ])
    def test_getter_mods_seven(self, value, expected):
        assert calendar.Calendar(value).firstweekday == expected

    def test_setter_round_trip(self):
        cal = calendar.Calendar()
        for value in range(7):
            cal.firstweekday = value
            assert cal.firstweekday == value

    def test_get_and_set_methods(self):
        cal = calendar.Calendar()
        cal.setfirstweekday(4)
        assert cal.getfirstweekday() == 4

    def test_iterweekdays_rotation(self):
        assert list(calendar.Calendar(0).iterweekdays()) == list(range(7))
        assert list(calendar.Calendar(3).iterweekdays()) == [3, 4, 5, 6, 0, 1, 2]
        assert list(calendar.Calendar(6).iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]

    def test_iterweekdays_is_iterator(self):
        it = calendar.Calendar().iterweekdays()
        assert iter(it) is it
        assert len(list(it)) == 7


class TestIterMonthDays:
    @pytest.mark.parametrize("firstweekday", range(7))
    @pytest.mark.parametrize("year, month", [
        (2024, 1), (2024, 2), (2023, 2), (2024, 9), (2000, 12), (1999, 5),
    ])
    def test_itermonthdays_shape(self, firstweekday, year, month):
        cal = calendar.Calendar(firstweekday)
        days = list(cal.itermonthdays(year, month))
        assert len(days) % 7 == 0
        _, ndays = calendar.monthrange(year, month)
        assert days.count(0) == len(days) - ndays
        assert days.count(0) == len(days) - sum(1 for d in days if d)
        assert [d for d in days if d] == list(range(1, ndays + 1))

    @pytest.mark.parametrize("firstweekday", range(7))
    def test_itermonthdays2_weekday_consistency(self, firstweekday):
        cal = calendar.Calendar(firstweekday)
        for year, month in [(2024, 1), (2024, 2), (2023, 12), (2024, 6)]:
            pairs = list(cal.itermonthdays2(year, month))
            assert len(pairs) % 7 == 0
            for index, (day, wd) in enumerate(pairs):
                assert wd == (firstweekday + index) % 7
                if day:
                    assert wd == real_weekday(year, month, day)

    @pytest.mark.parametrize("firstweekday", range(7))
    def test_itermonthdays3_consistency(self, firstweekday):
        cal = calendar.Calendar(firstweekday)
        year, month = 2024, 3
        triples = list(cal.itermonthdays3(year, month))
        assert len(triples) % 7 == 0
        for y, m, d in triples:
            if (y, m) == (year, month):
                assert 1 <= d <= 31
        in_month = [d for (y, m, d) in triples if (y, m) == (year, month)]
        assert in_month == list(range(1, calendar.monthrange(year, month)[1] + 1))

    @pytest.mark.parametrize("firstweekday", range(7))
    def test_itermonthdays4_matches_weekday(self, firstweekday):
        cal = calendar.Calendar(firstweekday)
        year, month = 2024, 11
        quads = list(cal.itermonthdays4(year, month))
        triples = list(cal.itermonthdays3(year, month))
        assert len(quads) == len(triples)
        assert len(quads) % 7 == 0
        for index, (y, m, d, wd) in enumerate(quads):
            assert wd == (firstweekday + index) % 7
            if (y, m) == (year, month):
                assert wd == real_weekday(y, m, d)

    def test_itermonthdates_matches_days3(self):
        cal = calendar.Calendar(2)
        dates = list(cal.itermonthdates(2024, 2))
        triples = list(cal.itermonthdays3(2024, 2))
        assert [d.timetuple()[:3] for d in dates] == triples
        assert all(isinstance(d, datetime.date) for d in dates)

    def test_itermonthdays3_supports_out_of_datetime_range(self):
        # datetime.date cannot represent year 0 or year 10000, but
        # itermonthdays3 must still iterate complete weeks.
        cal = calendar.Calendar(6)
        triples = list(cal.itermonthdays3(1, 1))
        assert (0, 12, 31) in triples
        cal2 = calendar.Calendar(0)
        triples2 = list(cal2.itermonthdays3(9999, 12))
        assert triples2[-1][0] == 10000
        assert triples2[-1][1] == 1


class TestMonthCalendars:
    @pytest.mark.parametrize("firstweekday", range(7))
    def test_monthdayscalendar(self, firstweekday):
        cal = calendar.Calendar(firstweekday)
        weeks = cal.monthdayscalendar(2024, 1)
        assert 4 <= len(weeks) <= 6
        assert all(len(week) == 7 for week in weeks)
        flat = [d for week in weeks for d in week]
        assert flat == list(cal.itermonthdays(2024, 1))
        if firstweekday == 0:
            assert flat[0] == 1
        else:
            assert flat[0] == 0

    def test_monthdays2calendar(self):
        cal = calendar.Calendar(0)
        weeks = cal.monthdays2calendar(2024, 1)
        flat = [pair for week in weeks for pair in week]
        assert flat == list(cal.itermonthdays2(2024, 1))
        assert weeks[0][0] == (1, 0)  # 2024-01-01 was a Monday

    def test_monthdatescalendar(self):
        cal = calendar.Calendar(0)
        weeks = cal.monthdatescalendar(2024, 2)
        assert all(len(w) == 7 for w in weeks)
        assert weeks[0][0] == datetime.date(2024, 1, 29)
        assert weeks[-1][-1] == datetime.date(2024, 3, 3)
        assert all(w[0].weekday() == 0 for w in weeks)

    def test_monthdatescalendar_for_every_month(self):
        cal = calendar.Calendar(3)
        for month in range(1, 13):
            weeks = cal.monthdatescalendar(2024, month)
            dates = [d for w in weeks for d in w]
            assert all(w[0].weekday() == 3 for w in weeks)
            assert dates == sorted(dates)
            assert (dates[1] - dates[0]).days == 1


class TestYearCalendars:
    @pytest.mark.parametrize("width, rows", [(1, 12), (2, 6), (3, 4), (4, 3),
                                             (6, 2), (12, 1)])
    def test_yeardatescalendar_shape(self, width, rows):
        cal = calendar.Calendar()
        result = cal.yeardatescalendar(2024, width)
        assert len(result) == rows
        assert sum(len(row) for row in result) == 12
        assert all(len(row) <= width for row in result)

    def test_yeardatescalendar_values(self):
        cal = calendar.Calendar(0)
        result = cal.yeardatescalendar(2024, 3)
        january = result[0][0]
        assert january == cal.monthdatescalendar(2024, 1)
        december = result[-1][-1]
        assert december == cal.monthdatescalendar(2024, 12)
        flat = [d for row in result for month in row for week in month
                for d in week]
        assert len(flat) > 365

    def test_yeardays2calendar(self):
        cal = calendar.Calendar(6)
        result = cal.yeardays2calendar(2024, 3)
        assert len(result) == 4
        assert result[0][0] == cal.monthdays2calendar(2024, 1)
        for row in result:
            for month in row:
                assert all(len(week) == 7 for week in month)

    def test_yeardayscalendar(self):
        cal = calendar.Calendar(0)
        result = cal.yeardayscalendar(2024, 3)
        assert len(result) == 4
        assert result[0][0] == cal.monthdayscalendar(2024, 1)
        flat = [d for row in result for month in row for week in month
                for d in week]
        assert len(flat) % 7 == 0
        # Each month contributes exactly the sum of its own day numbers.
        assert sum(flat) == sum(
            sum(range(1, calendar.monthrange(2024, m)[1] + 1))
            for m in range(1, 13))
        assert sum(flat) == 5767


# --------------------------------------------------------------------------- #
# TextCalendar
# --------------------------------------------------------------------------- #

class TestTextCalendarBasics:
    def test_is_calendar_subclass(self):
        assert issubclass(calendar.TextCalendar, calendar.Calendar)
        assert isinstance(calendar.TextCalendar(), calendar.Calendar)

    def test_default_firstweekday(self):
        assert calendar.TextCalendar().firstweekday == 0
        assert calendar.TextCalendar(6).firstweekday == 6

    def test_formatday(self):
        cal = calendar.TextCalendar()
        assert cal.formatday(0, 0, 2) == "  "
        assert cal.formatday(0, 3, 5) == "     "
        assert cal.formatday(1, 0, 2) == " 1"
        assert cal.formatday(9, 0, 2) == " 9"
        assert cal.formatday(10, 0, 2) == "10"
        assert cal.formatday(31, 0, 2) == "31"
        assert cal.formatday(5, 0, 4) == "  5 "

    def test_formatweek(self):
        cal = calendar.TextCalendar()
        week = list(cal.monthdays2calendar(2024, 1))[0]
        assert cal.formatweek(week, 2) == " 1  2  3  4  5  6  7"
        week2 = list(cal.monthdays2calendar(2024, 1))[-1]
        assert cal.formatweek(week2, 2) == "29 30 31".ljust(20)
        assert cal.formatweek(week2, 2).rstrip() == "29 30 31"

    def test_formatweek_pads_with_blanks(self):
        cal = calendar.TextCalendar()
        week = [(0, 0), (0, 1), (0, 2), (1, 3), (0, 4), (0, 5), (0, 6)]
        out = cal.formatweek(week, 2)
        assert len(out) == 7 * 2 + 6
        assert out.rstrip() == "          1"
        assert out.strip() == "1"

    def test_formatweekday_widths(self):
        cal = calendar.TextCalendar()
        assert cal.formatweekday(0, 2) == "Mo"
        assert cal.formatweekday(0, 3) == "Mon"
        assert cal.formatweekday(0, 9) == "  Monday "
        assert cal.formatweekday(6, 2) == "Su"

    def test_formatweekday_full_names_for_wide_columns(self):
        cal = calendar.TextCalendar()
        for i, name in enumerate(WEEKDAY_NAMES):
            assert cal.formatweekday(i, 9).strip() == name

    def test_formatweekheader(self):
        cal = calendar.TextCalendar()
        assert cal.formatweekheader(2) == "Mo Tu We Th Fr Sa Su"
        assert cal.formatweekheader(3) == "Mon Tue Wed Thu Fri Sat Sun"

    def test_formatweekheader_respects_firstweekday(self):
        cal = calendar.TextCalendar(6)
        assert cal.formatweekheader(2) == "Su Mo Tu We Th Fr Sa"

    def test_formatmonthname(self):
        cal = calendar.TextCalendar()
        assert cal.formatmonthname(2024, 1, 20) == "    January 2024    "
        assert cal.formatmonthname(2024, 1, 20, False) == "      January       "
        assert cal.formatmonthname(2024, 12, 5).strip() == "December 2024"

    def test_formatmonthname_invalid_month(self):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.TextCalendar().formatmonthname(2024, 0, 20)
        with pytest.raises(calendar.IllegalMonthError):
            calendar.TextCalendar().formatmonthname(2024, 13, 20)


class TestTextCalendarMonth:
    def test_exact_output_january_2024(self):
        expected = (
            "    January 2024\n"
            "Mo Tu We Th Fr Sa Su\n"
            " 1  2  3  4  5  6  7\n"
            " 8  9 10 11 12 13 14\n"
            "15 16 17 18 19 20 21\n"
            "22 23 24 25 26 27 28\n"
            "29 30 31\n"
        )
        assert calendar.TextCalendar().formatmonth(2024, 1) == expected

    def test_exact_output_custom_width_and_lines(self):
        expected = (
            "       February 2024\n"
            "\n"
            "Mon Tue Wed Thu Fri Sat Sun\n"
            "\n"
            "              1   2   3   4\n"
            "\n"
            "  5   6   7   8   9  10  11\n"
            "\n"
            " 12  13  14  15  16  17  18\n"
            "\n"
            " 19  20  21  22  23  24  25\n"
            "\n"
            " 26  27  28  29\n"
            "\n"
        )
        assert calendar.TextCalendar().formatmonth(2024, 2, w=3, l=2) == expected

    def test_width_and_lines_are_clamped(self):
        cal = calendar.TextCalendar()
        assert cal.formatmonth(2024, 1, w=0, l=0) == \
            cal.formatmonth(2024, 1, w=2, l=1)
        assert cal.formatmonth(2024, 1, w=-5, l=-5) == \
            cal.formatmonth(2024, 1, w=2, l=1)

    def test_month_enum_argument(self):
        cal = calendar.TextCalendar()
        assert cal.formatmonth(2024, calendar.JANUARY) == \
            cal.formatmonth(2024, 1)

    def test_structure(self):
        out = calendar.TextCalendar().formatmonth(2024, 1)
        lines = out.splitlines()
        assert lines[0].strip() == "January 2024"
        assert lines[1] == "Mo Tu We Th Fr Sa Su"
        assert all(len(line) <= 20 for line in lines)
        assert out.endswith("\n")

    def test_respects_firstweekday(self):
        cal = calendar.TextCalendar(6)
        lines = cal.formatmonth(2024, 1).splitlines()
        assert lines[1] == "Su Mo Tu We Th Fr Sa"
        # January 2024 starts on Monday, so Sunday-first leaves a blank cell.
        assert lines[2] == "    1  2  3  4  5  6"
        assert lines[2].startswith("  ") and lines[2].lstrip().startswith("1")

    def test_invalid_month(self):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.TextCalendar().formatmonth(2024, 13)


class TestTextCalendarYear:
    def test_contains_year_and_months(self):
        out = calendar.TextCalendar().formatyear(2024)
        assert "2024" in out
        for name in MONTH_NAMES:
            assert name[:3] in out

    def test_first_line_is_year(self):
        out = calendar.TextCalendar().formatyear(2024)
        assert out.splitlines()[0].strip() == "2024"

    def test_months_per_row(self):
        cal = calendar.TextCalendar()
        for m in (1, 2, 3, 4, 6, 12):
            out = cal.formatyear(2024, m=m)
            assert "2024" in out
        # A single column must mention every month exactly once.
        out1 = cal.formatyear(2024, m=1)
        assert out1.count("January") == 1
        assert out1.count("December") == 1

    def test_parameters_are_clamped(self):
        cal = calendar.TextCalendar()
        assert cal.formatyear(2024, w=0, l=0, c=0) == \
            cal.formatyear(2024, w=2, l=1, c=2)

    def test_year_with_large_width(self):
        out = calendar.TextCalendar().formatyear(2024, m=20)
        assert "2024" in out
        assert "January" in out and "December" in out

    def test_deterministic(self):
        cal = calendar.TextCalendar()
        assert cal.formatyear(2024) == cal.formatyear(2024)


class TestTextCalendarPrint:
    def test_prweek(self, capsys):
        cal = calendar.TextCalendar()
        cal.prweek([(1, 0), (2, 1)], 2)
        captured = capsys.readouterr()
        assert captured.out == " 1  2"
        assert not captured.out.endswith("\n")

    def test_prmonth_matches_formatmonth(self, capsys):
        cal = calendar.TextCalendar()
        cal.prmonth(2024, 1)
        captured = capsys.readouterr()
        assert captured.out == cal.formatmonth(2024, 1)

    def test_pryear_matches_formatyear(self, capsys):
        cal = calendar.TextCalendar()
        cal.pryear(2024)
        captured = capsys.readouterr()
        assert captured.out == cal.formatyear(2024)

    def test_prmonth_accepts_custom_width(self, capsys):
        cal = calendar.TextCalendar()
        cal.prmonth(2024, 1, 3, 2)
        assert capsys.readouterr().out == cal.formatmonth(2024, 1, 3, 2)


# --------------------------------------------------------------------------- #
# HTMLCalendar
# --------------------------------------------------------------------------- #

class TestHTMLCalendarBasics:
    def test_is_calendar_subclass(self):
        assert issubclass(calendar.HTMLCalendar, calendar.Calendar)

    def test_css_class_constants(self):
        cal = calendar.HTMLCalendar()
        assert cal.cssclasses == ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        assert cal.cssclasses_weekday_head is cal.cssclasses
        assert cal.cssclass_noday == "noday"
        assert cal.cssclass_month_head == "month"
        assert cal.cssclass_month == "month"
        assert cal.cssclass_year_head == "year"
        assert cal.cssclass_year == "year"

    def test_formatday_in_month(self):
        cal = calendar.HTMLCalendar()
        assert cal.formatday(5, 2) == '<td class="wed">5</td>'
        assert cal.formatday(31, 0) == '<td class="mon">31</td>'

    def test_formatday_out_of_month(self):
        cal = calendar.HTMLCalendar()
        assert cal.formatday(0, 0) == '<td class="noday">&nbsp;</td>'
        assert cal.formatday(0, 6) == '<td class="noday">&nbsp;</td>'

    def test_formatweek(self):
        cal = calendar.HTMLCalendar()
        week = list(cal.monthdays2calendar(2024, 1))[0]
        out = cal.formatweek(week)
        assert out.startswith("<tr>") and out.endswith("</tr>")
        assert out.count("<td") == 7
        assert '<td class="mon">1</td>' in out
        assert '<td class="sun">7</td>' in out

    def test_formatweekday(self):
        cal = calendar.HTMLCalendar()
        assert cal.formatweekday(0) == '<th class="mon">Mon</th>'
        assert cal.formatweekday(6) == '<th class="sun">Sun</th>'

    def test_formatweekheader(self):
        cal = calendar.HTMLCalendar()
        out = cal.formatweekheader()
        assert out.startswith("<tr>") and out.endswith("</tr>")
        assert out.count("<th") == 7
        assert '<th class="mon">Mon</th>' in out
        assert '<th class="sun">Sun</th>' in out

    def test_formatweekheader_respects_firstweekday(self):
        out = calendar.HTMLCalendar(6).formatweekheader()
        assert out.index("sun") < out.index("mon")

    def test_formatmonthname(self):
        cal = calendar.HTMLCalendar()
        assert cal.formatmonthname(2024, 1) == \
            '<tr><th colspan="7" class="month">January 2024</th></tr>'
        assert cal.formatmonthname(2024, 1, False) == \
            '<tr><th colspan="7" class="month">January</th></tr>'

    def test_formatmonthname_invalid_month(self):
        with pytest.raises(calendar.IllegalMonthError):
            calendar.HTMLCalendar().formatmonthname(2024, 0)


class TestHTMLCalendarMonth:
    def test_formatmonth_structure(self):
        cal = calendar.HTMLCalendar()
        out = cal.formatmonth(2024, 1)
        assert out.startswith(
            '<table border="0" cellpadding="0" cellspacing="0" class="month">\n')
        assert out.endswith("</table>\n")
        assert '<tr><th colspan="7" class="month">January 2024</th></tr>' in out
        # month-name row + weekday-header row + one row per week
        assert out.count("<tr>") == 2 + len(cal.monthdays2calendar(2024, 1))

    def test_formatmonth_withyear_false(self):
        out = calendar.HTMLCalendar().formatmonth(2024, 1, withyear=False)
        assert "January 2024" not in out
        assert ">January<" in out

    def test_formatmonth_noday_cells(self):
        out = calendar.HTMLCalendar(6).formatmonth(2024, 1)
        assert '<td class="noday">&nbsp;</td>' in out

    def test_formatmonth_deterministic(self):
        cal = calendar.HTMLCalendar()
        assert cal.formatmonth(2024, 1) == cal.formatmonth(2024, 1)

    def test_formatmonth_respects_firstweekday(self):
        out = calendar.HTMLCalendar(6).formatmonth(2024, 1)
        header = out.splitlines()[2]
        assert header.index("sun") < header.index("mon")


class TestHTMLCalendarYear:
    @pytest.mark.parametrize("width, month_rows", [(1, 12), (2, 6), (3, 4),
                                                   (4, 3), (6, 2), (12, 1),
                                                   (20, 1), (0, 12)])
    def test_formatyear_rows(self, width, month_rows):
        out = calendar.HTMLCalendar().formatyear(2024, width)
        # exactly one top-level cell per month
        assert out.count("<td>") == 12
        assert out.count("<td><table") == 12
        # each top-level month row ends with the final cell's closing tags
        assert out.count("</table>\n</td></tr>") == month_rows

    def test_formatyear_header(self):
        out = calendar.HTMLCalendar().formatyear(2024, width=3)
        assert ('<tr><th colspan="3" class="year">2024</th></tr>') in out
        assert out.startswith(
            '<table border="0" cellpadding="0" cellspacing="0" class="year">\n')
        assert out.endswith("</table>")

    def test_formatyear_all_months_present(self):
        out = calendar.HTMLCalendar().formatyear(2024)
        for name in MONTH_NAMES:
            assert name in out
        assert "January 2024" not in out  # months are rendered without year


class TestHTMLCalendarYearPage:
    def test_returns_bytes(self):
        page = calendar.HTMLCalendar().formatyearpage(2024)
        assert isinstance(page, bytes)

    def test_default_encoding_is_utf8(self):
        page = calendar.HTMLCalendar().formatyearpage(2024)
        assert b'encoding="utf-8"' in page
        assert b'charset=utf-8' in page
        assert page.startswith(b'<?xml version="1.0" encoding="utf-8"?>\n')

    def test_custom_encoding(self):
        page = calendar.HTMLCalendar().formatyearpage(2024, encoding="ascii")
        assert b'encoding="ascii"' in page
        assert b"<title>Calendar for 2024</title>" in page

    def test_default_title_and_css_link(self):
        page = calendar.HTMLCalendar().formatyearpage(2024)
        assert b"<title>Calendar for 2024</title>" in page
        assert b'href="calendar.css"' in page

    def test_custom_css(self):
        page = calendar.HTMLCalendar().formatyearpage(2024, css="style.css")
        assert b'href="style.css"' in page
        assert b"calendar.css" not in page

    def test_css_none_omits_link(self):
        page = calendar.HTMLCalendar().formatyearpage(2024, css=None)
        assert b"<link" not in page

    def test_html_skeleton(self):
        page = calendar.HTMLCalendar().formatyearpage(2024)
        for fragment in (b"<!DOCTYPE html", b"<html>", b"</html>", b"<head>",
                         b"</head>", b"<body>", b"</body>"):
            assert fragment in page

    def test_width_controls_year_table(self):
        page = calendar.HTMLCalendar().formatyearpage(2024, width=1)
        assert b'colspan="1" class="year"' in page

    def test_unencodable_encoding_raises_lookup_error(self):
        with pytest.raises(LookupError):
            calendar.HTMLCalendar().formatyearpage(2024,
                                                   encoding="not-an-encoding")

    def test_xmlcharrefreplace_is_used(self):
        # With an ASCII page the non-ASCII characters should be character
        # references rather than raising, if the locale ever yields any.
        page = calendar.HTMLCalendar().formatyearpage(2024, encoding="ascii")
        page.decode("ascii")


# --------------------------------------------------------------------------- #
# Locale-aware calendars
# --------------------------------------------------------------------------- #

class TestLocaleCalendars:
    def test_locale_text_calendar_is_text_calendar(self):
        assert issubclass(calendar.LocaleTextCalendar, calendar.TextCalendar)

    def test_locale_html_calendar_is_html_calendar(self):
        assert issubclass(calendar.LocaleHTMLCalendar, calendar.HTMLCalendar)

    def test_locale_text_calendar_explicit_c_locale(self):
        cal = calendar.LocaleTextCalendar(0, "C")
        assert cal.locale == "C"
        assert cal.formatmonthname(2024, 1, 20) == \
            calendar.TextCalendar().formatmonthname(2024, 1, 20)
        assert cal.formatweekday(0, 2) == "Mo"

    def test_locale_text_calendar_default_locale(self):
        cal = calendar.LocaleTextCalendar()
        assert isinstance(cal.locale, str)
        assert cal.formatmonth(2024, 1) == calendar.TextCalendar().formatmonth(2024, 1)

    def test_locale_text_calendar_firstweekday(self):
        assert calendar.LocaleTextCalendar(5, "C").firstweekday == 5

    def test_locale_html_calendar_explicit_c_locale(self):
        cal = calendar.LocaleHTMLCalendar(0, "C")
        assert cal.locale == "C"
        assert cal.formatweekday(0) == '<th class="mon">Mon</th>'
        assert cal.formatmonthname(2024, 1) == \
            calendar.HTMLCalendar().formatmonthname(2024, 1)

    def test_locale_html_calendar_default_locale(self):
        cal = calendar.LocaleHTMLCalendar()
        assert isinstance(cal.locale, str)
        assert cal.formatmonth(2024, 1) == calendar.HTMLCalendar().formatmonth(2024, 1)

    def test_locale_calendar_restores_locale_after_use(self):
        before = locale.setlocale(locale.LC_TIME, None)
        cal = calendar.LocaleTextCalendar(0, "C")
        cal.formatmonth(2024, 1)
        assert locale.setlocale(locale.LC_TIME, None) == before

    def test_get_default_locale_returns_string(self):
        assert isinstance(calendar._get_default_locale(), str)


# --------------------------------------------------------------------------- #
# Module level "old interface"
# --------------------------------------------------------------------------- #

class TestModuleLevelInterface:
    def test_default_calendar_instance(self):
        assert isinstance(calendar.c, calendar.TextCalendar)
        assert calendar.c.firstweekday == 0

    def test_firstweekday_function(self):
        assert calendar.firstweekday() == calendar.c.getfirstweekday()
        assert calendar.firstweekday() == 0

    def test_setfirstweekday_valid(self):
        for value in range(7):
            calendar.setfirstweekday(value)
            assert calendar.firstweekday() == value
            assert calendar.c.firstweekday == value

    @pytest.mark.parametrize("bad", [-1, 7, 100, -100])
    def test_setfirstweekday_invalid(self, bad):
        before = calendar.firstweekday()
        with pytest.raises(calendar.IllegalWeekdayError):
            calendar.setfirstweekday(bad)
        assert calendar.firstweekday() == before

    def test_setfirstweekday_accepts_float_within_range(self):
        # Values in [0, 6] pass the bounds check; the getter applies ``% 7``.
        calendar.setfirstweekday(1.5)
        assert calendar.firstweekday() == 1.5
        assert calendar.c.firstweekday == 1.5

    @pytest.mark.parametrize("bad", ["0", None, object()])
    def test_setfirstweekday_non_comparable_types(self, bad):
        with pytest.raises(TypeError):
            calendar.setfirstweekday(bad)

    def test_monthcalendar_alias(self):
        assert calendar.monthcalendar(2024, 1) == \
            calendar.TextCalendar().monthdayscalendar(2024, 1)

    def test_week_alias(self):
        week = list(calendar.TextCalendar().monthdays2calendar(2024, 1))[0]
        assert calendar.week(week, 2) == " 1  2  3  4  5  6  7"

    def test_weekheader_alias(self):
        assert calendar.weekheader(2) == "Mo Tu We Th Fr Sa Su"

    def test_month_alias(self):
        assert calendar.month(2024, 1) == \
            calendar.TextCalendar().formatmonth(2024, 1)

    def test_calendar_alias(self):
        assert calendar.calendar(2024) == \
            calendar.TextCalendar().formatyear(2024)

    def test_print_aliases(self, capsys):
        calendar.prweek([(1, 0)], 2)
        assert capsys.readouterr().out == " 1"
        calendar.prmonth(2024, 1)
        assert capsys.readouterr().out == calendar.month(2024, 1)
        calendar.prcal(2024)
        assert capsys.readouterr().out == calendar.calendar(2024)


# --------------------------------------------------------------------------- #
# format / formatstring / timegm
# --------------------------------------------------------------------------- #

class TestFormatString:
    def test_basic(self):
        assert calendar.formatstring(["a", "bb"], 3, 2) == " a    bb"

    def test_defaults(self):
        assert calendar.formatstring(["x"]) == "x".center(calendar._colwidth)

    def test_centers_each_column(self):
        result = calendar.formatstring(["a", "b", "c"], 5, 1)
        assert result == "  a  " + " " + "  b  " + " " + "  c  "
        assert result.index("a") == 2
        assert result.index("b") == 8
        assert result.index("c") == 14

    def test_spacing_join_width(self):
        result = calendar.formatstring(["a", "b"], 3, 4)
        assert result == " a " + " " * 4 + " b "


class TestFormatFunction:
    def test_prints_formatted_string(self, capsys):
        calendar.format(["a", "bb"], 3, 2)
        assert capsys.readouterr().out == " a    bb\n"


class TestTimegm:
    @pytest.mark.parametrize("tup, expected", [
        ((1970, 1, 1, 0, 0, 0), 0),
        ((1970, 1, 2, 0, 0, 0), 86400),
        ((1969, 12, 31, 23, 59, 59), -1),
        ((2000, 1, 1, 0, 0, 0), 946684800),
        ((2024, 3, 1, 12, 30, 45), 1709296245),
    ])
    def test_known_values(self, tup, expected):
        assert calendar.timegm(tup) == expected

    def test_matches_datetime_reference(self):
        epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
        for tup in [(1980, 6, 15, 3, 4, 5),
                    (2024, 2, 29, 23, 59, 59),
                    (2038, 1, 19, 3, 14, 7)]:
            dt = datetime.datetime(*tup, tzinfo=datetime.timezone.utc)
            assert calendar.timegm(tup) == int((dt - epoch).total_seconds())

    def test_accepts_struct_time_like_tuple(self):
        st = time.struct_time((2024, 3, 1, 12, 30, 45, 4, 61, 0))
        assert calendar.timegm(st) == calendar.timegm((2024, 3, 1, 12, 30, 45))

    def test_too_short_tuple_raises(self):
        with pytest.raises(ValueError):
            calendar.timegm((1970, 1, 1))

    def test_epoch_and_ordinal_constants(self):
        assert calendar.EPOCH == 1970
        assert calendar._EPOCH_ORD == datetime.date(1970, 1, 1).toordinal()


# --------------------------------------------------------------------------- #
# main() command line entry point
# --------------------------------------------------------------------------- #

class TestMainFunction:
    def test_text_year_default(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar().formatyear(2024)

    def test_text_month(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "2024", "2"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar().formatmonth(2024, 2)

    def test_text_custom_width_and_lines(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-w", "3", "-l", "2", "2024", "1"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar().formatmonth(2024, 1, w=3, l=2)

    def test_text_custom_spacing_and_months(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-s", "4", "-m", "4", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar().formatyear(2024, c=4, m=4)

    def test_text_first_weekday(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "-f", "6", "2024", "1"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar(6).formatmonth(2024, 1)

    def test_text_default_year_is_current(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar().formatyear(datetime.date.today().year)

    def test_text_encoding_writes_bytes(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-e", "ascii", "2024", "1"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert out == calendar.TextCalendar().formatmonth(2024, 1).encode("ascii")

    def test_text_locale_with_encoding(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-L", "C", "-e", "ascii", "2024", "1"])
        calendar.main()
        out = capsysbinary.readouterr().out.decode("ascii")
        assert out == calendar.TextCalendar().formatmonth(2024, 1)

    def test_html_year(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "-t", "html", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert out == calendar.HTMLCalendar().formatyearpage(2024)

    def test_html_custom_css(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-t", "html", "-c", "x.css", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert b'href="x.css"' in out

    def test_html_encoding(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-t", "html", "-e", "ascii", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert b'encoding="ascii"' in out

    def test_html_with_month_errors(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-t", "html", "2024", "2"])
        with pytest.raises(SystemExit) as info:
            calendar.main()
        assert info.value.code != 0

    def test_locale_without_encoding_errors(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "-L", "C", "2024"])
        with pytest.raises(SystemExit) as info:
            calendar.main()
        assert info.value.code != 0

    def test_invalid_month_raises(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "2024", "13"])
        with pytest.raises(calendar.IllegalMonthError):
            calendar.main()

    def test_invalid_type_argument_errors(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "-t", "bogus", "2024"])
        with pytest.raises(SystemExit):
            calendar.main()

    def test_accepts_explicit_args_list(self, capsysbinary):
        calendar.main(["2024", "1"])
        out = capsysbinary.readouterr().out.decode()
        assert out == calendar.TextCalendar().formatmonth(2024, 1)

    def test_html_default_year_is_current(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "-t", "html"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert out == calendar.HTMLCalendar().formatyearpage(
            datetime.date.today().year)

    def test_html_first_weekday(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv",
                            ["calendar", "-t", "html", "-f", "6", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert out == calendar.HTMLCalendar(6).formatyearpage(2024)

    def test_html_locale_uses_locale_calendar(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(
            sys, "argv",
            ["calendar", "-t", "html", "-L", "C", "-e", "ascii", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out
        expected = calendar.LocaleHTMLCalendar(
            locale=("C", "ascii")).formatyearpage(2024, encoding="ascii")
        assert out == expected

    def test_text_locale_month(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(
            sys, "argv",
            ["calendar", "-L", "C", "-e", "ascii", "2024", "2"])
        calendar.main()
        out = capsysbinary.readouterr().out
        expected = calendar.LocaleTextCalendar(
            locale=("C", "ascii")).formatmonth(2024, 2).encode("ascii")
        assert out == expected

    def test_text_year_with_encoding(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "-e", "ascii", "2024"])
        calendar.main()
        out = capsysbinary.readouterr().out
        assert out == calendar.TextCalendar().formatyear(2024).encode("ascii")

    def test_too_many_positional_arguments(self, monkeypatch, capsysbinary):
        monkeypatch.setattr(sys, "argv", ["calendar", "2024", "1", "2"])
        with pytest.raises(SystemExit):
            calendar.main()


# --------------------------------------------------------------------------- #
# Refinement pass: boundary years, degenerate widths, subclassing
# --------------------------------------------------------------------------- #

class TestBoundaryYears:
    def test_weekday_at_datetime_boundaries(self):
        # MINYEAR and MAXYEAR are inside the accepted range: no normalization.
        assert calendar.weekday(datetime.MINYEAR, 1, 1) == real_weekday(1, 1, 1)
        assert calendar.weekday(datetime.MAXYEAR, 12, 31) == \
            real_weekday(9999, 12, 31)

    @pytest.mark.parametrize("year, month, expected_day1, expected_ndays", [
        (0, 2, 1, 29),       # year 0 normalizes to 2000, a leap year
        (0, 1, 5, 31),
        (10000, 2, 1, 29),   # 10000 % 400 == 0 -> leap
    ])
    def test_monthrange_out_of_range_years(self, year, month, expected_day1,
                                           expected_ndays):
        day1, ndays = calendar.monthrange(year, month)
        assert day1 == expected_day1
        assert ndays == expected_ndays

    def test_ndays_is_plain_int(self):
        for year, month in [(2024, 2), (2023, 2), (2024, 1)]:
            _, ndays = calendar.monthrange(year, month)
            assert type(ndays) is int

    def test_itermonthdays_out_of_range_year(self):
        days = list(calendar.Calendar().itermonthdays(0, 2))
        assert len(days) % 7 == 0
        assert days.count(0) == len(days) - 29
        assert days.count(0) + sum(1 for d in days if d) == len(days)
        assert [d for d in days if d] == list(range(1, 30))

    def test_prev_and_next_month_boundaries(self):
        cal = calendar.Calendar(6)
        jan = list(cal.itermonthdays3(2024, 1))
        assert jan[0][:2] == (2023, 12)
        dec = list(cal.itermonthdays3(2024, 12))
        assert dec[-1][:2] == (2025, 1)

    def test_formatyear_supports_extreme_years(self):
        cal = calendar.TextCalendar()
        assert "10000" in cal.formatyear(10000)
        assert "-1" in cal.formatyear(-1)

    @pytest.mark.parametrize("call", [
        lambda: calendar.Calendar().yeardatescalendar(2024, 0),
        lambda: calendar.Calendar().yeardays2calendar(2024, 0),
        lambda: calendar.Calendar().yeardayscalendar(2024, 0),
    ])
    def test_zero_width_year_calendar_raises(self, call):
        with pytest.raises(ValueError):
            call()

    def test_negative_html_year_width_is_clamped(self):
        out = calendar.HTMLCalendar().formatyear(2024, -5)
        assert 'colspan="1" class="year"' in out
        assert out.count("<td>") == 12

    def test_december_and_january_iterweekdays_wrap(self):
        assert calendar.Calendar(6).itermonthdays2(2024, 12) is not None
        first = next(calendar.Calendar(6).itermonthdays4(2024, 12))
        assert first[3] == 6


class TestCustomSubclassBehavior:
    def test_html_subclass_css_customization(self):
        class Custom(calendar.HTMLCalendar):
            cssclasses = ["a", "b", "c", "d", "e", "f", "g"]
            cssclasses_weekday_head = ["h0", "h1", "h2", "h3", "h4", "h5", "h6"]
            cssclass_noday = "blank"
            cssclass_month_head = "mhead"
            cssclass_year_head = "yhead"

        cal = Custom()
        assert cal.formatday(0, 0) == '<td class="blank">&nbsp;</td>'
        assert cal.formatday(3, 4) == '<td class="e">3</td>'
        assert cal.formatweekday(2) == '<th class="h2">Wed</th>'
        assert cal.formatmonthname(2024, 1) == \
            '<tr><th colspan="7" class="mhead">January 2024</th></tr>'
        assert 'class="yhead"' in cal.formatyear(2024)
        assert 'class="mhead"' in cal.formatmonth(2024, 1)

    def test_text_subclass_can_override_formatday(self):
        class Stars(calendar.TextCalendar):
            def formatday(self, day, weekday, width):
                return ("*" if day else " ").center(width)

        assert Stars().formatweek([(1, 0), (0, 1)], 1) == "*  "


class TestLocaleErrorPaths:
    def test_locale_text_calendar_invalid_locale(self):
        cal = calendar.LocaleTextCalendar(0, "bogus_locale_xyz")
        with pytest.raises(locale.Error):
            cal.formatmonthname(2024, 1, 20)
        with pytest.raises(locale.Error):
            cal.formatweekday(0, 2)

    def test_locale_html_calendar_invalid_locale(self):
        cal = calendar.LocaleHTMLCalendar(0, "bogus_locale_xyz")
        with pytest.raises(locale.Error):
            cal.formatmonthname(2024, 1)
        with pytest.raises(locale.Error):
            cal.formatweekday(0)

    def test_enter_returns_none(self):
        ctx = calendar.different_locale("C")
        assert ctx.__enter__() is None
        ctx.__exit__(None, None, None)


class TestFormatDefaults:
    def test_formatstring_defaults(self):
        cols = ["a", "b"]
        expected = ("a".center(calendar._colwidth) + " " * calendar._spacing
                    + "b".center(calendar._colwidth))
        assert calendar.formatstring(cols) == expected

    def test_format_uses_defaults_and_prints_newline(self, capsys):
        calendar.format(["a", "b"])
        captured = capsys.readouterr()
        assert captured.out == calendar.formatstring(["a", "b"]) + "\n"

    def test_colwidth_and_spacing_values(self):
        assert calendar._colwidth == 20
        assert calendar._spacing == 6

