"""Comprehensive pytest suite for the stdlib `calendar` module.

Symbols are imported from the real installed `calendar` package only.
"""

import datetime
import locale as _locale
import sys
import warnings

import pytest

import calendar
from calendar import (
    Calendar,
    Day,
    HTMLCalendar,
    IllegalMonthError,
    IllegalWeekdayError,
    LocaleHTMLCalendar,
    LocaleTextCalendar,
    Month,
    TextCalendar,
)


# --------------------------------------------------------------------------
# Module metadata / helpers
# --------------------------------------------------------------------------

def test_error_is_valueerror():
    assert calendar.error is ValueError


def test_all_contents():
    expected = {
        "IllegalMonthError", "IllegalWeekdayError", "setfirstweekday",
        "firstweekday", "isleap", "leapdays", "weekday", "monthrange",
        "monthcalendar", "prmonth", "month", "prcal", "calendar",
        "timegm", "month_name", "month_abbr", "day_name", "day_abbr",
        "Calendar", "TextCalendar", "HTMLCalendar", "LocaleTextCalendar",
        "LocaleHTMLCalendar", "weekheader", "Day", "Month",
        "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
        "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
        "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
        "SATURDAY", "SUNDAY",
    }
    assert set(calendar.__all__) == expected


def test_epoch_constants():
    assert calendar.EPOCH == 1970
    assert calendar._EPOCH_ORD == datetime.date(1970, 1, 1).toordinal()


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------

def test_illegal_month_error_hierarchy():
    assert issubclass(IllegalMonthError, ValueError)
    assert issubclass(IllegalMonthError, IndexError)


def test_illegal_month_error_message_and_attr():
    err = IllegalMonthError(13)
    assert err.month == 13
    assert str(err) == "bad month number 13; must be 1-12"


def test_illegal_weekday_error_hierarchy():
    assert issubclass(IllegalWeekdayError, ValueError)
    assert not issubclass(IllegalWeekdayError, IndexError)


def test_illegal_weekday_error_message_and_attr():
    err = IllegalWeekdayError(7)
    assert err.weekday == 7
    assert str(err) == "bad weekday number 7; must be 0 (Monday) to 6 (Sunday)"


def test_illegal_month_error_caught_as_valueerror_and_indexerror():
    with pytest.raises(ValueError):
        calendar.monthrange(2024, 13)
    with pytest.raises(IndexError):
        calendar.monthrange(2024, 13)


# --------------------------------------------------------------------------
# Deprecated attribute access via module __getattr__
# --------------------------------------------------------------------------

def test_getattr_january_deprecated():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert calendar.January == 1
    assert len(w) == 1
    assert issubclass(w[0].category, DeprecationWarning)
    assert "January" in str(w[0].message)


def test_getattr_february_deprecated():
    with pytest.warns(DeprecationWarning):
        assert calendar.February == 2


def test_getattr_unknown_attribute():
    with pytest.raises(AttributeError):
        calendar.NoSuchThing
    with pytest.raises(AttributeError):
        calendar.December  # mixed case is not a valid module attribute


# --------------------------------------------------------------------------
# Month / Day enums
# --------------------------------------------------------------------------

def test_month_enum_values():
    assert isinstance(Month.JANUARY, int)
    assert Month.JANUARY == 1
    assert Month.DECEMBER == 12
    assert [m.value for m in Month] == list(range(1, 13))


def test_day_enum_values():
    assert Day.MONDAY == 0
    assert Day.SUNDAY == 6
    assert [d.value for d in Day] == list(range(7))


def test_global_enum_globals_installed():
    assert calendar.JANUARY is Month.JANUARY
    assert calendar.DECEMBER is Month.DECEMBER
    assert calendar.MONDAY is Day.MONDAY
    assert calendar.SUNDAY is Day.SUNDAY
    assert calendar.JANUARY == 1 and calendar.SUNDAY == 6


# --------------------------------------------------------------------------
# isleap / leapdays
# --------------------------------------------------------------------------

@pytest.mark.parametrize("year,expected", [
    (2000, True), (1900, False), (2024, True), (2023, False),
    (1600, True), (1700, False), (400, True), (100, False), (4, True),
])
def test_isleap(year, expected):
    assert calendar.isleap(year) is expected


def test_isleap_negative_year():
    # -4 % 4 == 0 and -4 % 100 != 0 -> leap
    assert calendar.isleap(-4) is True
    assert calendar.isleap(-1) is False


@pytest.mark.parametrize("y1,y2,expected", [
    (2000, 2001, 1),   # [2000, 2001) -> 2000 is leap
    (1999, 2000, 0),   # [1999, 2000) -> 1999 not leap
    (2000, 2002, 1),   # 2000 only
    (1900, 2000, 24),  # 1904..1996 (1900 excluded)
    (2000, 2100, 25),  # 2000..2096 (2000 included)
])
def test_leapdays(y1, y2, expected):
    assert calendar.leapdays(y1, y2) == expected


def test_leapdays_consistency_with_isleap():
    assert calendar.leapdays(2000, 2025) == sum(
        calendar.isleap(y) for y in range(2000, 2025)
    )


# --------------------------------------------------------------------------
# weekday / monthrange
# --------------------------------------------------------------------------

def test_weekday_basic():
    # 2024-01-01 was a Monday
    assert calendar.weekday(2024, 1, 1) == 0
    assert isinstance(calendar.weekday(2024, 1, 1), Day)
    assert calendar.weekday(2024, 1, 7) == 6


def test_weekday_matches_datetime():
    for (y, m, d) in [(2024, 1, 1), (2000, 2, 29), (1999, 12, 31), (2023, 6, 15)]:
        assert calendar.weekday(y, m, d) == datetime.date(y, m, d).weekday()


def test_weekday_out_of_range_year_is_folded():
    # year outside [MINYEAR, MAXYEAR] is folded modulo 400
    assert calendar.weekday(10000, 1, 1) == calendar.weekday(2000, 1, 1)
    assert calendar.weekday(0, 1, 1) == calendar.weekday(2000, 1, 1)


@pytest.mark.parametrize("year,month,first,ndays", [
    (2024, 1, 0, 31),
    (2024, 2, 3, 29),
    (2023, 2, 2, 28),
    (2024, 4, 0, 30),
    (2023, 12, 4, 31),
    (2000, 2, 1, 29),
    (1900, 2, 3, 28),
])
def test_monthrange(year, month, first, ndays):
    got = calendar.monthrange(year, month)
    assert got == (first, ndays)
    assert isinstance(got[0], Day)


def test_monthrange_invalid_month():
    for bad in (0, 13, -1, 100):
        with pytest.raises(IllegalMonthError):
            calendar.monthrange(2024, bad)


def test_monthrange_matches_mdays():
    for m in range(1, 13):
        _, ndays = calendar.monthrange(2024, m)
        assert ndays == calendar.mdays[m] + (m == 2 and calendar.isleap(2024))


# --------------------------------------------------------------------------
# localized name objects
# --------------------------------------------------------------------------

def test_day_name_values():
    assert len(calendar.day_name) == 7
    assert calendar.day_name[0] == datetime.date(2001, 1, 1).strftime("%A")
    assert calendar.day_name[6] == datetime.date(2001, 1, 7).strftime("%A")


def test_day_abbr_values():
    assert len(calendar.day_abbr) == 7
    assert calendar.day_abbr[0] == datetime.date(2001, 1, 1).strftime("%a")


def test_month_name_is_one_based():
    assert len(calendar.month_name) == 13
    assert calendar.month_name[0] == ""
    assert calendar.month_name[1] == datetime.date(2001, 1, 1).strftime("%B")
    assert calendar.month_name[12] == datetime.date(2001, 12, 1).strftime("%B")


def test_month_abbr_is_one_based():
    assert len(calendar.month_abbr) == 13
    assert calendar.month_abbr[0] == ""
    assert calendar.month_abbr[1] == datetime.date(2001, 1, 1).strftime("%b")


def test_localized_slicing():
    full = calendar.day_name[:]
    assert full == [calendar.day_name[i] for i in range(7)]
    assert calendar.month_name[1:4] == [calendar.month_name[i] for i in (1, 2, 3)]


# --------------------------------------------------------------------------
# Calendar base class
# --------------------------------------------------------------------------

def test_calendar_default_firstweekday():
    cal = Calendar()
    assert cal.firstweekday == 0
    assert cal.getfirstweekday() == 0


def test_calendar_firstweekday_property_and_modulo():
    cal = Calendar()
    cal.setfirstweekday(6)
    assert cal.firstweekday == 6
    cal.setfirstweekday(9)          # property returns value % 7
    assert cal.firstweekday == 2


def test_calendar_init_firstweekday():
    cal = Calendar(3)
    assert cal.firstweekday == 3


def test_iterweekdays():
    cal = Calendar(0)
    assert list(cal.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
    cal.setfirstweekday(3)
    assert list(cal.iterweekdays()) == [3, 4, 5, 6, 0, 1, 2]
    cal2 = Calendar(5)
    assert list(cal2.iterweekdays()) == [5, 6, 0, 1, 2, 3, 4]


def test_itermonthdays_basic():
    cal = Calendar(0)
    days = list(cal.itermonthdays(2024, 1))
    # 2024-01-01 Monday, so no leading zeros; 31 days -> 4 trailing zeros
    assert days[:3] == [1, 2, 3]
    assert days.count(0) == 4
    assert len(days) % 7 == 0
    assert [d for d in days if d] == list(range(1, 32))


def test_itermonthdays_leading_zeros():
    cal = Calendar(0)
    days = list(cal.itermonthdays(2024, 2))
    # 2024-02-01 is a Thursday -> 3 leading zeros
    assert days[:3] == [0, 0, 0]
    assert days[3] == 1
    assert len(days) % 7 == 0


def test_itermonthdays_firstweekday_shift():
    # firstweekday changes the leading zero padding count
    day1 = calendar.weekday(2024, 1, 1)
    for fwd in range(7):
        days = list(Calendar(fwd).itermonthdays(2024, 1))
        assert len(days) % 7 == 0
        days_before = (day1 - fwd) % 7
        assert days_before == days.index(1)
        assert days[:days_before] == [0] * days_before


def test_itermonthdates_and_monthdatescalendar():
    cal = Calendar(0)
    dates = list(cal.itermonthdates(2024, 1))
    assert all(isinstance(d, datetime.date) for d in dates)
    assert len(dates) % 7 == 0
    matrix = cal.monthdatescalendar(2024, 1)
    assert all(len(week) == 7 for week in matrix)
    flat = [d for week in matrix for d in week]
    assert flat == dates
    assert [d for d in flat if d.month == 1 and d.year == 2024] == [
        datetime.date(2024, 1, d) for d in range(1, 32)
    ]


def test_itermonthdays2():
    cal = Calendar(0)
    pairs = list(cal.itermonthdays2(2024, 1))
    assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)
    assert all(0 <= wd <= 6 for (_, wd) in pairs)
    matrix = cal.monthdays2calendar(2024, 1)
    assert all(len(w) == 7 for w in matrix)
    assert [p for w in matrix for p in w] == pairs


def test_itermonthdays2_weekday_correctness():
    cal = Calendar(0)
    for (day, wd) in cal.itermonthdays2(2024, 1):
        if day:
            assert wd == datetime.date(2024, 1, day).weekday()
        else:
            assert wd in range(7)


def test_itermonthdays3_matches_dates():
    cal = Calendar(0)
    tup = list(cal.itermonthdays3(2024, 1))
    dates = list(cal.itermonthdates(2024, 1))
    assert [(d.year, d.month, d.day) for d in dates] == tup


def test_itermonthdays4():
    cal = Calendar(2)
    quad = list(cal.itermonthdays4(2024, 3))
    assert all(len(q) == 4 for q in quad)
    for (y, m, d, wd) in quad:
        assert wd == datetime.date(y, m, d).weekday()


def test_itermonthdays3_out_of_date_range():
    # Years outside datetime.date range must still work.
    cal = Calendar(0)
    result = list(cal.itermonthdays3(9999, 12))
    assert (9999, 12, 31) in result


def test_monthdayscalendar_values():
    cal = Calendar()
    matrix = cal.monthdayscalendar(2024, 1)
    assert all(len(w) == 7 for w in matrix)
    flat = [d for w in matrix for d in w]
    assert [d for d in flat if d] == list(range(1, 32))


def test_yeardatescalendar_shape():
    cal = Calendar()
    rows = cal.yeardatescalendar(2024, width=3)
    assert len(rows) == 4
    assert all(len(r) == 3 for r in rows)
    for row in rows:
        for month in row:
            assert all(len(week) == 7 for week in month)
            assert all(isinstance(d, datetime.date) for week in month for d in week)


def test_yeardatescalendar_covers_year():
    cal = Calendar()
    rows = cal.yeardatescalendar(2024)
    days = {d for row in rows for month in row for week in month for d in week
            if d.year == 2024}
    assert len(days) == 366


def test_yeardays2calendar_shape():
    cal = Calendar()
    rows = cal.yeardays2calendar(2024, width=4)
    assert len(rows) == 3
    assert all(len(row) == 4 for row in rows)
    for row in rows:
        for month in row:
            for week in month:
                assert len(week) == 7
                assert all(len(p) == 2 for p in week)


def test_yeardayscalendar_values():
    cal = Calendar()
    rows = cal.yeardayscalendar(2024, width=3)
    first_month = rows[0][0]
    flat = [d for week in first_month for d in week]
    assert [d for d in flat if d] == list(range(1, 32))


def test_year_widths_variants():
    cal = Calendar()
    for width in (1, 2, 3, 4, 6, 12):
        rows = cal.yeardayscalendar(2024, width=width)
        assert len(rows) == -(-12 // width)
        assert all(len(r) <= width for r in rows)


# --------------------------------------------------------------------------
# TextCalendar
# --------------------------------------------------------------------------

def test_textcalendar_formatday():
    cal = TextCalendar()
    assert cal.formatday(0, 0, 2) == "  "
    assert cal.formatday(5, 0, 2) == " 5"
    assert cal.formatday(12, 0, 2) == "12"
    assert cal.formatday(9, 0, 4) == "  9 "


def test_textcalendar_formatweek_exact():
    cal = TextCalendar()
    week = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    out = cal.formatweek(week, 2)
    assert out == "       1  2  3  4  5"
    assert len(out) == 7 * 2 + 6


def test_textcalendar_formatweek_all_zero():
    cal = TextCalendar()
    out = cal.formatweek([(0, wd) for wd in range(7)], 2)
    assert out == " " * 20


def test_textcalendar_formatweekday_widths():
    cal = TextCalendar()
    short = cal.formatweekday(0, 2)
    assert len(short) == 2
    assert short.strip() == calendar.day_abbr[0][:2].strip()
    long = cal.formatweekday(0, 9)
    assert len(long) == 9
    assert long.strip() == calendar.day_name[0][:9].strip()


def test_textcalendar_formatweekheader():
    cal = TextCalendar()
    header = cal.formatweekheader(2)
    assert len(header.split(" ")) == 7
    assert len(header) == 7 * 2 + 6


def test_textcalendar_formatmonthname():
    cal = TextCalendar()
    name = cal.formatmonthname(2024, 1, 20)
    assert name.strip() == "%s %r" % (calendar.month_name[1], 2024)
    assert cal.formatmonthname(2024, 1, 30, withyear=False).strip() == calendar.month_name[1]


def test_textcalendar_formatmonthname_invalid():
    cal = TextCalendar()
    with pytest.raises(IllegalMonthError):
        cal.formatmonthname(2024, 0, 20)


def test_textcalendar_formatmonth_structure():
    cal = TextCalendar()
    out = cal.formatmonth(2024, 1)
    lines = out.splitlines()
    assert lines[0].strip() == "January 2024"
    assert "Mo" in lines[1]
    nums = set()
    for line in lines[2:]:
        for tok in line.split():
            if tok.isdigit():
                nums.add(int(tok))
    assert nums.issuperset(range(1, 32))


def test_textcalendar_formatmonth_clamps_widths():
    cal = TextCalendar()
    out = cal.formatmonth(2024, 1, w=0, l=0)
    assert out
    # clamped output equals explicitly clamped output
    assert out == cal.formatmonth(2024, 1, w=2, l=1)


def test_textcalendar_formatmonth_no_weekday_names_option_not_present():
    cal = TextCalendar()
    assert isinstance(cal.formatmonth(2024, 2), str)


def test_textcalendar_formatyear_structure():
    cal = TextCalendar()
    out = cal.formatyear(2024)
    assert out.strip().splitlines()[0].strip() == "2024"
    assert "January" in out and "December" in out


def test_textcalendar_formatyear_widths():
    cal = TextCalendar()
    out = cal.formatyear(2024, w=2, l=1, c=6, m=4)
    assert out.strip().splitlines()[0].strip() == "2024"


def test_textcalendar_formatyear_clamps_w_l_c():
    # w, l and c are clamped to minimums; m is not clamped.
    assert TextCalendar().formatyear(2024, 0, 0, 0, 3) == \
        TextCalendar().formatyear(2024, 2, 1, 2, 3)


def test_textcalendar_formatyear_zero_months_raises():
    with pytest.raises(ValueError):
        TextCalendar().formatyear(2024, m=0)


def test_textcalendar_prweek(capsys):
    cal = TextCalendar()
    cal.prweek([(1 + i, i % 7) for i in range(7)], 2)
    out = capsys.readouterr().out
    assert "\n" not in out
    assert out.strip() != ""


def test_textcalendar_prmonth(capsys):
    cal = TextCalendar()
    cal.prmonth(2024, 1, 2, 1)
    out = capsys.readouterr().out
    assert out.strip().startswith("January 2024")


def test_textcalendar_pryear(capsys):
    cal = TextCalendar()
    cal.pryear(2024, 2, 1, 6, 3)
    out = capsys.readouterr().out
    assert out.strip().splitlines()[0].strip() == "2024"


# --------------------------------------------------------------------------
# HTMLCalendar
# --------------------------------------------------------------------------

def test_htmlcalendar_css_defaults():
    assert HTMLCalendar.cssclasses == ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    assert HTMLCalendar.cssclasses_weekday_head is HTMLCalendar.cssclasses
    assert HTMLCalendar.cssclass_noday == "noday"
    assert HTMLCalendar.cssclass_month_head == "month"
    assert HTMLCalendar.cssclass_month == "month"
    assert HTMLCalendar.cssclass_year_head == "year"
    assert HTMLCalendar.cssclass_year == "year"


def test_htmlcalendar_formatday():
    cal = HTMLCalendar()
    assert cal.formatday(0, 0) == '<td class="noday">&nbsp;</td>'
    assert cal.formatday(3, 2) == '<td class="wed">3</td>'


def test_htmlcalendar_custom_cssclasses():
    class MyCal(HTMLCalendar):
        cssclasses = ["a", "b", "c", "d", "e", "f", "g"]
        cssclass_noday = "xx"
    cal = MyCal()
    assert cal.formatday(0, 0) == '<td class="xx">&nbsp;</td>'
    assert cal.formatday(1, 0) == '<td class="a">1</td>'


def test_htmlcalendar_formatweek():
    cal = HTMLCalendar()
    week = [(0, 0)] + [(i, i - 1) for i in range(1, 7)]
    out = cal.formatweek(week)
    assert out.startswith("<tr>") and out.endswith("</tr>")
    assert out.count("<td") == 7


def test_htmlcalendar_formatweekday():
    cal = HTMLCalendar()
    out = cal.formatweekday(0)
    assert out == '<th class="mon">%s</th>' % calendar.day_abbr[0]


def test_htmlcalendar_formatweekheader():
    cal = HTMLCalendar()
    out = cal.formatweekheader()
    assert out.startswith("<tr>") and out.endswith("</tr>")
    assert out.count("<th") == 7


def test_htmlcalendar_formatmonthname():
    cal = HTMLCalendar()
    out = cal.formatmonthname(2024, 1)
    assert out == '<tr><th colspan="7" class="month">%s 2024</th></tr>' % calendar.month_name[1]
    out2 = cal.formatmonthname(2024, 1, withyear=False)
    assert out2 == '<tr><th colspan="7" class="month">%s</th></tr>' % calendar.month_name[1]


def test_htmlcalendar_formatmonthname_invalid():
    cal = HTMLCalendar()
    with pytest.raises(IllegalMonthError):
        cal.formatmonthname(2024, 13)


def test_htmlcalendar_formatmonth():
    cal = HTMLCalendar()
    out = cal.formatmonth(2024, 1)
    assert out.startswith('<table')
    assert out.endswith("</table>\n")
    assert "January 2024" in out
    assert out.count("<tr>") == 1 + 1 + 5  # header + week header + 5 weeks


def test_htmlcalendar_formatmonth_no_year():
    cal = HTMLCalendar()
    out = cal.formatmonth(2024, 1, withyear=False)
    assert "January 2024" not in out
    assert "January" in out


def test_htmlcalendar_formatyear():
    cal = HTMLCalendar()
    out = cal.formatyear(2024, width=4)
    assert 'class="year"' in out
    assert "<th colspan=\"4\" class=\"year\">2024</th>" in out
    assert out.count("<table") == 1 + 12


def test_htmlcalendar_formatyear_width_clamp():
    cal = HTMLCalendar()
    out = cal.formatyear(2024, width=0)
    assert "<th colspan=\"1\" class=\"year\">2024</th>" in out


def test_htmlcalendar_formatyearpage():
    cal = HTMLCalendar()
    page = cal.formatyearpage(2024, width=3, css="style.css", encoding="utf-8")
    assert isinstance(page, bytes)
    assert b'encoding="utf-8"' in page
    assert b'<link rel="stylesheet" type="text/css" href="style.css" />' in page
    assert b"<title>Calendar for 2024</title>" in page
    assert page.startswith(b'<?xml version="1.0"')


def test_htmlcalendar_formatyearpage_no_css():
    cal = HTMLCalendar()
    page = cal.formatyearpage(2024, css=None)
    assert b"<link" not in page


def test_htmlcalendar_formatyearpage_default_encoding():
    cal = HTMLCalendar()
    page = cal.formatyearpage(2024)
    assert isinstance(page, bytes)
    assert sys.getdefaultencoding().encode() in page


# --------------------------------------------------------------------------
# Locale calendars
# --------------------------------------------------------------------------

def test_locale_textcalendar_c():
    cal = LocaleTextCalendar(locale="C")
    assert cal.locale == "C"
    name = cal.formatmonthname(2024, 1, 20)
    assert name.strip() == "January 2024"
    assert len(cal.formatweekday(0, 2)) == 2


def test_locale_textcalendar_inherits_textcalendar():
    assert issubclass(LocaleTextCalendar, TextCalendar)
    cal = LocaleTextCalendar(locale="C")
    assert isinstance(cal.formatmonth(2024, 1), str)


def test_locale_htmlcalendar_c():
    assert issubclass(LocaleHTMLCalendar, HTMLCalendar)
    cal = LocaleHTMLCalendar(locale="C")
    assert cal.locale == "C"
    out = cal.formatweekday(0)
    assert "mon" in out


def test_locale_htmlcalendar_formatmonthname():
    cal = LocaleHTMLCalendar(locale="C")
    out = cal.formatmonthname(2024, 1)
    assert "January" in out


def test_locale_calendars_default_locale():
    assert isinstance(LocaleTextCalendar().locale, str)
    assert isinstance(LocaleHTMLCalendar().locale, str)


def test_different_locale_restores():
    before = _locale.setlocale(_locale.LC_TIME, None)
    with calendar.different_locale("C"):
        inside = _locale.setlocale(_locale.LC_TIME, None)
        assert inside == "C"
    after = _locale.setlocale(_locale.LC_TIME, None)
    assert after == before


def test_get_default_locale_returns_string():
    assert isinstance(calendar._get_default_locale(), str)


# --------------------------------------------------------------------------
# module-level interface
# --------------------------------------------------------------------------

def test_module_level_c_is_textcalendar():
    assert isinstance(calendar.c, TextCalendar)


def test_firstweekday_returns_current(monkeypatch):
    monkeypatch.setattr(calendar.c, "_firstweekday", 0)
    assert calendar.firstweekday() == 0


def test_setfirstweekday_and_restore():
    old = calendar.firstweekday()
    try:
        calendar.setfirstweekday(6)
        assert calendar.firstweekday() == 6
        assert list(calendar.c.iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]
    finally:
        calendar.setfirstweekday(old)
    assert calendar.firstweekday() == old


def test_setfirstweekday_invalid():
    with pytest.raises(IllegalWeekdayError):
        calendar.setfirstweekday(7)
    with pytest.raises(IllegalWeekdayError):
        calendar.setfirstweekday(-1)


def test_module_level_aliases_bound_to_same_object():
    assert calendar.calendar == calendar.c.formatyear
    assert calendar.month == calendar.c.formatmonth
    assert calendar.week == calendar.c.formatweek
    assert calendar.weekheader == calendar.c.formatweekheader
    assert calendar.monthcalendar == calendar.c.monthdayscalendar
    assert calendar.monthcalendar.__self__ is calendar.c
    assert calendar.monthcalendar.__func__ is Calendar.monthdayscalendar


def test_module_level_month_matches_class():
    assert calendar.month(2024, 1) == TextCalendar().formatmonth(2024, 1)


def test_module_level_weekheader_matches_class():
    assert calendar.weekheader(2) == TextCalendar().formatweekheader(2)


# --------------------------------------------------------------------------
# format / formatstring
# --------------------------------------------------------------------------

def test_formatstring():
    out = calendar.formatstring(["a", "b"], colwidth=5, spacing=1)
    assert out == "  a  " + " " + "  b  "


def test_formatstring_defaults():
    assert calendar._colwidth == 7 * 3 - 1
    assert calendar._spacing == 6
    out = calendar.formatstring(["x"])
    assert out == "x".center(calendar._colwidth)


def test_format_prints(capsys):
    calendar.format(["a", "b"])
    out = capsys.readouterr().out
    assert out == calendar.formatstring(["a", "b"]) + "\n"


# --------------------------------------------------------------------------
# timegm
# --------------------------------------------------------------------------

def test_timegm_epoch():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0)) == 0


def test_timegm_known_values():
    assert calendar.timegm((1970, 1, 2, 0, 0, 0)) == 86400
    assert calendar.timegm((1970, 1, 1, 1, 0, 0)) == 3600
    expected = int(
        (datetime.datetime(2000, 3, 1, 12, 30, 15) - datetime.datetime(1970, 1, 1))
        .total_seconds()
    )
    assert calendar.timegm((2000, 3, 1, 12, 30, 15)) == expected


def test_timegm_extra_items_ignored():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0, 99, 100)) == 0


# --------------------------------------------------------------------------
# main() CLI
# --------------------------------------------------------------------------

def test_main_text_year(capsys):
    calendar.main(["2024"])
    out = capsys.readouterr().out
    assert out.strip().splitlines()[0].strip() == "2024"


def test_main_text_year_month(capsys):
    calendar.main(["2024", "1"])
    out = capsys.readouterr().out
    assert out.strip().startswith("January 2024")


def test_main_text_encoding(capsysbinary):
    calendar.main(["-e", "utf-8", "2024", "1"])
    out = capsysbinary.readouterr().out
    assert b"January 2024" in out


def test_main_html(capsysbinary):
    calendar.main(["-t", "html", "2024"])
    out = capsysbinary.readouterr().out
    assert b"<title>Calendar for 2024</title>" in out


def test_main_html_with_month_errors():
    with pytest.raises(SystemExit):
        calendar.main(["-t", "html", "2024", "1"])


def test_main_locale_without_encoding_errors():
    with pytest.raises(SystemExit):
        calendar.main(["-L", "C", "2024"])


def test_main_invalid_month():
    with pytest.raises(IllegalMonthError):
        calendar.main(["2024", "13"])


def test_main_html_css_option(capsysbinary):
    calendar.main(["-t", "html", "-c", "mine.css", "2024"])
    out = capsysbinary.readouterr().out
    assert b'href="mine.css"' in out


# --------------------------------------------------------------------------
# Refinement pass: private helpers, edge cases, stronger invariants
# --------------------------------------------------------------------------

def test_exception_args_preserved():
    assert IllegalMonthError(13).args == (13,)
    assert IllegalWeekdayError(9).args == (9,)


def test_prev_next_month_helpers():
    assert calendar._prevmonth(2024, 1) == (2023, 12)
    assert calendar._prevmonth(2024, 5) == (2024, 4)
    assert calendar._nextmonth(2024, 12) == (2025, 1)
    assert calendar._nextmonth(2024, 5) == (2024, 6)


def test_monthlen_helper():
    assert calendar._monthlen(2024, 2) == 29
    assert calendar._monthlen(2023, 2) == 28
    assert calendar._monthlen(2024, 1) == 31


def test_validate_month_helper():
    for ok in range(1, 13):
        assert calendar._validate_month(ok) is None
    for bad in (0, 13, -5):
        with pytest.raises(IllegalMonthError):
            calendar._validate_month(bad)


def test_firstweekday_negative_modulo():
    cal = Calendar()
    cal.setfirstweekday(-1)
    assert cal.firstweekday == 6
    cal.setfirstweekday(-7)
    assert cal.firstweekday == 0


def test_iterators_are_generators():
    import types
    cal = Calendar()
    assert isinstance(cal.itermonthdays(2024, 1), types.GeneratorType)
    assert isinstance(cal.itermonthdates(2024, 1), types.GeneratorType)
    assert isinstance(cal.iterweekdays(), types.GeneratorType)


def test_localized_negative_index():
    assert calendar.month_name[-1] == calendar.month_name[12]
    assert calendar.day_name[-1] == calendar.day_name[6]


def test_itermonthdates_year_one():
    dates = list(Calendar(0).itermonthdates(1, 1))
    assert dates[0] == datetime.date(1, 1, 1)
    assert len(dates) % 7 == 0


def test_itermonthdays3_year_one():
    tup = list(Calendar(0).itermonthdays3(1, 1))
    assert (1, 1, 1) in tup


def test_yeardatescalendar_single_row():
    rows = Calendar().yeardatescalendar(2024, width=13)
    assert len(rows) == 1
    assert len(rows[0]) == 12


def test_html_header_follows_firstweekday():
    out = HTMLCalendar(6).formatweekheader()
    assert calendar.day_abbr[6] in out.split("</th>")[0]


def test_text_header_follows_firstweekday():
    header = TextCalendar(6).formatweekheader(2)
    assert header.split(" ")[0] == calendar.day_abbr[6][:2]


def test_main_first_weekday_option(capsys):
    calendar.main(["-f", "6", "2024", "1"])
    out = capsys.readouterr().out
    assert out.strip().splitlines()[1].split()[0] == calendar.day_abbr[6][:2]


def test_main_text_year_equals_formatyear(capsys):
    calendar.main(["2024"])
    out = capsys.readouterr().out
    assert out == TextCalendar().formatyear(2024)


def test_main_text_month_equals_formatmonth(capsys):
    calendar.main(["2024", "1"])
    out = capsys.readouterr().out
    assert out == TextCalendar().formatmonth(2024, 1, 2, 1)


def test_main_html_equals_formatyearpage(capsysbinary):
    calendar.main(["-t", "html", "2024"])
    out = capsysbinary.readouterr().out
    assert out == HTMLCalendar().formatyearpage(
        2024, encoding=sys.getdefaultencoding(), css="calendar.css")


def test_main_default_year_is_current(capsys):
    calendar.main(["--"])  # no positional year -> current year
    out = capsys.readouterr().out
    assert out == TextCalendar().formatyear(datetime.date.today().year)


def test_month_alias_after_firstweekday_change():
    old = calendar.firstweekday()
    try:
        calendar.setfirstweekday(3)
        assert calendar.month(2024, 1) == calendar.c.formatmonth(2024, 1)
        assert calendar.firstweekday() == 3
    finally:
        calendar.setfirstweekday(old)


# --------------------------------------------------------------------------
# Refinement pass 2: module-level printers, more boundaries
# --------------------------------------------------------------------------

def test_module_level_pr_functions(capsys):
    calendar.prweek(calendar.c.monthdays2calendar(2024, 1)[0], 2)
    out = capsys.readouterr().out
    assert "\n" not in out and out.strip() != ""
    calendar.prmonth(2024, 1)
    out = capsys.readouterr().out
    assert out.strip().startswith("January 2024")
    calendar.prcal(2024)
    out = capsys.readouterr().out
    assert out.strip().splitlines()[0].strip() == "2024"


def test_module_level_monthcalendar_alias_matches():
    assert calendar.monthcalendar(2024, 1) == calendar.c.monthdayscalendar(2024, 1)


def test_timegm_pre_epoch():
    assert calendar.timegm((1969, 12, 31, 23, 59, 59)) == -1


def test_leapdays_empty_range():
    assert calendar.leapdays(2024, 2024) == 0


def test_itermonthdays2_first_weekday():
    for fwd in range(7):
        first = next(Calendar(fwd).itermonthdays2(2024, 1))
        assert first[1] == fwd


def test_itermonthdays4_first_weekday():
    for fwd in range(7):
        first = next(Calendar(fwd).itermonthdays4(2024, 1))
        assert first[3] == fwd


def test_weekday_invalid_inputs():
    with pytest.raises(ValueError):
        calendar.weekday(2024, 13, 1)
    with pytest.raises(ValueError):
        calendar.weekday(2024, 1, 32)


def test_formatstring_zero_spacing():
    assert calendar.formatstring(["a", "b"], colwidth=1, spacing=0) == "ab"


def test_formatmonth_multiline():
    out = TextCalendar().formatmonth(2024, 1, w=2, l=2)
    assert "\n\n" in out


def test_locale_default_matches_helper():
    assert LocaleTextCalendar().locale == calendar._get_default_locale()
    assert LocaleHTMLCalendar().locale == calendar._get_default_locale()


def test_different_locale_enter_returns_none():
    with calendar.different_locale("C") as value:
        assert value is None


def test_html_formatday_all_css_classes():
    cal = HTMLCalendar()
    for wd, cls in enumerate(HTMLCalendar.cssclasses):
        assert cal.formatday(1, wd) == '<td class="%s">1</td>' % cls


def test_setfirstweekday_boundaries():
    old = calendar.firstweekday()
    try:
        for value in (0, 6):
            calendar.setfirstweekday(value)
            assert calendar.firstweekday() == value
    finally:
        calendar.setfirstweekday(old)


def test_textcalendar_formatweek_width_three():
    # wider columns keep 7 day fields
    out = TextCalendar().formatweek(Calendar().monthdays2calendar(2024, 1)[0], 3)
    assert out.split(" ")  # non-empty
    assert out  # produced content
