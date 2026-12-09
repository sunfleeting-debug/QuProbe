import datetime
import io
import sys
import warnings
import pytest

import calendar
from calendar import (
    IllegalMonthError,
    IllegalWeekdayError,
    setfirstweekday,
    firstweekday,
    isleap,
    leapdays,
    weekday,
    monthrange,
    monthcalendar,
    prmonth,
    month,
    prcal,
    calendar as calendar_func,
    timegm,
    month_name,
    month_abbr,
    day_name,
    day_abbr,
    Calendar,
    TextCalendar,
    HTMLCalendar,
    LocaleTextCalendar,
    LocaleHTMLCalendar,
    weekheader,
    Day,
    Month,
    JANUARY,
    FEBRUARY,
    MARCH,
    APRIL,
    MAY,
    JUNE,
    JULY,
    AUGUST,
    SEPTEMBER,
    OCTOBER,
    NOVEMBER,
    DECEMBER,
    MONDAY,
    TUESDAY,
    WEDNESDAY,
    THURSDAY,
    FRIDAY,
    SATURDAY,
    SUNDAY,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

def test_illegal_month_error_attributes():
    err = IllegalMonthError(13)
    assert err.month == 13
    assert "bad month number 13" in str(err)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)


def test_illegal_weekday_error_attributes():
    err = IllegalWeekdayError(7)
    assert err.weekday == 7
    assert "bad weekday number 7" in str(err)
    assert isinstance(err, ValueError)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

def test_month_enum_values():
    assert Month.JANUARY == 1
    assert Month.DECEMBER == 12
    assert int(Month.MARCH) == 3
    assert JANUARY == 1
    assert DECEMBER == 12


def test_day_enum_values():
    assert Day.MONDAY == 0
    assert Day.SUNDAY == 6
    assert MONDAY == 0
    assert SUNDAY == 6


# ---------------------------------------------------------------------------
# isleap / leapdays
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("year,expected", [
    (2000, True),
    (1900, False),
    (2004, True),
    (2001, False),
    (2020, True),
    (2100, False),
    (2400, True),
])
def test_isleap(year, expected):
    assert isleap(year) is expected


def test_leapdays_basic():
    assert leapdays(2000, 2001) == 1
    assert leapdays(2001, 2002) == 0
    assert leapdays(2000, 2005) == 2  # 2000, 2004
    assert leapdays(2000, 2000) == 0


def test_leapdays_century():
    # Range [1900, 2001) contains leap years 1904, 1908, ..., 2000
    # Count: 1904..1996 step 4 = 24 years, plus 2000 = 25
    assert leapdays(1900, 2001) == 25


# ---------------------------------------------------------------------------
# weekday
# ---------------------------------------------------------------------------

def test_weekday_known_dates():
    # 2000-01-01 was a Saturday
    assert weekday(2000, 1, 1) == SATURDAY
    # 2021-01-01 was a Friday
    assert weekday(2021, 1, 1) == FRIDAY
    # 2024-02-29 was a Thursday
    assert weekday(2024, 2, 29) == THURSDAY


def test_weekday_returns_day_enum():
    result = weekday(2020, 1, 1)
    assert isinstance(result, Day)


# ---------------------------------------------------------------------------
# monthrange
# ---------------------------------------------------------------------------

def test_monthrange_february_leap():
    first, ndays = monthrange(2020, 2)
    assert ndays == 29
    assert first == SATURDAY  # 2020-02-01 was Saturday


def test_monthrange_february_nonleap():
    first, ndays = monthrange(2021, 2)
    assert ndays == 28


def test_monthrange_april():
    first, ndays = monthrange(2021, 4)
    assert ndays == 30


def test_monthrange_invalid_month():
    with pytest.raises(IllegalMonthError):
        monthrange(2021, 0)
    with pytest.raises(IllegalMonthError):
        monthrange(2021, 13)


# ---------------------------------------------------------------------------
# month_name / month_abbr / day_name / day_abbr
# ---------------------------------------------------------------------------

def test_month_name_length():
    assert len(month_name) == 13
    assert len(month_abbr) == 13


def test_month_name_indexing():
    assert month_name[0] == ""
    assert month_name[1] == "January"
    assert month_name[12] == "December"
    assert month_abbr[1] == "Jan"


def test_month_name_slice():
    result = month_name[1:4]
    assert result == ["January", "February", "March"]


def test_day_name_length():
    assert len(day_name) == 7
    assert len(day_abbr) == 7


def test_day_name_indexing():
    assert day_name[0] == "Monday"
    assert day_name[6] == "Sunday"
    assert day_abbr[0] == "Mon"


def test_day_name_slice():
    result = day_name[0:3]
    assert result == ["Monday", "Tuesday", "Wednesday"]


# ---------------------------------------------------------------------------
# Calendar class
# ---------------------------------------------------------------------------

def test_calendar_default_firstweekday():
    c = Calendar()
    assert c.firstweekday == 0


def test_calendar_set_firstweekday():
    c = Calendar()
    c.firstweekday = 6
    assert c.firstweekday == 6


def test_calendar_firstweekday_modulo():
    c = Calendar()
    c.firstweekday = 7
    assert c.firstweekday == 0
    c.firstweekday = 8
    assert c.firstweekday == 1


def test_calendar_iterweekdays():
    c = Calendar()
    assert list(c.iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
    c.firstweekday = 3
    assert list(c.iterweekdays()) == [3, 4, 5, 6, 0, 1, 2]


def test_calendar_itermonthdates():
    c = Calendar()
    dates = list(c.itermonthdates(2021, 1))
    # All entries should be datetime.date
    assert all(isinstance(d, datetime.date) for d in dates)
    # Length should be a multiple of 7
    assert len(dates) % 7 == 0
    # January 1, 2021 should be in the list
    assert datetime.date(2021, 1, 1) in dates


def test_calendar_itermonthdays():
    c = Calendar()
    days = list(c.itermonthdays(2021, 1))
    assert len(days) % 7 == 0
    # Days 1..31 should be present
    for d in range(1, 32):
        assert d in days
    # Padding zeros
    assert 0 in days


def test_calendar_itermonthdays2():
    c = Calendar()
    days = list(c.itermonthdays2(2021, 1))
    assert len(days) % 7 == 0
    for d, wd in days:
        assert 0 <= wd <= 6


def test_calendar_itermonthdays3():
    c = Calendar()
    days = list(c.itermonthdays3(2021, 1))
    assert len(days) % 7 == 0
    for y, m, d in days:
        assert isinstance(y, int)
        assert isinstance(m, int)
        assert isinstance(d, int)


def test_calendar_itermonthdays4():
    c = Calendar()
    days = list(c.itermonthdays4(2021, 1))
    assert len(days) % 7 == 0
    for y, m, d, wd in days:
        assert 0 <= wd <= 6


def test_calendar_monthdatescalendar():
    c = Calendar()
    weeks = c.monthdatescalendar(2021, 1)
    assert all(len(w) == 7 for w in weeks)
    assert all(isinstance(d, datetime.date) for w in weeks for d in w)


def test_calendar_monthdays2calendar():
    c = Calendar()
    weeks = c.monthdays2calendar(2021, 1)
    assert all(len(w) == 7 for w in weeks)
    for w in weeks:
        for d, wd in w:
            assert 0 <= wd <= 6


def test_calendar_monthdayscalendar():
    c = Calendar()
    weeks = c.monthdayscalendar(2021, 1)
    assert all(len(w) == 7 for w in weeks)
    # Flatten and check days 1..31 present
    flat = [d for w in weeks for d in w]
    for d in range(1, 32):
        assert d in flat


def test_calendar_yeardatescalendar():
    c = Calendar()
    year = c.yeardatescalendar(2021, width=3)
    # 12 months / 3 = 4 rows
    assert len(year) == 4
    for row in year:
        assert len(row) == 3


def test_calendar_yeardays2calendar():
    c = Calendar()
    year = c.yeardays2calendar(2021, width=3)
    assert len(year) == 4


def test_calendar_yeardayscalendar():
    c = Calendar()
    year = c.yeardayscalendar(2021, width=3)
    assert len(year) == 4


# ---------------------------------------------------------------------------
# TextCalendar
# ---------------------------------------------------------------------------

def test_textcalendar_formatday():
    c = TextCalendar()
    assert c.formatday(0, 0, 2) == "  "
    assert c.formatday(1, 0, 2) == " 1"
    assert c.formatday(15, 0, 2) == "15"


def test_textcalendar_formatweek():
    c = TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    result = c.formatweek(week, 2)
    assert " 1" in result
    assert " 7" in result


def test_textcalendar_formatweekday():
    c = TextCalendar()
    result = c.formatweekday(0, 2)
    assert len(result) == 2


def test_textcalendar_formatweekheader():
    c = TextCalendar()
    header = c.formatweekheader(2)
    assert len(header) > 0


def test_textcalendar_formatmonthname():
    c = TextCalendar()
    result = c.formatmonthname(2021, 1, 20)
    assert "January" in result
    assert "2021" in result


def test_textcalendar_formatmonthname_no_year():
    c = TextCalendar()
    result = c.formatmonthname(2021, 1, 20, withyear=False)
    assert "January" in result
    assert "2021" not in result


def test_textcalendar_formatmonth():
    c = TextCalendar()
    result = c.formatmonth(2021, 1)
    assert "January" in result
    assert "2021" in result
    assert " 1" in result


def test_textcalendar_formatyear():
    c = TextCalendar()
    result = c.formatyear(2021)
    assert "2021" in result
    assert "January" in result
    assert "December" in result


def test_textcalendar_prmonth(capsys):
    c = TextCalendar()
    c.prmonth(2021, 1)
    captured = capsys.readouterr()
    assert "January" in captured.out


def test_textcalendar_pryear(capsys):
    c = TextCalendar()
    c.pryear(2021)
    captured = capsys.readouterr()
    assert "2021" in captured.out


def test_textcalendar_prweek(capsys):
    c = TextCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    c.prweek(week, 2)
    captured = capsys.readouterr()
    assert " 1" in captured.out


# ---------------------------------------------------------------------------
# HTMLCalendar
# ---------------------------------------------------------------------------

def test_htmlcalendar_formatday():
    c = HTMLCalendar()
    result = c.formatday(0, 0)
    assert "noday" in result
    result = c.formatday(1, 0)
    assert "mon" in result
    assert ">1<" in result


def test_htmlcalendar_formatweek():
    c = HTMLCalendar()
    week = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6)]
    result = c.formatweek(week)
    assert result.startswith("<tr>")
    assert result.endswith("</tr>")


def test_htmlcalendar_formatweekday():
    c = HTMLCalendar()
    result = c.formatweekday(0)
    assert "<th" in result
    assert "Mon" in result


def test_htmlcalendar_formatweekheader():
    c = HTMLCalendar()
    result = c.formatweekheader()
    assert result.startswith("<tr>")
    assert result.endswith("</tr>")


def test_htmlcalendar_formatmonthname():
    c = HTMLCalendar()
    result = c.formatmonthname(2021, 1)
    assert "January" in result
    assert "2021" in result


def test_htmlcalendar_formatmonthname_no_year():
    c = HTMLCalendar()
    result = c.formatmonthname(2021, 1, withyear=False)
    assert "January" in result
    assert "2021" not in result


def test_htmlcalendar_formatmonth():
    c = HTMLCalendar()
    result = c.formatmonth(2021, 1)
    assert "<table" in result
    assert "</table>" in result
    assert "January" in result


def test_htmlcalendar_formatyear():
    c = HTMLCalendar()
    result = c.formatyear(2021)
    assert "<table" in result
    assert "2021" in result


def test_htmlcalendar_formatyearpage():
    c = HTMLCalendar()
    result = c.formatyearpage(2021)
    assert isinstance(result, bytes)
    assert b"<html>" in result
    assert b"</html>" in result
    assert b"2021" in result


def test_htmlcalendar_formatyearpage_no_css():
    c = HTMLCalendar()
    result = c.formatyearpage(2021, css=None)
    assert b"stylesheet" not in result


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def test_module_firstweekday():
    # Save and restore
    old = firstweekday()
    try:
        setfirstweekday(0)
        assert firstweekday() == 0
        setfirstweekday(6)
        assert firstweekday() == 6
    finally:
        setfirstweekday(old)


def test_module_setfirstweekday_invalid():
    with pytest.raises(IllegalWeekdayError):
        setfirstweekday(7)
    with pytest.raises(IllegalWeekdayError):
        setfirstweekday(-1)


def test_module_monthcalendar():
    result = monthcalendar(2021, 1)
    assert all(len(w) == 7 for w in result)


def test_module_month():
    result = month(2021, 1)
    assert "January" in result


def test_module_calendar():
    result = calendar_func(2021)
    assert "2021" in result


def test_module_weekheader():
    result = weekheader(2)
    assert len(result) > 0


def test_module_prmonth(capsys):
    prmonth(2021, 1)
    captured = capsys.readouterr()
    assert "January" in captured.out


def test_module_prcal(capsys):
    prcal(2021)
    captured = capsys.readouterr()
    assert "2021" in captured.out


# ---------------------------------------------------------------------------
# timegm
# ---------------------------------------------------------------------------

def test_timegm_epoch():
    assert timegm((1970, 1, 1, 0, 0, 0)) == 0


def test_timegm_known_value():
    # 2000-01-01 00:00:00 UTC
    expected = 946684800
    assert timegm((2000, 1, 1, 0, 0, 0)) == expected


def test_timegm_with_time():
    # 1970-01-02 00:00:00
    assert timegm((1970, 1, 2, 0, 0, 0)) == 86400


def test_timegm_extra_elements():
    # Extra elements should be ignored
    assert timegm((1970, 1, 1, 0, 0, 0, 0, 0, 0)) == 0


# ---------------------------------------------------------------------------
# Deprecated attributes
# ---------------------------------------------------------------------------

def test_deprecated_january():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        val = calendar.January
        assert val == 1
        assert any(issubclass(x.category, DeprecationWarning) for x in w)


def test_deprecated_february():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        val = calendar.February
        assert val == 2
        assert any(issubclass(x.category, DeprecationWarning) for x in w)


def test_unknown_attribute():
    with pytest.raises(AttributeError):
        calendar.NonExistentAttribute


# ---------------------------------------------------------------------------
# LocaleTextCalendar / LocaleHTMLCalendar
# ---------------------------------------------------------------------------

def test_localetextcalendar_creation():
    c = LocaleTextCalendar()
    assert c.firstweekday == 0


def test_localehtmlcalendar_creation():
    c = LocaleHTMLCalendar()
    assert c.firstweekday == 0


def test_localetextcalendar_formatmonth():
    c = LocaleTextCalendar()
    result = c.formatmonth(2021, 1)
    # Locale may not be English; just check the year and that it's non-empty
    assert "2021" in result
    assert len(result) > 0


def test_localehtmlcalendar_formatmonth():
    c = LocaleHTMLCalendar()
    result = c.formatmonth(2021, 1)
    # Locale may not be English; just check the year and that it's non-empty
    assert "2021" in result
    assert len(result) > 0


# ---------------------------------------------------------------------------
# formatstring
# ---------------------------------------------------------------------------

def test_formatstring():
    result = calendar.formatstring(["a", "b"], colwidth=5, spacing=1)
    assert "a" in result
    assert "b" in result


# ---------------------------------------------------------------------------
# main() function
# ---------------------------------------------------------------------------

def test_main_text_year(capsys):
    calendar.main(["2021"])
    captured = capsys.readouterr()
    assert "2021" in captured.out


def test_main_text_month(capsys):
    calendar.main(["2021", "1"])
    captured = capsys.readouterr()
    assert "January" in captured.out


def test_main_html(capsys):
    calendar.main(["-t", "html", "2021"])
    captured = capsys.readouterr()
    assert "2021" in captured.out


def test_main_invalid_month():
    with pytest.raises(IllegalMonthError):
        calendar.main(["2021", "13"])


def test_main_locale_requires_encoding():
    with pytest.raises(SystemExit):
        calendar.main(["-L", "en_US", "2021"])


def test_main_html_with_month_errors():
    with pytest.raises(SystemExit):
        calendar.main(["-t", "html", "2021", "1"])