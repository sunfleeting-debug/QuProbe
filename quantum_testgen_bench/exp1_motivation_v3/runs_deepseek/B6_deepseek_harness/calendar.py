"""Comprehensive, deterministic pytest suite for the installed ``calendar`` module.

All symbols are imported from the real installed package ``calendar`` -- never
from ``target_source_readonly``.
"""

import datetime
import io
import locale as _locale
import sys
import warnings

import pytest

import calendar


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_global_firstweekday():
    """Keep the module-level singleton calendar in a known state."""
    calendar.setfirstweekday(0)
    yield
    calendar.setfirstweekday(0)


class _CaptureStdout:
    """A minimal stdout replacement exposing both text ``write`` and ``buffer``."""

    def __init__(self):
        self.text = io.StringIO()
        self.buffer = io.BytesIO()

    def write(self, s):
        return self.text.write(s)

    def flush(self):  # pragma: no cover - trivial
        pass


# ---------------------------------------------------------------------------
# Module metadata, aliases and exceptions
# ---------------------------------------------------------------------------

def test_error_alias_is_value_error():
    assert calendar.error is ValueError


def test_all_names_exist():
    for name in calendar.__all__:
        assert hasattr(calendar, name), name


def test_illegal_month_error_type_and_attrs():
    err = calendar.IllegalMonthError(13)
    assert isinstance(err, ValueError)
    assert isinstance(err, IndexError)
    assert err.month == 13
    assert str(err) == "bad month number 13; must be 1-12"
    assert str(calendar.IllegalMonthError("x")) == (
        "bad month number 'x'; must be 1-12"
    )


def test_illegal_weekday_error_type_and_attrs():
    err = calendar.IllegalWeekdayError(7)
    assert isinstance(err, ValueError)
    assert not isinstance(err, IndexError)
    assert err.weekday == 7
    assert str(err) == (
        "bad weekday number 7; must be 0 (Monday) to 6 (Sunday)"
    )


def test_deprecated_january_february_attributes():
    with pytest.warns(DeprecationWarning):
        assert calendar.January == 1
    with pytest.warns(DeprecationWarning):
        assert calendar.February == 2


def test_getattr_raises_for_unknown_name():
    with pytest.raises(AttributeError):
        calendar.DoesNotExist


# ---------------------------------------------------------------------------
# Month / Day enums and constants
# ---------------------------------------------------------------------------

def test_month_enum_values():
    assert issubclass(calendar.Month, int)
    expected = [
        "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
        "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
    ]
    assert len(list(calendar.Month)) == 12
    for value, name in enumerate(expected, start=1):
        member = getattr(calendar.Month, name)
        assert member == value
        # global_enum injects the members into the module namespace too
        assert getattr(calendar, name) == value


def test_day_enum_values():
    assert issubclass(calendar.Day, int)
    expected = [
        "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
        "SATURDAY", "SUNDAY",
    ]
    assert len(list(calendar.Day)) == 7
    for value, name in enumerate(expected):
        member = getattr(calendar.Day, name)
        assert member == value
        assert getattr(calendar, name) == value


# ---------------------------------------------------------------------------
# isleap / leapdays
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "year, expected",
    [
        (1900, False),
        (1996, True),
        (1999, False),
        (2000, True),
        (2001, False),
        (2004, True),
        (2023, False),
        (2024, True),
        (2100, False),
        (2400, True),
        (0, True),
        (-4, True),
        (-100, False),
        (-400, True),
    ],
)
def test_isleap(year, expected):
    assert calendar.isleap(year) is expected


def test_isleap_returns_bool():
    assert isinstance(calendar.isleap(2024), bool)
    assert isinstance(calendar.isleap(2023), bool)


@pytest.mark.parametrize(
    "y1, y2, expected",
    [
        (2000, 2000, 0),      # empty range
        (2000, 2001, 1),
        (2000, 2005, 2),      # 2000, 2004
        (1900, 2000, 24),     # 1904..1996 -> 24 leap years
        (1999, 2004, 1),      # only 2000 (2004 is excluded)
        (2000, 2101, 25),     # excludes 2100
        (1, 5, 1),            # 4
    ],
)
def test_leapdays(y1, y2, expected):
    assert calendar.leapdays(y1, y2) == expected


def test_leapdays_count_matches_bruteforce():
    years = range(1896, 2410)
    expected = sum(1 for y in range(1896, 2408) if calendar.isleap(y))
    assert calendar.leapdays(1896, 2408) == expected


# ---------------------------------------------------------------------------
# weekday / monthrange and private helpers
# ---------------------------------------------------------------------------

def test_weekday_known_dates():
    assert calendar.weekday(2024, 1, 1) == 0   # Monday
    assert calendar.weekday(2024, 2, 1) == 3   # Thursday
    assert calendar.weekday(2000, 1, 1) == 5   # Saturday
    assert calendar.weekday(1970, 1, 1) == 3   # Thursday


def test_weekday_matches_datetime():
    for (y, m, d) in [(1900, 3, 1), (2000, 2, 29), (2024, 12, 31),
                      (1, 1, 1), (9999, 12, 31)]:
        assert int(calendar.weekday(y, m, d)) == datetime.date(y, m, d).weekday()


def test_weekday_out_of_datetime_range_is_normalized():
    # year is mapped to 2000 + year % 400 before building a date
    for year in (0, -1, 10000, 12345):
        normalized = 2000 + year % 400
        assert calendar.weekday(year, 6, 15) == calendar.weekday(normalized, 6, 15)


def test_weekday_invalid_date_raises_value_error():
    with pytest.raises(ValueError):
        calendar.weekday(2023, 2, 29)
    with pytest.raises(ValueError):
        calendar.weekday(2023, 13, 1)


@pytest.mark.parametrize(
    "year, month, first, ndays",
    [
        (2024, 1, 0, 31),
        (2024, 2, 3, 29),
        (2023, 2, 2, 28),
        (2024, 4, 0, 30),
        (2000, 2, 1, 29),
        (1900, 2, 3, 28),
        (2024, 12, 6, 31),
    ],
)
def test_monthrange(year, month, first, ndays):
    result = calendar.monthrange(year, month)
    assert result == (first, ndays)
    assert int(result[0]) == datetime.date(year, month, 1).weekday()


@pytest.mark.parametrize("month", [0, 13, -1, 100])
def test_monthrange_invalid_month(month):
    with pytest.raises(calendar.IllegalMonthError):
        calendar.monthrange(2024, month)


def test_monthrange_invalid_month_is_indexerror():
    with pytest.raises(IndexError):
        calendar.monthrange(2024, 0)


def test_validate_month_accepts_valid_and_rejects_invalid():
    for m in range(1, 13):
        assert calendar._validate_month(m) is None
    for m in (0, 13, -5):
        with pytest.raises(calendar.IllegalMonthError):
            calendar._validate_month(m)


def test_monthlen_matches_monthrange():
    for m in range(1, 13):
        assert calendar._monthlen(2024, m) == calendar.monthrange(2024, m)[1]
        assert calendar._monthlen(2023, m) == calendar.monthrange(2023, m)[1]


def test_prevmonth_and_nextmonth():
    assert calendar._prevmonth(2024, 1) == (2023, 12)
    assert calendar._prevmonth(2024, 6) == (2024, 5)
    assert calendar._nextmonth(2024, 12) == (2025, 1)
    assert calendar._nextmonth(2024, 6) == (2024, 7)
    # wrap-around consistency
    assert calendar._nextmonth(*calendar._prevmonth(2024, 1)) == (2024, 1)


# ---------------------------------------------------------------------------
# timegm / formatstring / format
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tup, expected",
    [
        ((1970, 1, 1, 0, 0, 0), 0),
        ((1970, 1, 2, 0, 0, 0), 86400),
        ((2000, 1, 1, 0, 0, 0), 946684800),
        ((2024, 1, 1, 12, 30, 15), 1704112215),
    ],
)
def test_timegm(tup, expected):
    assert calendar.timegm(tup) == expected


def test_timegm_ignores_extra_tuple_items():
    assert calendar.timegm((1970, 1, 1, 0, 0, 0, 999, "ignored")) == 0


def test_timegm_roundtrip_with_datetime_utc():
    dt = datetime.datetime(2021, 7, 4, 23, 59, 58)
    assert calendar.timegm(dt.timetuple()) == int(
        dt.replace(tzinfo=datetime.timezone.utc).timestamp()
    )


def test_formatstring_centers_and_joins():
    out = calendar.formatstring(["a", "b"], colwidth=5, spacing=1)
    assert out == "  a     b  "
    # custom spacing is repeated between columns
    out2 = calendar.formatstring(["x", "y"], colwidth=3, spacing=3)
    assert out2 == " x     y "


def test_formatstring_default_spacing_is_six():
    assert calendar._spacing == 6
    assert calendar._colwidth == 7 * 3 - 1
    assert calendar.formatstring(["a"], colwidth=1) == "a"


def test_format_prints_formatstring(capsys):
    calendar.format(["a", "b"], colwidth=5, spacing=1)
    assert capsys.readouterr().out == "  a     b  \n"


# ---------------------------------------------------------------------------
# Localized name tables
# ---------------------------------------------------------------------------

def test_month_name_table():
    assert len(calendar.month_name) == 13
    assert calendar.month_name[0] == ""
    assert calendar.month_name[1] == "January"
    assert calendar.month_name[12] == "December"
    assert calendar.month_name[1:4] == ["January", "February", "March"]
    assert calendar.month_abbr[1] == "Jan"
    assert calendar.month_abbr[12] == "Dec"
    assert calendar.month_abbr[0] == ""


def test_day_name_table():
    assert len(calendar.day_name) == 7
    assert calendar.day_name[0] == "Monday"
    assert calendar.day_name[6] == "Sunday"
    assert calendar.day_name[0:2] == ["Monday", "Tuesday"]
    assert calendar.day_abbr[0] == "Mon"
    assert calendar.day_abbr[6] == "Sun"
    assert list(calendar.day_abbr[0:7]) == [
        "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
    ]


def test_localized_month_class_slice_and_len():
    table = calendar._localized_month("%B")
    assert len(table) == 13
    assert table[1] == "January"
    assert table[1:3] == ["January", "February"]


def test_localized_day_class_slice_and_len():
    table = calendar._localized_day("%A")
    assert len(table) == 7
    assert table[0] == "Monday"
    assert table[0:2] == ["Monday", "Tuesday"]


# ---------------------------------------------------------------------------
# Calendar base class
# ---------------------------------------------------------------------------

def test_calendar_default_firstweekday():
    assert calendar.Calendar().firstweekday == 0
    assert calendar.Calendar(firstweekday=6).firstweekday == 6


def test_calendar_firstweekday_is_normalized_modulo_seven():
    cal = calendar.Calendar(firstweekday=7)
    assert cal.firstweekday == 0
    cal.firstweekday = 8
    assert cal.firstweekday == 1
    cal.firstweekday = -1
    assert cal.firstweekday == 6


def test_iterweekdays_order_and_rotation():
    assert list(calendar.Calendar().iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
    assert list(calendar.Calendar(3).iterweekdays()) == [3, 4, 5, 6, 0, 1, 2]
    assert list(calendar.Calendar(6).iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]


def test_itermonthdays_basic_shape():
    days = list(calendar.Calendar().itermonthdays(2024, 1))  # Jan 1 2024 = Monday
    assert len(days) % 7 == 0
    assert days == list(range(0, 0)) + list(range(1, 32)) + [0, 0, 0, 0]
    assert days.count(0) == 4
    assert [d for d in days if d != 0] == list(range(1, 32))


@pytest.mark.parametrize("firstweekday", range(7))
def test_itermonthdays_length_multiple_of_seven(firstweekday):
    cal = calendar.Calendar(firstweekday)
    for month in range(1, 13):
        days = list(cal.itermonthdays(2024, month))
        assert len(days) % 7 == 0
        assert days.count(0) == len(days) - calendar.monthrange(2024, month)[1]


@pytest.mark.parametrize("firstweekday", range(7))
def test_itermonthdays2_weekday_alignment(firstweekday):
    cal = calendar.Calendar(firstweekday)
    for month in (1, 2, 12):
        pairs = list(cal.itermonthdays2(2024, month))
        assert len(pairs) % 7 == 0
        for index, (day, weekday) in enumerate(pairs):
            assert weekday == (firstweekday + index) % 7
            assert isinstance(weekday, int)
        # days within the month carry their true weekday
        for day, weekday in pairs:
            if day != 0:
                assert weekday == calendar.weekday(2024, month, day)


def test_itermonthdays2_zeros_pair_with_weekday():
    # February 2024 starts on a Thursday, so there are leading zero days.
    pairs = list(calendar.Calendar().itermonthdays2(2024, 2))
    assert pairs[:3] == [(0, 0), (0, 1), (0, 2)]
    assert (1, 3) in pairs


def test_itermonthdates_matches_days_and_weekday():
    base = calendar.Calendar()
    dates = list(base.itermonthdates(2024, 2))
    days = list(base.itermonthdays(2024, 2))
    assert len(dates) == len(days)
    for date, day in zip(dates, days):
        if day == 0:
            assert date.month != 2 or date.year != 2024
        else:
            assert (date.year, date.month, date.day) == (2024, 2, day)
        assert date.weekday() == int(calendar.weekday(date.year, date.month, date.day))


def test_itermonthdays3_structure_and_continuity():
    days3 = list(calendar.Calendar().itermonthdays3(2024, 1))
    assert len(days3) % 7 == 0
    dates = [datetime.date(*t) for t in days3]
    # contiguous runs of dates
    for earlier, later in zip(dates, dates[1:]):
        assert (later - earlier).days == 1
    assert (2024, 1, 1) in days3
    assert (2024, 1, 31) in days3


def test_itermonthdays3_supports_years_outside_datetime_range():
    days3 = list(calendar.Calendar().itermonthdays3(10000, 1))
    assert days3
    assert all(t[0] in (9999, 10000, 10001) for t in days3)
    assert (10000, 1, 1) in days3
    # year 0 is also representable here
    assert calendar.Calendar().itermonthdays3(0, 2)


def test_itermonthdays4_weekday_progression():
    cal = calendar.Calendar(2)
    days4 = list(cal.itermonthdays4(2024, 3))
    assert len(days4) % 7 == 0
    for index, (y, m, d, wd) in enumerate(days4):
        assert wd == (cal.firstweekday + index) % 7
        assert datetime.date(y, m, d).weekday() == wd


def test_monthdatescalendar_shape():
    weeks = calendar.Calendar().monthdatescalendar(2024, 1)
    assert 4 <= len(weeks) <= 6
    assert all(len(week) == 7 for week in weeks)
    assert all(isinstance(d, datetime.date) for week in weeks for d in week)
    flat = [d for week in weeks for d in week]
    assert len(flat) == 7 * len(weeks)


def test_monthdays2calendar_shape_and_values():
    weeks = calendar.Calendar().monthdays2calendar(2024, 1)
    assert all(len(week) == 7 for week in weeks)
    assert all(len(pair) == 2 for week in weeks for pair in week)
    flat = [pair for week in weeks for pair in week]
    assert [d for d, _ in flat if d != 0] == list(range(1, 32))


def test_monthdayscalendar_shape_and_values():
    weeks = calendar.Calendar().monthdayscalendar(2024, 2)
    assert all(len(week) == 7 for week in weeks)
    flat = [d for week in weeks for d in week]
    assert flat.count(0) == len(flat) - 29
    assert [d for d in flat if d] == list(range(1, 30))


def test_yeardatescalendar_top_level_shape():
    cal = calendar.Calendar()
    year = cal.yeardatescalendar(2024, width=3)
    assert len(year) == 4
    assert [len(row) for row in year] == [3, 3, 3, 3]
    assert all(isinstance(d, datetime.date) for row in year for m in row for w in m for d in w)


def test_yeardatescalendar_width_variants():
    cal = calendar.Calendar()
    assert [len(r) for r in cal.yeardatescalendar(2024, width=1)] == [1] * 12
    assert [len(r) for r in cal.yeardatescalendar(2024, width=4)] == [4, 4, 4]
    assert [len(r) for r in cal.yeardatescalendar(2024, width=12)] == [12]


def test_yeardays2calendar_shape_and_values():
    cal = calendar.Calendar()
    year = cal.yeardays2calendar(2024, width=2)
    assert [len(r) for r in year] == [2] * 6
    months = [m for row in year for m in row]
    assert len(months) == 12
    for month_index, month in enumerate(months, start=1):
        names = [d for week in month for d, _ in week if d != 0]
        assert names == list(range(1, calendar.monthrange(2024, month_index)[1] + 1))


def test_yeardayscalendar_shape_and_values():
    cal = calendar.Calendar()
    year = cal.yeardayscalendar(2024, width=3)
    months = [m for row in year for m in row]
    assert len(months) == 12
    for month_index, month in enumerate(months, start=1):
        flat = [d for week in month for d in week]
        assert flat.count(0) == len(flat) - calendar.monthrange(2024, month_index)[1]


# ---------------------------------------------------------------------------
# TextCalendar
# ---------------------------------------------------------------------------

def test_textcalendar_formatday():
    cal = calendar.TextCalendar()
    assert cal.formatday(0, 0, 2) == "  "
    assert cal.formatday(5, 2, 2) == " 5"
    assert cal.formatday(15, 0, 3) == " 15"


def test_textcalendar_formatweek():
    cal = calendar.TextCalendar()
    week = [(1, 0), (2, 1)]
    expected = cal.formatday(1, 0, 2) + " " + cal.formatday(2, 1, 2)
    assert cal.formatweek(week, 2) == expected


def test_textcalendar_formatweekday_abbr_and_full():
    cal = calendar.TextCalendar()
    assert cal.formatweekday(0, 3) == "Mon"
    assert cal.formatweekday(6, 3) == "Sun"
    assert cal.formatweekday(0, 9) == "Monday".center(9)
    assert cal.formatweekday(0, 2) == "Mo"


def test_textcalendar_formatweekheader():
    cal = calendar.TextCalendar()
    header = cal.formatweekheader(2)
    assert header == " ".join(cal.formatweekday(i, 2) for i in range(7))


def test_textcalendar_formatweekheader_respects_firstweekday():
    cal = calendar.TextCalendar(6)
    days = [calendar.day_abbr[i % 7][:2] for i in range(6, 13)]
    assert cal.formatweekheader(2) == " ".join(d.center(2) for d in days)
    assert cal.formatweekheader(2).startswith("Su")


def test_textcalendar_formatmonthname():
    cal = calendar.TextCalendar()
    assert cal.formatmonthname(2024, 1, 20) == "January 2024".center(20)
    assert cal.formatmonthname(2024, 1, 20, withyear=False) == "January".center(20)


def test_textcalendar_formatmonthname_invalid_month():
    with pytest.raises(calendar.IllegalMonthError):
        calendar.TextCalendar().formatmonthname(2024, 0, 20)


def test_textcalendar_formatmonth_defaults_and_structure():
    cal = calendar.TextCalendar()
    text = cal.formatmonth(2024, 1)
    lines = text.splitlines()
    assert lines[0].strip() == "January 2024"
    assert "Mo" in lines[1]
    # one line per week plus name + header
    expected_weeks = len(cal.monthdays2calendar(2024, 1))
    assert len(lines) == expected_weeks + 2
    assert text.endswith("\n")


def test_textcalendar_formatmonth_clamps_width_and_lines():
    cal = calendar.TextCalendar()
    assert cal.formatmonth(2024, 1, w=0, l=0) == cal.formatmonth(2024, 1, w=2, l=1)
    assert cal.formatmonth(2024, 1, w=1, l=-5) == cal.formatmonth(2024, 1, w=2, l=1)


def test_textcalendar_formatyear_structure():
    cal = calendar.TextCalendar()
    text = cal.formatyear(2024)
    assert text.splitlines()[0].strip() == "2024"
    for name in calendar.month_name[1:]:
        assert name in text
    assert text.endswith("\n")


def test_textcalendar_formatyear_parameters():
    cal = calendar.TextCalendar()
    text = cal.formatyear(2024, w=3, l=2, c=4, m=2)
    assert "2024" in text
    assert cal.formatyear(2024, w=0, l=0, c=0, m=1)


def test_textcalendar_formatyear_spans_full_grid():
    cal = calendar.TextCalendar()
    text = cal.formatyear(2024, m=4)
    assert "January" in text and "December" in text


def test_textcalendar_prweek(capsys):
    cal = calendar.TextCalendar()
    cal.prweek([(1, 0), (2, 1)], 2)
    captured = capsys.readouterr()
    assert captured.out == cal.formatweek([(1, 0), (2, 1)], 2)
    assert not captured.out.endswith("\n")


def test_textcalendar_prmonth(capsys):
    cal = calendar.TextCalendar()
    cal.prmonth(2024, 3)
    captured = capsys.readouterr()
    assert captured.out == cal.formatmonth(2024, 3)
    assert captured.out.endswith("\n")


def test_textcalendar_pryear(capsys):
    cal = calendar.TextCalendar()
    cal.pryear(2024)
    captured = capsys.readouterr()
    assert captured.out == cal.formatyear(2024)


# ---------------------------------------------------------------------------
# HTMLCalendar
# ---------------------------------------------------------------------------

def test_htmlcalendar_formatday():
    cal = calendar.HTMLCalendar()
    assert cal.formatday(0, 0) == '<td class="noday">&nbsp;</td>'
    assert cal.formatday(9, 2) == '<td class="wed">9</td>'


def test_htmlcalendar_formatweek():
    cal = calendar.HTMLCalendar()
    week = [(0, 0), (1, 1)]
    assert cal.formatweek(week) == "<tr>%s%s</tr>" % (
        cal.formatday(0, 0), cal.formatday(1, 1)
    )


def test_htmlcalendar_formatweekday_and_header():
    cal = calendar.HTMLCalendar()
    assert cal.formatweekday(0) == '<th class="mon">Mon</th>'
    header = cal.formatweekheader()
    assert header.startswith("<tr>") and header.endswith("</tr>")
    assert header.count("<th") == 7


def test_htmlcalendar_formatmonthname():
    cal = calendar.HTMLCalendar()
    with_year = cal.formatmonthname(2024, 1)
    assert with_year == (
        '<tr><th colspan="7" class="month">January 2024</th></tr>'
    )
    without_year = cal.formatmonthname(2024, 1, withyear=False)
    assert "January" in without_year and "2024" not in without_year


def test_htmlcalendar_formatmonthname_invalid_month():
    with pytest.raises(calendar.IllegalMonthError):
        calendar.HTMLCalendar().formatmonthname(2024, 13)


def test_htmlcalendar_formatmonth():
    cal = calendar.HTMLCalendar()
    html = cal.formatmonth(2024, 1)
    assert html.startswith('<table border="0" cellpadding="0" cellspacing="0" class="month">')
    assert html.endswith("</table>\n")
    assert html.count("<tr>") == 1 + 1 + len(cal.monthdays2calendar(2024, 1))
    assert ">1<" in html


def test_htmlcalendar_formatyear():
    cal = calendar.HTMLCalendar()
    html = cal.formatyear(2024, width=3)
    assert html.startswith('<table border="0" cellpadding="0" cellspacing="0" class="year">')
    assert html.endswith("</table>")
    assert "Calendar" not in html
    assert '<th colspan="3" class="year">2024</th>' in html
    assert html.count('<td>') == 12


def test_htmlcalendar_formatyear_width_clamped():
    cal = calendar.HTMLCalendar()
    html = cal.formatyear(2024, width=0)
    assert '<th colspan="1" class="year">2024</th>' in html


def test_htmlcalendar_formatyearpage_default():
    cal = calendar.HTMLCalendar()
    page = cal.formatyearpage(2024)
    assert isinstance(page, bytes)
    assert page.endswith(b"</html>\n")
    assert b"<?xml version=\"1.0\"" in page
    assert b"calendar.css" in page
    assert b"<title>Calendar for 2024</title>" in page


def test_htmlcalendar_formatyearpage_css_none_and_encoding():
    cal = calendar.HTMLCalendar()
    page = cal.formatyearpage(2024, css=None, encoding="ascii")
    assert b"<link" not in page
    assert b'charset=ascii' in page
    assert b'encoding="ascii"' in page


def test_htmlcalendar_formatyearpage_default_encoding():
    cal = calendar.HTMLCalendar()
    page = cal.formatyearpage(2024, css=None)
    assert sys.getdefaultencoding().encode() in page


# ---------------------------------------------------------------------------
# Locale-aware calendars
# ---------------------------------------------------------------------------

def test_different_locale_restores_previous_locale():
    old = _locale.setlocale(_locale.LC_TIME, None)
    with calendar.different_locale("C"):
        assert _locale.setlocale(_locale.LC_TIME, None) == "C"
    assert _locale.setlocale(_locale.LC_TIME, None) == old


def test_get_default_locale_returns_string():
    result = calendar._get_default_locale()
    assert isinstance(result, str)
    assert result


def test_locale_text_calendar_c_locale():
    cal = calendar.LocaleTextCalendar(locale="C")
    assert cal.locale == "C"
    assert cal.formatmonthname(2024, 1, 20) == "January 2024".center(20)
    assert cal.formatweekday(0, 3) == "Mon"
    # the locale must be restored after formatting
    assert _locale.setlocale(_locale.LC_TIME, None) != "en_US"


def test_locale_text_calendar_default_locale():
    cal = calendar.LocaleTextCalendar()
    assert isinstance(cal.locale, str)
    assert cal.formatmonth(2024, 1)


def test_locale_text_calendar_subclass_of_textcalendar():
    assert issubclass(calendar.LocaleTextCalendar, calendar.TextCalendar)


def test_locale_html_calendar_c_locale():
    cal = calendar.LocaleHTMLCalendar(locale="C")
    assert cal.locale == "C"
    assert "January 2024" in cal.formatmonthname(2024, 1)
    assert '<th class="mon">Mon</th>' in cal.formatweekheader()


def test_locale_html_calendar_default_locale():
    cal = calendar.LocaleHTMLCalendar()
    assert isinstance(cal.locale, str)
    assert cal.formatmonth(2024, 1).startswith("<table")


def test_locale_html_calendar_subclass_of_htmlcalendar():
    assert issubclass(calendar.LocaleHTMLCalendar, calendar.HTMLCalendar)


# ---------------------------------------------------------------------------
# Module-level interface (singleton ``c``)
# ---------------------------------------------------------------------------

def test_module_level_singleton_is_textcalendar():
    assert isinstance(calendar.c, calendar.TextCalendar)
    assert calendar.c.firstweekday == 0


def test_firstweekday_module_function():
    assert calendar.firstweekday() == 0
    calendar.setfirstweekday(4)
    assert calendar.firstweekday() == 4


def test_setfirstweekday_valid_range():
    for day in range(7):
        calendar.setfirstweekday(day)
        assert calendar.firstweekday() == day


@pytest.mark.parametrize("bad", [-1, 7, 100, -100])
def test_setfirstweekday_invalid_raises(bad):
    with pytest.raises(calendar.IllegalWeekdayError):
        calendar.setfirstweekday(bad)
    # state unchanged
    assert calendar.firstweekday() == 0


def test_module_level_monthcalendar_matches_class():
    assert calendar.monthcalendar(2024, 1) == calendar.Calendar().monthdayscalendar(2024, 1)


def test_module_level_week_and_header():
    cal = calendar.TextCalendar()
    assert calendar.week([(1, 0)], 2) == cal.formatweek([(1, 0)], 2)
    assert calendar.weekheader(2) == cal.formatweekheader(2)


def test_module_level_month_and_calendar_strings():
    assert calendar.month(2024, 1) == calendar.TextCalendar().formatmonth(2024, 1)
    assert calendar.calendar(2024) == calendar.TextCalendar().formatyear(2024)


def test_module_level_prints(capsys):
    calendar.prweek([(1, 0), (2, 1)], 2)
    assert capsys.readouterr().out == calendar.week([(1, 0), (2, 1)], 2)

    calendar.prmonth(2024, 1)
    assert capsys.readouterr().out == calendar.month(2024, 1)

    calendar.prcal(2024)
    assert capsys.readouterr().out == calendar.calendar(2024)


def test_module_level_firstweekday_affects_output():
    default_header = calendar.weekheader(2)
    calendar.setfirstweekday(6)
    rotated_header = calendar.weekheader(2)
    assert default_header != rotated_header
    assert rotated_header.startswith("Su")


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def _run_main(monkeypatch, argv):
    capture = _CaptureStdout()
    monkeypatch.setattr(sys, "stdout", capture)
    calendar.main(argv)
    return capture


def test_main_text_year(monkeypatch):
    capture = _run_main(monkeypatch, ["2024"])
    assert capture.text.getvalue() == calendar.TextCalendar().formatyear(2024)
    assert capture.buffer.getvalue() == b""


def test_main_text_year_month(monkeypatch):
    capture = _run_main(monkeypatch, ["2024", "1"])
    assert capture.text.getvalue() == calendar.TextCalendar().formatmonth(2024, 1)


def test_main_text_custom_options(monkeypatch):
    capture = _run_main(
        monkeypatch, ["-w", "3", "-l", "2", "-s", "4", "-m", "2", "2024"]
    )
    expected = calendar.TextCalendar().formatyear(2024, w=3, l=2, c=4, m=2)
    assert capture.text.getvalue() == expected


def test_main_text_with_encoding_writes_bytes(monkeypatch):
    capture = _run_main(monkeypatch, ["-e", "utf-8", "2024"])
    assert capture.buffer.getvalue() == calendar.TextCalendar().formatyear(2024).encode("utf-8")
    assert capture.text.getvalue() == ""


def test_main_text_first_weekday(monkeypatch):
    capture = _run_main(monkeypatch, ["-f", "6", "2024", "1"])
    expected = calendar.TextCalendar(6).formatmonth(2024, 1)
    assert capture.text.getvalue() == expected


def test_main_html_year(monkeypatch):
    capture = _run_main(monkeypatch, ["-t", "html", "2024"])
    expected = calendar.HTMLCalendar().formatyearpage(2024)
    assert capture.buffer.getvalue() == expected


def test_main_html_with_css(monkeypatch):
    capture = _run_main(monkeypatch, ["-t", "html", "-c", "style.css", "2024"])
    assert b'href="style.css"' in capture.buffer.getvalue()


def test_main_html_with_encoding(monkeypatch):
    capture = _run_main(monkeypatch, ["-t", "html", "-e", "ascii", "2024"])
    assert b'encoding="ascii"' in capture.buffer.getvalue()


def test_main_default_year_is_current_year(monkeypatch):
    capture = _run_main(monkeypatch, [])
    this_year = datetime.date.today().year
    assert capture.text.getvalue() == calendar.TextCalendar().formatyear(this_year)


def test_main_html_rejects_month(monkeypatch):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, ["-t", "html", "2024", "1"])


def test_main_locale_requires_encoding(monkeypatch):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, ["--locale", "C", "2024"])


def test_main_locale_with_encoding(monkeypatch):
    capture = _run_main(
        monkeypatch, ["--locale", "C", "-e", "utf-8", "2024", "1"]
    )
    expected = calendar.LocaleTextCalendar(locale="C").formatmonth(2024, 1).encode("utf-8")
    assert capture.buffer.getvalue() == expected


def test_main_invalid_month(monkeypatch):
    with pytest.raises(calendar.IllegalMonthError):
        _run_main(monkeypatch, ["2024", "13"])


def test_main_invalid_type(monkeypatch):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, ["-t", "bogus", "2024"])


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------

def test_month_calendar_round_trips_through_text_and_html():
    for month in range(1, 13):
        assert calendar.month_name[month] in calendar.month(2024, month)
        assert str(month) in calendar.HTMLCalendar().formatmonth(2024, month)


def test_leap_year_february_length_consistent_everywhere():
    for year, expected in [(2024, 29), (2023, 28), (2000, 29), (1900, 28)]:
        assert calendar.monthrange(year, 2)[1] == expected
        flat = [d for week in calendar.monthcalendar(year, 2) for d in week if d]
        assert len(flat) == expected
        assert max(flat) == expected


def test_no_warnings_on_normal_use(recwarn):
    warnings.simplefilter("error")
    calendar.monthrange(2024, 2)
    calendar.month(2024, 2)
    calendar.HTMLCalendar().formatyearpage(2024)
    assert recwarn.list == []


# ---------------------------------------------------------------------------
# Refinement pass: additional edge cases and branch coverage
# ---------------------------------------------------------------------------

def test_weekday_and_monthrange_return_day_enum():
    assert calendar.weekday(2024, 1, 1) is calendar.Day.MONDAY
    assert calendar.monthrange(2024, 1)[0] is calendar.Day.MONDAY
    assert isinstance(calendar.monthrange(2024, 1)[1], int)


def test_localized_tables_support_negative_indexing():
    assert calendar.month_name[-1] == "December"
    assert calendar.month_abbr[-1] == "Dec"
    assert calendar.day_name[-1] == "Sunday"
    assert calendar.day_abbr[-1] == "Sun"


def test_month_name_slice_with_step():
    assert calendar.month_name[1:13:3] == [
        "January", "April", "July", "October"
    ]


def test_itermonthdays_exact_four_week_month_has_no_padding():
    days = list(calendar.Calendar().itermonthdays(2021, 2))  # Feb 2021: Mon, 28d
    assert days == list(range(1, 29))
    assert 0 not in days


def test_itermonthdays_six_week_month():
    days = list(calendar.Calendar().itermonthdays(2024, 12))  # Dec 2024: Sun
    assert len(days) == 42
    assert days.count(0) == 11
    assert days.index(1) == 6


def test_itermonthdays3_wraps_into_previous_year():
    days3 = list(calendar.Calendar(6).itermonthdays3(2024, 1))
    assert (2023, 12, 31) in days3
    assert days3[0][0] == 2023
    assert days3[-1][0] == 2024


def test_itermonthdays3_wraps_into_next_year():
    days3 = list(calendar.Calendar().itermonthdays3(2024, 12))
    assert (2025, 1, 1) in days3
    assert days3[-1][0] == 2025


def test_yeardatescalendar_width_beyond_twelve():
    rows = calendar.Calendar().yeardatescalendar(2024, width=20)
    assert len(rows) == 1
    assert len(rows[0]) == 12


def test_timegm_pre_epoch_and_month_rollover():
    assert calendar.timegm((1969, 12, 31, 23, 59, 59)) == -1
    assert calendar.timegm((1970, 3, 1, 0, 0, 0)) == 59 * 86400
    assert calendar.timegm((1970, 2, 1, 0, 0, 0)) == 31 * 86400


def test_formatstring_empty_iterable():
    assert calendar.formatstring([], colwidth=5, spacing=1) == ""


def test_get_default_locale_uses_user_preference_when_c(monkeypatch):
    queries = {"n": 0}

    def fake_setlocale(category, loc):
        assert category == calendar._locale.LC_TIME
        if loc is None:
            queries["n"] += 1
            return "C" if queries["n"] == 1 else "en_US.UTF-8"
        return loc

    monkeypatch.setattr(calendar._locale, "setlocale", fake_setlocale)
    assert calendar._get_default_locale() == "en_US.UTF-8"
    assert queries["n"] >= 2


def test_get_default_locale_keeps_configured_locale(monkeypatch):
    def fake_setlocale(category, loc):
        if loc is None:
            return "de_DE.UTF-8"
        return loc

    monkeypatch.setattr(calendar._locale, "setlocale", fake_setlocale)
    assert calendar._get_default_locale() == "de_DE.UTF-8"


def test_module_setfirstweekday_accepts_day_enum():
    calendar.setfirstweekday(calendar.Day.SUNDAY)
    assert calendar.firstweekday() == 6
    calendar.setfirstweekday(calendar.MONDAY)
    assert calendar.firstweekday() == 0


def test_htmlcalendar_custom_cssclasses_are_used():
    class Cal(calendar.HTMLCalendar):
        cssclasses = ["a", "b", "c", "d", "e", "f", "g"]
        cssclasses_weekday_head = ["A", "B", "C", "D", "E", "F", "G"]

    cal = Cal()
    assert cal.formatday(1, 0) == '<td class="a">1</td>'
    assert cal.formatweekday(6) == '<th class="G">Sun</th>'


def test_textcalendar_formatweek_uses_overridden_formatday():
    class Cal(calendar.TextCalendar):
        def formatday(self, day, weekday, width):
            return "%d:%d" % (day, weekday)

    assert Cal().formatweek([(1, 2), (3, 4)], 5) == "1:2 3:4"


def test_html_formatyear_width_variants():
    cal = calendar.HTMLCalendar()
    for width in (1, 12, 20):
        html = cal.formatyear(2024, width=width)
        assert html.count("<td>") == 12
        assert html.count("<td><table") == 12
    wide = calendar.HTMLCalendar().formatyear(2024, width=20)
    assert wide.count("<tr><td>") == 1


def test_text_formatyear_every_month_name_present():
    text = calendar.TextCalendar().formatyear(2024, m=12)
    for name in calendar.month_name[1:]:
        assert name in text


def test_module_invalid_month_raises_illegal_month_error():
    for func in (calendar.monthcalendar, calendar.month, calendar.prmonth):
        with pytest.raises(calendar.IllegalMonthError):
            func(2024, 0)


def test_main_html_locale_with_encoding(monkeypatch):
    capture = _run_main(
        monkeypatch, ["-t", "html", "--locale", "C", "-e", "UTF-8", "2024"]
    )
    out = capture.buffer.getvalue()
    assert b"Calendar for 2024" in out
    assert b'encoding="UTF-8"' in out


def test_main_html_first_weekday(monkeypatch):
    capture = _run_main(monkeypatch, ["-t", "html", "-f", "6", "2024"])
    expected = calendar.HTMLCalendar(6).formatyearpage(2024)
    assert capture.buffer.getvalue() == expected


def test_main_html_default_css_and_explicit_css(monkeypatch):
    default = _run_main(monkeypatch, ["-t", "html", "2024"]).buffer.getvalue()
    explicit = _run_main(
        monkeypatch, ["-t", "html", "-c", "theme.css", "2024"]
    ).buffer.getvalue()
    assert b"calendar.css" in default
    assert b"theme.css" in explicit
    assert b"calendar.css" not in explicit


def test_formatyearpage_explicit_css():
    page = calendar.HTMLCalendar().formatyearpage(2024, css="custom.css")
    assert b'href="custom.css"' in page


def test_main_html_default_year_is_current_year(monkeypatch):
    capture = _run_main(monkeypatch, ["-t", "html"])
    this_year = datetime.date.today().year
    assert capture.buffer.getvalue() == calendar.HTMLCalendar().formatyearpage(this_year)


def test_main_text_month_only_uses_current_year(monkeypatch):
    # Documented edge case/bug: when month is given but year is omitted, main()
    # takes the "year is None" branch and prints the whole current year (the
    # month argument is effectively ignored and c/m stay at their defaults).
    capture = _run_main(monkeypatch, ["1"])
    this_year = datetime.date.today().year
    assert capture.text.getvalue() == calendar.TextCalendar().formatyear(
        this_year, w=2, l=1
    )


def test_htmlcalendar_formatmonth_without_year():
    html = calendar.HTMLCalendar().formatmonth(2024, 1, withyear=False)
    assert "January" in html
    assert "2024" not in html


def test_calendar_out_of_range_firstweekday_is_normalized():
    assert list(calendar.Calendar(7).iterweekdays()) == [0, 1, 2, 3, 4, 5, 6]
    assert list(calendar.Calendar(13).iterweekdays()) == [6, 0, 1, 2, 3, 4, 5]


def test_weekheader_full_names_at_width_nine():
    header = calendar.TextCalendar().formatweekheader(9)
    assert header.startswith("Monday".center(9))
    assert "Sunday".center(9) in header


