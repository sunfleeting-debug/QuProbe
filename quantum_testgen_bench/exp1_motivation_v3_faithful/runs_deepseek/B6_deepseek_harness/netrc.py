"""Deterministic pytest suite for the installed ``netrc`` module.

All symbols are imported from the real installed package ``netrc``; the
read-only copy in ``target_source_readonly.py`` is never imported.
"""

import builtins
import io
import os
import stat as stat_mod
import types

import pytest

import netrc as netrc_mod
from netrc import (
    NetrcParseError,
    _can_security_check,
    _getpwuid,
    _netrclex,
    netrc,
)


# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------

def write_netrc(tmp_path, text, name=".netrc", encoding="utf-8"):
    path = tmp_path / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding=encoding)
    return str(path)


def fake_stat(mode=0o600, uid=0):
    return os.stat_result((mode, 1, 1, 1, uid, 0, 0, 0, 0, 0))


@pytest.fixture
def token_stream():
    def _make(text):
        return _netrclex(io.StringIO(text))

    return _make


# ---------------------------------------------------------------------------
# module metadata
# ---------------------------------------------------------------------------

def test_all_exports():
    assert netrc_mod.__all__ == ["netrc", "NetrcParseError"]


def test_exports_exist():
    assert hasattr(netrc_mod, "netrc")
    assert hasattr(netrc_mod, "NetrcParseError")
    assert issubclass(NetrcParseError, Exception)


# ---------------------------------------------------------------------------
# NetrcParseError
# ---------------------------------------------------------------------------

def test_parse_error_defaults():
    err = NetrcParseError("boom")
    assert err.msg == "boom"
    assert err.filename is None
    assert err.lineno is None
    assert err.args == ("boom",)
    assert str(err) == "boom (None, line None)"


def test_parse_error_with_location():
    err = NetrcParseError("bad", "/tmp/x", 7)
    assert err.msg == "bad"
    assert err.filename == "/tmp/x"
    assert err.lineno == 7
    assert str(err) == "bad (/tmp/x, line 7)"
    assert isinstance(err, Exception)


def test_parse_error_is_raisable_and_catchable():
    with pytest.raises(NetrcParseError) as info:
        raise NetrcParseError("msg", "f", 3)
    assert info.value.lineno == 3


# ---------------------------------------------------------------------------
# _can_security_check / _getpwuid
# ---------------------------------------------------------------------------

def test_can_security_check_matches_environment_rules():
    expected = os.name == "posix" and hasattr(os, "getuid")
    assert _can_security_check() is expected
    assert isinstance(_can_security_check(), bool)


def test_getpwuid_returns_name_or_placeholder():
    pwd = pytest.importorskip("pwd")
    name = _getpwuid(os.getuid())
    assert isinstance(name, str)
    assert name

    def boom(uid):
        raise LookupError("nope")

    original = pwd.getpwuid
    pwd.getpwuid = boom
    try:
        assert _getpwuid(123456789) == "uid 123456789"
    finally:
        pwd.getpwuid = original


def test_getpwuid_import_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pwd", None)
    # A ``None`` entry makes ``import pwd`` raise ImportError.
    assert _getpwuid(42) == "uid 42"


# ---------------------------------------------------------------------------
# _netrclex
# ---------------------------------------------------------------------------

def test_lexer_initial_state():
    fp = io.StringIO("")
    lexer = _netrclex(fp)
    assert lexer.lineno == 1
    assert lexer.instream is fp
    assert lexer.pushback == []
    assert set(lexer.whitespace) == {"\n", "\t", "\r", " "}


def test_lexer_read_char_tracks_newlines():
    lexer = _netrclex(io.StringIO("a\nb"))
    assert lexer._read_char() == "a"
    assert lexer.lineno == 1
    assert lexer._read_char() == "\n"
    assert lexer.lineno == 2
    assert lexer._read_char() == "b"
    assert lexer._read_char() == ""
    assert lexer.lineno == 2


def test_lexer_simple_tokens(token_stream):
    lexer = token_stream("machine example.com login bob password secret")
    assert lexer.get_token() == "machine"
    assert lexer.get_token() == "example.com"
    assert lexer.get_token() == "login"
    assert lexer.get_token() == "bob"
    assert lexer.get_token() == "password"
    assert lexer.get_token() == "secret"
    assert lexer.get_token() is None


def test_lexer_whitespace_variants(token_stream):
    lexer = token_stream("  a\t\tb\r\nc \n d ")
    assert [lexer.get_token() for _ in range(4)] == ["a", "b", "c", "d"]
    assert lexer.get_token() is None


def test_lexer_quoted_token_keeps_spaces(token_stream):
    lexer = token_stream('"hello world" next')
    assert lexer.get_token() == "hello world"
    assert lexer.get_token() == "next"


def test_lexer_quoted_token_with_escaped_quote(token_stream):
    lexer = token_stream(r'"a\"b" rest')
    assert lexer.get_token() == 'a"b'
    assert lexer.get_token() == "rest"


def test_lexer_unquoted_backslash_escape(token_stream):
    lexer = token_stream(r"a\ b rest")
    assert lexer.get_token() == "a b"
    assert lexer.get_token() == "rest"


def test_lexer_empty_quoted_token(token_stream):
    lexer = token_stream('"" x')
    assert lexer.get_token() == ""
    assert lexer.get_token() == "x"


def test_lexer_unterminated_quote_returns_rest(token_stream):
    lexer = token_stream('"unterminated rest')
    assert lexer.get_token() == "unterminated rest"
    assert lexer.get_token() is None


def test_lexer_push_token_and_pop(token_stream):
    lexer = token_stream("")
    lexer.push_token("saved")
    lexer.push_token("second")
    assert lexer.pushback == ["saved", "second"]
    assert lexer.get_token() == "saved"
    assert lexer.get_token() == "second"
    assert lexer.get_token() is None


def test_lexer_push_token_none_is_preserved(token_stream):
    lexer = token_stream("")
    assert lexer.get_token() is None
    lexer.push_token(None)
    assert lexer.pushback == [None]
    assert lexer.get_token() is None
    assert lexer.pushback == []


def test_lexer_eof_returns_none_and_is_repeatable(token_stream):
    lexer = token_stream("")
    assert lexer.get_token() is None
    assert lexer.get_token() is None


def test_lexer_quoted_multiline_updates_lineno(token_stream):
    lexer = token_stream('"line1\nline2" x')
    assert lexer.get_token() == "line1\nline2"
    assert lexer.lineno == 2
    assert lexer.get_token() == "x"


def test_lexer_trailing_backslash(token_stream):
    lexer = token_stream("\\")
    assert lexer.get_token() == ""
    assert lexer.get_token() is None


def test_lexer_lineno_advances_across_token_lines(token_stream):
    lexer = token_stream("a\nb\nc\n")
    assert lexer.get_token() == "a"
    assert lexer.lineno == 2
    assert lexer.get_token() == "b"
    assert lexer.lineno == 3
    assert lexer.get_token() == "c"
    assert lexer.lineno == 4
    assert lexer.get_token() is None


# ---------------------------------------------------------------------------
# netrc: successful parsing
# ---------------------------------------------------------------------------

def test_parse_single_machine(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine example.com login bob password s3cret\n",
    )
    n = netrc(path)
    assert n.hosts == {"example.com": ("bob", "", "s3cret")}
    assert n.macros == {}
    assert n.authenticators("example.com") == ("bob", "", "s3cret")


def test_parse_user_is_alias_for_login(tmp_path):
    path = write_netrc(tmp_path, "machine h user alice password pw\n")
    n = netrc(path)
    assert n.hosts["h"] == ("alice", "", "pw")


def test_parse_account_field(tmp_path):
    path = write_netrc(
        tmp_path, "machine h login u account acct password pw\n"
    )
    assert netrc(path).hosts["h"] == ("u", "acct", "pw")


def test_parse_default_entry(tmp_path):
    path = write_netrc(tmp_path, "default login guest password pw\n")
    n = netrc(path)
    assert n.hosts["default"] == ("guest", "", "pw")


def test_parse_multiple_machines(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine a login ua password pa\n"
        "machine b login ub password pb\n"
        "machine c login uc\n",
    )
    n = netrc(path)
    assert set(n.hosts) == {"a", "b", "c"}
    assert n.hosts["a"] == ("ua", "", "pa")
    assert n.hosts["b"] == ("ub", "", "pb")
    assert n.hosts["c"] == ("uc", "", "")


def test_parse_missing_fields_default_to_empty(tmp_path):
    path = write_netrc(tmp_path, "machine only\n")
    assert netrc(path).hosts["only"] == ("", "", "")


def test_parse_quoted_machine_and_values(tmp_path):
    path = write_netrc(
        tmp_path,
        'machine "my host" login "user name" password "p w"\n',
    )
    n = netrc(path)
    assert n.hosts["my host"] == ("user name", "", "p w")


def test_parse_comments_top_level_and_inline(tmp_path):
    path = write_netrc(
        tmp_path,
        "# leading comment\n"
        "machine h login u password p # trailing comment\n"
        "# another comment\n"
        "machine h2 login u2 # c\n",
    )
    n = netrc(path)
    assert n.hosts["h"] == ("u", "", "p")
    assert n.hosts["h2"] == ("u2", "", "")


def test_parse_utf8_content(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine caf\u00e9 login jos\u00e9 password \u00fcber\n",
    )
    n = netrc(path)
    assert n.hosts["caf\u00e9"] == ("jos\u00e9", "", "\u00fcber")


def test_parse_blank_lines_and_extra_whitespace(tmp_path):
    path = write_netrc(
        tmp_path,
        "\n\n   machine   h   login   u   password   p   \n\n",
    )
    assert netrc(path).hosts["h"] == ("u", "", "p")


def test_parse_last_entry_finalized_at_eof(tmp_path):
    path = write_netrc(tmp_path, "machine h login u password p")
    assert netrc(path).hosts["h"] == ("u", "", "p")


def test_parse_empty_file(tmp_path):
    path = write_netrc(tmp_path, "")
    n = netrc(path)
    assert n.hosts == {}
    assert n.macros == {}


def test_parse_only_comments(tmp_path):
    path = write_netrc(tmp_path, "# one\n# two\n")
    assert netrc(path).hosts == {}


def test_parse_macdef(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine h login u password p\n"
        "macdef init\n"
        "cd /pub\n"
        "binary\n"
        "\n"
        "machine k login uk\n",
    )
    n = netrc(path)
    assert n.macros["init"] == ["cd /pub\n", "binary\n"]
    assert n.hosts["k"] == ("uk", "", "")


def test_parse_macdef_empty_body(tmp_path):
    path = write_netrc(tmp_path, "macdef empty\n\nmachine h\n")
    n = netrc(path)
    assert n.macros["empty"] == []
    assert "h" in n.hosts


def test_parse_macdef_at_eof_with_terminator(tmp_path):
    path = write_netrc(tmp_path, "macdef m\nline\n\n")
    assert netrc(path).macros["m"] == ["line\n"]


def test_parse_user_is_not_shadowed_by_quoted_form(tmp_path):
    path = write_netrc(tmp_path, 'machine h login "a b" password pw\n')
    assert netrc(path).hosts["h"] == ("a b", "", "pw")


# ---------------------------------------------------------------------------
# netrc: error conditions
# ---------------------------------------------------------------------------

def test_error_bad_toplevel_token(tmp_path):
    path = write_netrc(tmp_path, "garbage\n")
    with pytest.raises(NetrcParseError) as info:
        netrc(path)
    assert "bad toplevel token" in str(info.value)
    assert info.value.filename == path
    assert info.value.lineno == 2


def test_error_missing_machine_name(tmp_path):
    path = write_netrc(tmp_path, "machine\n")
    with pytest.raises(NetrcParseError) as info:
        netrc(path)
    assert "missing 'machine' name" in str(info.value)
    assert info.value.filename == path


def test_error_missing_default_name_is_not_possible(tmp_path):
    # ``default`` always synthesizes a name; it must parse fine at EOF.
    path = write_netrc(tmp_path, "default\n")
    assert netrc(path).hosts["default"] == ("", "", "")


def test_error_missing_machine_name_at_eof(tmp_path):
    path = write_netrc(tmp_path, "machine")
    with pytest.raises(NetrcParseError) as info:
        netrc(path)
    assert "missing 'machine' name" in str(info.value)


def test_error_nameless_macdef_hits_terminator_check(tmp_path):
    # The ``macdef`` branch consumes its name and loops before the
    # shared missing-name check, so a nameless macro surfaces as a
    # missing-terminator error instead.
    path = write_netrc(tmp_path, "macdef\n")
    with pytest.raises(NetrcParseError) as info:
        netrc(path)
    assert "Macro definition missing null line terminator" in str(info.value)


def test_error_bad_follower_token(tmp_path):
    path = write_netrc(tmp_path, "machine h bogus value\n")
    with pytest.raises(NetrcParseError) as info:
        netrc(path)
    assert "bad follower token" in str(info.value)
    assert info.value.filename == path


def test_error_macro_missing_terminator(tmp_path):
    path = write_netrc(tmp_path, "macdef m\nline one\nline two\n")
    with pytest.raises(NetrcParseError) as info:
        netrc(path)
    assert "Macro definition missing null line terminator" in str(info.value)


def test_file_not_found_propagates(tmp_path):
    missing = str(tmp_path / "does-not-exist")
    with pytest.raises(FileNotFoundError):
        netrc(missing)


def test_directory_path_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        netrc(str(tmp_path))


# ---------------------------------------------------------------------------
# netrc: encoding fallback
# ---------------------------------------------------------------------------

def test_unicode_decode_error_falls_back_to_locale(monkeypatch, tmp_path):
    path = write_netrc(tmp_path, "machine h login u password p\n")
    real_open = builtins.open
    seen = []

    def fake_open(file, *args, **kwargs):
        seen.append(kwargs.get("encoding"))
        if kwargs.get("encoding") == "utf-8":
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    n = netrc(path)
    assert n.hosts["h"] == ("u", "", "p")
    assert seen[0] == "utf-8"
    assert seen[1] == "locale"


def test_unicode_decode_error_in_both_encodings_propagates(monkeypatch, tmp_path):
    path = write_netrc(tmp_path, "machine h\n")

    def fake_open(file, *args, **kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start")

    monkeypatch.setattr(builtins, "open", fake_open)
    with pytest.raises(UnicodeDecodeError):
        netrc(path)


# ---------------------------------------------------------------------------
# netrc: security check
# ---------------------------------------------------------------------------

def _use_default_netrc(monkeypatch, tmp_path, text):
    """Make ``netrc()`` (file=None) read ``tmp_path/.netrc``."""
    write_netrc(tmp_path, text)
    monkeypatch.setattr(
        netrc_mod.os.path, "expanduser", lambda p: str(tmp_path)
    )
    return str(tmp_path / ".netrc")


def test_security_check_skipped_for_explicit_file(tmp_path, monkeypatch):
    path = write_netrc(tmp_path, "machine h login root password p\n")
    os.chmod(path, 0o666)
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    # An explicit file is never treated as ~/.netrc: even a world-writable
    # file is parsed without complaint.
    assert netrc(path).hosts["h"] == ("root", "", "p")


def test_security_check_skipped_for_anonymous(monkeypatch, tmp_path):
    path = _use_default_netrc(monkeypatch, tmp_path,
                              "default login anonymous password p\n")
    os.chmod(path, 0o666)
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    # ``default`` with login ``anonymous`` must not trigger permission errors
    # even though the file is world-writable.
    n = netrc()
    assert n.hosts["default"] == ("anonymous", "", "p")


def test_security_check_rejects_wrong_owner(monkeypatch, tmp_path):
    _use_default_netrc(monkeypatch, tmp_path,
                       "default login bob password p\n")
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 1000)
    monkeypatch.setattr(
        netrc_mod.os, "fstat", lambda fd: fake_stat(0o600, uid=4321)
    )

    with pytest.raises(NetrcParseError) as info:
        netrc()
    assert "does not match current user" in str(info.value)


def test_security_check_rejects_group_or_other_access(monkeypatch, tmp_path):
    _use_default_netrc(monkeypatch, tmp_path,
                       "default login bob password p\n")
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 1000)
    monkeypatch.setattr(
        netrc_mod.os, "fstat", lambda fd: fake_stat(0o644, uid=1000)
    )

    with pytest.raises(NetrcParseError) as info:
        netrc()
    assert "access too permissive" in str(info.value)


def test_security_check_accepts_private_owned_file(monkeypatch, tmp_path):
    _use_default_netrc(monkeypatch, tmp_path,
                       "default login bob password p\n")
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 1000)
    monkeypatch.setattr(
        netrc_mod.os, "fstat", lambda fd: fake_stat(0o600, uid=1000)
    )
    assert netrc().hosts["default"] == ("bob", "", "p")


def test_security_check_accepts_owner_only_exec_bits(monkeypatch, tmp_path):
    _use_default_netrc(monkeypatch, tmp_path,
                       "default login bob password p\n")
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 1000)
    monkeypatch.setattr(
        netrc_mod.os, "fstat", lambda fd: fake_stat(0o700, uid=1000)
    )
    assert netrc().hosts["default"] == ("bob", "", "p")


def test_security_check_reads_default_file_path(monkeypatch, tmp_path):
    seen = []
    write_netrc(tmp_path, "machine h login bob password p\n")
    monkeypatch.setattr(
        netrc_mod.os.path, "expanduser", lambda p: seen.append(p) or str(tmp_path)
    )
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 1000)
    monkeypatch.setattr(
        netrc_mod.os, "fstat", lambda fd: fake_stat(0o600, uid=1000)
    )
    assert netrc().hosts["h"] == ("bob", "", "p")
    assert seen == ["~"]


def test_security_check_disabled_by_platform(monkeypatch, tmp_path):
    _use_default_netrc(monkeypatch, tmp_path,
                       "default login bob password p\n")
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: False)
    # Even a permissive file is accepted when the platform cannot check.
    assert netrc().hosts["default"] == ("bob", "", "p")


def test_security_check_direct_call_valid(monkeypatch, tmp_path):
    path = write_netrc(tmp_path, "x\n")
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 1000)
    monkeypatch.setattr(
        netrc_mod.os, "fstat", lambda fd: fake_stat(0o600, uid=1000)
    )
    n = object.__new__(netrc)
    with builtins.open(path, encoding="utf-8") as fp:
        assert n._security_check(fp, True, "bob") is None


def test_security_check_direct_call_anonymous_short_circuits(
    monkeypatch, tmp_path
):
    # A world-writable file would fail the permission check, but the
    # ``anonymous`` short-circuit must accept it.
    path = write_netrc(tmp_path, "x\n")
    os.chmod(path, 0o666)
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    n = object.__new__(netrc)
    with builtins.open(path, encoding="utf-8") as fp:
        assert n._security_check(fp, True, "anonymous") is None


def test_security_check_direct_call_non_default_short_circuits(
    monkeypatch, tmp_path
):
    path = write_netrc(tmp_path, "x\n")
    os.chmod(path, 0o666)
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    n = object.__new__(netrc)
    with builtins.open(path, encoding="utf-8") as fp:
        assert n._security_check(fp, False, "bob") is None


# ---------------------------------------------------------------------------
# authenticators
# ---------------------------------------------------------------------------

def test_authenticators_exact_host(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine a login ua password pa\n"
        "default login d password pd\n",
    )
    n = netrc(path)
    assert n.authenticators("a") == ("ua", "", "pa")


def test_authenticators_falls_back_to_default(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine a login ua password pa\n"
        "default login d password pd\n",
    )
    n = netrc(path)
    assert n.authenticators("missing") == ("d", "", "pd")


def test_authenticators_returns_none_without_default(tmp_path):
    path = write_netrc(tmp_path, "machine a login ua password pa\n")
    n = netrc(path)
    assert n.authenticators("missing") is None
    assert n.authenticators("a") == ("ua", "", "pa")


def test_authenticators_empty_instance():
    n = object.__new__(netrc)
    n.hosts = {}
    n.macros = {}
    assert n.authenticators("anything") is None


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

def test_repr_machine_without_account(tmp_path):
    path = write_netrc(tmp_path, "machine h login u password p\n")
    assert repr(netrc(path)) == "machine h\n\tlogin u\n\tpassword p\n"


def test_repr_machine_with_account(tmp_path):
    path = write_netrc(tmp_path, "machine h login u account a password p\n")
    assert repr(netrc(path)) == (
        "machine h\n\tlogin u\n\taccount a\n\tpassword p\n"
    )


def test_repr_multiple_hosts_order(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine first login f password fp\n"
        "machine second login s password sp\n",
    )
    assert repr(netrc(path)) == (
        "machine first\n\tlogin f\n\tpassword fp\n"
        "machine second\n\tlogin s\n\tpassword sp\n"
    )


def test_repr_macros(tmp_path):
    path = write_netrc(tmp_path, "macdef m\nline1\nline2\n\n")
    assert repr(netrc(path)) == "macdef m\nline1\nline2\n\n"


def test_repr_empty():
    n = object.__new__(netrc)
    n.hosts = {}
    n.macros = {}
    assert repr(n) == ""


def test_repr_round_trip(tmp_path):
    original = write_netrc(
        tmp_path,
        "machine a login ua password pa\n"
        "machine b login ub account ab password pb\n"
        "default login d password pd\n"
        "macdef m\necho hi\n\n",
    )
    first = netrc(original)
    dumped = repr(first)
    second_path = write_netrc(tmp_path, dumped, name="second.netrc")
    second = netrc(second_path)
    assert second.hosts == first.hosts
    assert second.macros == first.macros


# ---------------------------------------------------------------------------
# generic invariants
# ---------------------------------------------------------------------------

def test_authenticators_values_are_tuples_of_str(tmp_path):
    path = write_netrc(tmp_path, "machine h login u account a password p\n")
    creds = netrc(path).authenticators("h")
    assert isinstance(creds, tuple)
    assert len(creds) == 3
    assert all(isinstance(part, str) for part in creds)


def test_hosts_values_are_three_tuples(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine a login u password p\n"
        "default account only\n",
    )
    for value in netrc(path).hosts.values():
        assert isinstance(value, tuple)
        assert len(value) == 3


def test_macros_values_are_lists_of_lines(tmp_path):
    path = write_netrc(tmp_path, "macdef m\none\ntwo\n\n")
    macros = netrc(path).macros
    assert isinstance(macros["m"], list)
    assert all(line.endswith("\n") for line in macros["m"])


def test_parsing_is_deterministic(tmp_path):
    text = (
        "machine a login ua password pa\n"
        "machine b login ub password pb\n"
        "default login d password pd\n"
    )
    path = write_netrc(tmp_path, text)
    results = [netrc(path).hosts for _ in range(5)]
    assert all(r == results[0] for r in results)


# ---------------------------------------------------------------------------
# additional edge cases
# ---------------------------------------------------------------------------

def test_missing_field_value_at_eof_becomes_empty_string(tmp_path):
    cases = {
        "machine h login\n": ("", "", ""),
        "machine h password\n": ("", "", ""),
        "machine h account\n": ("", "", ""),
    }
    for text, expected in cases.items():
        path = write_netrc(tmp_path, text, name="case.netrc")
        assert netrc(path).hosts["h"] == expected


def test_field_value_that_looks_like_keyword(tmp_path):
    path = write_netrc(tmp_path, "machine h login machine password default\n")
    assert netrc(path).hosts["h"] == ("machine", "", "default")


def test_repeated_login_last_value_wins(tmp_path):
    path = write_netrc(tmp_path, "machine h login a login b\n")
    assert netrc(path).hosts["h"][0] == "b"


def test_user_then_login_last_value_wins(tmp_path):
    path = write_netrc(tmp_path, "machine h user a login b\n")
    assert netrc(path).hosts["h"][0] == "b"


def test_repeated_password_and_account_last_value_wins(tmp_path):
    path = write_netrc(
        tmp_path, "machine h password p1 password p2 account a1 account a2\n"
    )
    assert netrc(path).hosts["h"] == ("", "a2", "p2")


def test_quoted_hash_is_a_value_not_a_comment(tmp_path):
    path = write_netrc(
        tmp_path, 'machine h login "#user" password "#pw"\n'
    )
    assert netrc(path).hosts["h"] == ("#user", "", "#pw")


def test_hash_only_comment_line_is_skipped(tmp_path):
    path = write_netrc(tmp_path, "#\nmachine h login u password p\n")
    assert netrc(path).hosts["h"] == ("u", "", "p")


def test_hash_attached_comment_token_is_skipped(tmp_path):
    path = write_netrc(
        tmp_path, "#attached\nmachine h login u password p\n"
    )
    assert netrc(path).hosts["h"] == ("u", "", "p")


def test_comment_between_entry_fields(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine h\n"
        "login u # inline\n"
        "# full line\n"
        "password p\n",
    )
    assert netrc(path).hosts["h"] == ("u", "", "p")


def test_machine_name_starting_with_hash(tmp_path):
    path = write_netrc(tmp_path, 'machine "#host" login u password p\n')
    assert netrc(path).hosts["#host"] == ("u", "", "p")


def test_escaped_characters_in_values(tmp_path):
    path = write_netrc(tmp_path, r"machine h login a\ b password p\ q" + "\n")
    assert netrc(path).hosts["h"] == ("a b", "", "p q")


def test_authenticators_returns_stored_object(tmp_path):
    path = write_netrc(tmp_path, "machine h login u password p\n")
    n = netrc(path)
    assert n.authenticators("h") is n.hosts["h"]


def test_macdef_does_not_become_a_host(tmp_path):
    path = write_netrc(tmp_path, "macdef m\nbody\n\n")
    n = netrc(path)
    assert n.hosts == {}
    assert n.macros == {"m": ["body\n"]}


def test_multiple_macdefs(tmp_path):
    path = write_netrc(
        tmp_path,
        "macdef a\nline a\n\nmacdef b\nline b\n\n",
    )
    n = netrc(path)
    assert n.macros == {"a": ["line a\n"], "b": ["line b\n"]}


def test_macdef_then_default(tmp_path):
    path = write_netrc(
        tmp_path, "macdef m\nx\n\ndefault login d password p\n"
    )
    n = netrc(path)
    assert n.macros["m"] == ["x\n"]
    assert n.hosts["default"] == ("d", "", "p")


def test_default_then_machine_precedence_in_authenticators(tmp_path):
    path = write_netrc(
        tmp_path,
        "default login d password pd\n"
        "machine h login h password ph\n",
    )
    n = netrc(path)
    assert n.authenticators("h") == ("h", "", "ph")
    assert n.authenticators("other") == ("d", "", "pd")


def test_repr_order_is_insertion_order(tmp_path):
    path = write_netrc(
        tmp_path,
        "machine z login uz password pz\n"
        "machine a login ua password pa\n"
    )
    dumped = repr(netrc(path))
    assert dumped.index("machine z") < dumped.index("machine a")


def test_repr_omits_empty_account_line(tmp_path):
    path = write_netrc(tmp_path, "machine h login u password p\n")
    assert "account" not in repr(netrc(path))


def test_repr_includes_nonempty_account_line(tmp_path):
    path = write_netrc(tmp_path, "machine h login u account a password p\n")
    assert "\taccount a\n" in repr(netrc(path))

