"""Deterministic pytest suite for the installed ``netrc`` module.

Covers NetrcParseError, _netrclex, netrc parsing (machines, default,
macdef, comments, escapes, error paths), authenticators(), __repr__,
_security_check(), and the module helpers _can_security_check/_getpwuid.

All symbols are imported from the real installed ``netrc`` package.
"""
import io
import locale
import os
import stat
import sys
import types

import pytest

import netrc as netrc_mod
from netrc import NetrcParseError, netrc

# ---------------------------------------------------------------- helpers


def write(tmp_path, text, name=".netrc", encoding="utf-8"):
    p = tmp_path / name
    p.write_text(text, encoding=encoding)
    return str(p)


def write_bytes(tmp_path, data, name=".netrc"):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def new_netrc():
    """An unparsed instance so _parse() can be driven directly."""
    obj = netrc.__new__(netrc)
    obj.hosts = {}
    obj.macros = {}
    return obj


class FakeFile:
    """Object exposing just the fileno() interface _security_check needs."""

    def __init__(self, fd=3):
        self._fd = fd

    def fileno(self):
        return self._fd


class FakeStat:
    def __init__(self, st_uid=1000, st_mode=0o600):
        self.st_uid = st_uid
        self.st_mode = st_mode


class OsShim:
    """Proxy for ``netrc.os`` that overrides only fstat()/getuid()."""

    def __init__(self, st, uid=1000):
        self._st = st
        self._uid = uid

    def __getattr__(self, name):
        return getattr(os, name)

    def fstat(self, fd):
        return self._st

    def getuid(self):
        return self._uid


# ---------------------------------------------------------------- module API


def test_all_exports():
    assert netrc_mod.__all__ == ["netrc", "NetrcParseError"]


def test_module_is_the_real_installed_one():
    # Guard against accidentally testing the read-only reference copy.
    assert netrc_mod.__name__ == "netrc"
    assert "target_source_readonly" not in repr(netrc_mod)


def test_symbols_are_importable_and_callable():
    assert callable(netrc)
    assert issubclass(NetrcParseError, Exception)


# ---------------------------------------------------------------- NetrcParseError


def test_parse_error_attributes_and_args():
    err = NetrcParseError("bad thing", "/tmp/x", 7)
    assert err.msg == "bad thing"
    assert err.filename == "/tmp/x"
    assert err.lineno == 7
    assert err.args == ("bad thing",)
    assert isinstance(err, Exception)


def test_parse_error_defaults_are_none():
    err = NetrcParseError("oops")
    assert err.filename is None
    assert err.lineno is None
    assert err.msg == "oops"


def test_parse_error_str_format():
    err = NetrcParseError("msg", "file.netrc", 3)
    assert str(err) == "msg (file.netrc, line 3)"


def test_parse_error_str_with_none_placeholders():
    err = NetrcParseError("msg")
    assert str(err) == "msg (None, line None)"


def test_parse_error_can_be_raised_and_caught():
    with pytest.raises(NetrcParseError) as ei:
        raise NetrcParseError("boom", "f", 1)
    assert ei.value.lineno == 1
    assert str(ei.value) == "boom (f, line 1)"


# ---------------------------------------------------------------- _netrclex


def lex(text):
    return netrc_mod._netrclex(io.StringIO(text))


def tokens(text):
    lx = lex(text)
    out = []
    while True:
        t = lx.get_token()
        if not t:
            break
        out.append(t)
    return out


def test_lexer_initial_state():
    lx = lex("abc")
    assert lx.lineno == 1
    assert lx.whitespace == "\n\t\r "
    assert lx.pushback == []


def test_lexer_simple_tokens():
    assert tokens("machine example.com\n") == ["machine", "example.com"]


def test_lexer_skips_all_whitespace_kinds():
    assert tokens("\t\r\n  a\t\tb\r\nc ") == ["a", "b", "c"]


def test_lexer_empty_input_yields_empty_token():
    assert lex("").get_token() == ""
    assert lex("   \n\t \r ").get_token() == ""


def test_lexer_eof_keeps_returning_empty():
    lx = lex("only")
    assert lx.get_token() == "only"
    assert lx.get_token() == ""
    assert lx.get_token() == ""


def test_lexer_counts_newlines():
    lx = lex("a\nb\nc")
    assert lx.lineno == 1
    assert lx.get_token() == "a"
    assert lx.lineno == 2
    assert lx.get_token() == "b"
    assert lx.lineno == 3
    assert lx.get_token() == "c"


def test_lexer_newline_inside_quotes_counts():
    lx = lex('"a\nb"')
    assert lx.get_token() == "a\nb"
    assert lx.lineno == 2


def test_lexer_quoted_token_keeps_spaces():
    assert tokens('machine "my host.example"\n') == ["machine", "my host.example"]


def test_lexer_quoted_token_escaping_keeps_next_char_literally():
    # Inside quotes a backslash is dropped and the following char kept as-is.
    assert tokens('"a\\"b"') == ['a"b']


def test_lexer_unquoted_backslash_escape():
    assert tokens("\\machine host") == ["machine", "host"]


def test_lexer_empty_quoted_token():
    lx = lex('"" x')
    assert lx.get_token() == ""
    assert lx.get_token() == "x"


def test_lexer_push_token_is_fifo_and_precedes_stream():
    lx = lex("stream")
    lx.push_token("first")
    lx.push_token("second")
    assert lx.pushback == ["first", "second"]
    assert lx.get_token() == "first"
    assert lx.get_token() == "second"
    assert lx.get_token() == "stream"


def test_lexer_read_char_returns_one_char_and_tracks_lines():
    lx = lex("x\ny")
    assert lx._read_char() == "x"
    assert lx._read_char() == "\n"
    assert lx.lineno == 2
    assert lx._read_char() == "y"
    assert lx._read_char() == ""


# ---------------------------------------------------------------- parsing basics


def test_parse_single_machine_full_entry(tmp_path):
    f = write(tmp_path, "machine example.com\n\tlogin alice\n"
                        "\taccount acct\n\tpassword s3cr3t\n")
    n = netrc(f)
    assert n.hosts == {"example.com": ("alice", "acct", "s3cr3t")}
    assert n.macros == {}


def test_parse_login_defaults_to_empty_strings(tmp_path):
    assert netrc(write(tmp_path, "machine example.com\n")).hosts["example.com"] == ("", "", "")


def test_parse_account_is_optional(tmp_path):
    assert netrc(write(tmp_path, "machine h\nlogin l\npassword p\n")).hosts["h"] == ("l", "", "p")


def test_parse_user_is_alias_for_login(tmp_path):
    assert netrc(write(tmp_path, "machine h\nuser u\npassword p\n")).hosts["h"] == ("u", "", "p")


def test_parse_multiple_machines_are_independent(tmp_path):
    f = write(tmp_path,
              "machine a\n\tlogin au\n\tpassword ap\n"
              "machine b\n\tuser bu\n\taccount ba\n\tpassword bp\n")
    assert netrc(f).hosts == {"a": ("au", "", "ap"), "b": ("bu", "ba", "bp")}


def test_parse_duplicate_machine_overwrites_previous(tmp_path):
    f = write(tmp_path, "machine dup\nlogin first\npassword 1\n"
                        "machine dup\nlogin second\npassword 2\n")
    assert netrc(f).hosts == {"dup": ("second", "", "2")}


def test_parse_default_entry(tmp_path):
    f = write(tmp_path, "machine h\nlogin hu\npassword hp\n"
                        "default\n\tlogin du\n\tpassword dp\n")
    n = netrc(f)
    assert n.hosts["default"] == ("du", "", "dp")
    assert n.hosts["h"] == ("hu", "", "hp")
    assert len(n.hosts) == 2


def test_parse_default_can_come_first(tmp_path):
    f = write(tmp_path, "default login d password p\nmachine h login x password y\n")
    n = netrc(f)
    assert n.hosts["default"] == ("d", "", "p")
    assert n.hosts["h"] == ("x", "", "y")


def test_parse_entries_values_order_is_flexible(tmp_path):
    assert netrc(write(tmp_path, "machine h\npassword p\nlogin l\naccount a\n")).hosts["h"] == ("l", "a", "p")


def test_parse_hosts_values_are_tuples_of_three(tmp_path):
    f = write(tmp_path, "machine h login l password p\n")
    entry = netrc(f).hosts["h"]
    assert isinstance(entry, tuple) and len(entry) == 3


def test_parse_empty_file(tmp_path):
    n = netrc(write(tmp_path, ""))
    assert n.hosts == {} and n.macros == {}


def test_parse_whitespace_only_file(tmp_path):
    n = netrc(write(tmp_path, "\n\n \t\r\n"))
    assert n.hosts == {} and n.macros == {}


def test_parse_crlf_line_endings(tmp_path):
    assert netrc(write(tmp_path, "machine h\r\n\tlogin l\r\n\tpassword p\r\n")).hosts["h"] == ("l", "", "p")


def test_parse_no_trailing_newline(tmp_path):
    assert netrc(write(tmp_path, "machine h login l password p")).hosts["h"] == ("l", "", "p")


def test_parse_machine_name_is_pushed_back_correctly(tmp_path):
    # A machine keyword must terminate the previous entry without being lost.
    f = write(tmp_path, "machine a\nmachine b\nmachine c\n")
    assert set(netrc(f).hosts) == {"a", "b", "c"}


def test_parse_quoted_values(tmp_path):
    f = write(tmp_path, 'machine h login "my user" password "p w d"\n')
    assert netrc(f).hosts["h"] == ("my user", "", "p w d")


def test_parse_two_machines_on_one_line(tmp_path):
    f = write(tmp_path, "machine a login al password ap machine b login bl password bp\n")
    assert netrc(f).hosts == {"a": ("al", "", "ap"), "b": ("bl", "", "bp")}


# ---------------------------------------------------------------- comments


def test_parse_toplevel_comment_line_skipped(tmp_path):
    f = write(tmp_path, "# a comment\nmachine h\nlogin l\npassword p\n")
    assert netrc(f).hosts == {"h": ("l", "", "p")}


def test_parse_bare_hash_without_space_skipped(tmp_path):
    f = write(tmp_path, "#comment\nmachine h\nlogin l\npassword p\n")
    assert netrc(f).hosts["h"] == ("l", "", "p")


def test_parse_comment_between_entries(tmp_path):
    f = write(tmp_path, "machine a\npassword 1\n# note\nmachine b\npassword 2\n")
    n = netrc(f)
    assert n.hosts["a"] == ("", "", "1")
    assert n.hosts["b"] == ("", "", "2")


def test_parse_inline_comment_inside_entry(tmp_path):
    f = write(tmp_path, "machine h\n# comment here\nlogin l\npassword p\n")
    assert netrc(f).hosts["h"] == ("l", "", "p")


def test_parse_comment_at_end_of_entry(tmp_path):
    f = write(tmp_path, "machine h login l password p # trailing\n")
    assert netrc(f).hosts["h"] == ("l", "", "p")


# ---------------------------------------------------------------- macdef


def test_parse_macdef_collects_lines(tmp_path):
    f = write(tmp_path, "macdef init\ncd /pub\nbinary\n\nmachine h login l password p\n")
    n = netrc(f)
    assert n.macros == {"init": ["cd /pub\n", "binary\n"]}
    assert n.hosts["h"] == ("l", "", "p")


def test_parse_macdef_terminated_by_eof_after_blank_line(tmp_path):
    f = write(tmp_path, "macdef m\nline\n\n")
    assert netrc(f).macros == {"m": ["line\n"]}


def test_parse_macdef_with_blank_first_line(tmp_path):
    f = write(tmp_path, "macdef m\n\n")
    assert netrc(f).macros == {"m": []}


def test_parse_multiple_macros(tmp_path):
    f = write(tmp_path, "macdef m1\n\nmacdef m2\nline\n\n")
    assert netrc(f).macros == {"m1": [], "m2": ["line\n"]}


def test_parse_macdef_before_machine(tmp_path):
    f = write(tmp_path, "macdef m\nx\n\nmachine h login l password p\n")
    n = netrc(f)
    assert n.macros == {"m": ["x\n"]}
    assert n.hosts["h"] == ("l", "", "p")


def test_parse_macdef_missing_terminator_raises(tmp_path):
    f = write(tmp_path, "macdef init\ncd /pub\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert ei.value.msg == "Macro definition missing null line terminator."
    assert ei.value.filename == f
    assert isinstance(ei.value.lineno, int)


def test_parse_macdef_empty_name_raises_terminator_error(tmp_path):
    # 'macdef' with no name reaches the macro-body loop and fails there.
    f = write(tmp_path, "macdef\n\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert "Macro definition missing null line terminator." in ei.value.msg


def test_parse_macdef_empty_name_registers_macro_before_failing(tmp_path):
    f = write(tmp_path, "macdef\n\n")
    n = new_netrc()
    with open(f, encoding="utf-8") as fp:
        with pytest.raises(NetrcParseError):
            n._parse(f, fp, False)
    assert n.macros == {"": []}
    assert n.hosts == {}


def test_parse_macdef_at_eof_raises_terminator_error(tmp_path):
    f = write(tmp_path, "macdef\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert ei.value.msg == "Macro definition missing null line terminator."
    assert ei.value.filename == f
    assert isinstance(ei.value.lineno, int)


# ---------------------------------------------------------------- error paths


def test_parse_bad_toplevel_token_raises(tmp_path):
    f = write(tmp_path, "bogus token\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert ei.value.msg == "bad toplevel token 'bogus'"
    assert ei.value.filename == f
    assert ei.value.lineno == 1


def test_parse_missing_machine_name_raises(tmp_path):
    f = write(tmp_path, "machine\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert ei.value.msg == "missing 'machine' name"
    assert ei.value.filename == f


def test_parse_bad_follower_token_raises(tmp_path):
    f = write(tmp_path, "machine h\nfrobnicate x\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert ei.value.msg == "bad follower token 'frobnicate'"


def test_parse_error_lineno_tracks_position(tmp_path):
    f = write(tmp_path, "\n\nmachine h\n\nbogus\n")
    with pytest.raises(NetrcParseError) as ei:
        netrc(f)
    assert ei.value.msg == "bad follower token 'bogus'"
    assert ei.value.lineno >= 4


def test_parse_partial_state_kept_when_error_raised_later(tmp_path):
    f = write(tmp_path, "machine good login l password p\nmachine bad\nwrong token\n")
    n = new_netrc()
    with open(f, encoding="utf-8") as fp:
        with pytest.raises(NetrcParseError):
            n._parse(f, fp, False)
    assert n.hosts["good"] == ("l", "", "p")


def test_missing_file_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        netrc(str(tmp_path / "does-not-exist.netrc"))


def test_nonexistent_absolute_path_raises_oserror():
    with pytest.raises(OSError):
        netrc(os.path.join(os.sep, "definitely", "not", "here"))


def test_default_file_is_expanded_home_dot_netrc(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".netrc").write_text("machine h login l password p\n", encoding="utf-8")
    monkeypatch.setattr(netrc_mod.os.path, "expanduser", lambda p: str(home))
    assert netrc().hosts["h"] == ("l", "", "p")


def test_default_file_path_uses_expanduser_argument(tmp_path, monkeypatch):
    seen = []
    home = tmp_path / "home"
    home.mkdir()
    (home / ".netrc").write_text("machine h login l password p\n", encoding="utf-8")

    def spy(path):
        seen.append(path)
        return str(home)

    monkeypatch.setattr(netrc_mod.os.path, "expanduser", spy)
    netrc()
    assert seen == ["~"]


def test_utf8_values_are_decoded(tmp_path):
    f = write(tmp_path, "machine h\u00e9 login l password p\u00e4ss\n")
    assert netrc(f).hosts["h\u00e9"] == ("l", "", "p\u00e4ss")


def test_locale_encoding_fallback(tmp_path):
    enc = locale.getencoding()
    if enc.lower().replace("-", "") in ("utf8", "utf"):
        pytest.skip("locale encoding is already utf-8")
    text = "machine \u4e2d\u6587 login l password p\n"
    data = text.encode(enc)
    if data == text.encode("utf-8"):
        pytest.skip("locale encoding is byte-compatible with utf-8")
    f = write_bytes(tmp_path, data)
    assert netrc(f).hosts["\u4e2d\u6587"] == ("l", "", "p")


def test_undecodable_file_raises_unicode_error(tmp_path):
    raw = b"machine \xff\xfe\xff login l password p\n"
    try:
        raw.decode(locale.getencoding())
    except UnicodeDecodeError:
        pass
    else:
        pytest.skip("locale codec happens to decode the probe bytes")
    with pytest.raises(UnicodeDecodeError):
        netrc(write_bytes(tmp_path, raw))


# ---------------------------------------------------------------- authenticators


def test_authenticators_exact_host(tmp_path):
    f = write(tmp_path, "machine h\nlogin l\naccount a\npassword p\n")
    assert netrc(f).authenticators("h") == ("l", "a", "p")


def test_authenticators_unknown_host_without_default_is_none(tmp_path):
    f = write(tmp_path, "machine h\nlogin l\npassword p\n")
    assert netrc(f).authenticators("other") is None


def test_authenticators_falls_back_to_default(tmp_path):
    f = write(tmp_path, "machine h login l password p\n"
                        "default login dl account da password dp\n")
    n = netrc(f)
    assert n.authenticators("unknown") == ("dl", "da", "dp")
    assert n.authenticators("h") == ("l", "", "p")


def test_authenticators_lookup_by_default_name(tmp_path):
    f = write(tmp_path, "default login dl password dp\n")
    assert netrc(f).authenticators("default") == ("dl", "", "dp")


def test_authenticators_on_empty_netrc_is_none(tmp_path):
    assert netrc(write(tmp_path, "")).authenticators("anything") is None


def test_authenticators_returns_the_stored_tuple(tmp_path):
    n = netrc(write(tmp_path, "machine h login l password p\n"))
    assert n.authenticators("h") is n.hosts["h"]


def test_authenticators_empty_host_string(tmp_path):
    n = netrc(write(tmp_path, ""))
    assert n.authenticators("") is None


# ---------------------------------------------------------------- __repr__


def test_repr_single_machine_format(tmp_path):
    n = netrc(write(tmp_path, "machine h\nlogin l\npassword p\n"))
    assert repr(n) == "machine h\n\tlogin l\n\tpassword p\n"


def test_repr_includes_account_when_present(tmp_path):
    n = netrc(write(tmp_path, "machine h login l account a password p\n"))
    assert repr(n) == "machine h\n\tlogin l\n\taccount a\n\tpassword p\n"


def test_repr_omits_account_when_empty(tmp_path):
    out = repr(netrc(write(tmp_path, "machine h login l password p\n")))
    assert "account" not in out
    assert out.count("machine") == 1


def test_repr_of_empty_netrc_is_empty_string(tmp_path):
    assert repr(netrc(write(tmp_path, ""))) == ""


def test_repr_lists_machines_in_insertion_order(tmp_path):
    n = netrc(write(tmp_path, "machine a login l password p\n"
                              "machine b login l password p\n"))
    assert repr(n).index("machine a") < repr(n).index("machine b")
    assert list(n.hosts) == ["a", "b"]


def test_repr_roundtrip_hosts(tmp_path):
    text = ("machine a\n\tlogin au\n\taccount aa\n\tpassword ap\n"
            "machine b\n\tlogin bu\n\tpassword bp\n")
    n = netrc(write(tmp_path, text))
    reparsed = netrc(write(tmp_path, repr(n), name="reparsed.netrc"))
    assert reparsed.hosts == n.hosts
    assert repr(reparsed) == repr(n)


def test_repr_roundtrip_macros(tmp_path):
    text = "macdef init\ncd /pub\nbinary\n\nmachine h login l password p\n"
    n = netrc(write(tmp_path, text))
    reparsed = netrc(write(tmp_path, repr(n), name="reparsed.netrc"))
    assert reparsed.macros == n.macros
    assert reparsed.hosts == n.hosts


def test_repr_empty_values_reparse_quirk(tmp_path):
    # repr() writes "login \n\tpassword \n" with empty values, and re-parsing
    # that lets the next keyword be swallowed as the login value.
    n = netrc(write(tmp_path, "machine h\n"))
    assert repr(n) == "machine h\n\tlogin \n\tpassword \n"
    reparsed = netrc(write(tmp_path, repr(n), name="r.netrc"))
    assert reparsed.hosts == {"h": ("password", "", "")}


def test_str_matches_repr(tmp_path):
    n = netrc(write(tmp_path, "machine h login l password p\n"))
    assert str(n) == repr(n)


# ---------------------------------------------------------------- helpers


def test_can_security_check_matches_platform():
    expected = os.name == "posix" and hasattr(os, "getuid")
    assert netrc_mod._can_security_check() == expected


def test_can_security_check_returns_bool():
    assert isinstance(netrc_mod._can_security_check(), bool)


def test_can_security_check_false_when_no_getuid(monkeypatch):
    monkeypatch.setattr(netrc_mod.os, "name", "posix")
    monkeypatch.delattr(netrc_mod.os, "getuid", raising=False)
    assert netrc_mod._can_security_check() is False


def test_can_security_check_false_when_not_posix(monkeypatch):
    monkeypatch.setattr(netrc_mod.os, "name", "java")
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 0, raising=False)
    assert netrc_mod._can_security_check() is False


def test_can_security_check_true_with_posix_and_getuid(monkeypatch):
    monkeypatch.setattr(netrc_mod.os, "name", "posix")
    monkeypatch.setattr(netrc_mod.os, "getuid", lambda: 0, raising=False)
    assert netrc_mod._can_security_check() is True


def test_getpwuid_returns_string():
    assert isinstance(netrc_mod._getpwuid(0), str)


def test_getpwuid_lookup_error_fallback(monkeypatch):
    fake = types.ModuleType("pwd")

    def boom(uid):
        raise LookupError("no such user")

    fake.getpwuid = boom
    monkeypatch.setitem(sys.modules, "pwd", fake)
    assert netrc_mod._getpwuid(4242) == "uid 4242"


def test_getpwuid_import_error_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "pwd", None)
    assert netrc_mod._getpwuid(7) == "uid 7"


def test_getpwuid_uses_first_field(monkeypatch):
    fake = types.ModuleType("pwd")
    fake.getpwuid = lambda uid: ("alice", "pw", 1000)
    monkeypatch.setitem(sys.modules, "pwd", fake)
    assert netrc_mod._getpwuid(1000) == "alice"


def test_getpwuid_keyerror_is_lookuperror_fallback(monkeypatch):
    # KeyError subclasses LookupError, so the same fallback handles it.
    fake = types.ModuleType("pwd")
    fake.getpwuid = lambda uid: (_ for _ in ()).throw(KeyError(uid))
    monkeypatch.setitem(sys.modules, "pwd", fake)
    assert netrc_mod._getpwuid(11) == "uid 11"


def test_getpwuid_non_lookup_errors_propagate(monkeypatch):
    fake = types.ModuleType("pwd")
    fake.getpwuid = lambda uid: (_ for _ in ()).throw(TypeError("boom"))
    monkeypatch.setitem(sys.modules, "pwd", fake)
    with pytest.raises(TypeError):
        netrc_mod._getpwuid(3)


# ---------------------------------------------------------------- _security_check


@pytest.fixture
def enabled_security(monkeypatch):
    """Force the posix-only branch of _security_check to execute.

    Only netrc's own view of ``os`` is replaced (via OsShim) so pytest's
    internal use of ``os.fstat`` during capture keeps working.
    """
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)

    def install(st, uid=1000):
        monkeypatch.setattr(netrc_mod, "os", OsShim(st, uid))

    return install


def test_security_check_skipped_when_not_posix(tmp_path, monkeypatch):
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: False)
    n = netrc(write(tmp_path, "machine h login l password p\n"))
    assert n._security_check(FakeFile(), True, "l") is None


def test_security_check_passes_for_owner_only_file(enabled_security):
    enabled_security(FakeStat(st_uid=1000, st_mode=0o600))
    assert new_netrc()._security_check(FakeFile(), True, "l") is None


def test_security_check_owner_mismatch_raises(enabled_security):
    enabled_security(FakeStat(st_uid=999, st_mode=0o600))
    with pytest.raises(NetrcParseError) as ei:
        new_netrc()._security_check(FakeFile(), True, "l")
    assert "does not match current user" in ei.value.msg


def test_security_check_group_readable_raises(enabled_security):
    enabled_security(FakeStat(st_uid=1000, st_mode=0o640))
    with pytest.raises(NetrcParseError) as ei:
        new_netrc()._security_check(FakeFile(), True, "l")
    assert "access too permissive" in ei.value.msg


def test_security_check_other_writable_raises(enabled_security):
    enabled_security(FakeStat(st_uid=1000, st_mode=0o602))
    with pytest.raises(NetrcParseError):
        new_netrc()._security_check(FakeFile(), True, "l")


def test_security_check_skips_anonymous_login(enabled_security):
    enabled_security(FakeStat(st_uid=999, st_mode=0o666))
    assert new_netrc()._security_check(FakeFile(), True, "anonymous") is None


def test_security_check_skips_non_default_netrc(enabled_security):
    enabled_security(FakeStat(st_uid=999, st_mode=0o666))
    assert new_netrc()._security_check(FakeFile(), False, "l") is None


def test_security_check_owner_checked_before_mode(enabled_security):
    # Both problems present: the owner error is reported first.
    enabled_security(FakeStat(st_uid=999, st_mode=0o666))
    with pytest.raises(NetrcParseError) as ei:
        new_netrc()._security_check(FakeFile(), True, "l")
    assert "does not match current user" in ei.value.msg


def test_security_check_ignores_file_type_bits(enabled_security):
    # Only group/other permission bits matter, not the file type bits.
    enabled_security(FakeStat(st_uid=1000, st_mode=0o100600))
    assert new_netrc()._security_check(FakeFile(), True, "l") is None


def test_security_check_reports_both_users(enabled_security, monkeypatch):
    enabled_security(FakeStat(st_uid=555, st_mode=0o600))
    monkeypatch.setattr(netrc_mod, "_getpwuid", lambda uid: f"user{uid}")
    with pytest.raises(NetrcParseError) as ei:
        new_netrc()._security_check(FakeFile(), True, "l")
    assert "user555" in ei.value.msg and "user1000" in ei.value.msg


def test_security_check_uses_fileno_of_fp(enabled_security, monkeypatch):
    seen = []

    class RecordingOs(OsShim):
        def fstat(self, fd):
            seen.append(fd)
            return self._st

    monkeypatch.setattr(netrc_mod, "os", RecordingOs(FakeStat(1000, 0o600)))
    new_netrc()._security_check(FakeFile(fd=42), True, "l")
    assert seen == [42]


def test_parse_invokes_security_check_for_default_netrc(enabled_security, tmp_path):
    enabled_security(FakeStat(st_uid=1000, st_mode=0o644))
    f = write(tmp_path, "machine h login l password p\n")
    with open(f, encoding="utf-8") as fp:
        with pytest.raises(NetrcParseError) as ei:
            new_netrc()._parse(f, fp, True)
    assert "access too permissive" in ei.value.msg


def test_parse_security_check_uses_login_of_entry(enabled_security, tmp_path):
    # 'anonymous' logins are exempt even for the default file.
    enabled_security(FakeStat(st_uid=999, st_mode=0o644))
    f = write(tmp_path, "machine h login anonymous password p\n")
    with open(f, encoding="utf-8") as fp:
        n = new_netrc()
        n._parse(f, fp, True)
    assert n.hosts["h"] == ("anonymous", "", "p")


def test_parse_with_non_default_flag_skips_security(monkeypatch, tmp_path):
    monkeypatch.setattr(netrc_mod, "_can_security_check", lambda: True)
    monkeypatch.setattr(netrc_mod, "os", OsShim(FakeStat(st_uid=999, st_mode=0o666)))
    f = write(tmp_path, "machine h login l password p\n")
    with open(f, encoding="utf-8") as fp:
        n = new_netrc()
        n._parse(f, fp, False)
    assert n.hosts["h"] == ("l", "", "p")


def test_stat_group_other_mask_values():
    assert (stat.S_IRWXG | stat.S_IRWXO) == 0o077
    assert (0o600 & (stat.S_IRWXG | stat.S_IRWXO)) == 0
    assert (0o640 & (stat.S_IRWXG | stat.S_IRWXO)) != 0
    assert (0o604 & (stat.S_IRWXG | stat.S_IRWXO)) != 0


def test_constructed_netrc_has_expected_attributes(tmp_path):
    n = netrc(write(tmp_path, "machine h login l password p\n"))
    assert isinstance(n.hosts, dict)
    assert isinstance(n.macros, dict)
    assert isinstance(n.authenticators, types.MethodType)

# ---------------------------------------------------------------- more lexing edges


def test_lexer_unquoted_escape_mid_token():
    assert tokens("ab\\cd ef") == ["abcd", "ef"]


def test_lexer_unquoted_trailing_backslash():
    assert tokens("ab\\") == ["ab"]


def test_lexer_quoted_trailing_backslash():
    assert tokens('"ab\\') == ["ab"]


def test_lexer_backslash_before_newline_joins_lines():
    lx = lex("a\\\nb")
    assert lx.get_token() == "a\nb"


def test_lexer_quoted_escapes_are_literal_not_interpreted():
    # "\n" inside quotes stays a backslash followed by 'n'.
    assert tokens('"a\\nb"') == ["anb"]


def test_lexer_multiple_quoted_tokens():
    assert tokens('"a b" "c d"') == ["a b", "c d"]


def test_lexer_pushback_preserves_remaining_stream():
    lx = lex("tail")
    lx.push_token("head")
    assert lx.get_token() == "head"
    assert lx.get_token() == "tail"
    assert lx.pushback == []


# ---------------------------------------------------------------- more parsing edges


def test_hash_value_after_keyword_is_kept(tmp_path):
    # '#' only starts a comment in follower/keyword position, not as a value.
    f = write(tmp_path, "machine h login #foo password p\nmachine j login l password p\n")
    n = netrc(f)
    assert n.hosts["h"] == ("#foo", "", "p")
    assert n.hosts["j"] == ("l", "", "p")


def test_hash_token_in_follower_position_starts_comment(tmp_path):
    f = write(tmp_path, "machine h\n#foo bar\nlogin l\npassword p\n")
    assert netrc(f).hosts["h"] == ("l", "", "p")


def test_quoted_hash_value_is_kept(tmp_path):
    f = write(tmp_path, 'machine h login "#foo" password "#bar"\n')
    assert netrc(f).hosts["h"] == ("#foo", "", "#bar")


def test_machine_named_default_after_default_keyword(tmp_path):
    f = write(tmp_path, "machine default login ml password mp\n")
    assert netrc(f).hosts["default"] == ("ml", "", "mp")


def test_default_entry_used_when_machine_list_is_empty(tmp_path):
    n = netrc(write(tmp_path, "default login dl password dp\n"))
    assert n.hosts == {"default": ("dl", "", "dp")}
    assert n.authenticators("anything") == ("dl", "", "dp")


def test_login_reassigned_last_value_wins(tmp_path):
    f = write(tmp_path, "machine h login first login second password p\n")
    assert netrc(f).hosts["h"] == ("second", "", "p")


def test_value_equal_to_keyword_is_consumed_as_value(tmp_path):
    # 'password'/'login' are only keywords in follower position; when they
    # appear as a *value* they are stored literally.
    f = write(tmp_path, "machine h login login password password\n")
    assert netrc(f).hosts["h"] == ("login", "", "password")


def test_entry_with_only_hosts_and_macros_mixed(tmp_path):
    f = write(tmp_path,
              "machine a login al password ap\n"
              "macdef go\nls\n\n"
              "default login dl password dp\n")
    n = netrc(f)
    assert n.hosts == {"a": ("al", "", "ap"), "default": ("dl", "", "dp")}
    assert n.macros == {"go": ["ls\n"]}


def test_parsed_netrc_is_reusable_across_queries(tmp_path):
    n = netrc(write(tmp_path, "machine a login al password ap\ndefault login dl password dp\n"))
    assert n.authenticators("a") == n.authenticators("a")
    assert n.authenticators("zzz") == ("dl", "", "dp")
    assert n.hosts["a"] == ("al", "", "ap")
