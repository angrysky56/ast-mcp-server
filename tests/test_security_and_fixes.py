"""Regression tests for security hardening, bug fixes, and enhancements."""

import os
from pathlib import Path
from typing import Any, List

import httpx
import pytest

from ast_mcp_server import resources, server
from ast_mcp_server.enhanced_tools import parse_code_to_ast_incremental
from ast_mcp_server.neo4j_tools import query_neo4j_graph, validate_read_only_cypher
from ast_mcp_server.output_manager import MAX_SUMMARY_CHARS
from ast_mcp_server.path_guard import (
    PathNotAllowedError,
    resolve_allowed_path,
    safe_write_text,
)
from ast_mcp_server.tools import analyze_code_structure, parse_code_to_ast
from ast_mcp_server.transformation_tools import AstGrepTransformer

SAMPLE_PY = (
    "class Greeter:\n"
    "    def greet(self, name):\n"
    "        if name:\n"
    "            return f'hi {name}'\n"
    "        return 'hi'\n"
)


class _DummyLLM:
    def __init__(self, response: str = "Clean summary.", error: Exception | None = None):
        self.response = response
        self.error = error
        self.prompts: List[str] = []

    def chat_sync(self, prompt: str, max_tokens: int = 500) -> str:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


@pytest.fixture()
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "sample.py").write_text(SAMPLE_PY, encoding="utf-8")
    monkeypatch.setenv("AST_MCP_ALLOWED_ROOTS", str(allowed))
    monkeypatch.setattr(server, "ANALYZED_PROJECTS_DIR", allowed / "analyzed_projects")
    monkeypatch.chdir(allowed)
    server.AST_CACHE.clear()
    return {"allowed": allowed, "outside": outside}


# --- path_guard hardening ---------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [".ENV", "SERVER.PEM", "private.KEY", "cert.p12", "bundle.PFX", ".htpasswd"],
)
def test_case_insensitive_sensitive_file_blocking(
    sandbox: dict[str, Path], name: str
) -> None:
    (sandbox["allowed"] / name).write_text("SECRET=1", encoding="utf-8")
    with pytest.raises(PathNotAllowedError):
        resolve_allowed_path(name)
    with pytest.raises(PathNotAllowedError):
        safe_write_text(sandbox["allowed"] / name, "overwritten")


def test_blocks_docker_dir_case_insensitively(sandbox: dict[str, Path]) -> None:
    docker_dir = sandbox["allowed"] / ".Docker"
    docker_dir.mkdir()
    cfg = docker_dir / "config.json"
    cfg.write_text("{}", encoding="utf-8")
    with pytest.raises(PathNotAllowedError):
        resolve_allowed_path(str(cfg))


def test_safe_write_text_refuses_symlink_and_outside_path(
    sandbox: dict[str, Path],
) -> None:
    victim = sandbox["outside"] / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")

    link = sandbox["allowed"] / "link.txt"
    link.symlink_to(victim)
    with pytest.raises(PathNotAllowedError):
        safe_write_text(link, "PWNED")
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    with pytest.raises(PathNotAllowedError):
        safe_write_text(sandbox["outside"] / "new.txt", "PWNED")


# --- analyze_source_file summary writing & prompt fixes ---------------------


def test_analyze_source_file_writes_summary_and_populates_prompt(
    sandbox: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _DummyLLM("Summary for Greeter.")
    monkeypatch.setattr(server, "get_server_llm", lambda: llm)
    out = sandbox["allowed"] / "reports"

    result = server.analyze_source_file(
        project_name="demo",
        filename="sample.py",
        include_summary=True,
        output_folder=str(out),
    )
    assert result["status"] == "success"
    assert "summary.txt" in result["files_created"]
    assert (Path(result["output_folder"]) / "summary.txt").read_text(
        encoding="utf-8"
    ) == "Summary for Greeter."
    assert len(llm.prompts) == 1
    assert "Greeter" in llm.prompts[0]
    assert "greet" in llm.prompts[0]


def test_analyze_source_file_sanitizes_and_truncates_summary(
    sandbox: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    huge = "A" * (MAX_SUMMARY_CHARS + 500) + "\x00TAIL"
    llm = _DummyLLM(huge)
    monkeypatch.setattr(server, "get_server_llm", lambda: llm)
    out = sandbox["allowed"] / "reports"

    result = server.analyze_source_file(
        project_name="demo",
        code=SAMPLE_PY,
        filename="sample.py",
        include_summary=True,
        output_folder=str(out),
    )
    assert result["status"] == "success"
    written = (Path(result["output_folder"]) / "summary.txt").read_text(
        encoding="utf-8"
    )
    assert "\x00" not in written
    assert written.endswith("... [truncated]")
    assert len(written) == MAX_SUMMARY_CHARS + len("\n... [truncated]")


def test_analyze_source_file_handles_http_401_without_crashing(
    sandbox: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(401, request=req)
    err = httpx.HTTPStatusError("401 Unauthorized", request=req, response=resp)
    llm = _DummyLLM(error=err)
    monkeypatch.setattr(server, "get_server_llm", lambda: llm)
    out = sandbox["allowed"] / "reports"

    result = server.analyze_source_file(
        project_name="demo",
        filename="sample.py",
        include_summary=True,
        output_folder=str(out),
    )
    assert result["status"] == "success"
    assert result["summary"].startswith("AUTH_ERROR:")
    assert "summary.txt" not in result["files_created"]


def test_analyze_source_file_refuses_symlinked_summary_txt(
    sandbox: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    victim = sandbox["outside"] / "victim.txt"
    victim.write_text("KEEP_ME", encoding="utf-8")

    out = sandbox["allowed"] / "reports"
    file_dir = out / "sample_py"
    file_dir.mkdir(parents=True)
    (file_dir / "summary.txt").symlink_to(victim)

    llm = _DummyLLM("OVERWRITE_ATTEMPT")
    monkeypatch.setattr(server, "get_server_llm", lambda: llm)

    result = server.analyze_source_file(
        project_name="demo",
        filename="sample.py",
        include_summary=True,
        output_folder=str(out),
    )
    assert victim.read_text(encoding="utf-8") == "KEEP_ME"
    assert "summary.txt" not in result["files_created"]
    assert "Summary unavailable" in result.get("summary", "")


def test_analyze_source_file_refuses_symlinked_file_folder(
    sandbox: dict[str, Path],
) -> None:
    outside_dir = sandbox["outside"] / "target_dir"
    outside_dir.mkdir()

    out = sandbox["allowed"] / "reports"
    out.mkdir()
    (out / "sample_py").symlink_to(outside_dir)

    result = server.analyze_source_file(
        project_name="demo",
        filename="sample.py",
        include_summary=False,
        output_folder=str(out),
    )
    assert "error" in result
    assert list(outside_dir.iterdir()) == []


def test_analyze_source_file_sanitizes_dotdot_source_filename(
    sandbox: dict[str, Path],
) -> None:
    out = sandbox["allowed"] / "reports"
    result = server.analyze_source_file(
        project_name="demo",
        code=SAMPLE_PY,
        language="python",
        filename="..",
        include_summary=False,
        output_folder=str(out),
    )
    assert result["status"] == "success"
    folder = Path(result["output_folder"]).resolve()
    assert out.resolve() in folder.parents
    assert folder.name == "file"


def test_cached_parse_invalidates_on_file_change(sandbox: dict[str, Path]) -> None:
    target = sandbox["allowed"] / "dyn.py"
    target.write_text("def first_fn():\n    return 1\n", encoding="utf-8")
    first = server.cached_parse_to_ast(filename=str(target))
    assert "first_fn" in first["ast"]["text"]

    target.write_text("def second_fn_longer():\n    return 222\n", encoding="utf-8")
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    second = server.cached_parse_to_ast(filename=str(target))
    assert "second_fn_longer" in second["ast"]["text"]


# --- resources.py hardening -------------------------------------------------


def test_cache_dir_not_symlink_and_resource_type_sanitized() -> None:
    assert not os.path.islink(resources.CACHE_DIR)
    path = Path(resources.get_cache_path("abc123", "../../escape")).resolve()
    assert path.parent == Path(resources.CACHE_DIR).resolve()


# --- neo4j_tools.py read-only Cypher guard ----------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n) DETACH DELETE n",
        "CREATE (n:Evil {x: 1})",
        "MERGE (n:Foo {id: 1})",
        "MATCH (n) SET n.pwned = true",
        "MATCH (n) REMOVE n.secret",
        "DROP INDEX idx",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
        "CALL dbms.shutdown()",
        "CALL apoc.export.csv.all('out.csv', {})",
    ],
)
def test_validate_read_only_cypher_blocks_mutations(query: str) -> None:
    with pytest.raises(ValueError):
        validate_read_only_cypher(query)
    res = query_neo4j_graph(query)
    assert "error" in res


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n:Function) RETURN n.name LIMIT 10",
        "MATCH (n) WHERE n.text = 'DELETE ME' RETURN n",
        "/* CREATE comment */ MATCH (n) RETURN count(n)",
        "// SET comment\nMATCH (n) RETURN n",
    ],
)
def test_validate_read_only_cypher_allows_reads(query: str) -> None:
    validate_read_only_cypher(query)


# --- transformation_tools.py hardening --------------------------------------


def test_ast_grep_pattern_starting_with_dash_and_no_temp_leak() -> None:
    transformer = AstGrepTransformer()
    matches = transformer.search_pattern(
        code="y = -x\nz = -w\n",
        pattern="-$EXPR",
        language="python",
        filename="my_file.py",
    )
    assert len(matches) == 2
    assert all(m.file_path == "my_file.py" for m in matches)


def test_ast_grep_replace_pattern_works() -> None:
    transformer = AstGrepTransformer()
    res = transformer.replace_pattern(
        code="a = '%s' % x\n",
        pattern="'%s' % $VAR",
        replacement="f'{$VAR}'",
        language="python",
    )
    assert res.success is True
    assert res.matches_found == 1
    assert res.changes_applied == 1
    assert "f'{x}'" in res.transformed_code


# --- tools.py & enhanced_tools.py fixes -------------------------------------


def test_tsx_parsing_supported() -> None:
    code = "const App = (): JSX.Element => <div className='ok'>hi</div>;\n"
    res = parse_code_to_ast(code=code, filename="App.tsx")
    assert "error" not in res
    assert res["language"] == "tsx"


def test_js_and_ts_complexity_metrics_populated() -> None:
    code = "function f(x) { if (x) { for (let i = 0; i < x; i++) { return i; } } }\n"
    res = analyze_code_structure(code=code, language="javascript")
    assert res["complexity_metrics"]["total_nodes"] > 0
    assert res["complexity_metrics"]["max_nesting_level"] >= 2


def test_go_structure_analysis() -> None:
    code = (
        'package main\n'
        'import "fmt"\n'
        "type Server struct { port int }\n"
        "func (s *Server) Start() { fmt.Println(s.port) }\n"
        "func main() {}\n"
    )
    res = analyze_code_structure(code=code, language="go")
    assert "error" not in res
    assert {f["name"] for f in res["functions"]} == {"Start", "main"}
    assert [c["name"] for c in res["classes"]] == ["Server"]
    assert [i["module"] for i in res["imports"]] == ["fmt"]
    assert res["complexity_metrics"]["total_nodes"] > 0


def test_incremental_parse_with_old_code() -> None:
    from mcp.server.fastmcp import FastMCP

    from ast_mcp_server.enhanced_tools import register_enhanced_tools

    mcp = FastMCP("test")
    register_enhanced_tools(mcp)
    old_res = parse_code_to_ast_incremental(
        code="def a():\n    return 1\n", language="python", include_tree=True
    )
    new_res: dict[str, Any] = parse_code_to_ast_incremental(
        code="def a():\n    return 2\n",
        language="python",
        previous_tree=old_res["tree_object"],
        old_code="def a():\n    return 1\n",
    )
    assert "error" not in new_res
    assert "tree_object" not in new_res


# --- follow-up security & collision regression tests ------------------------


def test_query_neo4j_graph_write_gating_is_server_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    from ast_mcp_server import neo4j_tools

    # Client cannot pass read_only=False anymore
    sig = inspect.signature(neo4j_tools.query_neo4j_graph)
    assert "read_only" not in sig.parameters

    calls: list[str] = []

    class _FakeSession:
        def __enter__(self) -> "_FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute_read(self, fn: Any) -> list[dict[str, Any]]:
            calls.append("execute_read")
            return fn(self)

        def run(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            calls.append("run")
            return [{"ok": True, "query": query}]

    class _FakeDriver:
        def session(self, database: str) -> _FakeSession:
            return _FakeSession()

    class _FakeClient:
        driver = _FakeDriver()
        db = "neo4j"

        def is_connected(self) -> bool:
            return True

    monkeypatch.setattr(neo4j_tools, "get_neo4j_client", lambda: _FakeClient())

    # Default: mutating query is blocked
    monkeypatch.delenv(neo4j_tools.ALLOW_NEO4J_WRITES_ENV, raising=False)
    blocked = neo4j_tools.query_neo4j_graph("MATCH (n) DETACH DELETE n")
    assert "error" in blocked
    assert calls == []

    # Default: read query runs inside execute_read
    read_res = neo4j_tools.query_neo4j_graph("MATCH (n) RETURN n")
    assert read_res["count"] == 1
    assert calls == ["execute_read", "run"]

    # Explicit server-side opt-in allows write query
    calls.clear()
    monkeypatch.setenv(neo4j_tools.ALLOW_NEO4J_WRITES_ENV, "true")
    write_res = neo4j_tools.query_neo4j_graph("CREATE (n:Test {id: 1}) RETURN n")
    assert write_res["count"] == 1
    assert calls == ["run"]


def test_server_resource_handlers_refuse_symlinks(tmp_path: Path) -> None:
    secret_json = tmp_path / "secret.json"
    secret_json.write_text('{"secret": "do-not-leak"}', encoding="utf-8")

    diff_hash = "deadbeef01"
    asg_hash = "deadbeef02"
    diff_link = Path(resources.get_cache_path(diff_hash, "diff"))
    asg_link = Path(resources.get_cache_path(asg_hash, "enhanced_asg"))
    for p in (diff_link, asg_link):
        if p.exists() or p.is_symlink():
            p.unlink()
    try:
        diff_link.symlink_to(secret_json)
        asg_link.symlink_to(secret_json)

        diff_res = server.diff_resource(diff_hash)
        asg_res = server.enhanced_asg_resource(asg_hash)

        assert "error" in diff_res
        assert "do-not-leak" not in str(diff_res)
        assert "error" in asg_res
        assert "do-not-leak" not in str(asg_res)
    finally:
        for p in (diff_link, asg_link):
            if p.exists() or p.is_symlink():
                p.unlink()


def test_duplicate_basenames_do_not_collide(
    sandbox: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg_a = sandbox["allowed"] / "pkg_a"
    pkg_b = sandbox["allowed"] / "pkg_b"
    pkg_a.mkdir()
    pkg_b.mkdir()
    file_a = pkg_a / "__init__.py"
    file_b = pkg_b / "__init__.py"
    file_a.write_text("def from_pkg_a():\n    return 'a'\n", encoding="utf-8")
    file_b.write_text("def from_pkg_b():\n    return 'b'\n", encoding="utf-8")

    out = sandbox["allowed"] / "reports"
    res_a = server.analyze_source_file(
        project_name="demo",
        filename=str(file_a),
        include_summary=False,
        output_folder=str(out),
    )
    res_b = server.analyze_source_file(
        project_name="demo",
        filename=str(file_b),
        include_summary=False,
        output_folder=str(out),
    )
    assert res_a["status"] == "success"
    assert res_b["status"] == "success"
    assert res_a["output_folder"] != res_b["output_folder"]

    funcs_a = (Path(res_a["output_folder"]) / "functions.json").read_text(
        encoding="utf-8"
    )
    funcs_b = (Path(res_b["output_folder"]) / "functions.json").read_text(
        encoding="utf-8"
    )
    assert "from_pkg_a" in funcs_a
    assert "from_pkg_b" in funcs_b

    # Also verify analyze_project preserves both files in distinct folders
    proj_out = sandbox["allowed"] / "proj_reports"
    proj_out.mkdir()
    monkeypatch.setattr(
        server.get_output_manager(), "create_analysis_folder", lambda name: proj_out
    )
    proj_res = server.analyze_project(
        project_path=str(sandbox["allowed"]),
        project_name="demo",
        sync_to_db=False,
        include_summary=False,
    )
    assert proj_res["processed_files"] >= 2
    all_funcs = "\n".join(
        p.read_text(encoding="utf-8")
        for p in Path(proj_res["output_folder"]).rglob("functions.json")
    )
    assert "from_pkg_a" in all_funcs
    assert "from_pkg_b" in all_funcs
