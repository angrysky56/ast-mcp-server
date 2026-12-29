# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security
- Path allow-list for every tool that reads or writes files (GitHub issue #2,
  CWE-22). New `ast_mcp_server/path_guard.py`; folders are set with
  `AST_MCP_ALLOWED_ROOTS` and default to the server's working directory.
- Credential-looking files (`.env`, keys, `.ssh`, `.docker`, `*.p12`, `*.pfx`,
  `.htpasswd` ...) are refused case-insensitively even inside allowed folders.
- `output_folder` for `analyze_source_file` must be inside the allow-list or
  `analyzed_projects/`.
- Symlink-safe, realpath-contained UTF-8 writes (`safe_write_text` with
  `O_NOFOLLOW`), sanitized `source_filename` subfolders, and NUL-byte stripping
  / size capping (`MAX_SUMMARY_CHARS`) for `summary.txt` and JSON reports.
- Cache directory is now user-private on POSIX (with `AST_MCP_CACHE_DIR`
  override), rejects symlinks on read/write, uses UTF-8, and sanitizes both
  `code_hash` and `resource_type` in cache file paths.
- Read-only Cypher validation and read transactions enforced by default in
  `query_neo4j_graph` and always for LLM-generated queries in `USSAgent`.
- Moved Neo4j write opt-in strictly to the server-side
  `AST_MCP_ALLOW_NEO4J_WRITES` environment variable (removed client-controlled
  `read_only` flag from `query_neo4j_graph`).
- Routed `diff_resource` and `enhanced_asg_resource` in `server.py` through
  `resources.read_cache_json` for consistent symlink checks.
- Prevented CLI flag injection in `ast-grep` invocations by using
  `ast-grep run --option=value -- <file>` and unique temp files.

### Fixed
- Prevented per-file report folder collisions (e.g., `pkg_a/__init__.py` vs
  `pkg_b/__init__.py`) by appending a short parent-path hash when a source
  filename includes parent directories.
- Fixed `analyze_source_file` reading `analysis_data.get("structure")` (always
  `None`) so LLM summary prompts now include detected functions and classes.
- Caught `httpx.HTTPError` and `OSError` in `analyze_source_file` so LLM
  401/network/write failures return structured error summaries and trigger the
  `AUTH_ERROR` kill switch instead of crashing.
- Fixed stale AST cache entries by incorporating resolved file `mtime_ns` and
  `size` into the cache key.
- Fixed `store_asg` cross-file `ASGNode` ID collisions by namespacing IDs with
  `asg_id`.
- Added TSX parser registration, generic complexity metrics across all
  languages, Go structure analysis, and `include_tree=True` in incremental
  parsing.
- Fixed `USS_VECTOR_STORE_PATH` lookup, UTF-8 file I/O in `uss_core`,
  `build_parsers.py` output path, `cli.py` `build_parsers` command,
  `pyproject.toml` entry point/sdist/mypy target, `__init__.py` version, and
  `dev_server.sh` path.
- Resolved all mypy errors and converted legacy script tests so `pytest`
  collects and passes cleanly.
- Moved `neo4j` and `chromadb` into optional extras (`neo4j`, `uss`, `all`),
  added `.github/workflows/ci.yml`, updated `README.md`, `.env.example`, and
  `claude_desktop_config.json`, and removed tracked clutter files (`error.log`,
  `tests/output_upgrade.txt`, `archive/server_enhanced.py.bak`).

## [0.2.0] - 2025-06-06

### Added
- **pyproject.toml** configuration file for modern Python packaging
- **uv** package manager support for faster dependency management
- Entry point scripts: `ast-mcp-server` and `build-parsers`
- Development dependencies and tool configurations (black, isort, flake8, mypy)
- Testing infrastructure with pytest
- Documentation generation support with Sphinx
- Installation validation script (`validate_installation.py`)
- Enhanced .gitignore for uv and modern Python development

### Changed
- **BREAKING**: Minimum Python version increased from 3.9 to 3.10 (required by MCP)
- Converted from requirements.txt to pyproject.toml dependency management
- Updated README.md with comprehensive uv-based installation and usage instructions
- Updated Claude Desktop configuration to use new entry points
- Improved server.py and build_parsers.py with proper main() functions
- Enhanced error messages to reference uv commands

### Removed
- requirements.txt file (replaced by pyproject.toml)

### Technical Details
- Updated MCP dependency to latest version (1.9.3)
- Added comprehensive tool configuration for development workflow
- Improved package metadata and classifiers
- Added optional dependency groups for development, testing, and documentation

### Migration Guide
If you're upgrading from a previous version:

1. **Install uv** if you haven't already:
   ```bash
   pip install uv
   ```

2. **Remove old virtual environment and reinstall**:
   ```bash
   rm -rf .venv
   uv sync
   ```

3. **Update Claude Desktop configuration** to use new entry point:
   ```json
   {
     "mcpServers": {
       "AstAnalyzer": {
         "command": "uv",
         "args": [
           "--directory", "/path/to/ast-mcp-server",
           "run", "ast-mcp-server"
         ]
       }
     }
   }
   ```

4. **Rebuild parsers**:
   ```bash
   uv run build-parsers
   ```

## [0.1.0] - 2024-XX-XX

### Initial Release
- Basic AST parsing with tree-sitter
- ASG (Abstract Semantic Graph) generation
- Support for Python and JavaScript
- MCP server integration
- Claude Desktop compatibility
- Incremental parsing support
- Enhanced AST analysis tools
