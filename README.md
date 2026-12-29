# AST MCP Server

An MCP (Model Context Protocol) server that provides code structure and semantic analysis capabilities through Abstract Syntax Trees (AST) and Abstract Semantic Graphs (ASG).

## Features

- Parse code into Abstract Syntax Trees (AST)
- Generate Abstract Semantic Graphs (ASG) from code
- Analyze code structure and complexity across supported languages
- Support for Python, JavaScript, TypeScript, TSX, Go, Rust, C, C++, and Java
- Structural code search and transformation via `ast-grep`
- Incremental parsing and AST diffing
- Optional Neo4j graph persistence and ChromaDB semantic search (USS)
- Compatible with Claude Desktop and other MCP clients

## Installation

### Prerequisites

- Python 3.12 or higher
- [uv](https://docs.astral.sh/uv/) package manager (recommended) or pip

### Using uv (Recommended)

1. Clone this repository:

```bash
git clone https://github.com/angrysky56/ast-mcp-server.git
cd ast-mcp-server
```

2. Install the project and dependencies:

```bash
# Core AST/ASG analysis and ast-grep transformation tools
uv sync

# Optional extras
uv sync --extra neo4j    # Neo4j graph database integration
uv sync --extra uss      # ChromaDB vector store for semantic search
uv sync --extra all      # Both Neo4j and ChromaDB
uv sync --extra dev      # Linting, formatting, and type checking
uv sync --extra testing  # Test dependencies
uv sync --extra docs     # Documentation tools
```

3. Build/verify the tree-sitter parsers:

```bash
uv run build-parsers
```

### Using pip (Alternative)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
python -m ast_mcp_server.build_parsers
```

## Usage with Claude Desktop

1. Edit your Claude Desktop configuration file:
   - macOS: `~/Library/Application Support/claude-desktop/claude_desktop_config.json`
   - Linux: `~/.config/claude-desktop/claude_desktop_config.json`
   - Windows: `%APPDATA%\claude-desktop\claude_desktop_config.json`

2. Add the AST MCP server entry (replace `/absolute/path/to/ast-mcp-server` with your clone location):

```json
{
  "mcpServers": {
    "AstAnalyzer": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/ast-mcp-server",
        "run",
        "ast-mcp-server"
      ]
    }
  }
}
```

3. Restart Claude Desktop to load the server.

![Antigravity Self-Scan Example](image.png)

## Security

- **Folder allow-list (`AST_MCP_ALLOWED_ROOTS`)**: Tools that take `filename`, `project_path`, `output_folder`, or `graph_path` only operate inside allow-listed directories (colon-separated on Linux/macOS, semicolon-separated on Windows). If unset, only the server's current working directory is allowed.
- **Credential protection**: Sensitive directories (`.ssh`, `.gnupg`, `.aws`, `.kube`, `.docker`) and files (`.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, SSH keys, `.netrc`, `.pgpass`, `.npmrc`, `.pypirc`, `.htpasswd`) are refused case-insensitively even inside allowed folders.
- **Symlink-safe writes**: Report outputs and `summary.txt` are verified for realpath containment, written with `O_NOFOLLOW` and UTF-8 encoding, and never overwrite existing symlinks. `summary.txt` strips NUL bytes and caps output at 100,000 characters.
- **Private cache directory (`AST_MCP_CACHE_DIR`)**: Cached resources default to a user-private (`0700`) directory under the OS temp folder, refuse symlinks on read/write, and sanitize both hash and resource-type segments.
- **Read-only Neo4j queries by default (`AST_MCP_ALLOW_NEO4J_WRITES`)**: `query_neo4j_graph` validates Cypher queries to block mutating/admin clauses and executes in a read transaction unless the server operator explicitly sets `AST_MCP_ALLOW_NEO4J_WRITES=true`. LLM-generated queries in `USSAgent.query` are always read-only.
- **Passing code directly**: When real source code is passed in `code`, `filename` is only used as a language hint.

This is a local, single-user stdio server. These controls limit what a confused or prompt-injected agent can access or modify; they are not an OS sandbox.

## Available Tools & Resources

### Core AST/ASG Tools
- `parse_to_ast`: Parse code or a file into an Abstract Syntax Tree
- `generate_asg`: Generate an Abstract Semantic Graph from code or a file
- `analyze_code`: Extract functions, classes, imports, and complexity metrics
- `analyze_source_file`: Analyze a single source file, save JSON reports to disk, and optionally generate an AI summary
- `analyze_project`: Recursively analyze a project directory, save reports, and optionally sync to Neo4j

### Enhanced Tools
- `parse_to_ast_incremental`: Incremental tree-sitter parsing
- `generate_enhanced_asg`: Enhanced ASG with scope hierarchy and control-flow edges
- `diff_ast`: Diff two versions of code structurally
- `find_node_at_position`: Locate the AST node at a given line/column

### Structural Transformation Tools (`ast-grep`)
- `search_code_patterns`: Search for structural AST patterns
- `transform_code_patterns`: Rewrite structural AST patterns (with `preview_only` support)
- `validate_ast_pattern`: Validate `ast-grep` pattern syntax for a language
- `list_transformation_examples`: Return common search/refactoring pattern examples

### Neo4j & USS Tools (Optional Extras)
- `sync_file_to_graph`: Store AST, ASG, and structure analysis in Neo4j
- `query_neo4j_graph`: Execute Cypher queries (read-only unless `AST_MCP_ALLOW_NEO4J_WRITES=true`)
- `ask_uss_agent`: Ask natural-language questions over Neo4j/ChromaDB via OpenRouter
- `uss_agent_status`: Check availability of Neo4j, ChromaDB, and LLM configuration

### MCP Resources
- `ast://{code_hash}` and `ast://{code_hash}/node/{node_id}`
- `asg://{code_hash}`
- `analysis://{code_hash}`
- `diff://{diff_hash}`
- `enhanced_asg://{code_hash}`

## Supported Languages

- **Python** (`tree-sitter-python`)
- **JavaScript** (`tree-sitter-javascript`)
- **TypeScript & TSX** (`tree-sitter-typescript`)
- **Go** (`tree-sitter-go`)
- **Rust** (`tree-sitter-rust`)
- **C** (`tree-sitter-c`)
- **C++** (`tree-sitter-cpp`)
- **Java** (`tree-sitter-java`)

## Directory Structure

```text
ast-mcp-server/
├── ast_mcp_server/
│   ├── __init__.py
│   ├── server.py               # MCP server entry point & analyze_source_file/analyze_project
│   ├── tools.py                # Core AST/ASG parsing and structure analysis
│   ├── enhanced_tools.py       # Incremental parsing, enhanced ASG, diffing
│   ├── transformation_tools.py # ast-grep search and transformation tools
│   ├── path_guard.py           # Allow-list, credential blocking, symlink-safe writes
│   ├── output_manager.py       # Report and summary persistence
│   ├── resources.py            # Cached MCP resource handlers
│   ├── neo4j_client.py         # Neo4j persistence client (optional extra)
│   ├── neo4j_tools.py          # Neo4j MCP tools & read-only Cypher guard
│   ├── vector_store.py         # ChromaDB vector store (optional extra)
│   ├── uss_core.py             # Universal Semantic Structure data model
│   ├── uss_tools.py            # USS query/search tool helpers
│   ├── uss_agent.py            # OpenRouter-backed USS query agent
│   ├── uss_agent_tools.py      # USS agent MCP tool wrappers
│   ├── server_llm.py           # OpenRouter LLM helper for summaries
│   ├── embeddings.py           # OpenRouter embedding client
│   ├── build_parsers.py        # Parser setup/verification script
│   └── cli.py                  # Typer CLI interface
├── examples/                   # Usage examples
├── tests/                      # Test suite
├── .github/workflows/ci.yml    # CI workflow (pytest, mypy, flake8)
├── claude_desktop_config.json  # Example Claude Desktop config
├── dev_server.sh               # Local MCP inspector script
└── pyproject.toml              # Project metadata and dependencies
```

## Development

```bash
# Run in development mode with the MCP inspector
./dev_server.sh

# Run tests
uv run --extra testing --extra all pytest -v

# Type check and lint
uv run --extra dev --extra all mypy ast_mcp_server/
uv run --extra dev flake8 --ignore=E501,W503,E203 ast_mcp_server/ tests/test_path_guard.py tests/test_security_and_fixes.py tests/test_languages.py tests/test_tsl.py
```

## License

MIT License - see [LICENSE](LICENSE) file for details.
