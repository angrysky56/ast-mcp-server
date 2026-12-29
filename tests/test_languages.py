#!/usr/bin/env python
"""Tests for tree-sitter language modules."""

import tree_sitter_javascript
import tree_sitter_python
from tree_sitter import Language, Parser


def test_python_parser() -> None:
    """Verify Python tree-sitter parser parses a simple function."""
    python_language = Language(tree_sitter_python.language())
    python_parser = Parser()
    python_parser.language = python_language

    python_code = b"""
def hello():
    print("Hello, world!")
"""
    python_tree = python_parser.parse(python_code)
    assert python_tree.root_node.type == "module"
    assert len(python_tree.root_node.children) > 0


def test_javascript_parser() -> None:
    """Verify JavaScript tree-sitter parser parses a simple function."""
    js_language = Language(tree_sitter_javascript.language())
    js_parser = Parser()
    js_parser.language = js_language

    js_code = b"""
function hello() {
    console.log("Hello, world!");
}
"""
    js_tree = js_parser.parse(js_code)
    assert js_tree.root_node.type == "program"
    assert len(js_tree.root_node.children) > 0


if __name__ == "__main__":
    test_python_parser()
    test_javascript_parser()
    print("All language parser tests passed!")
