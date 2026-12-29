#!/usr/bin/env python
"""Test script for optional tree-sitter-languages dependency."""

import pytest


def test_tree_sitter_languages() -> None:
    """Smoke test tree-sitter-languages if installed."""
    tree_sitter_languages = pytest.importorskip("tree_sitter_languages")
    from tree_sitter import Parser

    code = b"""
def hello():
    print("Hello, world!")
"""
    parser = tree_sitter_languages.get_parser("python")
    tree = parser.parse(code)
    assert tree.root_node.type == "module"

    python_lang = tree_sitter_languages.get_language("python")
    custom_parser = Parser()
    custom_parser.set_language(python_lang)
    tree2 = custom_parser.parse(code)
    assert tree2.root_node.type == "module"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
