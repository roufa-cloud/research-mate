"""
Tests for utility functions.
"""

import pytest
from pathlib import Path
from src.utils.text_utils import (
    clean_text,
    truncate_text,
    count_words,
    extract_title_from_text
)


def test_clean_text():
    """Test text cleaning."""
    dirty_text = "  This   is   a  test!!!  "
    clean = clean_text(dirty_text)
    assert clean == "This is a test!!!"


def test_truncate_text():
    """Test text truncation."""
    long_text = "a" * 1000
    truncated = truncate_text(long_text, max_length=100)
    assert len(truncated) <= 100
    assert truncated.endswith("...")


def test_count_words():
    """Test word counting."""
    text = "This is a test sentence"
    assert count_words(text) == 5


def test_extract_title():
    """Test title extraction."""
    text = "This is the Title\nThis is the body text"
    title = extract_title_from_text(text)
    assert "Title" in title


if __name__ == "__main__":
    pytest.main([__file__, "-v"])