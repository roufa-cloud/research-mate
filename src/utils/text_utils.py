import re


def clean_text(text):
    """ clean and normalize text  """
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
    text = text.strip()
    return text


def truncate_text(text, max_length=500, suffix= "..."):
    """ truncate text to maximum length """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def extract_title_from_text(text , max_words=15):
    """ extract title from text (first line or sentence)  """
    lines = text.split('\n')
    first_line = lines[0].strip() if lines else ""
    words = first_line.split()
    if len(words) > max_words:
        first_line = ' '.join(words[:max_words]) + "..."
    return first_line if first_line else "Untitled Document"


def count_words(text):
    """ count words in text """
    return len(text.split())


def split_into_sentences(text):
    """ split text into sentences  """ 
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]