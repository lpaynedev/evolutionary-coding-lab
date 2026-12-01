# Count words in text

Write `count_words(text)` in `word_count.py`. Use one pure Python 3.10+ function. It takes a string and returns a dictionary mapping
each word to the number of times it appeared.

A word is a maximal run of ASCII letters (`A-Z` or `a-z`). Convert each word
to lowercase before counting it. Check whether the original character is ASCII before lowercasing it. Everything else is a separator, including
digits, punctuation, emoji, and non-ASCII letters. For example:

- `"Cat, cat! DOG"` returns `{"cat": 2, "dog": 1}`.
- `"re-do 2DO"` returns `{"re": 1, "do": 2}`.
- `"   123!"` returns `{}`.

Dictionary order does not matter. Keys must be lowercase ASCII words and
counts must be positive built-in integers. Do not print or write files, and
do not keep state between calls. The public cases in `visible.json` include
expected outputs to help you test. An evaluator checks additional unseen cases.
