"""Unit tests for the text preprocessing (run with ``pytest``)."""
from sentiment.preprocess import TweetPreprocessor, expand_contractions, normalize


def tokens(text, **kwargs):
    return TweetPreprocessor(**kwargs).transform([text])[0].split()


def test_mentions_urls_and_entities_are_normalized():
    out = normalize("@united check this &amp; that http://t.co/abc123")
    assert out == "@user check this & that http"
    assert "united" not in out


def test_mentions_can_be_kept():
    assert normalize("@united hi", mask_users=False) == "@united hi"


def test_contractions_become_not():
    assert expand_contractions("I didn't and can't and won't") == "I did not and can not and will not"
    assert expand_contractions("it isn’t") == "it is not"        # curly apostrophe


def test_negations_survive_stopword_removal():
    toks = tokens("The service was not good", remove_stopwords=True, lemmatize=False, mark_negation=False)
    assert "not" in toks and "good" in toks
    assert "the" not in toks and "was" not in toks


def test_standard_stopword_list_drops_negation():
    # the brief's plain stop-word removal (NLTK list) deletes "not": the case the instructor warned about
    toks = tokens("The service was not good", remove_stopwords=True, keep_negations=False,
                  lemmatize=False, mark_negation=False)
    assert "not" not in toks and "good" in toks


def test_negation_scope_marking_stops_at_punctuation():
    toks = tokens("not good at all. great crew", remove_stopwords=False, lemmatize=False, mark_negation=True)
    assert toks[:4] == ["not", "NOT_good", "NOT_at", "NOT_all"]
    assert "great" in toks and "NOT_great" not in toks


def test_negation_scope_stops_at_but():
    toks = tokens("never on time but nice staff", remove_stopwords=False, lemmatize=False, mark_negation=True)
    assert "NOT_time" in toks and "nice" in toks and "NOT_nice" not in toks


def test_negation_marking_with_stopwords_removed():
    toks = tokens("I don't like the delays", remove_stopwords=True, lemmatize=False, mark_negation=True)
    assert toks == ["not", "NOT_like", "NOT_delays"]


def test_punctuation_removed_but_signals_kept():
    toks = tokens("Thanks!!! Great :) , ok?", remove_stopwords=False, lemmatize=False, mark_negation=False)
    assert "!" in toks and "?" in toks and ":)" in toks
    assert "," not in toks


def test_hashtag_symbol_removed():
    assert "fail" in tokens("#fail again", remove_stopwords=False, lemmatize=False, mark_negation=False)


def test_lemmatization_uses_part_of_speech():
    toks = tokens("flights were delayed", remove_stopwords=False, lemmatize=True, mark_negation=False)
    assert toks == ["flight", "be", "delay"]


def test_lemmatization_inside_negation_scope():
    toks = tokens("not delayed flights", remove_stopwords=False, lemmatize=True, mark_negation=True)
    assert toks == ["not", "NOT_delay", "NOT_flight"]


def test_elongation_reduced_and_lowercased():
    assert tokens("SOOOOO late", remove_stopwords=False, lemmatize=False, mark_negation=False) == ["sooo", "late"]


def test_preprocessor_is_stateless():
    p = TweetPreprocessor()
    a = p.fit(["completely different text"]).transform(["not happy"])
    b = TweetPreprocessor().transform(["not happy"])
    assert a == b
