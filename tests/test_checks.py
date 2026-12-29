"""The plain Python checks on the LLM's reply. No LLM and no internet."""
import pytest

from rag.checks import find_quote, numbers, unsupported_numbers


@pytest.mark.parametrize("text, expected", [
    ("six months", {6}), ("6 months", {6}),
    ("Rupees One Lakh", {100000}), ("₹1,00,000", {100000}), ("₹100,000", {100000}), ("1 lakh", {100000}),
    ("two lakh and fifty thousand", {250000}), ("1.5 crore", {15000000}),
    ("one hundred and fifty", {150}), ("twenty-four months", {24}), ("the 31st day", {31}),
    ("eight and ten years", {8, 10}), ("10 (ten) days", {10}), ("two or three", {2, 3}),
    ("April 1, 2021", {1, 2021}), ("10 percent", {10}), ("one year", {1}),
])
def test_words_and_digits_are_the_same_number(text, expected):
    assert numbers(text) == expected


def test_one_as_an_ordinary_word_is_not_a_number():
    assert numbers("No one may use one of these accounts") == set()


def test_a_number_must_come_from_a_quote_or_the_question():
    quote = "at least once in every six months"
    assert unsupported_numbers("Every 6 months.", [quote], "How often?") == set()
    assert unsupported_numbers("Every 9 months.", [quote], "How often?") == {9}
    assert unsupported_numbers("Yes, after 90 days.", ["after the said period"], "Is it after 90 days?") == set()
    assert unsupported_numbers("Up to ₹1,00,000.", ["does not exceed Rupees One Lakh"], "Limit?") == set()


def test_known_limit_a_wrong_number_passes_if_the_quote_also_contains_it():
    # Bank 42(1) gives a period for each risk level. The check cannot tell which one the
    # answer should use, so step 4 has to measure this by hand.
    quote = "once in every eight years for medium risk customers and once in every 10 years for low-risk customers"
    assert unsupported_numbers("Every 8 years for low-risk customers.", [quote], "How often?") == set()


TEXT = "The bank’s limit does not\nexceed ₹10,000 – in a “small” account, for 10 years."


def test_a_quote_is_found_and_our_own_wording_is_returned():
    assert find_quote("The bank's limit does not exceed ₹10,000", TEXT) == "The bank’s limit does not\nexceed ₹10,000"
    assert find_quote('₹10,000 - in a "small" account', TEXT) == "₹10,000 – in a “small” account"


@pytest.mark.parametrize("quote", [
    "The bank's limit must not exceed ₹10,000",     # changed word
    "the bank's limit does not exceed",             # changed capital
    "limit does not … ₹10,000",                     # shortened
    "does not exceed ₹10",                          # half a number
    "for 10 year",                                  # half a word
    "₹10,000",                                      # too short to prove anything
    "", "   ",
])
def test_changed_cut_or_tiny_quotes_are_refused(quote):
    assert find_quote(quote, TEXT) is None


# Quotes shortened with "..."

RULE = ("Where the customer is an entity listed on a stock exchange in India, or a subsidiary of such an entity, it is "
        "not necessary to identify any shareholder. The limit is rupees fifty lakh in one year or two thousand in a day.")


@pytest.mark.parametrize("quote, shown", [
    ("Where the customer is an entity listed ... it is not necessary to identify any shareholder",
     "Where the customer is an entity listed ... it is not necessary to identify any shareholder"),
    ("Where the customer is … it is not necessary […] any shareholder. The limit",
     "Where the customer is ... it is not necessary ... any shareholder. The limit"),
    ("... it is not necessary to identify any shareholder....", "it is not necessary to identify any shareholder"),
])
def test_a_shortened_quote_is_accepted_if_every_piece_is_there_in_order(quote, shown):
    assert find_quote(quote, RULE) == shown


@pytest.mark.parametrize("quote", [
    "it is not necessary to identify ... Where the customer is an entity",       # wrong order
    "Where the customer is an entity ... it is always necessary to identify",    # a changed word
    "Where the customer is ... not necessary",                                   # a piece under three words
    "it is not necessary ... it is not necessary",                               # one piece used twice
    "Where the customer is an ent ... it is not necessary",                      # a word cut short
    "...", "... ...",
])
def test_a_shortened_quote_is_refused_otherwise(quote):
    assert find_quote(quote, RULE) is None


def test_dots_that_are_in_the_paragraph_itself_still_match_word_for_word():
    assert find_quote("as follows ... the list below", "It is as follows ... the list below ends.") \
        == "as follows ... the list below"


def test_a_number_is_never_made_by_joining_two_pieces():
    quote = find_quote("The limit is rupees fifty ... or two thousand in a day", RULE)
    assert quote == "The limit is rupees fifty ... or two thousand in a day"
    assert unsupported_numbers("Rs 50,000", ["rupees fifty ... thousand in a day"], "") == {50000}
    assert unsupported_numbers("2,000", [quote], "") == set()
