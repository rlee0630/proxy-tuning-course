"""Numeric exact match following the upstream GSM prompt and last-number protocol."""
from decimal import Decimal
import re


NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)")
NEXT_PROMPT = re.compile(r"Answer the following question|Question:|Comment:")
GROUP_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")


def extract(text):
    answer = NEXT_PROMPT.split(text, maxsplit=1)[0]
    numbers = NUMBER.findall(GROUP_SEPARATOR.sub("", answer))
    return numbers[-1] if numbers else None


def score_answer(text, reference):
    _, marker, gold = reference.rpartition("####")
    if not marker:
        raise ValueError("Missing GSM8K gold answer delimiter.")
    gold = gold.strip().replace(",", "")
    prediction = extract(text)
    return prediction, gold, prediction is not None and Decimal(prediction) == Decimal(gold)
