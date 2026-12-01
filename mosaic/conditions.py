"""Text predicates and group-by attributes of MOSAIC, as registered in docs/PREREGISTRATION.md.

Each entry names its dataset and the natural-language predicate and maps the hidden label of
a row (a JSON string) to ground truth. The fields of a `TEXT_CONDITIONS` entry:

- `dataset`: key of the processed dataset (`data/processed/<dataset>.parquet`).
- `unit`: what one row is, for example "online comment".
- `task`: the query types that use the predicate: "agg" (aggregation), "retr" (retrieval) or
  both.
- `where`: the predicate in natural language.
- `gt`: maps the hidden label to 0 or 1.
- `occurrence`: reference occurrence rate of the predicate (the fraction of positive rows), or
  None where none is recorded.

A `TEXT_GROUPBY` entry names its `dataset`, the `attribute` to group by, an optional `filter`
(the key of a predicate that restricts the rows; None groups the whole table) and `gt_group`,
which maps the hidden label to the name of the true group.

The per-row oracle prompt has the generic form of the per-row prompts of UQE (Dai et al.,
2024):

    system: 'Read the following {unit}, and only reply <True> if {where}, or <False> otherwise.'
"""

import json


def _j(label):
    return json.loads(label) if isinstance(label, str) else label


TEXT_CONDITIONS = {
    # Civil Comments (thresholds pre-registered at 0.5 and 0.8).
    "civil_comments/toxic": {
        "dataset": "ext/civil_comments",
        "unit": "online comment",
        "task": ["agg", "retr"],
        "where": "the comment is toxic (rude, disrespectful, or unreasonable)",
        "gt": lambda l: int(_j(l)["toxicity"] >= 0.5),
        "occurrence": 0.0800,
    },
    "civil_comments/insult": {
        "dataset": "ext/civil_comments",
        "unit": "online comment",
        "task": ["agg"],
        "where": "the comment insults a person or group",
        "gt": lambda l: int(_j(l)["insult"] >= 0.5),
        "occurrence": 0.054,
    },
    "civil_comments/severe": {
        "dataset": "ext/civil_comments",
        "unit": "online comment",
        "task": ["retr"],
        "where": "the comment is severely hateful or abusive",
        "gt": lambda l: int(_j(l)["toxicity"] >= 0.8),
        "occurrence": 0.0171,
    },
    "civil_comments/threat": {
        "dataset": "ext/civil_comments",
        "unit": "online comment",
        "task": ["retr"],
        "where": "the comment contains a threat of violence",
        "gt": lambda l: int(_j(l)["threat"] >= 0.5),
        "occurrence": 0.00237,
    },
    # Amazon Reviews 2023.
    "amazon/dissatisfied": {
        "dataset": "ext/amazon_reviews",
        "unit": "product review",
        "task": ["agg"],
        "where": "the reviewer is dissatisfied with the product",
        "gt": lambda l: int(_j(l)["rating"] <= 2),
        "occurrence": 0.1866,
    },
    "amazon/fully_satisfied": {
        "dataset": "ext/amazon_reviews",
        "unit": "product review",
        "task": ["agg"],
        "where": "the reviewer is fully satisfied and would recommend the product",
        "gt": lambda l: int(_j(l)["rating"] == 5),
        "occurrence": None,
    },
    "amazon/broken": {
        "dataset": "ext/amazon_reviews",
        "unit": "product review",
        "task": ["retr"],
        "where": "the reviewer reports the product broke, failed, or was unusable",
        "gt": lambda l: int(_j(l)["rating"] == 1),
        "occurrence": None,
    },
    "amazon/onestar_giftcard": {
        "dataset": "ext/amazon_reviews",
        "unit": "product review",
        "task": ["retr"],
        "where": "this is a gift-card review where the reviewer is completely dissatisfied",
        "gt": lambda l: int(_j(l)["rating"] == 1 and _j(l)["category"] == "Gift_Cards"),
        "occurrence": 0.0144,
    },
    # GoEmotions (multi-label: a row is positive iff its label set contains the target).
    "goemotions/gratitude": {
        "dataset": "ext/go_emotions",
        "unit": "Reddit comment",
        "task": ["agg"],
        "where": "the commenter expresses gratitude",
        "gt": lambda l: int("gratitude" in _j(l)["emotions"]),
        "occurrence": 0.0613,
    },
    "goemotions/anger": {
        "dataset": "ext/go_emotions",
        "unit": "Reddit comment",
        "task": ["agg"],
        "where": "the commenter expresses anger or annoyance",
        "gt": lambda l: int(bool({"anger", "annoyance"} & set(_j(l)["emotions"]))),
        "occurrence": 0.093,
    },
    "goemotions/fear": {
        "dataset": "ext/go_emotions",
        "unit": "Reddit comment",
        "task": ["retr"],
        "where": "the commenter is afraid or nervous",
        "gt": lambda l: int(bool({"fear", "nervousness"} & set(_j(l)["emotions"]))),
        "occurrence": 0.0175,
    },
    "goemotions/grief": {
        "dataset": "ext/go_emotions",
        "unit": "Reddit comment",
        "task": ["retr"],
        "where": "the commenter expresses grief or mourning over a loss",
        "gt": lambda l: int("grief" in _j(l)["emotions"]),
        "occurrence": 0.0018,
    },
    # CLINC150.
    "clinc/travel": {
        "dataset": "ext/clinc150",
        "unit": "user query to a task-oriented assistant",
        "task": ["agg"],
        "where": "the query is about travel (flights, visas, or vacation plans)",
        "gt": lambda l: int(_j(l)["domain"] == "travel"),
        "occurrence": 0.0984,
    },
    "clinc/kitchen": {
        "dataset": "ext/clinc150",
        "unit": "user query to a task-oriented assistant",
        "task": ["agg"],
        "where": "the query is about cooking, food, or dining",
        "gt": lambda l: int(_j(l)["domain"] == "kitchen_and_dining"),
        "occurrence": 0.0984,
    },
    "clinc/cancel": {
        "dataset": "ext/clinc150",
        "unit": "user query to a task-oriented assistant",
        "task": ["retr"],
        "where": "the user wants to cancel, freeze, or stop something",
        "gt": lambda l: int(_j(l)["intent"] in ("cancel", "cancel_reservation", "freeze_account")),
        "occurrence": 0.0197,
    },
    "clinc/oos": {
        "dataset": "ext/clinc150",
        "unit": "user query to a task-oriented assistant",
        "task": ["retr"],
        "where": (
            "the query is OUT OF SCOPE for an assistant that only handles: banking, "
            "credit cards, kitchen and dining, home, auto and commute, travel, "
            "utilities, work, small talk, and meta requests about the assistant"
        ),
        "gt": lambda l: int(_j(l)["intent"] == "oos"),
        "occurrence": 0.0164,
    },
    # MASSIVE en-US.
    "massive/calendar_set": {
        "dataset": "ext/massive",
        "unit": "voice-assistant utterance",
        "task": ["agg"],
        "where": "the user wants to create or modify a calendar entry",
        "gt": lambda l: int(_j(l)["intent"] == "calendar_set"),
        "occurrence": 0.0703,
    },
    "massive/weather": {
        "dataset": "ext/massive",
        "unit": "voice-assistant utterance",
        "task": ["agg"],
        "where": "the user asks about the weather",
        "gt": lambda l: int(_j(l)["intent"] == "weather_query"),
        "occurrence": 0.0498,
    },
    "massive/audio_volume": {
        "dataset": "ext/massive",
        "unit": "voice-assistant utterance",
        "task": ["retr"],
        "where": "the user complains about or adjusts audio volume",
        "gt": lambda l: int(_j(l)["scenario"] == "audio"),
        "occurrence": 0.025,
    },
    "massive/cooking": {
        "dataset": "ext/massive",
        "unit": "voice-assistant utterance",
        "task": ["retr"],
        "where": "the user asks how to cook something or for a recipe",
        "gt": lambda l: int(_j(l)["intent"] == "cooking_query"),
        "occurrence": 0.00035,
    },
}

# Registered predicates that are withdrawn from the benchmark. The label map of massive/cooking
# keeps the cooking_query intent (4 of 11,514 rows) and omits cooking_recipe (207 rows), which
# its wording asks for. The entry stays above so that the pre-registered list and the cached runs
# remain readable; MOSAIC counts 50 filter predicates, and no table or figure uses this one.
WITHDRAWN = frozenset({"massive/cooking"})

TEXT_GROUPBY = {
    "civil_comments/subtype": {
        "dataset": "ext/civil_comments",
        "filter": "civil_comments/toxic",
        "attribute": "the dominant type of toxicity in the comment",
        "gt_group": lambda l: max(
            (
                ("insult", _j(l)["insult"]),
                ("obscene", _j(l)["obscene"]),
                ("threat", _j(l)["threat"]),
                ("identity attack", _j(l)["identity_attack"]),
                ("sexually explicit", _j(l)["sexual_explicit"]),
            ),
            key=lambda kv: kv[1],
        )[0],
    },
    "amazon/category": {
        "dataset": "ext/amazon_reviews",
        "filter": None,
        "attribute": "what kind of product is being reviewed",
        "gt_group": lambda l: _j(l)["category"].replace("_", " "),
    },
    "goemotions/emotion": {
        "dataset": "ext/go_emotions",
        "filter": None,
        "attribute": "the primary emotion expressed by the commenter",
        "gt_group": lambda l: (_j(l)["emotions"] or ["neutral"])[0],
    },
    "clinc/domain": {
        "dataset": "ext/clinc150",
        "filter": None,
        "attribute": "the domain of the user's request",
        "gt_group": lambda l: _j(l)["domain"].replace("_", " "),
    },
    "massive/scenario": {
        "dataset": "ext/massive",
        "filter": None,
        "attribute": "the scenario of the user's request",
        "gt_group": lambda l: _j(l)["scenario"].replace("_", " "),
    },
}


def row_oracle_messages(unit: str, where: str, content: str) -> list:
    """Build the chat messages that ask the oracle whether one text row satisfies a predicate.

    The messages enter the key of the response cache, so a change of wording invalidates the
    cached verdicts.

    Args:
        unit: What a row is (the `unit` field of the registry entry).
        where: The predicate (the `where` field of the registry entry).
        content: Text of the row.

    Returns:
        The system message with the True/False instruction and the user message with the row.
    """
    system = f"Read the following {unit}, and only reply <True> if {where}, or <False> otherwise."
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]
