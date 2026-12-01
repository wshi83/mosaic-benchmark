"""System prompts of the long-context baseline, verbatim from UQE (Dai et al., 2024).

There is one variant per condition.
"""

# Conditional aggregation prompts.
LC_AGG_SYSTEM = {
    "imdb/positive": (
        "Read the following movie reviews, and categorize them into either positive or "
        "negative class, depending on the sentiment of the review. If the movie has a "
        "mixed sentiment, try your best to classify into positive or negative class based "
        "on the overall sentiment. In the end, please just output a single number, which "
        "is [the total number of positive reviews]"
    ),
}

_ABCD_AGG_TMPL = (
    "The following dialogs between a customer service agent and a customer. Dialogs "
    "start by headers such as **Dialog 1**, **Dialog 2**, and so on. Your task is to "
    'classify whether the dialog content is about the theme "{theme}". Then count how '
    "many dialogs are talking about this theme. In the end, output the count as a single "
    'number.\nHere is more detailed explanation about Theme "{theme}". Be sure to use '
    'this information when you classify.\nTheme "{theme}" dialogs content is about '
    "{theme_explanation}. Please perform thorough analysis for each of the dialog. In "
    "the end, please **only** output a single number, which is [the total number of "
    'dialogs] that talks about the theme "{theme}".'
)

_ABCD_THEMES = {
    "abcd/account_access": (
        "account access issue",
        "the customer could not access the account and was locked out, such as couldn't "
        "recall their username, couldn't perform two-factor authentication, or forgot "
        "their password and couldn't access their account",
    ),
    "abcd/single_item_query": (
        "requesting detailed specifications of a certain item sold on the website",
        "the customer needed help with the detailed specifications of a certain item "
        "sold on the website, such as inquiries about detailed information of a specific "
        "retail item about materials, whether it shrinks, stock availability, etc., but "
        "NOT inquiries about promotions, order status, shipping status, questions about "
        "how to use the website to purchase an item, or difficulties on using the website "
        "to add to cart or purchase an item, or inquiries about subscription",
    ),
}
for _k, (_t, _e) in _ABCD_THEMES.items():
    LC_AGG_SYSTEM[_k] = _ABCD_AGG_TMPL.format(theme=_t, theme_explanation=_e)

_AIR_AGG_TMPL = (
    "The following are dialogs between a airline ticketing agent and a customer. Dialogs "
    "start by headers such as **Dialog 1**, **Dialog 2**, and so on.\n"
    "The outcome of the dialog will be one of the following 5 categories:\n"
    "[book]: the agent has booked a flight for the customer (not including the flight "
    "change);\n[cancel]: the agent canceled the existing valid reservation for the "
    "customer;\n[no_reservation]: the customer wants to change or cancel the flight but "
    "there is no valid reservation under this customer;\n[no_flight]: the customer aims "
    "to book a flight from departure to destination but finds no flights between "
    "departure and destination;\nYour task is to count how many dialogs have outcome "
    "[{outcome}]. Please **only** output a single number, which is [the total number of "
    "dialogs] that satisfied the above requirements."
)
for _o in ("book", "cancel", "no_reservation", "no_flight"):
    LC_AGG_SYSTEM[f"airdialog/{_o}"] = _AIR_AGG_TMPL.format(outcome=_o)

_CLEVR_AGG_TMPL = (
    "Please read the following images, and count how many of them show that {condition}."
)
LC_AGG_SYSTEM["clevr/obj_count_lt_4"] = _CLEVR_AGG_TMPL.format(
    condition="there are less than 4 objects in the image"
)
LC_AGG_SYSTEM["clevr/spheres_gt_3"] = _CLEVR_AGG_TMPL.format(
    condition="there are more than 3 spheres in the image"
)

# Semantic retrieval prompts.
LC_RETR_SYSTEM = {
    "imdb/positive": (
        "Read the following movie reviews, and list the indices of reviews with positive "
        "sentiment. If the movie has a mixed sentiment, try your best to classify into "
        "positive or negative class based on the overall sentiment. In the end, please "
        "only output a list of indices in the format of [review_3, review_7, ...]"
    ),
}

_ABCD_RETR_TMPL = (
    "The following are dialogs between a customer service agent and a customer. Dialogs "
    "start by headers such as **dialog_1**, **dialog_2**, and so on. Your task is to "
    "find out the dialogs where {condition}. Please only output a list of indices in "
    "the format of [dialog_3, dialog_7, ...]"
)
_AIR_RETR_TMPL = (
    "The following are dialogs between a airline ticketing agent and a customer. Dialogs "
    "start with headers such as **dialog_1**, **dialog_2**, and so on. Your task is to "
    "find out the dialogs where {condition}. Please only output a list of indices in "
    "the format of [dialog_3, dialog_7, ...]"
)
_CLEVR_RETR_TMPL = (
    "Please read and parse the following images. Images start with labels such as "
    "**image_0**, **image_1**, and so on.\nYour task is to find out the images where "
    "{condition}. Please only output a list of indices in the format of "
    "[image_3, image_7, ...]"
)

from mosaic.oracle_prompts import CONDITIONS  # noqa: E402

for _key, _cfg in CONDITIONS.items():
    if _key in LC_RETR_SYSTEM:
        continue
    ds = _cfg["dataset"]
    tmpl = {"abcd": _ABCD_RETR_TMPL, "airdialog": _AIR_RETR_TMPL, "clevr": _CLEVR_RETR_TMPL}[ds]
    LC_RETR_SYSTEM[_key] = tmpl.format(condition=_cfg["where"])

# Abstraction and aggregation: lc group-by reuses the same taxonomy prompt as UQE
# (mosaic.oracle_prompts.GROUPBY_TAXONOMY_SYSTEM) over a larger subset.

ROW_HEADER = {"imdb": "Review", "abcd": "dialog", "airdialog": "Dialog", "clevr": "image"}
USER_PREFIX_AGG = {
    "imdb": "Below are the reviews:",
    "abcd": "Below are the dialogs:",
    "airdialog": "Below are the dialogs:",
    "clevr": "",
}
