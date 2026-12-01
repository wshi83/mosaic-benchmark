"""Prompts of UQE (Dai et al., 2024), verbatim, and the nine conditions of the UQE benchmark.

The condition keys match the conditions that UQE lists for its benchmark. `gt` maps a row's
hidden label to {0, 1}. UQE and UDF share these per-row oracle prompts; the long-context
baseline uses the batch prompts in `mosaic/baselines/lc_prompts.py`.
"""

ORACLE_SYSTEM = {
    "imdb": (
        "Please analyze the following movie review, and only reply <True> if "
        "{where_clause}, or <False> otherwise."
    ),
    "abcd": (
        "Read the following customer support dialog between an agent and a customer, "
        "and only reply <True> if {where_clause}, or <False> otherwise."
    ),
    "airdialog": (
        "Read the following airline ticketing dialog between the customer and the "
        "agent, and only reply <True> if {where_clause}, or <False> otherwise."
    ),
    "clevr": (
        "Read the following image, and only reply <True> if {where_clause}, or <False> otherwise."
    ),
}

ORACLE_USER_PREFIX = {
    "imdb": "[Movie review]: ",
    "abcd": "[Dialog]: ",
    "airdialog": "[Dialog]: ",
    "clevr": "Image: ",  # image content is attached as an image part, not text
}

# The benchmark conditions of UQE, with its WHERE clauses verbatim.
CONDITIONS = {
    "imdb/positive": {
        "dataset": "imdb",
        "where": "the review sentiment is overall positive",
        "gt": lambda label: int(label == "pos"),
        "occurrence": 0.50,
    },
    "abcd/account_access": {
        "dataset": "abcd",
        "where": (
            "the customer could not access the account and was locked out, such as "
            "couldn't recall their username, couldn't perform two-factor authentication, "
            "or forgot their password and couldn't access their account"
        ),
        "gt": lambda label: int(label == "account_access"),  # ABCD flow name
        "occurrence": 0.1044,
    },
    "abcd/single_item_query": {
        "dataset": "abcd",
        "where": (
            "the customer needed help with the detailed specifications of a certain item "
            "sold on the website, such as inquiries about detailed information of a "
            "specific retail item about materials, whether it shrinks, stock availability, "
            "etc., but NOT inquiries about promotions, order status, shipping status, "
            "questions about how to use the website to purchase an item, or difficulties "
            "on using the website to add to cart or purchase an item, or inquiries about "
            "subscription"
        ),
        "gt": lambda label: int(label == "single_item_query"),
        "occurrence": 0.1041,
    },
    "airdialog/book": {
        "dataset": "airdialog",
        "where": "the agent has booked a flight for the customer (not including the flight change)",
        "gt": lambda label: int(label == "book"),
        "occurrence": 0.5140,
    },
    "airdialog/cancel": {
        "dataset": "airdialog",
        "where": "the agent canceled the existing valid reservation for the customer",
        "gt": lambda label: int(label == "cancel"),
        "occurrence": 0.0146,
    },
    "airdialog/no_flight": {
        "dataset": "airdialog",
        "where": (
            "the customer aims to book a flight from departure to destination but finds "
            "no flights between departure and destination"
        ),
        "gt": lambda label: int(label == "no_flight"),
        "occurrence": 0.2308,
    },
    "airdialog/no_reservation": {
        "dataset": "airdialog",
        "where": (
            "the customer wants to change or cancel the flight but there is no valid "
            "reservation under this customer"
        ),
        "gt": lambda label: int(label == "no_reservation"),
        "occurrence": 0.2389,
    },
    "clevr/obj_count_lt_4": {
        "dataset": "clevr",
        "where": "there are less than 4 objects in the image",
        "gt": lambda label: int(label["obj_count"] < 4),
        "occurrence": 0.1265,
    },
    "clevr/spheres_gt_3": {
        "dataset": "clevr",
        "where": "there are more than 3 spheres in the image",
        "gt": lambda label: int(label["n_spheres"] > 3),
        "occurrence": 0.1753,
    },
}

# Prompts and configurations of the GROUP BY benchmark of UQE.
GROUPBY_TAXONOMY_SYSTEM = {
    "abcd": (
        "The following are dialogs between a customer service agent and a customer. "
        "Dialogs start with headers such as **dialog_1**, **dialog_2**, and so on.\n"
        'Your task is to analyze all the dialogs, and summarize "{abstract_attribute}" '
        "into groups. Please output the table of your analysis, in the format of pairs of "
        '("{abstract_attribute}", number_of_dialogs belong to that). Specifically in the '
        "format as:\ngroup 1,number_of_dialogs\ngroup 2,number_of_dialogs\n..."
    ),
    "airdialog": (
        "The following are dialogs between a airline ticketing agent and a customer. "
        "Dialogs start with headers such as **dialog_1**, **dialog_2**, and so on.\n"
        'Your task is to analyze all the dialogs, and summarize "{abstract_attribute}" '
        "into groups. Please output the table of your analysis, in the format of pairs of "
        '("{abstract_attribute}", number_of_dialogs belong to that). Specifically in the '
        "format as:\ngroup 1,number_of_dialogs\ngroup 2,number_of_dialogs\n..."
    ),
}

GROUPBY_CLASSIFY_SYSTEM = {
    "abcd": (
        "Read the given customer support dialog between an agent and a customer, and "
        "classify {attribute_short}, into one or several categories below. Here are the "
        "description of the {n} categories:\n{category_list}\n"
        'Only reply the index of the category, separated by ",". '
        "Here is the example format:\n[0, 3]"
    ),
    "airdialog": (
        "Read the given airline ticketing dialog between the customer and the agent, and "
        "classify {attribute_short}, into one or several categories below. Here are the "
        "description of the {n} categories:\n{category_list}\n"
        'Only reply the index of the category, separated by ",". '
        "Here is the example format:\n[0, 3]"
    ),
}

GROUPBY_CONFIGS = {
    "abcd/account_access_types": {
        "dataset": "abcd",
        "filter_condition": "abcd/account_access",
        "abstract_attribute": "the type of account access issue",
        "attribute_short": "issue",
        # The true taxonomy: recover_username, recover_password, reset_2fa (ABCD subflows).
        "gt_subflows": ["recover_username", "recover_password", "reset_2fa"],
    },
    "abcd/single_items": {
        "dataset": "abcd",
        "filter_condition": "abcd/single_item_query",
        "abstract_attribute": "the single item involved in the dialog",
        "attribute_short": "item",
        "gt_subflows": None,  # true groups: the item slot values in the dialog metadata
    },
    "airdialog/outcomes": {
        "dataset": "airdialog",
        "filter_condition": None,  # whole table
        "abstract_attribute": "the outcome of the dialog",
        "attribute_short": "outcome",
        "gt_subflows": ["book", "cancel", "no_flight", "no_reservation", "change"],
    },
}


def oracle_messages(
    dataset: str, where_clause: str, content: str = None, image_b64: str = None
) -> list:
    """Build the per-row True/False oracle messages that UQE and UDF share.

    Args:
        dataset: A key of `ORACLE_SYSTEM`: "imdb", "abcd", "airdialog" or "clevr".
        where_clause: The condition, inserted into the system prompt.
        content: Text of the row, for every dataset except "clevr".
        image_b64: Base64-encoded PNG of the row, for "clevr".

    Returns:
        The system message and the user message of one oracle call.
    """
    system = ORACLE_SYSTEM[dataset].format(where_clause=where_clause)
    if dataset == "clevr":
        user_content = [
            {"type": "text", "text": "Image:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]
    else:
        user_content = ORACLE_USER_PREFIX[dataset] + content
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
