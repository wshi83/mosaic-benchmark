"""Image, audio and video predicates and group-by attributes of MOSAIC, as registered.

The entries have the fields described in `mosaic.conditions`, plus `modality` ("image", "audio"
or "video"); they carry no `occurrence` and no `filter`. The ground-truth maps compare against
exact class names and the class lists defined below (`K400_*`, `PLACES_FOOD`, `SC_NUMBERS`,
`SC_MOVES`). Nothing is matched by substring, with one exception: places/ice_rink accepts
every scene name that contains "ice skating rink".
"""

import json


def _j(label):
    return json.loads(label) if isinstance(label, str) else label


K400_DANCE = {
    "belly dancing",
    "breakdancing",
    "country line dancing",
    "dancing ballet",
    "dancing charleston",
    "dancing gangnam style",
    "dancing macarena",
    "jumpstyle dancing",
    "robot dancing",
    "salsa dancing",
    "swing dancing",
    "tango dancing",
    "tap dancing",
}
K400_INSTRUMENT = {
    "playing accordion",
    "playing bagpipes",
    "playing bass guitar",
    "playing cello",
    "playing clarinet",
    "playing didgeridoo",
    "playing drums",
    "playing flute",
    "playing guitar",
    "playing harmonica",
    "playing harp",
    "playing keyboard",
    "playing organ",
    "playing piano",
    "playing recorder",
    "playing saxophone",
    "playing trombone",
    "playing trumpet",
    "playing ukulele",
    "playing violin",
    "playing xylophone",
    "strumming guitar",
    "tapping guitar",
}
K400_WATER = {
    "canoeing or kayaking",
    "diving cliff",
    "jetskiing",
    "kitesurfing",
    "parasailing",
    "sailing",
    "scuba diving",
    "snorkeling",
    "springboard diving",
    "surfing crowd",
    "surfing water",
    "swimming backstroke",
    "swimming breast stroke",
    "swimming butterfly stroke",
    "water skiing",
    "windsurfing",
}
PLACES_FOOD = {
    "bakery - shop",
    "bar",
    "beer hall",
    "cafeteria",
    "coffee shop",
    "diner - outdoor",
    "dining hall",
    "dining room",
    "fastfood restaurant",
    "food court",
    "ice cream parlor",
    "kitchen",
    "pizzeria",
    "pub - indoor",
    "restaurant",
    "restaurant kitchen",
    "restaurant patio",
    "sushi bar",
    "wet bar",
}
SC_NUMBERS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
SC_MOVES = {"up", "down", "left", "right"}

MEDIA_CONDITIONS = {
    # COCO val2017 (vision).
    "coco/person": {
        "dataset": "ext/coco",
        "modality": "image",
        "task": ["agg"],
        "unit": "photograph",
        "where": "the image contains at least one person",
        "gt": lambda l: int("person" in _j(l)["counts"]),
    },
    "coco/dog": {
        "dataset": "ext/coco",
        "modality": "image",
        "task": ["agg"],
        "unit": "photograph",
        "where": "the image contains a dog",
        "gt": lambda l: int("dog" in _j(l)["counts"]),
    },
    "coco/traffic_light": {
        "dataset": "ext/coco",
        "modality": "image",
        "task": ["retr"],
        "unit": "photograph",
        "where": "the image contains a traffic light",
        "gt": lambda l: int("traffic light" in _j(l)["counts"]),
    },
    "coco/hair_drier": {
        "dataset": "ext/coco",
        "modality": "image",
        "task": ["retr"],
        "unit": "photograph",
        "where": "the image contains a hair drier",
        "gt": lambda l: int("hair drier" in _j(l)["counts"]),
    },
    # Places365 val (vision).
    "places/outdoor": {
        "dataset": "ext/places365",
        "modality": "image",
        "task": ["agg"],
        "unit": "photograph of a place",
        "where": "this is an outdoor scene",
        "gt": lambda l: int(_j(l)["in_out"] == "outdoor"),
    },
    "places/food": {
        "dataset": "ext/places365",
        "modality": "image",
        "task": ["agg"],
        "unit": "photograph of a place",
        "where": "this is a place where food or drink is prepared or served",
        "gt": lambda l: int(_j(l)["scene"] in PLACES_FOOD),
    },
    "places/ice_rink": {
        "dataset": "ext/places365",
        "modality": "image",
        "task": ["retr"],
        "unit": "photograph of a place",
        "where": "this is an ice skating rink",
        "gt": lambda l: int("ice skating rink" in _j(l)["scene"]),
    },
    # Speech Commands v2 (audio).
    "speech/number": {
        "dataset": "ext/speech_commands",
        "modality": "audio",
        "task": ["agg"],
        "unit": "one-second speech recording",
        "where": "the speaker says a number word (zero through nine)",
        "gt": lambda l: int(_j(l)["word"] in SC_NUMBERS),
    },
    "speech/movement": {
        "dataset": "ext/speech_commands",
        "modality": "audio",
        "task": ["agg"],
        "unit": "one-second speech recording",
        "where": "the speaker says a movement direction (up, down, left, or right)",
        "gt": lambda l: int(_j(l)["word"] in SC_MOVES),
    },
    "speech/stop": {
        "dataset": "ext/speech_commands",
        "modality": "audio",
        "task": ["retr"],
        "unit": "one-second speech recording",
        "where": "the speaker says the word 'stop'",
        "gt": lambda l: int(_j(l)["word"] == "stop"),
    },
    "speech/fwd_bwd": {
        "dataset": "ext/speech_commands",
        "modality": "audio",
        "task": ["retr"],
        "unit": "one-second speech recording",
        "where": "the speaker says 'forward' or 'backward'",
        "gt": lambda l: int(_j(l)["word"] in ("forward", "backward")),
    },
    # UrbanSound8K (audio).
    "urban/dog_bark": {
        "dataset": "ext/urbansound8k",
        "modality": "audio",
        "task": ["agg"],
        "unit": "field recording of urban sound",
        "where": "a dog is barking",
        "gt": lambda l: int(_j(l)["class"] == "dog_bark"),
    },
    "urban/construction": {
        "dataset": "ext/urbansound8k",
        "modality": "audio",
        "task": ["agg"],
        "unit": "field recording of urban sound",
        "where": "the sound is construction or machinery noise "
        "(drilling, jackhammer, or engine idling)",
        "gt": lambda l: int(_j(l)["class"] in ("drilling", "jackhammer", "engine_idling")),
    },
    "urban/siren": {
        "dataset": "ext/urbansound8k",
        "modality": "audio",
        "task": ["retr"],
        "unit": "field recording of urban sound",
        "where": "an emergency siren is sounding",
        "gt": lambda l: int(_j(l)["class"] == "siren"),
    },
    "urban/gunshot": {
        "dataset": "ext/urbansound8k",
        "modality": "audio",
        "task": ["retr"],
        "unit": "field recording of urban sound",
        "where": "a gunshot is heard",
        "gt": lambda l: int(_j(l)["class"] == "gun_shot"),
    },
    # CREMA-D (audio).
    "cremad/angry": {
        "dataset": "ext/cremad",
        "modality": "audio",
        "task": ["agg"],
        "unit": "short recording of an actor speaking a sentence",
        "where": "the speaker sounds angry",
        "gt": lambda l: int(_j(l)["emotion"] == "anger"),
    },
    "cremad/neutral": {
        "dataset": "ext/cremad",
        "modality": "audio",
        "task": ["agg"],
        "unit": "short recording of an actor speaking a sentence",
        "where": "the speaker sounds emotionally neutral",
        "gt": lambda l: int(_j(l)["emotion"] == "neutral"),
    },
    "cremad/fear": {
        "dataset": "ext/cremad",
        "modality": "audio",
        "task": ["retr"],
        "unit": "short recording of an actor speaking a sentence",
        "where": "the speaker sounds fearful",
        "gt": lambda l: int(_j(l)["emotion"] == "fear"),
    },
    # MSR-VTT (video).
    "msrvtt/music": {
        "dataset": "ext/msrvtt",
        "modality": "video",
        "task": ["agg"],
        "unit": "short web video clip",
        "where": "this is a music video or music performance",
        "gt": lambda l: int(_j(l)["category"] == "music"),
    },
    "msrvtt/food": {
        "dataset": "ext/msrvtt",
        "modality": "video",
        "task": ["agg"],
        "unit": "short web video clip",
        "where": "the video is about food, drink, or cooking",
        "gt": lambda l: int(_j(l)["category"] in ("food/drink", "cooking")),
    },
    "msrvtt/cooking": {
        "dataset": "ext/msrvtt",
        "modality": "video",
        "task": ["retr"],
        "unit": "short web video clip",
        "where": "the video shows cooking",
        "gt": lambda l: int(_j(l)["category"] == "cooking"),
    },
    "msrvtt/ad": {
        "dataset": "ext/msrvtt",
        "modality": "video",
        "task": ["retr"],
        "unit": "short web video clip",
        "where": "the video is an advertisement",
        "gt": lambda l: int(_j(l)["category"] == "advertisement"),
    },
    # Kinetics-400 val (video).
    "k400/dancing": {
        "dataset": "ext/kinetics400",
        "modality": "video",
        "task": ["agg"],
        "unit": "ten-second video clip of an activity",
        "where": "people are dancing",
        "gt": lambda l: int(_j(l)["action"] in K400_DANCE),
    },
    "k400/instrument": {
        "dataset": "ext/kinetics400",
        "modality": "video",
        "task": ["agg"],
        "unit": "ten-second video clip of an activity",
        "where": "the activity involves playing a musical instrument",
        "gt": lambda l: int(_j(l)["action"] in K400_INSTRUMENT),
    },
    "k400/water": {
        "dataset": "ext/kinetics400",
        "modality": "video",
        "task": ["agg"],
        "unit": "ten-second video clip of an activity",
        "where": "the activity takes place in or on water",
        "gt": lambda l: int(_j(l)["action"] in K400_WATER),
    },
    "k400/guitar": {
        "dataset": "ext/kinetics400",
        "modality": "video",
        "task": ["retr"],
        "unit": "ten-second video clip of an activity",
        "where": "someone is playing a guitar",
        "gt": lambda l: int(
            _j(l)["action"]
            in ("playing guitar", "playing bass guitar", "strumming guitar", "tapping guitar")
        ),
    },
}

_INAT_AGG = {
    "inat/bird": ("the organism in the photo is a bird", "Aves"),
    "inat/plant": ("the organism in the photo is a plant", "Plantae"),
    "inat/fungus": ("the organism in the photo is a fungus", "Fungi"),
}
for _k, (_where, _cls) in _INAT_AGG.items():
    field = "class" if _cls in ("Aves",) else "kingdom"
    MEDIA_CONDITIONS[_k] = {
        "dataset": "ext/inat2021",
        "modality": "image",
        "task": ["agg"],
        "unit": "nature photograph",
        "where": _where,
        "gt": (lambda c: lambda l: int(_j(l).get("class") == c or _j(l).get("kingdom") == c))(_cls),
    }
MEDIA_CONDITIONS["inat/insect"] = {
    "dataset": "ext/inat2021",
    "modality": "image",
    "task": ["retr"],
    "unit": "nature photograph",
    "where": "the photo shows an insect",
    "gt": lambda l: int(_j(l).get("class") == "Insecta"),
}
MEDIA_CONDITIONS["inat/fungus_retr"] = {
    "dataset": "ext/inat2021",
    "modality": "image",
    "task": ["retr"],
    "unit": "nature photograph",
    "where": "the photo shows a fungus or mushroom",
    "gt": lambda l: int(_j(l).get("kingdom") == "Fungi"),
}

MEDIA_GROUPBY = {
    "inat/kingdom": {
        "dataset": "ext/inat2021",
        "modality": "image",
        "attribute": "the kind of organism (e.g. bird, plant, insect, fungus, mammal, reptile)",
        "gt_group": lambda l: _j(l).get("kingdom", "unknown"),
    },
    "places/in_out": {
        "dataset": "ext/places365",
        "modality": "image",
        "attribute": "whether the scene is indoor or outdoor",
        "gt_group": lambda l: _j(l)["in_out"],
    },
    "urban/source": {
        "dataset": "ext/urbansound8k",
        "modality": "audio",
        "attribute": "the source of the sound",
        "gt_group": lambda l: _j(l)["class"].replace("_", " "),
    },
    "cremad/emotion": {
        "dataset": "ext/cremad",
        "modality": "audio",
        "attribute": "the emotion expressed by the speaker",
        "gt_group": lambda l: _j(l)["emotion"],
    },
    "msrvtt/category": {
        "dataset": "ext/msrvtt",
        "modality": "video",
        "attribute": "the category of the video",
        "gt_group": lambda l: _j(l)["category"],
    },
    "coco/supercategory": {
        "dataset": "ext/coco",
        "modality": "image",
        "attribute": "the general type of the most prominent object "
        "(e.g. person, vehicle, animal, food, furniture)",
        # The true group is the supercategory of the most frequent object in the image.
        "gt_group": lambda l: _coco_top_super(_j(l)),
    },
}


def _coco_top_super(label):
    counts = label.get("counts", {})
    supers = label.get("supercategories", [])
    if not counts:
        return "none"
    # The normalizer stored the supercategories as a set, so map the most frequent category to
    # its supercategory and fall back to the first supercategory listed.
    top_cat = max(counts.items(), key=lambda kv: kv[1])[0]
    return _COCO_CAT_TO_SUPER.get(top_cat, supers[0] if supers else "object")


# Supercategory of each COCO category (the categories block of instances_val2017).
_COCO_CAT_TO_SUPER = {
    "person": "person",
    "bicycle": "vehicle",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "airplane": "vehicle",
    "bus": "vehicle",
    "train": "vehicle",
    "truck": "vehicle",
    "boat": "vehicle",
    "traffic light": "outdoor",
    "fire hydrant": "outdoor",
    "stop sign": "outdoor",
    "parking meter": "outdoor",
    "bench": "outdoor",
    "bird": "animal",
    "cat": "animal",
    "dog": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "elephant": "animal",
    "bear": "animal",
    "zebra": "animal",
    "giraffe": "animal",
    "backpack": "accessory",
    "umbrella": "accessory",
    "handbag": "accessory",
    "tie": "accessory",
    "suitcase": "accessory",
    "frisbee": "sports",
    "skis": "sports",
    "snowboard": "sports",
    "sports ball": "sports",
    "kite": "sports",
    "baseball bat": "sports",
    "baseball glove": "sports",
    "skateboard": "sports",
    "surfboard": "sports",
    "tennis racket": "sports",
    "bottle": "kitchen",
    "wine glass": "kitchen",
    "cup": "kitchen",
    "fork": "kitchen",
    "knife": "kitchen",
    "spoon": "kitchen",
    "bowl": "kitchen",
    "banana": "food",
    "apple": "food",
    "sandwich": "food",
    "orange": "food",
    "broccoli": "food",
    "carrot": "food",
    "hot dog": "food",
    "pizza": "food",
    "donut": "food",
    "cake": "food",
    "chair": "furniture",
    "couch": "furniture",
    "potted plant": "furniture",
    "bed": "furniture",
    "dining table": "furniture",
    "toilet": "furniture",
    "tv": "electronic",
    "laptop": "electronic",
    "mouse": "electronic",
    "remote": "electronic",
    "keyboard": "electronic",
    "cell phone": "electronic",
    "microwave": "appliance",
    "oven": "appliance",
    "toaster": "appliance",
    "sink": "appliance",
    "refrigerator": "appliance",
    "book": "indoor",
    "clock": "indoor",
    "vase": "indoor",
    "scissors": "indoor",
    "teddy bear": "indoor",
    "hair drier": "indoor",
    "toothbrush": "indoor",
}
