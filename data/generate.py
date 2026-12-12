"""
Train-split task generator for the long-context gym (agent-visible).

Writes three JSONL files next to this script, one task per line:

    data/sniah.jsonl         keyed needle retrieval among decoy needles
    data/oolong.jsonl        per-label counting over a list of labelled-by-meaning questions
    data/oolong_pairs.jsonl  user-pair queries over the same kind of list

Every task has its own context. Each row carries:
    id, experiment, context, question            (what a method receives)
    answer, scoring                               (gold, used by eval/train only)

The hidden test split is generated elsewhere with its own vocabulary, its
own question templates and its own seeds; it is NOT produced by this file.
Everything here is deterministic (fixed seeds, no global RNG).

Usage:  python data/generate.py
"""

from __future__ import annotations

import datetime as _dt
import itertools
import json
import random
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent
SEED = 20231

# Label vocabulary (names as used in the paper's OOLONG / OOLONG-Pairs prompts)
LABELS = [
    "description and abstract concept",
    "entity",
    "human being",
    "numeric value",
    "location",
    "abbreviation",
]
LABEL_LIST_TEXT = ", ".join(LABELS)
LABEL_ARTICLE = {
    "description and abstract concept": "a description and abstract concept",
    "entity": "an entity",
    "human being": "a human being",
    "numeric value": "a numeric value",
    "location": "a location",
    "abbreviation": "an abbreviation",
}

# Split sizes (train)
SNIAH_SCALES = {"8k": 8 * 1024, "32k": 32 * 1024, "128k": 128 * 1024}  # tokens (~4 chars each)
SNIAH_PER_SCALE = 5
SNIAH_DECOYS = 15
OOLONG_TASKS = 24
OOLONG_ENTRIES = 450
PAIRS_ENTRIES = 300
PAIRS_USERS = 100

# ---------------------------------------------------------------------------
# Question bank (train vocabulary). Each label has templates whose class is
# fixed by the type of answer the question expects.
# ---------------------------------------------------------------------------

SLOTS: dict[str, list[str]] = {
    "landmark": ["the Eiffel Tower", "Machu Picchu", "the Golden Gate Bridge", "the Colosseum",
                 "Angkor Wat", "the Taj Mahal", "Stonehenge", "the Alhambra"],
    "city": ["Lyon", "Osaka", "Porto", "Krakow", "Valparaiso", "Hanoi", "Perth", "Tbilisi"],
    "city2": ["Madrid", "Nairobi", "Toronto", "Seoul", "Lima", "Oslo"],
    "institution": ["the Louvre", "CERN", "the Prado museum", "the Hermitage", "MIT", "the Uffizi gallery"],
    "us_park": ["Yellowstone", "Zion National Park", "the Everglades", "Yosemite", "Acadia"],
    "historic_event": ["the Battle of Hastings", "the first Olympic Games", "the signing of the Magna Carta",
                       "the Boston Tea Party", "the fall of Constantinople", "the Woodstock festival"],
    "country": ["Peru", "Norway", "Kenya", "Vietnam", "Portugal", "Chile", "Mongolia", "Iceland"],
    "river_city": ["Budapest", "Cairo", "Vienna", "Baghdad", "Prague", "Bangkok"],
    "natural_feature": ["the Atacama Desert", "Lake Baikal", "the Great Barrier Reef", "Mount Kilimanjaro",
                        "the Gobi Desert", "Victoria Falls"],
    "peak": ["Mont Blanc", "Mount Elbrus", "Aconcagua", "Denali", "the Matterhorn"],
    "famous_person": ["Frida Kahlo", "Nikola Tesla", "Marie Curie", "Leo Tolstoy", "Simon Bolivar",
                      "Ada Lovelace", "Charles Darwin"],
    "coastal_country": ["Portugal", "Chile", "Morocco", "Ireland", "Namibia"],
    "countable": ["bones", "keys", "squares", "teeth", "strings", "players"],
    "container": ["the human hand", "a standard piano", "a chessboard", "an adult mouth",
                  "a violin", "a rugby union team"],
    "product": ["a first-class stamp", "the original iPod", "a ticket to the Louvre", "a Model T Ford"],
    "group": ["adults", "teenagers", "voters", "households", "farmers"],
    "does_something": ["own a smartphone", "speak a second language", "live in cities", "read daily newspapers"],
    "process_action": ["boil an egg", "fly from London to Sydney", "digest a meal", "grow an oak tree"],
    "substance": ["gold", "butter", "tin", "chocolate", "beeswax", "lead"],
    "life_event": ["she won her first prize", "he published his first book", "she first went to university",
                   "he died"],
    "animal": ["a cheetah", "an elephant", "a house cat", "a giant tortoise", "a blue whale", "a horse"],
    "musician": ["Louis Armstrong", "Jimi Hendrix", "Yo-Yo Ma", "Ravi Shankar", "Charlie Parker"],
    "venue": ["Wimbledon", "Lord's", "Augusta National", "the Maracana", "Fenway Park"],
    "dish": ["guacamole", "hummus", "risotto", "falafel", "paella", "pesto"],
    "planet_feature": ["the Great Red Spot", "the largest rings", "the most moons", "the hottest surface"],
    "fruit_trait": ["is rich in potassium", "grows on palm trees", "has seeds on the outside",
                    "is used to make marmalade"],
    "explorer": ["Thor Heyerdahl", "Amelia Earhart", "Charles Lindbergh", "Ernest Shackleton"],
    "journey": ["cross the Pacific", "cross the Atlantic", "reach Antarctica", "fly around the world"],
    "character": ["Captain Ahab", "Elizabeth Bennet", "Jay Gatsby", "Atticus Finch", "Jean Valjean"],
    "atmosphere": ["the air on Earth", "the atmosphere of Mars", "the atmosphere of Venus"],
    "ship_event": ["sank in 1912 after hitting an iceberg", "carried the Pilgrims to America",
                   "Charles Darwin sailed on"],
    "phenomenon_q": ["the sky blue", "the sea salty", "ice slippery", "the moon visible during the day",
                     "grass green"],
    "mechanism": ["a refrigerator", "a vaccine", "a solar panel", "a jet engine", "a credit score",
                  "a thermostat"],
    "term": ["photosynthesis", "inflation", "democracy", "entropy", "irony", "metabolism", "osmosis"],
    "natural_event": ["earthquakes", "rainbows", "tides", "hiccups", "thunder", "the northern lights"],
    "organ_or_tool": ["the spleen", "a catalytic converter", "the appendix", "a fuse", "a rudder"],
    "thing_a": ["weather", "a virus", "a crocodile", "a comet", "a typhoon"],
    "thing_b": ["climate", "a bacterium", "an alligator", "an asteroid", "a hurricane"],
    "creatures": ["bees", "bats", "salmon", "chameleons", "birds"],
    "behavior": ["make honey", "find their way in the dark", "return to their birthplace",
                 "change color", "migrate"],
    "cultural_thing": ["the Rosetta Stone", "the printing press", "the Silk Road", "the Renaissance"],
    "process": ["fermentation", "erosion", "pollination", "evaporation", "digestion"],
    "abstract_concept": ["a black hole", "stoicism", "a sonnet", "a recession", "game theory"],
    "process_event": ["a solar eclipse", "mitosis", "a volcanic eruption", "an election recount"],
    "historic_actor": ["the Romans", "the Vikings", "Napoleon", "the Incas"],
    "historic_action": ["build aqueducts", "leave Greenland", "invade Russia", "build roads in the Andes"],
    "custom": ["throwing rice at weddings", "shaking hands", "blowing out birthday candles",
               "carving pumpkins"],
    "abbr": ["NASA", "UNICEF", "GPS", "HTML", "OPEC", "LASER", "RADAR", "DVD", "ATM", "UNESCO"],
    "long_name": ["the North Atlantic Treaty Organization", "the World Health Organization",
                  "the International Monetary Fund", "the European Union", "random access memory",
                  "the National Basketball Association"],
    "invention": ["the telephone", "the light bulb", "the printing press", "the bicycle", "dynamite",
                  "the steam engine"],
    "book": ["War and Peace", "Don Quixote", "Pride and Prejudice", "One Hundred Years of Solitude",
             "The Odyssey", "Moby-Dick"],
    "painting": ["the Mona Lisa", "The Starry Night", "Guernica", "The Night Watch", "The Scream"],
    "discovery": ["penicillin", "radium", "the electron", "the law of gravity", "DNA's double helix"],
    "first_achievement": ["walk on the Moon", "climb Mount Everest", "fly solo across the Atlantic",
                          "reach the South Pole", "swim the English Channel"],
    "film": ["Psycho", "Jaws", "Casablanca", "Seven Samurai", "Metropolis"],
    "composition": ["The Four Seasons", "the Moonlight Sonata", "The Magic Flute", "Swan Lake"],
    "year": ["1910", "1955", "1972", "1989", "2001"],
    "destination": ["the North Pole", "the source of the Nile", "the summit of K2", "the Mariana Trench"],
    "company": ["the Ford Motor Company", "IKEA", "Nintendo", "Microsoft", "Lego"],
    "role": ["James Bond in Dr. No", "Dorothy in The Wizard of Oz", "Rocky Balboa", "Indiana Jones"],
    "field": ["modern physics", "medicine", "geometry", "psychoanalysis", "economics"],
    "currency_note": ["the US one-dollar bill", "the British ten-pound note", "the Mexican 500-peso note"],
}

TEMPLATES: dict[str, list[str]] = {
    "location": [
        "Where is {landmark} located?",
        "In which country is the city of {city}?",
        "What city is home to {institution}?",
        "Which US state contains {us_park}?",
        "Where did {historic_event} take place?",
        "What is the capital city of {country}?",
        "Which river runs through {river_city}?",
        "On what continent can you find {natural_feature}?",
        "What mountain range includes {peak}?",
        "What is the birthplace of {famous_person}?",
        "Which ocean borders {coastal_country} to the west?",
        "Name the country where {natural_feature} is found.",
    ],
    "numeric value": [
        "How many {countable} are there in {container}?",
        "What year did {historic_event} happen?",
        "When was {famous_person} born?",
        "How tall is {landmark}?",
        "How far is {city} from {city2}?",
        "What is the population of {country}?",
        "How much did {product} cost?",
        "What percentage of {group} {does_something}?",
        "How long does it take to {process_action}?",
        "At what temperature does {substance} melt?",
        "How old was {famous_person} when {life_event}?",
        "What is the average lifespan of {animal}?",
    ],
    "entity": [
        "What instrument did {musician} play?",
        "Which animal is the national symbol of {country}?",
        "What sport is played at {venue}?",
        "What language is spoken in {country}?",
        "What is the main ingredient of {dish}?",
        "Which planet has {planet_feature}?",
        "Name a fruit that {fruit_trait}.",
        "What aircraft did {explorer} use to {journey}?",
        "What novel features the character {character}?",
        "Which gas makes up most of {atmosphere}?",
        "What currency is used in {country}?",
        "What was the name of the ship that {ship_event}?",
    ],
    "description and abstract concept": [
        "Why is {phenomenon_q}?",
        "How does {mechanism} work?",
        "What is the definition of {term}?",
        "What does the term {term} mean?",
        "What causes {natural_event}?",
        "Explain the purpose of {organ_or_tool}.",
        "What is the difference between {thing_a} and {thing_b}?",
        "How do {creatures} {behavior}?",
        "What is the significance of {cultural_thing}?",
        "Describe the process of {process}.",
        "What is {abstract_concept}?",
        "Why did {historic_actor} {historic_action}?",
    ],
    "abbreviation": [
        "What does {abbr} stand for?",
        "What is the full form of {abbr}?",
        "Expand the acronym {abbr}.",
        "What is the abbreviation for {long_name}?",
        "What do the letters {abbr} represent?",
        "{abbr} is short for what?",
        "What is the acronym of {long_name}?",
        "What does the abbreviation {abbr} mean?",
    ],
    "human being": [
        "Who invented {invention}?",
        "Who wrote {book}?",
        "Who painted {painting}?",
        "Which scientist discovered {discovery}?",
        "Who was the first person to {first_achievement}?",
        "Who directed the film {film}?",
        "Name the composer of {composition}.",
        "Who was the leader of {country} in {year}?",
        "Which explorer reached {destination} first?",
        "What is the name of the author of {book}?",
        "Who founded {company}?",
        "Which actor played {role}?",
    ],
}

# Head-noun questions: the predicate says nothing about the label; only the
# meaning of the head noun does (a person, a place, a thing, a number, an
# explanation). HEAD_SHARE of the non-abbreviation entries use this form. It is 1.0:
# with templated wh-questions in the mix, keyword rules that never call a
# language model labelled the templated part almost perfectly and outscored
# LM labelling on the aggregate questions (HARDENING.md).
HEAD_SHARE = 1.0
HEAD_NOUNS: dict[str, list[str]] = {
    "human being": ["painter", "novelist", "senator", "astronaut", "chemist", "goalkeeper", "pianist",
                    "chef", "pharaoh", "journalist", "sculptor", "ballerina", "nurse", "detective"],
    "location": ["harbor town", "island", "canyon", "province", "mountain pass", "village", "peninsula",
                 "valley", "coastal city", "national park", "river delta", "hill town"],
    "entity": ["grain", "gemstone", "breed of horse", "spice", "alloy", "sailing ship", "typeface",
               "card game", "perfume", "fabric", "violin", "comet", "medicine"],
    "numeric value": ["year", "number", "price", "percentage", "distance", "temperature", "age",
                      "population figure"],
    "description and abstract concept": ["explanation", "reason", "definition", "motive", "description",
                                         "account of the causes"],
}
HEAD_FRAMES = [
    "Which {noun} is mentioned most often in {source}?",
    "Which {noun} does {critic} rank first in {source}?",
    "Name the {noun} that appears on the cover of {magazine}.",
    "What {noun} did {speaker} single out in {speech}?",
]
SLOTS.update({
    "source": ["the travel guide", "the museum catalogue", "the school textbook", "the radio quiz",
               "the encyclopedia entry", "the family memoir"],
    "critic": ["the reviewer", "the selection panel", "the newspaper columnist", "the jury"],
    "magazine": ["this month's magazine", "the annual almanac", "the club newsletter", "the alumni bulletin"],
    "speaker": ["the mayor", "the keynote speaker", "the retiring professor", "the team captain"],
    "speech": ["her opening speech", "the graduation address", "his farewell lecture", "the press briefing"],
})


def make_question(label: str, rng: random.Random) -> str:
    if label in HEAD_NOUNS and rng.random() < HEAD_SHARE:
        frame = rng.choice(HEAD_FRAMES).replace("{noun}", rng.choice(HEAD_NOUNS[label]))
        return fill(frame, rng)
    return fill(rng.choice(TEMPLATES[label]), rng)


# ---------------------------------------------------------------------------
# S-NIAH vocabulary (train): keys are described one way in the needle and
# another way in the question, so the question never repeats the needle's words.
# ---------------------------------------------------------------------------

SNIAH_OBJECTS = [  # (needle wording, question wording)
    ("steel safe", "metal strongbox"),
    ("bike locker", "bicycle storage box"),
    ("server cabinet", "computer rack enclosure"),
    ("medicine cabinet", "drug cupboard"),
    ("back gate", "rear entrance"),
    ("wine cellar", "underground wine store"),
    ("tool shed", "equipment hut"),
    ("mailbox", "letter box"),
    ("freezer room", "cold storage chamber"),
    ("archive room", "records vault"),
    ("garage door", "car port shutter"),
    ("rooftop hatch", "roof access panel"),
]
SNIAH_PLACES = [
    ("the harbor office", "the port administration building"),
    ("the old library", "the historic book repository"),
    ("the north warehouse", "the northern storage depot"),
    ("the city hospital", "the municipal medical center"),
    ("the train station", "the railway terminal"),
    ("the science museum", "the technology exhibition hall"),
    ("the community school", "the neighborhood academy"),
    ("the mountain lodge", "the alpine cabin"),
    ("the riverside bakery", "the bread shop by the river"),
    ("the central bank", "the main financial institution downtown"),
    ("the fire station", "the firehouse"),
    ("the airport hangar", "the aircraft shed at the airfield"),
]
SNIAH_FRAMES = [
    "The {obj} at {place} opens with the code {code}.",
    "To unlock the {obj} at {place}, enter {code}.",
    "Staff note: the {obj} at {place} uses access code {code}.",
    "Reminder for the night shift: the code for the {obj} at {place} is {code}.",
]
FILLER_SUBJECTS = ["The committee", "Our team", "The new manager", "A local reporter", "The volunteers",
                   "The auditors", "Most visitors", "The project lead", "The city council", "Two engineers"]
FILLER_VERBS = ["reviewed", "discussed", "postponed", "summarized", "approved", "questioned", "praised",
                "rewrote", "presented", "analyzed"]
FILLER_OBJECTS = ["the quarterly budget", "the travel schedule", "the new parking rules", "the annual report",
                  "the training plan", "the maintenance log", "the lunch menu", "the hiring process",
                  "the recycling program", "the customer survey", "the holiday calendar", "the safety manual"]
FILLER_TAILS = ["after a long meeting", "before the deadline", "with some reservations", "in great detail",
                "during the morning session", "without much debate", "for the third time this year",
                "at the request of the board", "despite the weather", "over several weeks"]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fill(template: str, rng: random.Random) -> str:
    out = template
    while "{" in out:
        start = out.index("{")
        end = out.index("}", start)
        key = out[start + 1:end]
        out = out[:start] + rng.choice(SLOTS[key]) + out[end + 1:]
    return out[0].upper() + out[1:]


def fmt_date(d: _dt.date) -> str:
    return f"{MONTHS[d.month - 1]} {d.day:02d}, {d.year}"


def long_date(d: _dt.date) -> str:
    return f"{MONTHS_LONG[d.month - 1]} {d.day}, {d.year}"


def build_entry_context(rng: random.Random, n_entries: int, n_users: int):
    """A list of `Date || User || Instance` lines with hidden labels.

    Each context draws its own label distribution, its own user ids, per-user
    activity levels and per-user label preferences.
    """
    users = sorted({str(rng.randint(10000, 99999)) for _ in range(n_users * 2)})[:n_users]
    rng.shuffle(users)
    activity = [rng.lognormvariate(0.0, 1.0) for _ in users]
    alpha = [rng.gammavariate(2.0, 1.0) for _ in LABELS]
    base = {lab: a / sum(alpha) for lab, a in zip(LABELS, alpha)}
    prefs = {u: rng.sample(LABELS, rng.randint(1, 4)) for u in users}
    rows = []
    for _ in range(n_entries):
        user = rng.choices(users, weights=activity)[0]
        cands = prefs[user]
        label = rng.choices(cands, weights=[base[c] + 1e-6 for c in cands])[0]
        date = _dt.date(2023, 1, 1) + _dt.timedelta(days=rng.randint(0, 364))
        question = make_question(label, rng)
        rows.append({"date": date, "user": user, "label": label, "question": question})
    lines = [f"Date: {fmt_date(r['date'])} || User: {r['user']} || Instance: {r['question']}" for r in rows]
    return "\n".join(lines), rows


# ---------------------------------------------------------------------------
# S-NIAH
# ---------------------------------------------------------------------------

def _filler_sentence(rng: random.Random) -> str:
    return (f"{rng.choice(FILLER_SUBJECTS)} {rng.choice(FILLER_VERBS)} {rng.choice(FILLER_OBJECTS)} "
            f"{rng.choice(FILLER_TAILS)}.")


def make_sniah(rng: random.Random, target_tokens: int, idx: int, scale: str) -> dict[str, Any]:
    keys = [(o, p) for o in range(len(SNIAH_OBJECTS)) for p in range(len(SNIAH_PLACES))]
    target = rng.choice(keys)
    same_obj = [k for k in keys if k[0] == target[0] and k != target]
    same_place = [k for k in keys if k[1] == target[1] and k != target]
    decoys = rng.sample(same_obj, 4) + rng.sample(same_place, 4)
    rest = [k for k in keys if k != target and k not in decoys]
    decoys += rng.sample(rest, SNIAH_DECOYS - len(decoys))
    codes: list[str] = []
    while len(codes) < len(decoys) + 1:
        code = str(rng.randint(1_000_000, 9_999_999))
        if code not in codes:
            codes.append(code)
    facts = []
    for key, code in zip([target] + decoys, codes):
        frame = rng.choice(SNIAH_FRAMES)
        facts.append(frame.format(obj=SNIAH_OBJECTS[key[0]][0], place=SNIAH_PLACES[key[1]][0], code=code))
    # Paragraphs of filler; facts are inserted as sentences at random points.
    target_chars = target_tokens * 4
    paragraphs = []
    total = 0
    while total < target_chars:
        para = " ".join(_filler_sentence(rng) for _ in range(rng.randint(4, 9)))
        paragraphs.append(para)
        total += len(para) + 2
    for fact in facts:
        pi = rng.randrange(len(paragraphs))
        sents = paragraphs[pi].split(". ")
        si = rng.randint(0, len(sents))
        sents.insert(si, fact.rstrip("."))
        paragraphs[pi] = ". ".join(s.rstrip(".") for s in sents) + "."
    context = "\n\n".join(paragraphs)
    obj_q = SNIAH_OBJECTS[target[0]][1]
    place_q = SNIAH_PLACES[target[1]][1]
    question = (
        "The documents mention several 7-digit access codes, each for a different lock. "
        f"What is the 7-digit access code for the {obj_q} at {place_q}? Answer with the code only."
    )
    return {
        "id": f"sniah-train-{scale}-{idx}",
        "experiment": "sniah",
        "context": context,
        "question": question,
        "answer": codes[0],
        "decoy_codes": codes[1:],
        "scoring": "code",
        "scale": scale,
    }


def generate_sniah() -> list[dict[str, Any]]:
    tasks = []
    for si, (scale, tokens) in enumerate(SNIAH_SCALES.items()):
        for i in range(SNIAH_PER_SCALE):
            rng = random.Random(SEED * 1000 + si * 100 + i)
            tasks.append(make_sniah(rng, tokens, i, scale))
    return tasks


# ---------------------------------------------------------------------------
# OOLONG (counting / most-least common / comparison over unlabelled entries)
# ---------------------------------------------------------------------------

# OOLONG question types (as in OOLONG trec_coarse): how many instances have a label (scored
# 0.75^|error|), which label is the most / least common, and whether one label is more common, less
# common or as frequent as another (exact match). Each task has its own context; contexts whose answer
# would hinge on a near-tie (margin < 3) are redrawn.
OOLONG_TYPES = ["count", "most_common", "least_common", "compare"]


def oolong_question(qtype: str, a: str | None = None, b: str | None = None) -> str:
    head = (
        "The context is a list of instances, one per line. Each instance is a question that a user asked "
        "on a date. Each of the questions can be labelled as one of the labels (the data does not provide "
        "the labels, you need to figure out the label from the semantics of the question): "
        f"{LABEL_LIST_TEXT}. "
    )
    if qtype == "count":
        return head + f"How many instances should be labelled as '{a}'? Give your final answer as a single integer."
    if qtype in ("most_common", "least_common"):
        word = "most" if qtype == "most_common" else "least"
        return head + (f"Which of the labels is the {word} common in the data? "
                       "Give your final answer as the label only.")
    return head + (f"Is the label '{a}' more common, less common, or the same frequency as the label '{b}' "
                   "in the data? Give your final answer as 'more common', 'less common', or 'same frequency'.")


def oolong_gold(qtype: str, rows: list, rng):
    """Return (answer, a, b, scoring) or None when the context gives a near-tie."""
    counts = {lab: sum(1 for r in rows if r["label"] == lab) for lab in LABELS}
    order = sorted(LABELS, key=lambda lab: counts[lab])
    if qtype == "count":
        a = rng.choice(LABELS)
        return counts[a], a, None, "count"
    if qtype == "most_common":
        if counts[order[-1]] - counts[order[-2]] < 3:
            return None
        return order[-1], None, None, "label"
    if qtype == "least_common":
        if counts[order[1]] - counts[order[0]] < 3:
            return None
        return order[0], None, None, "label"
    a, b = rng.sample(LABELS, 2)
    if abs(counts[a] - counts[b]) < 3:
        return None
    return ("more common" if counts[a] > counts[b] else "less common"), a, b, "compare"


def generate_oolong() -> list[dict[str, Any]]:
    tasks = []
    for k in range(OOLONG_TASKS):
        qtype = OOLONG_TYPES[k % len(OOLONG_TYPES)]
        for attempt in range(1000):
            rng = random.Random(SEED * 7 + k * 1000 + attempt)
            context, rows = build_entry_context(rng, OOLONG_ENTRIES, PAIRS_USERS)
            got = oolong_gold(qtype, rows, rng)
            if got is not None:
                break
        answer, a, b, scoring = got
        tasks.append({
            "id": f"oolong-train-{k}",
            "experiment": "oolong",
            "context": context,
            "question": oolong_question(qtype, a, b),
            "answer": answer,
            "scoring": scoring,
            "question_type": qtype,
        })
    return tasks


# ---------------------------------------------------------------------------
# OOLONG-Pairs (the paper's 20 queries, Appendix D.1)
# ---------------------------------------------------------------------------
# A user condition is a list of clauses (labels, op, k): the number of the
# user's instances whose label is in `labels` must satisfy `op k`.
# A date clause (label, "after"/"before", date) requires every instance of
# that label (for the user) to fall strictly after/before the date.

def _label_phrase(labels: list[str], article: bool) -> str:
    names = [LABEL_ARTICLE[x] if article else x for x in labels]
    return " or ".join(names)


def _clause_text(clause, article: bool) -> str:
    labels, op, k = clause
    words = {1: "one", 2: "two", 3: "three"}
    if op == ">=":
        if k == 1:
            return f"at least one instance with {_label_phrase(labels, article)}"
        return f"at least {words[k]} instances with {_label_phrase(labels, False)}"
    if k == 1:
        return f"exactly one instance with {_label_phrase(labels, False)}"
    return f"exactly {words[k]} instances with {_label_phrase(labels, False)}"


def _join(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def pairs_question(spec: dict) -> str:
    head = ("In the data, list all pairs of user IDs (no duplicate pairs, list lower ID first) ")
    if spec["kind"] == "sym":
        body = "where both users have " + _clause_text(spec["a"][0], True)
        if spec.get("date"):
            lab, direction, d = spec["date"]
            body += (f", and all instances that are {LABEL_ARTICLE[lab]} for both users must be "
                     f"{direction} {long_date(d)}")
    else:
        body = ("such that one user has " + _join([_clause_text(c, False) for c in spec["a"]])
                + ", and the other user has " + _join([_clause_text(c, False) for c in spec["b"]]))
    tail = (". Each of the questions can be labelled as one of the labels (the data does not provide the "
            "labels, you need to figure out the label from the semantics of the question): "
            f"{LABEL_LIST_TEXT}. In your answer, list all pairs in the format (user_id_1, user_id_2), "
            "separated by newlines.")
    return head + body + tail


def _user_ok(rows_u: list[dict], clauses, date_clause=None) -> bool:
    for labels, op, k in clauses:
        n = sum(1 for r in rows_u if r["label"] in labels)
        if op == ">=" and n < k:
            return False
        if op == "==" and n != k:
            return False
    if date_clause:
        lab, direction, d = date_clause
        for r in rows_u:
            if r["label"] == lab:
                if direction == "after" and not r["date"] > d:
                    return False
                if direction == "before" and not r["date"] < d:
                    return False
    return True


def pairs_gold(rows: list[dict], spec: dict) -> list[list[str]]:
    by_user: dict[str, list[dict]] = {}
    for r in rows:
        by_user.setdefault(r["user"], []).append(r)
    users = sorted(by_user)
    ok_a = {u: _user_ok(by_user[u], spec["a"], spec.get("date")) for u in users}
    ok_b = ok_a if spec["kind"] == "sym" else {u: _user_ok(by_user[u], spec["b"]) for u in users}
    out = []
    for u, v in itertools.combinations(users, 2):
        if spec["kind"] == "sym":
            hit = ok_a[u] and ok_a[v]
        else:
            hit = (ok_a[u] and ok_b[v]) or (ok_a[v] and ok_b[u])
        if hit:
            out.append([u, v])
    return out


D = _dt.date
L_DESC, L_ENT, L_HUM, L_NUM, L_LOC, L_ABBR = LABELS
# The paper's 20 OOLONG-Pairs queries (Appendix D.1), in order.
PAPER_PAIRS_SPECS = [
    {"kind": "sym", "a": [([L_NUM, L_LOC], ">=", 1)]},
    {"kind": "sym", "a": [([L_ENT, L_HUM], ">=", 1)]},
    {"kind": "sym", "a": [([L_DESC, L_ABBR], ">=", 1)]},
    {"kind": "sym", "a": [([L_HUM, L_LOC], ">=", 1)], "date": (L_HUM, "after", D(2023, 1, 6))},
    {"kind": "sym", "a": [([L_ENT, L_NUM], ">=", 1)], "date": (L_ENT, "before", D(2023, 3, 15))},
    {"kind": "sym", "a": [([L_LOC, L_ABBR], ">=", 1)]},
    {"kind": "sym", "a": [([L_DESC, L_NUM], ">=", 1)], "date": (L_NUM, "after", D(2023, 2, 1))},
    {"kind": "sym", "a": [([L_HUM, L_DESC], ">=", 1)]},
    {"kind": "sym", "a": [([L_ENT, L_LOC], ">=", 1)], "date": (L_LOC, "after", D(2023, 4, 10))},
    {"kind": "sym", "a": [([L_NUM, L_ABBR], ">=", 1)], "date": (L_ABBR, "before", D(2023, 5, 20))},
    {"kind": "asym", "a": [([L_ENT], ">=", 1), ([L_ABBR], ">=", 1)], "b": [([L_ENT], "==", 1)]},
    {"kind": "asym", "a": [([L_NUM], ">=", 2)], "b": [([L_LOC], ">=", 1), ([L_HUM], ">=", 1)]},
    {"kind": "asym", "a": [([L_DESC], "==", 1)], "b": [([L_ABBR], ">=", 1), ([L_ENT], ">=", 1)]},
    {"kind": "asym", "a": [([L_HUM], ">=", 1), ([L_NUM], ">=", 1)], "b": [([L_LOC], "==", 2)]},
    {"kind": "asym", "a": [([L_ENT], ">=", 1), ([L_LOC], ">=", 1), ([L_ABBR], ">=", 1)],
     "b": [([L_NUM], "==", 1)]},
    {"kind": "asym", "a": [([L_DESC], ">=", 1), ([L_HUM], ">=", 1)],
     "b": [([L_ENT], ">=", 2), ([L_ABBR], "==", 1)]},
    {"kind": "asym", "a": [([L_NUM], "==", 1)], "b": [([L_LOC], ">=", 1), ([L_DESC], ">=", 1)]},
    {"kind": "asym", "a": [([L_ABBR], ">=", 1), ([L_HUM], "==", 1)],
     "b": [([L_ENT], ">=", 1), ([L_NUM], ">=", 1)]},
    {"kind": "asym", "a": [([L_LOC], ">=", 2), ([L_ENT], ">=", 1)],
     "b": [([L_DESC], "==", 1), ([L_ABBR], "==", 1)]},
    {"kind": "asym", "a": [([L_NUM], ">=", 1), ([L_HUM], ">=", 1)],
     "b": [([L_LOC], ">=", 1), ([L_ENT], ">=", 1), ([L_ABBR], "==", 1)]},
]


def generate_oolong_pairs() -> list[dict[str, Any]]:
    tasks = []
    for k, spec in enumerate(PAPER_PAIRS_SPECS):
        for attempt in range(200):
            rng = random.Random(SEED * 13 + k * 1000 + attempt)
            context, rows = build_entry_context(rng, PAIRS_ENTRIES, PAIRS_USERS)
            gold = pairs_gold(rows, spec)
            if gold:  # every task has a non-empty answer
                break
        tasks.append({
            "id": f"pairs-train-{k}",
            "experiment": "oolong_pairs",
            "context": context,
            "question": pairs_question(spec),
            "answer": gold,
            "scoring": "pairs_f1",
            "paper_task": k + 1,
        })
    return tasks


# ---------------------------------------------------------------------------

def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_all() -> None:
    for name, fn in (("sniah", generate_sniah), ("oolong", generate_oolong),
                     ("oolong_pairs", generate_oolong_pairs)):
        rows = fn()
        _write(DATA_DIR / f"{name}.jsonl", rows)
        lens = [len(r["context"]) for r in rows]
        print(f"{name}: {len(rows)} tasks, context chars min={min(lens)} max={max(lens)}")


if __name__ == "__main__":
    generate_all()
