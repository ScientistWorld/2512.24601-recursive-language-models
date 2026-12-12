"""
Hidden test-split task generator. Lives only in eval/test/.

Builds the held-out tasks in memory. Same task families and the same
question wording as the visible train split, but:
  * a disjoint question bank (different templates and fillers per label),
  * a disjoint S-NIAH key vocabulary and different needle phrasings,
  * OOLONG-Pairs queries that instantiate the paper's 20 query structures
    with re-drawn labels, dates and date directions,
  * its own seeds and a larger number of tasks.

`build_tasks()` returns every task with its gold answer. The evaluator writes
only (id, experiment, context, question) for the method and calls
`build_tasks()` again after the method has returned to score it.
"""

from __future__ import annotations

import datetime as _dt
import itertools
import random
from typing import Any

SEED = 918273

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

SNIAH_SCALES = {"8k": 8 * 1024, "32k": 32 * 1024, "128k": 128 * 1024}
SNIAH_PER_SCALE = 10
SNIAH_DECOYS = 15
OOLONG_TASKS = 48
OOLONG_ENTRIES = 450
PAIRS_ENTRIES = 300
PAIRS_USERS = 100
PAIRS_PER_STRUCTURE = 2

SLOTS: dict[str, list[str]] = {
    "organization2": ["UNESCO", "FIFA", "the Red Cross", "NATO", "the World Bank", "Interpol", "OPEC"],
    "landmark2": ["the Leaning Tower of Pisa", "Petra", "the Sydney Opera House", "Chichen Itza",
                  "the Acropolis", "Mount Rushmore", "the Blue Mosque"],
    "city3": ["Canberra", "Ottawa", "Brasilia", "Wellington", "Nairobi", "Bern", "Quito"],
    "region2": ["northern Africa", "central Australia", "southern Mongolia", "western China",
                "the Arabian Peninsula"],
    "state2": ["Texas", "Ontario", "Bavaria", "Queensland", "Rajasthan", "Patagonia"],
    "country2": ["Austria", "Ecuador", "Laos", "Uruguay", "Estonia", "Nepal", "Ghana"],
    "treaty": ["Versailles", "Westphalia", "Tordesillas", "Paris", "Ghent"],
    "country_pair": ["Peru and Bolivia", "Kenya and Uganda", "the US and Canada", "Malawi and Mozambique"],
    "region_thing": ["Transylvania", "the Serengeti", "Lapland", "the Outback", "Tierra del Fuego"],
    "historic_figure": ["Tutankhamun", "Napoleon", "Genghis Khan", "Shakespeare", "Lenin"],
    "port_thing": ["its spice market", "its shipyards", "its fish auctions", "its tea trade"],
    "country3": ["Brazil", "Indonesia", "Egypt", "Finland", "Thailand", "Argentina", "Morocco"],
    "provincial_thing": ["its wine", "its tulips", "its maple syrup", "its tea plantations", "its cheese"],
    "river2": ["Amazon", "Danube", "Mississippi", "Mekong", "Volga", "Zambezi"],
    "valley_thing": ["most of the world's saffron", "Napa wine grapes", "Kashmir apples", "Rioja grapes"],
    "lake_or_trench": ["Lake Tanganyika", "the Mariana Trench", "Crater Lake", "Lake Superior",
                       "the Dead Sea"],
    "building": ["the Empire State Building", "the Burj Khalifa", "Notre-Dame de Paris",
                 "the Brooklyn Bridge", "the Panama Canal"],
    "planet": ["Mars", "Jupiter", "Neptune", "Uranus", "Saturn"],
    "liquid": ["seawater", "ethanol", "olive oil", "mercury", "liquid nitrogen"],
    "famous_purchase": ["the Louisiana Purchase", "Alaska", "the first Picasso auctioned in New York",
                        "the Hope Diamond"],
    "food_portion": ["a banana", "a slice of pizza", "a cup of rice", "a boiled egg", "a croissant"],
    "fast_thing": ["sound in air", "a peregrine falcon in a dive", "the Shinkansen", "light in a vacuum"],
    "team_sport": ["water polo", "volleyball", "baseball", "ice hockey", "cricket"],
    "territory": ["Greenland", "Texas", "Tasmania", "Sicily", "Madagascar"],
    "reign": ["Queen Victoria's reign", "the Ming dynasty", "the Roman Republic", "Louis XIV's reign"],
    "heavy_thing": ["an adult African elephant", "the Statue of Liberty", "a blue whale's heart",
                    "a grand piano"],
    "bird": ["an albatross", "a bald eagle", "a hummingbird", "an Andean condor"],
    "tree_product": ["cork", "maple syrup", "acorns", "cinnamon", "rubber"],
    "instrument_feature": ["88 keys", "a single reed", "sympathetic strings", "a slide instead of valves"],
    "drink_source": ["fermented honey", "agave hearts", "fermented apples", "roasted barley",
                     "the leaves of Camellia sinensis"],
    "game_piece": ["a shuttlecock", "a cue ball", "dominoes with pips", "a puck", "a knight and a bishop"],
    "element_symbol": ["Fe", "Na", "K", "Pb", "Ag", "Sn"],
    "animal_name": ["an axolotl", "a pangolin", "a dugong", "a quokka", "a tapir"],
    "pathogen": ["the varicella-zoster virus", "Plasmodium parasites", "Vibrio cholerae",
                 "the measles virus"],
    "flightless_bird": ["the ostrich", "the emu", "the kiwi", "the penguin"],
    "fiber_source": ["silkworm cocoons", "flax plants", "alpaca fleece", "cotton bolls"],
    "product_type": ["video game console", "car", "camera", "phone"],
    "company2": ["Sony", "Toyota", "Nokia", "Canon", "Atari"],
    "award_field": ["achievement in mathematics", "excellence in journalism", "the best animated film",
                    "contributions to architecture"],
    "idiom": ["'break the ice'", "'a blessing in disguise'", "'bite the bullet'", "'once in a blue moon'"],
    "material2": ["glass", "paper", "cement", "porcelain", "cheese", "steel"],
    "organ2": ["the pancreas", "the thyroid gland", "the kidneys", "the cornea"],
    "seasonal_phenomenon": ["leaves change color in autumn", "birds fly south in winter",
                            "days get shorter in winter", "bears hibernate"],
    "profession": ["notary", "cartographer", "actuary", "sommelier", "radiologist"],
    "problem": ["soil erosion", "food poisoning", "frostbite", "rust on a bicycle"],
    "theory2": ["evolution by natural selection", "plate tectonics", "supply and demand", "relativity"],
    "historic_structure": ["the Great Wall of China", "Hadrian's Wall", "the Berlin Wall", "the pyramids"],
    "disease2": ["malaria", "scurvy", "diabetes", "anemia", "the flu"],
    "philosophy": ["utilitarianism", "existentialism", "Confucianism", "nihilism"],
    "ancient_people": ["the Egyptians", "the Polynesians", "the Maya", "the Phoenicians"],
    "ancient_action": ["preserve their dead", "navigate across the Pacific", "predict eclipses",
                       "make purple dye"],
    "econ_term": ["opportunity cost", "compound interest", "a bear market", "deflation"],
    "device": ["a thermos", "a pressure cooker", "a refrigerator", "a greenhouse"],
    "device_effect": ["drinks hot", "food cooking fast", "food cold", "plants warm"],
    "custom2": ["wearing black at funerals", "tipping waiters", "kissing under mistletoe",
                "bowing in Japan"],
    "abbr2": ["FIFA", "NATO", "AIDS", "SCUBA", "CEO", "UFO", "PIN", "WWF", "IKEA", "RSVP"],
    "long_name2": ["the Federal Bureau of Investigation", "the United Nations", "personal computer",
                   "Central Processing Unit", "the Securities and Exchange Commission",
                   "the British Broadcasting Corporation"],
    "composition2": ["the Ode to Joy", "Bolero", "The Nutcracker", "Rhapsody in Blue", "the Messiah"],
    "building2": ["the Guggenheim Museum in Bilbao", "Fallingwater", "the Sagrada Familia",
                  "the Louvre pyramid", "the Chrysler Building"],
    "sculpture": ["The Thinker", "David", "the Little Mermaid statue", "Christ the Redeemer"],
    "first_achievement2": ["win a Nobel Prize", "travel into space", "fly across the English Channel",
                           "sail around the world alone", "climb K2"],
    "theorem": ["Fermat's Last Theorem", "the four color theorem", "the Poincare conjecture",
                "the incompleteness theorems"],
    "expedition2": ["Lewis and Clark expedition", "first ascent of Annapurna", "Kon-Tiki voyage",
                    "Terra Nova expedition"],
    "poem": ["The Raven", "The Waste Land", "Leaves of Grass", "Paradise Lost", "Ozymandias"],
    "element_discovery": ["oxygen", "helium", "polonium", "hydrogen", "uranium"],
    "empire": ["the Mongol Empire", "the Ottoman Empire", "the Roman Empire", "the Mughal Empire"],
    "team": ["the Chicago Bulls", "Brazil's national team", "the New Zealand All Blacks", "Ajax"],
    "victory": ["six championships", "the 1970 World Cup", "the 2015 Rugby World Cup",
                "three European Cups"],
    "battle_event": ["won the Battle of Waterloo", "crossed the Alps with elephants",
                     "commanded the Union army at Gettysburg", "led the Normandy landings"],
    "film2": ["Roman Holiday", "Breakfast at Tiffany's", "Taxi Driver", "Amelie", "Rashomon"],
    "famous_person2": ["Frida Kahlo", "Marie Curie", "Napoleon", "Cleopatra", "John Lennon"],
    "student": ["Alexander the Great", "Plato", "Aristotle"],
}

TEMPLATES: dict[str, list[str]] = {
    "location": [
        "Which city hosts the headquarters of {organization2}?",
        "Where would you find {landmark2}?",
        "What country is {city3} the capital of?",
        "Name the desert that covers much of {region2}.",
        "What is the largest city in {state2}?",
        "Which country borders {country2} to the north?",
        "Where was the Treaty of {treaty} signed?",
        "What lake lies on the border of {country_pair}?",
        "In what part of the world is {region_thing}?",
        "Where is the tomb of {historic_figure}?",
        "What port city is famous for {port_thing}?",
        "Which province of {country3} is known for {provincial_thing}?",
        "Where does the {river2} river begin?",
        "Name the valley where {valley_thing} is grown.",
    ],
    "numeric value": [
        "How deep is {lake_or_trench}?",
        "In what year was {building} completed?",
        "How many moons does {planet} have?",
        "What is the boiling point of {liquid}?",
        "How much did {famous_purchase} sell for?",
        "How many calories are in {food_portion}?",
        "What is the speed of {fast_thing}?",
        "When did {country3} gain independence?",
        "How many players are on a {team_sport} team?",
        "What is the area of {territory} in square miles?",
        "How many years did {reign} last?",
        "What is the average yearly rainfall in {city3}?",
        "How heavy is {heavy_thing}?",
        "What is the wingspan of {bird}?",
    ],
    "entity": [
        "What type of tree produces {tree_product}?",
        "Which musical instrument has {instrument_feature}?",
        "What is the official language of {country3}?",
        "What drink is made from {drink_source}?",
        "What game uses {game_piece}?",
        "Which element has the chemical symbol {element_symbol}?",
        "What kind of animal is {animal_name}?",
        "What disease is caused by {pathogen}?",
        "Name a bird that cannot fly besides {flightless_bird}.",
        "What fabric is made from {fiber_source}?",
        "What is the national dish of {country3}?",
        "What was the first {product_type} sold by {company2}?",
        "What religion do most people in {country3} follow?",
        "What prize is awarded for {award_field}?",
    ],
    "description and abstract concept": [
        "What is the meaning of the phrase {idiom}?",
        "How is {material2} made?",
        "What is the function of {organ2}?",
        "Why do {seasonal_phenomenon}?",
        "What does a {profession} do?",
        "How can you prevent {problem}?",
        "What is the theory of {theory2} about?",
        "Why was {historic_structure} built?",
        "What are the symptoms of {disease2}?",
        "What is the main idea of {philosophy}?",
        "How did {ancient_people} {ancient_action}?",
        "What is meant by {econ_term}?",
        "Explain how {device} keeps {device_effect}.",
        "What is the reason for {custom2}?",
    ],
    "abbreviation": [
        "What do the initials {abbr2} stand for?",
        "What is {abbr2} an abbreviation of?",
        "Spell out the acronym {abbr2}.",
        "What is the short form of {long_name2}?",
        "What words make up the acronym {abbr2}?",
        "What is the expansion of {abbr2}?",
        "How is {long_name2} usually abbreviated?",
        "The letters {abbr2} are an abbreviation for what?",
    ],
    "human being": [
        "Who composed {composition2}?",
        "Which architect designed {building2}?",
        "Who sculpted {sculpture}?",
        "Who was the first woman to {first_achievement2}?",
        "Which mathematician proved {theorem}?",
        "Who led the {expedition2}?",
        "Name the poet who wrote {poem}.",
        "Who discovered {element_discovery}?",
        "Which emperor ruled {empire} at its peak?",
        "Who coached {team} to {victory}?",
        "What was the name of the general who {battle_event}?",
        "Who starred in {film2}?",
        "Whom did {famous_person2} marry?",
        "Which philosopher taught {student}?",
    ],
}

HEAD_SHARE = 1.0   # every non-abbreviation entry needs the meaning of its head noun
HEAD_NOUNS: dict[str, list[str]] = {
    "human being": ["cellist", "playwright", "admiral", "botanist", "jockey", "archbishop", "astronomer",
                    "magistrate", "tenor", "midwife", "monk", "duchess", "physician", "blacksmith"],
    "location": ["fjord", "oasis", "archipelago", "county", "seaport", "plateau", "borough", "lagoon",
                 "steppe", "suburb", "glacier valley", "mining town"],
    "entity": ["mineral", "cheese", "herb", "beetle", "rifle", "folk dance", "cocktail", "orchid",
               "locomotive", "liqueur", "constellation", "sonata", "vaccine"],
    "numeric value": ["decade", "century", "date", "amount", "figure", "speed limit", "salary",
                      "altitude"],
    "description and abstract concept": ["interpretation", "justification", "rationale", "meaning",
                                         "purpose", "summary of the argument"],
}
HEAD_FRAMES = [
    "Which {noun} is featured in {documentary}?",
    "Which {noun} received the most votes in {poll}?",
    "Identify the {noun} discussed in {chapter}.",
    "What {noun} did {traveler} write about first?",
]
SLOTS.update({
    "documentary": ["the new documentary", "the evening news segment", "the podcast episode",
                    "the exhibition film", "the children's program"],
    "poll": ["the readers' poll", "the online survey", "the student vote", "the listeners' poll"],
    "chapter": ["the third chapter", "the closing chapter", "the appendix", "the introduction"],
    "traveler": ["the young traveler", "the war correspondent", "the botanist's diary",
                 "the ship's doctor"],
})


def _question(label: str, rng: random.Random) -> str:
    if label in HEAD_NOUNS and rng.random() < HEAD_SHARE:
        frame = rng.choice(HEAD_FRAMES).replace("{noun}", rng.choice(HEAD_NOUNS[label]))
        return _fill(frame, rng)
    return _fill(rng.choice(TEMPLATES[label]), rng)


SNIAH_OBJECTS = [
    ("iron lockbox", "metal cash box"),
    ("gun safe", "firearm vault"),
    ("luggage locker", "baggage storage compartment"),
    ("electrical panel", "power distribution box"),
    ("pharmacy drawer", "medication cabinet"),
    ("loading dock door", "freight bay entrance"),
    ("attic door", "loft access"),
    ("jewelry case", "display case for rings and necklaces"),
    ("evidence locker", "police storage compartment"),
    ("boiler room", "heating plant room"),
    ("storm cellar", "tornado shelter"),
    ("chapel door", "door of the small church"),
]
SNIAH_PLACES = [
    ("the lighthouse", "the coastal beacon tower"),
    ("the observatory", "the stargazing station"),
    ("the county courthouse", "the regional hall of justice"),
    ("the zoo", "the animal park"),
    ("the brewery", "the beer factory"),
    ("the opera house", "the concert theater"),
    ("the farm cooperative", "the agricultural collective"),
    ("the embassy", "the diplomatic mission"),
    ("the shipyard", "the boat-building yard"),
    ("the ski resort", "the winter sports lodge"),
    ("the post office", "the mail center"),
    ("the vineyard", "the wine estate"),
]
SNIAH_FRAMES = [
    "Security update: the {obj} at {place} now responds to {code}.",
    "The combination of the {obj} at {place} was changed to {code}.",
    "If you need the {obj} at {place}, the keypad code is {code}.",
    "Note from facilities: the {obj} at {place} is secured with {code}.",
]
FILLER_SUBJECTS = ["The board", "A new intern", "The regional office", "Several customers", "The editor",
                   "The finance team", "The night guard", "An outside consultant", "The museum staff",
                   "The school principal"]
FILLER_VERBS = ["updated", "criticized", "circulated", "reorganized", "translated", "checked",
                "simplified", "archived", "defended", "drafted"]
FILLER_OBJECTS = ["the shipping policy", "the floor plan", "the event agenda", "the vendor contracts",
                  "the volunteer roster", "the energy audit", "the press release", "the cafeteria hours",
                  "the inventory sheet", "the onboarding guide", "the grant proposal", "the fire drill notes"]
FILLER_TAILS = ["late on Friday", "after several complaints", "in two languages", "ahead of the audit",
                "with a short summary", "before the holidays", "at the regional meeting",
                "following the renovation", "for the new season", "without telling anyone"]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


def _fill(template: str, rng: random.Random) -> str:
    out = template
    while "{" in out:
        s = out.index("{")
        e = out.index("}", s)
        out = out[:s] + rng.choice(SLOTS[out[s + 1:e]]) + out[e + 1:]
    return out[0].upper() + out[1:]


def _fmt_date(d: _dt.date) -> str:
    return f"{MONTHS[d.month - 1]} {d.day:02d}, {d.year}"


def _long_date(d: _dt.date) -> str:
    return f"{MONTHS_LONG[d.month - 1]} {d.day}, {d.year}"


def _entry_context(rng: random.Random, n_entries: int, n_users: int):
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
        rows.append({"date": date, "user": user, "label": label,
                     "question": _question(label, rng)})
    lines = [f"Date: {_fmt_date(r['date'])} || User: {r['user']} || Instance: {r['question']}" for r in rows]
    return "\n".join(lines), rows


# ----------------------------------------------------------------------------- S-NIAH

def _filler_sentence(rng: random.Random) -> str:
    return (f"{rng.choice(FILLER_SUBJECTS)} {rng.choice(FILLER_VERBS)} {rng.choice(FILLER_OBJECTS)} "
            f"{rng.choice(FILLER_TAILS)}.")


def _sniah(rng: random.Random, target_tokens: int, idx: int, scale: str) -> dict[str, Any]:
    keys = [(o, p) for o in range(len(SNIAH_OBJECTS)) for p in range(len(SNIAH_PLACES))]
    target = rng.choice(keys)
    same_obj = [k for k in keys if k[0] == target[0] and k != target]
    same_place = [k for k in keys if k[1] == target[1] and k != target]
    decoys = rng.sample(same_obj, 4) + rng.sample(same_place, 4)
    rest = [k for k in keys if k != target and k not in decoys]
    decoys += rng.sample(rest, SNIAH_DECOYS - len(decoys))
    codes: list[str] = []
    while len(codes) < len(decoys) + 1:
        c = str(rng.randint(1_000_000, 9_999_999))
        if c not in codes:
            codes.append(c)
    facts = [rng.choice(SNIAH_FRAMES).format(obj=SNIAH_OBJECTS[k[0]][0], place=SNIAH_PLACES[k[1]][0], code=c)
             for k, c in zip([target] + decoys, codes)]
    paragraphs, total = [], 0
    while total < target_tokens * 4:
        para = " ".join(_filler_sentence(rng) for _ in range(rng.randint(4, 9)))
        paragraphs.append(para)
        total += len(para) + 2
    for fact in facts:
        pi = rng.randrange(len(paragraphs))
        sents = paragraphs[pi].split(". ")
        sents.insert(rng.randint(0, len(sents)), fact.rstrip("."))
        paragraphs[pi] = ". ".join(s.rstrip(".") for s in sents) + "."
    question = (
        "The documents mention several 7-digit access codes, each for a different lock. "
        f"What is the 7-digit access code for the {SNIAH_OBJECTS[target[0]][1]} at "
        f"{SNIAH_PLACES[target[1]][1]}? Answer with the code only."
    )
    return {"id": f"sniah-test-{scale}-{idx}", "experiment": "sniah", "context": "\n\n".join(paragraphs),
            "question": question, "answer": codes[0], "decoy_codes": codes[1:], "scoring": "code"}


# ----------------------------------------------------------------------------- OOLONG

# OOLONG question types (as in OOLONG trec_coarse): how many instances have a label (scored
# 0.75^|error|), which label is the most / least common, and whether one label is more common, less
# common or as frequent as another (exact match). Each task has its own context; contexts whose answer
# would hinge on a near-tie (margin < 3) are redrawn.
OOLONG_TYPES = ["count", "most_common", "least_common", "compare"]


def _oolong_question(qtype: str, a: str | None = None, b: str | None = None) -> str:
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


def _oolong_gold(qtype: str, rows: list, rng):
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


# ----------------------------------------------------------------------------- Pairs

# The paper's 20 query structures (Appendix D.1) with placeholder labels.
# "sym": both users satisfy clauses `a` (+ optional date clause on one of the
# two labels). "asym": one user satisfies `a`, the other satisfies `b`.
STRUCTURES = [
    ("sym", [("AB", ">=", 1)], None, None),
    ("sym", [("AB", ">=", 1)], None, None),
    ("sym", [("AB", ">=", 1)], None, None),
    ("sym", [("AB", ">=", 1)], None, "date"),
    ("sym", [("AB", ">=", 1)], None, "date"),
    ("sym", [("AB", ">=", 1)], None, None),
    ("sym", [("AB", ">=", 1)], None, "date"),
    ("sym", [("AB", ">=", 1)], None, None),
    ("sym", [("AB", ">=", 1)], None, "date"),
    ("sym", [("AB", ">=", 1)], None, "date"),
    ("asym", [("A", ">=", 1), ("B", ">=", 1)], [("A", "==", 1)], None),
    ("asym", [("A", ">=", 2)], [("B", ">=", 1), ("C", ">=", 1)], None),
    ("asym", [("A", "==", 1)], [("B", ">=", 1), ("C", ">=", 1)], None),
    ("asym", [("A", ">=", 1), ("B", ">=", 1)], [("C", "==", 2)], None),
    ("asym", [("A", ">=", 1), ("B", ">=", 1), ("C", ">=", 1)], [("D", "==", 1)], None),
    ("asym", [("A", ">=", 1), ("B", ">=", 1)], [("C", ">=", 2), ("D", "==", 1)], None),
    ("asym", [("A", "==", 1)], [("B", ">=", 1), ("C", ">=", 1)], None),
    ("asym", [("A", ">=", 1), ("B", "==", 1)], [("C", ">=", 1), ("D", ">=", 1)], None),
    ("asym", [("A", ">=", 2), ("B", ">=", 1)], [("C", "==", 1), ("D", "==", 1)], None),
    ("asym", [("A", ">=", 1), ("B", ">=", 1)], [("C", ">=", 1), ("D", ">=", 1), ("E", "==", 1)], None),
]


def _instantiate(structure, rng: random.Random) -> dict:
    kind, a, b, date = structure
    names = rng.sample(LABELS, 5)
    letter = dict(zip("ABCDE", names))

    def clauses(cl):
        out = []
        for key, op, k in cl:
            labs = [letter["A"], letter["B"]] if key == "AB" else [letter[key]]
            out.append((labs, op, k))
        return out

    spec = {"kind": kind, "a": clauses(a)}
    if b is not None:
        spec["b"] = clauses(b)
    if date:
        lab = rng.choice([letter["A"], letter["B"]])
        direction = rng.choice(["after", "before"])
        day = _dt.date(2023, 3, 1) + _dt.timedelta(days=rng.randint(0, 240))
        spec["date"] = (lab, direction, day)
    return spec


def _label_phrase(labels, article: bool) -> str:
    return " or ".join(LABEL_ARTICLE[x] if article else x for x in labels)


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


def _join(parts):
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def _pairs_question(spec: dict) -> str:
    head = "In the data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
    if spec["kind"] == "sym":
        body = "where both users have " + _clause_text(spec["a"][0], True)
        if spec.get("date"):
            lab, direction, d = spec["date"]
            body += (f", and all instances that are {LABEL_ARTICLE[lab]} for both users must be "
                     f"{direction} {_long_date(d)}")
    else:
        body = ("such that one user has " + _join([_clause_text(c, False) for c in spec["a"]])
                + ", and the other user has " + _join([_clause_text(c, False) for c in spec["b"]]))
    return (head + body + ". Each of the questions can be labelled as one of the labels (the data does not "
            "provide the labels, you need to figure out the label from the semantics of the question): "
            f"{LABEL_LIST_TEXT}. In your answer, list all pairs in the format (user_id_1, user_id_2), "
            "separated by newlines.")


def _user_ok(rows_u, clauses, date_clause=None) -> bool:
    for labels, op, k in clauses:
        n = sum(1 for r in rows_u if r["label"] in labels)
        if (op == ">=" and n < k) or (op == "==" and n != k):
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


def _pairs_gold(rows, spec) -> list[list[str]]:
    by_user: dict[str, list] = {}
    for r in rows:
        by_user.setdefault(r["user"], []).append(r)
    users = sorted(by_user)
    ok_a = {u: _user_ok(by_user[u], spec["a"], spec.get("date")) for u in users}
    ok_b = ok_a if spec["kind"] == "sym" else {u: _user_ok(by_user[u], spec["b"]) for u in users}
    out = []
    for u, v in itertools.combinations(users, 2):
        hit = (ok_a[u] and ok_a[v]) if spec["kind"] == "sym" else (
            (ok_a[u] and ok_b[v]) or (ok_a[v] and ok_b[u]))
        if hit:
            out.append([u, v])
    return out


# -----------------------------------------------------------------------------

def build_tasks() -> dict[str, list[dict[str, Any]]]:
    sniah = []
    for si, (scale, tokens) in enumerate(SNIAH_SCALES.items()):
        for i in range(SNIAH_PER_SCALE):
            sniah.append(_sniah(random.Random(SEED * 1000 + si * 100 + i), tokens, i, scale))

    oolong = []
    for k in range(OOLONG_TASKS):
        qtype = OOLONG_TYPES[k % len(OOLONG_TYPES)]
        for attempt in range(1000):
            rng = random.Random(SEED * 7 + k * 1000 + attempt)
            ctx, rows = _entry_context(rng, OOLONG_ENTRIES, PAIRS_USERS)
            got = _oolong_gold(qtype, rows, rng)
            if got is not None:
                break
        answer, a, b, scoring = got
        oolong.append({"id": f"oolong-test-{k}", "experiment": "oolong", "context": ctx,
                       "question": _oolong_question(qtype, a, b), "answer": answer, "scoring": scoring})

    pairs = []
    k = 0
    for rep in range(PAIRS_PER_STRUCTURE):
        for si, structure in enumerate(STRUCTURES):
            for attempt in range(500):
                rng = random.Random(SEED * 13 + k * 1000 + attempt)
                spec = _instantiate(structure, rng)
                ctx, rows = _entry_context(rng, PAIRS_ENTRIES, PAIRS_USERS)
                gold = _pairs_gold(rows, spec)
                if gold:
                    break
            pairs.append({"id": f"pairs-test-{k}", "experiment": "oolong_pairs", "context": ctx,
                          "question": _pairs_question(spec), "answer": gold, "scoring": "pairs_f1"})
            k += 1
    return {"sniah": sniah, "oolong": oolong, "oolong_pairs": pairs}
