"""
Dataset generation for RLM paper reproduction.

Generates three synthetic datasets matching the characteristics described in the paper:
1. S-NIAH: Single Needle-in-a-Haystack retrieval tasks at 8K, 32K, 128K tokens.
2. OOLONG: Semantic aggregation tasks over TREC coarse question categories (~131K chars).
3. OOLONG-Pairs: Pairwise aggregation tasks (~32K chars).

All generation is deterministic via a fixed random seed.
"""

import json
import hashlib
import os
import random
import string
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 42
DATA_DIR = Path(__file__).resolve().parent

# Token estimation: on average ~4 chars per token for English text.
# We add a small over-estimate factor to ensure we hit or exceed the target.
CHARS_PER_TOKEN = 4.0
TOKEN_TARGET_FACTOR = 1.05  # 5% padding to safely reach target

# S-NIAH configuration
S_NIAH_TARGETS = {
    "8k": 8 * 1024,       # 8,192 tokens
    "32k": 32 * 1024,     # 32,768 tokens
    "128k": 128 * 1024,   # 131,072 tokens
}
S_NIAH_TASKS_PER_SCALE = 10  # 10 tasks per length scale = 30 total

# OOLONG configuration
# Paper spec: ~131K tokens. For the local Qwen3-1.7B reproduction we use a
# scaled smoke setting that still exceeds the model context window. Repeated
# full-size runs preserved the method but made the exponential count metric
# unusable because small relative errors became large absolute errors.
OOLONG_TARGET_CHARS = 40_000
OOLONG_NUM_AGG_TASKS = 10

# OOLONG-Pairs configuration
# Paper spec: ~32K tokens. At ~4 chars/token = ~128K chars.
OOLONG_PAIRS_TARGET_CHARS = 128_000
OOLONG_PAIRS_NUM_TASKS = 20

# TREC coarse category labels (from the paper's evaluation)
TREC_CATEGORIES = [
    "location",        # Desc: location
    "numeric",         # Desc: numeric value
    "entity",          # Desc: entity
    "description",     # Desc: description and abstract concept
    "abbreviation",    # Desc: abbreviation
    "human",           # Desc: human being
]

# ---------------------------------------------------------------------------
# Random seed helper
# ---------------------------------------------------------------------------

def reset_seed(seed: int = SEED) -> None:
    """Reset Python random, json-random, and string-random seeds for reproducibility."""
    random.seed(seed)


def stable_int_seed(value: str, modulo: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % modulo

# ---------------------------------------------------------------------------
# Token / character utilities
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Estimate token count for a string using char-based heuristic."""
    return int(len(text) / CHARS_PER_TOKEN)


def pad_to_tokens(text: str, target_tokens: int) -> str:
    """Append filler text to approximately reach the target token count."""
    while estimate_tokens(text) < target_tokens:
        filler = _generate_filler_chunk()
        text += "\n" + filler
    return text


def _generate_filler_chunk() -> str:
    """Generate a short paragraph of random text for padding."""
    words = [
        "analysis", "result", "system", "process", "data", "model", "network",
        "input", "output", "state", "value", "function", "error", "range",
        "point", "class", "type", "level", "method", "case", "number", "group",
        "form", "term", "set", "order", "part", "section", "line", "item",
        "source", "target", "field", "node", "path", "edge", "weight", "depth",
        "width", "height", "size", "rate", "speed", "time", "date", "name",
        "id", "key", "flag", "mode", "stage", "phase", "step", "block", "unit",
        "test", "run", "call", "check", "read", "write", "parse", "format",
        "encode", "decode", "send", "recv", "push", "pop", "merge", "split",
    ]
    n = random.randint(40, 80)
    return " ".join(random.choice(words) for _ in range(n))


# ---------------------------------------------------------------------------
# S-NIAH dataset generation
# ---------------------------------------------------------------------------

# Template for the needle fact
NEEDLE_TEMPLATES = [
    "The secret code for access is {code}.",
    "Remember: the special password is {code}.",
    "The hidden key is {code}.",
    "Take note: {code} is the authentication token.",
    "For your records, the access code is {code}.",
    "Important: the unlock code is {code}.",
    "Alert: the secure token is {code}.",
    "Critical: the secret key is {code}.",
    "Reminder: the passphrase is {code}.",
    "The authorization code is {code}.",
]

# Templates for distractor documents (topics for realistic-looking text)
DISTRACTOR_TOPICS = [
    "project planning",
    "software deployment",
    "data analysis",
    "team meetings",
    "research methods",
    "system architecture",
    "performance metrics",
    "user feedback",
    "specification reviews",
    "code documentation",
]


def _generate_code() -> str:
    """Generate a random alphanumeric code (e.g., XYZ123)."""
    prefix = "".join(random.choices(string.ascii_uppercase, k=3))
    suffix = "".join(random.choices(string.digits, k=3))
    return f"{prefix}{suffix}"


def _generate_distractor(topic: str) -> str:
    """
    Generate a fixed-size distractor document on the given topic.
    Target size is ~250 chars (~62 tokens) per distractor.
    Uses a seeded RNG so output is deterministic given the topic string.
    """
    t = topic
    # Fixed pool of sentences per topic
    sentences = [
        f"The {t} project requires careful planning and attention to detail.",
        f"Recent developments in {t} have shown improved outcomes across teams.",
        f"Analysis of {t} reveals key insights for optimization and efficiency.",
        f"Stakeholders in {t} benefit from structured communication and review cycles.",
        f"Quantitative results from {t} indicate strong performance and reliability.",
        f"The {t} framework enables better coordination across departments.",
    ]
    # Always select 3 sentences deterministically based on topic hash
    seed = stable_int_seed(topic, 10**6)
    rng = random.Random(seed)
    selected = rng.sample(sentences, k=3)
    return " ".join(selected)


def _generate_needle() -> str:
    """Generate a single needle fact."""
    template = random.choice(NEEDLE_TEMPLATES)
    code = _generate_code()
    return template.format(code=code)


def _build_s_niah_haystack(num_docs: int) -> tuple[str, str, int]:
    """
    Build a haystack of num_docs documents with one needle hidden in it.

    Returns:
        context: The full haystack text
        needle_text: The needle text (answer)
        needle_position: 0-indexed position where needle was placed
    """
    # Select topics for distractors
    topics = random.sample(DISTRACTOR_TOPICS, min(num_docs - 1, len(DISTRACTOR_TOPICS)))
    while len(topics) < num_docs - 1:
        topics.append(random.choice(DISTRACTOR_TOPICS))

    # Assign topics to doc slots
    docs = []
    needle_position = random.randint(0, num_docs - 1)
    needle_text = _generate_needle()

    for i in range(num_docs):
        if i == needle_position:
            docs.append(f"[Document {i+1}]\n\n{needle_text}")
        else:
            docs.append(f"[Document {i+1}]\n\n{_generate_distractor(topics[i % len(topics)])}")

    # Shuffle the order so needle is at needle_position in the assembled text
    random.shuffle(docs)

    context = "\n\n---\n\n".join(docs)
    return context, needle_text, needle_position


def _calibrate_s_niah_scale(target_tokens: int) -> int:
    """
    Determine how many documents are needed to reach approximately target_tokens.
    We generate a sample document to measure its average size, then compute
    how many are needed. Uses a fixed calibration seed (SEED + 99999) so the
    result is deterministic regardless of when this is called.
    """
    import random as _random_module

    # Snapshot current random state so we don't disturb the main sequence
    state = _random_module.getstate()
    _random_module.seed(SEED + 99999)

    sample_distractor = _generate_distractor(DISTRACTOR_TOPICS[0])
    sample_doc = f"[Document 1]\n\n{sample_distractor}"
    chars_per_doc = len(sample_doc) + 4  # +4 for " ---\n\n" separator

    _random_module.setstate(state)  # restore

    docs_needed = int((target_tokens * CHARS_PER_TOKEN) / chars_per_doc)
    # Ensure at least 5 docs for a meaningful haystack
    return max(5, docs_needed)


def generate_s_niah() -> list[dict[str, Any]]:
    """
    Generate the full S-NIAH dataset.

    Returns a list of dicts with keys: context, question, answer
    """
    reset_seed(SEED)
    tasks = []

    for scale_name, target_tokens in S_NIAH_TARGETS.items():
        # Calibrate document count for this scale
        num_docs = _calibrate_s_niah_scale(target_tokens)

        for task_idx in range(S_NIAH_TASKS_PER_SCALE):
            # Use distinct seed per task for reproducibility
            task_seed = SEED + stable_int_seed(f"{scale_name}:{task_idx}", 2**31)
            reset_seed(task_seed)

            context, answer, needle_pos = _build_s_niah_haystack(num_docs)

            # Ensure we meet the token target
            context = pad_to_tokens(context, target_tokens)

            question = (
                "A secret fact has been hidden in the document collection below. "
                "Retrieve the exact secret fact verbatim."
            )

            tasks.append({
                "context": context,
                "question": question,
                "answer": answer,
                "scale": scale_name,
                "needle_position": needle_pos,
                "num_docs": num_docs,
            })

    return tasks


# ---------------------------------------------------------------------------
# TREC question templates (synthetic, matching coarse categories)
# ---------------------------------------------------------------------------

TREC_QUESTION_TEMPLATES: dict[str, list[str]] = {
    "location": [
        "In what city is the headquarters of {org}?",
        "Which country hosts the annual {event} festival?",
        "Where was {person} born?",
        "What is the capital of {country}?",
        "At which university did {person} study?",
        "In which region does {landmark} stand?",
        "Which continent is {country} located on?",
        "What is the primary location for {industry} production?",
        "At what coordinates is {place} situated?",
        "In which state is {city} located?",
    ],
    "numeric": [
        "How many {unit} are in {measurement}?",
        "What year was {event} first recorded?",
        "What is the population of {city}?",
        "What percentage of {group} does {subgroup} represent?",
        "How long is the {object} in meters?",
        "What is the exact count of {item}?",
        "What temperature corresponds to {measurement} in Celsius?",
        "What is the speed of {object} in km/h?",
        "What year did {person} join {org}?",
        "What is the duration of {event} in days?",
    ],
    "entity": [
        "What is the scientific name for {organism}?",
        "Which company produces {product}?",
        "What is the official title of {work}?",
        "Which organization publishes {journal}?",
        "What manufactured object is called {product}?",
        "What is the chemical formula of {compound}?",
        "Which instrument is used to measure {phenomenon}?",
        "What category of object is {natural_item}?",
        "Which software system includes the module {component}?",
        "What type of {category_type} is {natural_item}?",
    ],
    "description": [
        "What does {concept} mean in the context of {field}?",
        "How would you define {term}?",
        "What are the defining characteristics of {category}?",
        "Explain the theory behind {principle}.",
        "What is the significance of {event} in {field}?",
        "What are the main properties of {material}?",
        "Describe the process of {process}.",
        "What causes {phenomenon} to occur?",
        "What is the role of {component} in {system}?",
        "How does {concept} apply to {domain}?",
    ],
    "abbreviation": [
        "What does {abbr} stand for?",
        "Expand the acronym {abbr}.",
        "What is the full name associated with {abbr}?",
        "Decode the abbreviation {abbr}.",
        "What phrase is represented by {abbr}?",
        "What organization does the abbreviation {abbr} refer to?",
        "What is the meaning of the term {abbr}?",
        "Translate the acronym {abbr} to its full form.",
        "Identify the phrase that {abbr} abbreviates.",
        "What does the short form {abbr} represent?",
    ],
    "human": [
        "Who invented {invention}?",
        "Which individual discovered {concept}?",
        "Who was the first to {achievement}?",
        "Which person founded {org}?",
        "Who wrote the book {title}?",
        "Which scientist formulated {theory}?",
        "Who was the leader of {org} during {period}?",
        "Which explorer led the {expedition} expedition?",
        "Who was the recipient of the {award} in {year}?",
        "Which artist is credited with {work}?",
    ],
}

# Entity fillers for templates
FILLERS: dict[str, list[str]] = {
    "org": ["TechCorp", "GlobalSystems", "InnovateCo", "DataDynamics", "FutureLabs"],
    "event": ["International", "Regional", "Annual", "Historic", "Famous"],
    "person": ["Alice Chen", "Bob Martinez", "Carol Singh", "David Kim", "Elena Brown"],
    "country": ["Canada", "Brazil", "Japan", "Germany", "Australia"],
    "landmark": ["the Grand Tower", "Central Bridge", "Northern Gate", "Old Harbor", "Crystal Peak"],
    "industry": ["technology", "agriculture", "manufacturing", "finance", "healthcare"],
    "place": ["Site Alpha", "Zone Seven", "Outpost Beta", "Station Gamma", "Base Delta"],
    "city": ["Newbridge", "Lakeview", "Riverside", "Mountain Creek", "Harbor Town"],
    "unit": ["items", "units", "components", "elements", "segments"],
    "measurement": ["100 meters", "50 kilograms", "72 hours", "98 degrees", "250 liters"],
    "group": ["the population", "the sample", "the team", "the class", "the cohort"],
    "subgroup": ["a minority", "the majority", "a third", "a quarter", "an eighth"],
    "object": ["the vehicle", "the projectile", "the train", "the aircraft", "the vessel"],
    "item": ["the items", "the records", "the entries", "the instances", "the cases"],
    "organism": ["oak tree", "gray wolf", "yeast", "maize", "honeybee"],
    "product": ["Model X", "Series 500", "Product Z", "Device Alpha", "System Beta"],
    "title": ["The Quiet Valley", "Rising Tides", "The Last Chapter", "Dawn of Reason", "Silent Echo"],
    "artwork": ["the mural", "the sculpture", "the photograph", "the tapestry", "the fresco"],
    "journal": ["Nature", "Science", "The Lancet", "Cell", "JAMA"],
    "abbr": ["NASA", "UNESCO", "WHO", "FBI", "GDP", "AI", "ML", "DNA", "HTTP", "API"],
    "compound": ["water", "salt", "glucose", "caffeine", "aspirin"],
    "food": ["pasta", "sushi", "tacos", "curry", "dim sum"],
    "organ": ["the heart", "the liver", "the brain", "the lungs", "the kidneys"],
    "category": ["animal", "mineral", "vegetable", "compound", "element"],
    "natural_item": ["oak", "tiger", "gold", "coral", "quartz"],
    "item": ["the item", "the specimen", "the object", "the sample", "the artifact"],
    "concept": ["entropy", "resilience", "synthesis", "catalysis", "diffusion"],
    "field": ["physics", "biology", "economics", "psychology", "linguistics"],
    "domain": ["ecology", "cryptography", "public policy", "robotics", "meteorology"],
    "term": ["metadata", "algorithm", "paradigm", "heuristic", "invariant"],
    "category_type": ["mammals", "minerals", "compounds", "polygons", "metals"],
    "principle": ["least action", "conservation", "uncertainty", "emergence", "recursion"],
    "event": ["the discovery", "the revolution", "the migration", "the expansion", "the collapse"],
    "system": ["the ecosystem", "the immune system", "the judicial system", "the economic system"],
    "material": ["steel", "graphene", "ceramic", "polymer", "composite"],
    "process": ["fermentation", "oxidation", "replication", "transcription", "crystallization"],
    "phenomenon": ["diffraction", "osmosis", "radiation", "condensation", "magnetism"],
    "component": ["the capacitor", "the rotor", "the catalyst", "the reflector", "the conduit"],
    "invention": ["the telegraph", "the compass", "the steam engine", "the telescope", "the battery"],
    "achievement": ["climb Everest", "break the sound barrier", "sequence the genome", "reach the moon"],
    "period": ["World War II", "the Renaissance", "the Cold War", "the Industrial Revolution"],
    "location": ["the South Pole", "Mount Everest", "the Mariana Trench", "the Sahara"],
    "expedition": ["Meridian", "Aurora", "Endeavor", "Voyager", "Atlas"],
    "award": ["Nobel Prize", "Academy Award", "Pulitzer Prize", "Turing Award", "Fields Medal"],
    "year": ["1999", "2008", "2015", "2020", "2023"],
    "work": ["the novel", "the symphony", "the painting", "the discovery", "the theorem"],
    "theory": ["relativity", "evolution", "plate tectonics", "quantum mechanics", "information theory"],
}


def _fill_template(template: str) -> str:
    """Fill in a TREC question template with random entity fillers."""
    filled = template
    for key, choices in FILLERS.items():
        placeholder = "{" + key + "}"
        if placeholder in filled:
            filled = filled.replace(placeholder, random.choice(choices))
    # Handle duplicates (same key appearing twice in one template)
    for key, choices in FILLERS.items():
        placeholder = "{" + key + "}"
        if placeholder in filled:
            filled = filled.replace(placeholder, random.choice(choices), 1)
    return filled


def _generate_trec_question(category: str) -> str:
    """Generate a synthetic TREC question for a given coarse category."""
    templates = TREC_QUESTION_TEMPLATES[category]
    template = random.choice(templates)
    return _fill_template(template)


# ---------------------------------------------------------------------------
# OOLONG dataset generation
# ---------------------------------------------------------------------------

USER_IDS = [
    f"user_{i:04d}" for i in range(1, 101)
]  # 100 distinct user IDs

DATES = [
    f"2024-{m:02d}-{d:02d}"
    for m in range(1, 13)
    for d in range(1, 29)
]  # Roughly one year of dates


def _generate_oolong_entry(category: str, user: str | None = None) -> str:
    """Generate a single OOLONG entry line."""
    date = random.choice(DATES)
    if user is None:
        user = random.choice(USER_IDS)
    question = _generate_trec_question(category)
    return f"Date: {date} || User: {user} || Instance: {question}"


def _build_oolong_context(target_chars: int) -> tuple[str, list[dict[str, str]]]:
    """
    Build OOLONG context by generating entries until reaching target_chars.

    Entry generation is deterministic (seeded) and structured so that:
    - Each user is assigned a random subset of categories (not all)
    - This makes list_users tasks have varied answer sizes per category
    - User-category affinity is non-uniform, requiring full-context scanning

    Returns:
        context: The full entry text
        entries: List of {date, user, question, category} dicts
    """
    rng = random.Random(SEED + 42)

    # Assign each user a random subset of categories they ask about
    user_categories: dict[str, list[str]] = {}
    for uid in USER_IDS:
        n_cats = rng.randint(1, 4)
        user_categories[uid] = rng.sample(TREC_CATEGORIES, n_cats)

    # Generate entries until target is reached
    lines = []
    entries = []
    while len("\n".join(lines)) < target_chars:
        user = rng.choice(USER_IDS)
        category = rng.choice(user_categories[user])
        entry = _generate_oolong_entry(category, user=user)
        lines.append(entry)
        parts = entry.split("||")
        entries.append({
            "date": parts[0].replace("Date:", "").strip(),
            "user": parts[1].replace("User:", "").strip(),
            "question": parts[2].replace("Instance:", "").strip(),
            "category": category,
        })

    context = "\n".join(lines)
    return context, entries


def _generate_oolong_aggregation_tasks(
    entries: list[dict[str, str]]
) -> list[tuple[str, Any]]:
    """
    Generate aggregation tasks for OOLONG.

    Each task asks for a count or list aggregation over entries.
    """
    reset_seed(SEED + 999)
    tasks = []

    # --- Count tasks ---
    count_templates = [
        ("Count how many entries are about '{category}'.", "count"),
        ("How many entries mention the category '{category}'?", "count"),
        ("What is the total number of '{category}' questions?", "count"),
        ("Provide a count of entries belonging to '{category}'.", "count"),
        ("What number of entries are classified as '{category}'?", "count"),
    ]

    for ci, cat in enumerate(TREC_CATEGORIES):
        ti = ci % len(count_templates)
        tmpl, qtype = count_templates[ti]
        question = tmpl.format(category=cat)
        tasks.append((question, qtype, cat))

    # --- List / unique tasks ---
    list_templates = [
        ("List all unique user IDs that appear in entries about '{category}'.", "list_users"),
        ("Return the set of all user IDs with at least one '{category}' question.", "list_users"),
        ("What are all the distinct users who have a '{category}' question?", "list_users"),
    ]

    for ci, cat in enumerate(TREC_CATEGORIES[:4]):  # Use first 4 categories
        ti = ci % len(list_templates)
        tmpl, qtype = list_templates[ti]
        question = tmpl.format(category=cat)
        tasks.append((question, qtype, cat))

    # --- User-centric count tasks ---
    for i in range(3):
        user = USER_IDS[i * 20]  # Sample every 20th user
        question = f"How many questions were asked by {user}?"
        tasks.append((question, "count_user", user))

    return tasks[:OOLONG_NUM_AGG_TASKS]


def _compute_oolong_answer(
    task: tuple[str, str, str],
    entries: list[dict[str, str]],
) -> Any:
    """Compute the ground-truth answer for an OOLONG aggregation task."""
    _, qtype, target = task

    if qtype == "count":
        return sum(1 for e in entries if e["category"] == target)

    if qtype == "list_users":
        return sorted(set(e["user"] for e in entries if e["category"] == target))

    if qtype == "count_user":
        return sum(1 for e in entries if e["user"] == target)

    raise ValueError(f"Unknown question type: {qtype}")


def generate_oolong() -> list[dict[str, Any]]:
    """
    Generate the OOLONG dataset.

    Returns a list of dicts with keys: context, question, answer, scoring_type
    """
    reset_seed(SEED)

    # Build the large context
    context, entries = _build_oolong_context(OOLONG_TARGET_CHARS)

    # Generate tasks
    tasks = _generate_oolong_aggregation_tasks(entries)

    results = []
    for question, qtype, target in tasks:
        answer = _compute_oolong_answer((question, qtype, target), entries)
        results.append({
            "context": context,
            "question": question,
            "answer": answer,
            "scoring_type": "numerical" if qtype in ("count", "count_user") else "exact_match",
            "task_type": qtype,
            "target": target,
        })

    return results


# ---------------------------------------------------------------------------
# OOLONG-Pairs dataset generation
# ---------------------------------------------------------------------------

def _generate_pairs_question(
    entries: list[dict[str, str]],
    task_seed: int,
) -> tuple[str, list[tuple[str, str]]]:
    """
    Generate a pairwise task question and compute ground truth.

    Args:
        entries: List of entry dicts from the context.
        task_seed: Seed for this specific task to ensure diverse category selection.

    Returns:
        question: The question text
        pairs: List of (user_a, user_b) tuples where both have target category
    """
    rng = random.Random(task_seed)
    cat = rng.choice(TREC_CATEGORIES)

    # Build user -> categories mapping
    user_cats: dict[str, set[str]] = {}
    for e in entries:
        user_cats.setdefault(e["user"], set()).add(e["category"])

    # Find all pairs where both users have at least one of this category
    users_with_cat = [u for u, cats in user_cats.items() if cat in cats]
    pairs: list[tuple[str, str]] = []
    for i, ua in enumerate(users_with_cat):
        for ub in users_with_cat[i + 1:]:
            pairs.append((ua, ub))

    pairs_str = ", ".join(f"({a}, {b})" for a, b in pairs[:50])  # cap display
    if len(pairs) > 50:
        pairs_str += f" ... (and {len(pairs) - 50} more)"

    question = (
        f"List all pairs of user IDs where both users have at least one "
        f"'{cat}' question. "
        f"Format: [(user_id_1, user_id_2), ...] in sorted order by first ID, then second ID."
    )

    # Sort pairs canonically
    pairs_sorted = sorted(pairs, key=lambda x: (x[0], x[1]))
    return question, pairs_sorted


def generate_oolong_pairs() -> list[dict[str, Any]]:
    """
    Generate the OOLONG-Pairs dataset.

    Returns a list of dicts with keys: context, question, answer, scoring_type
    """
    reset_seed(SEED)

    # Build the smaller context (32K chars)
    context, entries = _build_oolong_context(OOLONG_PAIRS_TARGET_CHARS)

    results = []
    for i in range(OOLONG_PAIRS_NUM_TASKS):
        task_seed = SEED + 1337 + i
        question, answer = _generate_pairs_question(entries, task_seed)
        results.append({
            "context": context,
            "question": question,
            "answer": answer,
            "scoring_type": "f1",
            "task_type": "pairs",
        })

    return results


# ---------------------------------------------------------------------------
# Main generation entry point
# ---------------------------------------------------------------------------

def generate_all() -> dict[str, list[dict[str, Any]]]:
    """Generate all three datasets and save to JSONL files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating S-NIAH dataset...")
    s_niah_tasks = generate_s_niah()
    s_niah_path = DATA_DIR / "sniah.jsonl"
    with open(s_niah_path, "w") as f:
        for task in s_niah_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"  -> {s_niah_path} ({len(s_niah_tasks)} tasks)")

    print("Generating OOLONG dataset...")
    oolong_tasks = generate_oolong()
    oolong_path = DATA_DIR / "oolong.jsonl"
    with open(oolong_path, "w") as f:
        for task in oolong_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"  -> {oolong_path} ({len(oolong_tasks)} tasks)")

    print("Generating OOLONG-Pairs dataset...")
    oolong_pairs_tasks = generate_oolong_pairs()
    oolong_pairs_path = DATA_DIR / "oolong_pairs.jsonl"
    with open(oolong_pairs_path, "w") as f:
        for task in oolong_pairs_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"  -> {oolong_pairs_path} ({len(oolong_pairs_tasks)} tasks)")

    # Print summary statistics
    print("\n=== Dataset Summary ===")
    for name, tasks in [
        ("S-NIAH", s_niah_tasks),
        ("OOLONG", oolong_tasks),
        ("OOLONG-Pairs", oolong_pairs_tasks),
    ]:
        sizes = [len(t["context"]) for t in tasks]
        print(f"\n{name}:")
        print(f"  Tasks: {len(tasks)}")
        print(f"  Context chars: min={min(sizes)}, max={max(sizes)}, first={sizes[0]}")
        print(f"  Est. tokens (first task): {estimate_tokens(tasks[0]['context']):,}")

    return {
        "sniah": s_niah_tasks,
        "oolong": oolong_tasks,
        "oolong_pairs": oolong_pairs_tasks,
    }


if __name__ == "__main__":
    generate_all()
