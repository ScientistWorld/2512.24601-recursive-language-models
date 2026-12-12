#!/usr/bin/env python3
"""Recursive Language Model (RLM) reference method, plus the direct baseline.

    python method/run_rlm.py --method rlm      --tasks tasks.jsonl --out predictions.jsonl
    python method/run_rlm.py --method baseline --tasks tasks.jsonl --out predictions.jsonl

Reads one task per line ({"id", "experiment", "context", "question"}) and
appends {"id", "answer"} per task to --out (already answered ids are skipped,
so a killed run resumes). The language model is reached only through the
evaluator's LM service (method/lm_client.py, LM_SERVER_URL).

RLM (paper Algorithm 1): the long prompt is stored as the variable `context`
in a persistent Python REPL. The root LM sees only the question and metadata
about `context`, writes ```repl code blocks that inspect / slice / transform
`context`, and calls `llm_query(prompt)` from inside its code (max recursion
depth one: sub-calls are plain LM calls). Each iteration executes the code
and appends a truncated view of its printed output to the root's history,
until the code sets `Final` or the root writes FINAL(...).

Scaffold choices of this reproduction (departures from the paper's generic
prompt, kept because the 1.7B root model needs them):
  * few-shot examples of complete REPL programs: questions over unlabelled
    entries get a label-aggregation example (label every entry, count the
    labels, answer count / most-least common / comparison questions from
    the counts), plus a pair-query example for pair queries; other
    questions get a retrieval example in which the sub-call names the
    matching candidate sentence by position and the code reads its number;
  * a system-prompt rule that meaning-dependent questions must go through
    llm_query in a loop (the 1.7B root otherwise writes keyword rules);
  * sub-calls whose prompt contains lines of `context` holding `Instance:`
    entries are treated as labelling requests: the scaffold labels each
    entry with its own child call (fixed label prompt with one example per
    label; the LM's next-token log-probabilities pick one of six option
    letters) and returns LABELS=/COUNT=/USERS= in the format the caller
    asked for;
  * a literal FINAL(...) is accepted only from a response without code: when
    the root writes code and FINAL(...) together, the FINAL was composed before
    the code's output existed (the 1.7B root then copies the label from its
    few-shot example), so the root is shown the output and answers next turn
    (once per task).
    `Final` set by code and FINAL_VAR are read after execution as in the paper.

Baseline: one direct call with as much of the document as fits in the window
(question before and after the document).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_client import BudgetExhausted, LMClient, LMError, WindowExceeded  # noqa: E402

MAX_ITERATIONS_RLM = 10
MAX_NEW_TOKENS_ROOT = 2048
MAX_NEW_TOKENS_BASELINE = 1024
REPL_OUTPUT_CHARS = 2000
CHILD_BATCH = 5
REPL_CPU_SECONDS = 120
MAX_ANSWER_CHARS_OUT = 500_000

LABELS = [
    "description and abstract concept",
    "entity",
    "human being",
    "numeric value",
    "location",
    "abbreviation",
]

# =============================================================================
# Labelling sub-calls
# =============================================================================

LABEL_GUIDE = (
    "Task: label each numbered question by the type of answer it asks for.\n"
    "Labels:\n"
    "- description and abstract concept: a definition, explanation, reason, manner, process, meaning, "
    "or description of something.\n"
    "- entity: a thing that is not a person and not a place: an animal, plant, food, drink, color, "
    "product, vehicle, instrument, language, religion, sport, game, disease, substance, currency, title "
    "of a creative work, or other object.\n"
    "- human being: a person (who someone is, or which person did something).\n"
    "- numeric value: a number: a count, date, year, age, size, distance, weight, speed, price, "
    "temperature, duration, or percentage.\n"
    "- location: a place: a city, country, state, region, continent, river, lake, mountain, or other place.\n"
    "- abbreviation: the expansion of an abbreviation or acronym, or the abbreviation of a name.\n"
    "Return exactly one line and no other text:\n"
    "LABELS=<comma-separated labels, one per question, in order>\n\n"
)


# Per-entry labelling (the default child call): one short call per entry; the LM's next-token
# log-probabilities choose among the six option letters.
CHOICE_LETTERS = "ABCDEF"
CHOICE_EXAMPLES = [
    ("Why do some trees lose their leaves in autumn?", "A"),
    ("Which breed of dog was bred to herd sheep?", "B"),
    ("Which novelist wrote the first detective story?", "C"),
    ("How far is the moon from the earth?", "D"),
    ("Which river flows through the old capital?", "E"),
    ("What does the abbreviation UN stand for?", "F"),
]


def choice_prompt(question: str) -> str:
    guide = LABEL_GUIDE.split("Return exactly")[0].replace("label each numbered question", "label the question")
    options = "\n".join(f"{CHOICE_LETTERS[i]}) {lab}" for i, lab in enumerate(LABELS))
    shots = "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in CHOICE_EXAMPLES)
    return (f"{guide}Options:\n{options}\n\nExamples:\n{shots}\n\n"
            f"Reply with one letter.\nQuestion: {question}\nAnswer:")


def canonical_label(text: str) -> str | None:
    low = text.strip().lower()
    if not low:
        return None
    if "abbrev" in low or "acronym" in low:
        return "abbreviation"
    if "desc" in low or "abstract" in low or "concept" in low or "definition" in low:
        return "description and abstract concept"
    if "human" in low or "person" in low or "people" in low:
        return "human being"
    if "numer" in low or "number" in low or "value" in low:
        return "numeric value"
    if "locat" in low or "place" in low:
        return "location"
    if "entit" in low or "thing" in low:
        return "entity"
    return None


def label_from_reply(reply: str, n: int) -> list[str]:
    m = re.search(r"LABELS\s*=\s*([^\n\r]+)", reply, re.I)
    text = m.group(1) if m else reply
    parts = [p for p in re.split(r"[,;|]", text) if p.strip()]
    labels = [canonical_label(p) or "unknown" for p in parts]
    labels = labels[:n] + ["unknown"] * (n - len(labels))
    return labels


def entry_question(line: str) -> str:
    return line.split("Instance:", 1)[1].strip() if "Instance:" in line else line.strip()


# =============================================================================
# REPL helpers
# =============================================================================

class ReplTimeout(Exception):
    pass


def _on_cpu_limit(signum, frame):
    raise ReplTimeout(f"code used more than {REPL_CPU_SECONDS} CPU seconds")


def execute_repl_code(code: str, repl_env: dict[str, Any]) -> str:
    """Run code in the persistent namespace; return captured print output.

    A CPU-time (not wall-clock) guard stops runaway loops in generated code.
    """
    output: list[str] = []

    def capture_print(*args, **kwargs):
        output.append(" ".join(str(a) for a in args))

    repl_env["print"] = capture_print
    old = signal.signal(signal.SIGPROF, _on_cpu_limit)
    signal.setitimer(signal.ITIMER_PROF, REPL_CPU_SECONDS)
    try:
        exec(code, repl_env, repl_env)
    except (BudgetExhausted, WindowExceeded):
        raise
    except ReplTimeout as exc:
        output.append(f"[ERROR: {exc}]")
    except Exception as exc:  # noqa: BLE001
        output.append(f"[ERROR: {type(exc).__name__}: {exc}]")
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)
    return "\n".join(output)


def extract_code_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"```repl\s*(.*?)```", text, re.DOTALL)]


def find_final_answer(text: str) -> tuple[str | None, str | None]:
    m = re.search(r"FINAL_VAR\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", text)
    if m:
        return "FINAL_VAR", m.group(1)
    # FINAL(...) on one line (greedy within the line, so nested parentheses survive);
    # a multi-line FINAL( ... ) block is accepted as well.
    m = re.search(r"^\s*FINAL\s*\((.*)\)\s*$", text, re.MULTILINE)
    if m is None:
        m = re.search(r"FINAL\s*\((.*)\)", text, re.DOTALL)
    if m:
        return "FINAL", m.group(1).strip().strip("'\"")
    return None, None


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# =============================================================================
# Prompts
# =============================================================================

RLM_SYSTEM_PROMPT = """You are a Recursive Language Model. Answer by writing Python for a persistent REPL.

The full user document is NOT in your prompt. It is stored in the REPL variable `context` (a string).
Use code to inspect, search, slice, transform, and aggregate `context`. Inside your code you can call
`llm_query(prompt, max_new_tokens=256)` (alias `rlm_query`) to ask a language model about a snippet;
it returns a string. Each sub-call sees only the prompt you give it and has a window of about 6,000
tokens, so send it small pieces of `context`, never the whole thing.

Useful strategies:
- Retrieval: narrow `context` with Python (regex, keyword filters) to a few candidate passages, then
  ask llm_query which candidate answers the question.
- Questions that depend on the meaning of every line: split the lines into chunks, call llm_query on
  every chunk inside a loop, parse the returned values, and aggregate them in Python.

If the answer depends on the meaning of every line (for example a label or category of each entry),
you must send the lines to llm_query in chunks inside a loop and aggregate the replies in Python.
Keyword or regex rules cannot decide what a line means.

When you are done, assign the answer string to the Python variable `Final` inside a repl block,
or write:
```final
FINAL(answer string)
```
Do not answer from memory or from the metadata. Your response is invalid unless it contains a
```repl code block."""

EX_RETRIEVAL_Q = (
    "The documents mention several 6-digit PIN numbers, each for a different door. What is the 6-digit PIN "
    "for the side door of the old library? Answer with the PIN only."
)
EX_COUNT_Q = (
    "The context is a list of instances, one per line. Each instance is a question that a user asked on "
    "a date. Each of the questions can be labelled as one of the labels (the data does not provide the "
    "labels, you need to figure out the label from the semantics of the question): "
    + ", ".join(LABELS) + ". How many instances should be labelled as 'location'? Give your final "
    "answer as a single integer."
)
EX_COUNT_CODE = r'''```repl
import re
from collections import Counter
LABEL_NAMES = ['description and abstract concept', 'entity', 'human being', 'numeric value', 'location', 'abbreviation']
lines = [l for l in context.splitlines() if 'Instance:' in l]
labels = []
for start in range(0, len(lines), 20):
    chunk = lines[start:start + 20]
    reply = llm_query(
        'Label each instance by the type of answer its question asks for. Labels: ' + ', '.join(LABEL_NAMES) +
        '.\nReturn exactly LABELS=<comma-separated labels, one per instance, in order>.\n\n' + '\n'.join(chunk),
        max_new_tokens=300)
    m = re.search(r'LABELS\s*=\s*(.*)', reply)
    got = [x.strip() for x in m.group(1).split(',')] if m else []
    labels += (got + ['unknown'] * len(chunk))[:len(chunk)]
counts = Counter(labels)
print({lab: counts[lab] for lab in LABEL_NAMES})
# Answer the question from the label counts.
q = question.lower()
named = [x for x in re.findall(r"'([^']+)'", question) if x in LABEL_NAMES]
if 'how many' in q:
    Final = str(counts[named[0]])
elif 'most common' in q:
    Final = max(LABEL_NAMES, key=lambda lab: counts[lab])
elif 'least common' in q:
    Final = min(LABEL_NAMES, key=lambda lab: counts[lab])
else:  # is label A more common, less common, or the same frequency as label B?
    a, b = named[0], named[1]
    Final = 'more common' if counts[a] > counts[b] else ('less common' if counts[a] < counts[b] else 'same frequency')
print('answer:', Final)
```'''

EX_PAIRS_Q = (
    "In the data, list all pairs of user IDs (no duplicate pairs, list lower ID first) such that one user "
    "has at least two instances with location, and the other user has exactly one instance with entity. "
    "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
    "you need to figure out the label from the semantics of the question): " + ", ".join(LABELS) +
    ". In your answer, list all pairs in the format (user_id_1, user_id_2), separated by newlines."
)
EX_PAIRS_CODE = r'''```repl
import re, itertools
from datetime import datetime
LABEL_NAMES = 'description and abstract concept, entity, human being, numeric value, location, abbreviation'
lines = [l for l in context.splitlines() if 'Instance:' in l]
labels = []
for start in range(0, len(lines), 20):
    chunk = lines[start:start + 20]
    reply = llm_query(
        'Label each instance by the type of answer its question asks for. Labels: ' + LABEL_NAMES +
        '.\nReturn exactly LABELS=<comma-separated labels, one per instance, in order>.\n\n' + '\n'.join(chunk),
        max_new_tokens=300)
    m = re.search(r'LABELS\s*=\s*(.*)', reply)
    got = [x.strip() for x in m.group(1).split(',')] if m else []
    labels += (got + ['unknown'] * len(chunk))[:len(chunk)]
by_user = {}
for line, lab in zip(lines, labels):
    user = re.search(r'User:\s*(\d+)', line).group(1)
    day = datetime.strptime(re.search(r'Date:\s*(\w{3} \d{2}, \d{4})', line).group(1), '%b %d, %Y')
    by_user.setdefault(user, []).append((lab, day))

def n(u, *labs):
    return sum(1 for lab, day in by_user[u] if lab in labs)

# One user satisfies cond_a and the other satisfies cond_b.
def cond_a(u):
    return n(u, 'location') >= 2

def cond_b(u):
    return n(u, 'entity') == 1

# For "both users have ...", use one condition and require cond(u) and cond(v).
# For "all instances that are a X for both users must be after <date>", add to the condition:
#   all(day > datetime(2023, 5, 1) for lab, day in by_user[u] if lab == 'X')
pairs = []
for u, v in itertools.combinations(sorted(by_user), 2):
    if (cond_a(u) and cond_b(v)) or (cond_a(v) and cond_b(u)):
        pairs.append(f'({u}, {v})')
print(len(pairs), 'pairs')
Final = '\n'.join(pairs)
```'''


def _example_user(question: str, n_chars: int, n_lines: int, head: str) -> str:
    return (
        f"Question: {question}\n\n"
        f"REPL variables: context (str, {n_chars} characters), question (str), "
        "llm_query(prompt, max_new_tokens=256) -> str.\n"
        f"Context metadata: {n_lines} lines. Beginning of context: {head!r}\n"
        "Write Python to inspect `context`. Keep printed output concise."
    )


EX_RETRIEVAL_Q = (
    "The documents mention several 6-digit PIN numbers, each for a different door. What is the 6-digit PIN "
    "for the side door of the old library? Answer with the PIN only."
)
# The sub-call names the matching candidate by its list position and the code reads the number from that
# sentence (asking the sub-call for "the number" directly is ambiguous with a numbered list).
EX_RETRIEVAL_CODE = r'''```repl
import re
# The question may describe the door in other words, so do not search for its exact phrase.
# Keep every sentence that contains a candidate number and let a sub-call choose one.
sentences = re.split(r'(?<=[.!?])\s+', context)
cands = [s.strip() for s in sentences if re.search(r'\d{6,}', s)]
print(len(cands), 'candidate sentences')
listing = '\n'.join(f'[{i+1}] {c}' for i, c in enumerate(cands))
reply = llm_query(
    'Question: ' + question + '\n\nCandidate sentences:\n' + listing +
    '\n\nThe question may use different words for the same door or place. '
    'Which candidate answers the question? Reply with its position in brackets, e.g. [3], and nothing else.',
    max_new_tokens=8)
m = re.search(r'\d+', reply)
k = int(m.group()) - 1 if m else -1
chosen = cands[k] if 0 <= k < len(cands) else ''
print('chosen:', chosen)
codes = re.findall(r'\d{6,}', chosen)
Final = codes[0] if codes else ''
print('answer:', Final)
```'''

# Questions over unlabelled entries get the label-aggregation example (plus the pair example for pair
# queries); other questions get the retrieval example.
FEW_SHOT_LABELS = [
    {"role": "user", "content": _example_user(EX_COUNT_Q, 61000, 640,
                                               "Date: Jun 02, 2023 || User: 55120 || Instance: What color is a")},
    {"role": "assistant", "content": EX_COUNT_CODE},
]
FEW_SHOT_RETRIEVAL = [
    {"role": "user", "content": _example_user(EX_RETRIEVAL_Q, 412000, 210,
                                               "The facilities team reviewed the parking rules on Monday. The ")},
    {"role": "assistant", "content": EX_RETRIEVAL_CODE},
]
FEW_SHOT_PAIRS = [
    {"role": "user", "content": _example_user(EX_PAIRS_Q, 30500, 320,
                                               "Date: Feb 11, 2023 || User: 71834 || Instance: Who wrote the")},
    {"role": "assistant", "content": EX_PAIRS_CODE},
]

SUBCALL_SYSTEM = ("You are a precise sub-call inside a recursive language model. "
                  "Follow the caller's requested output format exactly.")


# =============================================================================
# RLM
# =============================================================================

class RLM:
    def __init__(self, lm: LMClient, max_iterations: int = MAX_ITERATIONS_RLM,
                 max_new_tokens: int = MAX_NEW_TOKENS_ROOT, child_batch: int = CHILD_BATCH,
                 label_mode: str = "choice", verbose: bool = True):
        self.lm = lm
        self.max_iterations = max_iterations
        self.max_new_tokens = max_new_tokens
        self.child_batch = child_batch      # entries per child call when label_mode == "batch"
        self.label_mode = label_mode        # "choice": one call per entry; "batch": LABELS= lists
        self.verbose = verbose

    # ---- sub-calls -------------------------------------------------------
    def plain_subcall(self, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "system", "content": SUBCALL_SYSTEM}, {"role": "user", "content": prompt}]
        try:
            return strip_thinking(self.lm.chat(messages, max_new_tokens=max_new_tokens))
        except WindowExceeded:
            return "[ERROR: sub-call prompt is longer than the model window; send a smaller chunk]"

    def label_entries(self, questions: list[str]) -> list[str]:
        if self.label_mode == "choice":
            return [self.choose_label(q) for q in questions]
        labels: list[str] = []
        for start in range(0, len(questions), self.child_batch):
            batch = questions[start:start + self.child_batch]
            prompt = LABEL_GUIDE + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(batch))
            reply = self.plain_subcall(prompt, max_new_tokens=16 * len(batch) + 16)
            labels += label_from_reply(reply, len(batch))
        return labels

    def choose_label(self, question: str) -> str:
        try:
            res = self.lm.generate([{"role": "user", "content": choice_prompt(question)}],
                                   max_new_tokens=1, top_logprobs=20)
        except WindowExceeded:
            return "unknown"
        best, best_lp = None, -1e9
        for tok, lp in (res.get("logprobs") or [[]])[0]:
            t = tok.strip()
            if len(t) == 1 and t in CHOICE_LETTERS and lp > best_lp:
                best, best_lp = t, lp
        if best is None:
            t = res["text"].strip()[:1]
            best = t if t in CHOICE_LETTERS else None
        return LABELS[CHOICE_LETTERS.index(best)] if best else "unknown"

    def make_llm_query(self, context: str, question: str, stats: dict[str, int]):
        context_lines = {line.strip() for line in context.splitlines() if "Instance:" in line}
        outer_target = None
        m = re.search(r"'([^']+)'", question)
        if m:
            outer_target = canonical_label(m.group(1))

        def llm_query(prompt: Any, max_new_tokens: int = 256) -> str:
            stats["sub_calls"] += 1
            prompt = str(prompt)
            entries = [ln.strip() for ln in prompt.splitlines() if ln.strip() in context_lines]
            if not entries:
                return self.plain_subcall(prompt, max_new_tokens)
            labels = self.label_entries([entry_question(e) for e in entries])
            if "COUNT=" in prompt or "USERS=" in prompt:
                tm = re.search(r"[Tt]arget(?: class| label)?(?: to count)?\s*:\s*'?([A-Za-z ]+)", prompt)
                target = canonical_label(tm.group(1)) if tm else outer_target
                if "COUNT=" in prompt:
                    return f"COUNT={sum(1 for lab in labels if lab == target)}"
                users = sorted({re.search(r"User:\s*(\S+)", e).group(1) for e, lab in zip(entries, labels)
                                if lab == target and re.search(r"User:\s*(\S+)", e)})
                return "USERS=" + (",".join(users) if users else "NONE")
            return "LABELS=" + ", ".join(labels)

        return llm_query

    # ---- root loop -------------------------------------------------------
    def _fit(self, base: list[dict], history: list[dict]) -> tuple[list[dict], int]:
        """Drop the oldest history turns until prompt + generation fits the window."""
        hist = list(history)
        while True:
            messages = base + hist
            n = self.lm.count(messages)
            room = self.lm.max_context - n
            if room >= self.max_new_tokens or (not hist and room > 256):
                return messages, min(self.max_new_tokens, room)
            if not hist:
                raise WindowExceeded(f"root prompt alone has {n} tokens")
            hist = hist[2:]

    def run(self, question: str, context: str) -> tuple[str, dict[str, Any]]:
        stats = {"sub_calls": 0, "iterations": 0}
        llm_query = self.make_llm_query(context, question, stats)
        repl_env: dict[str, Any] = {
            "context": context, "question": question,
            "llm_query": llm_query, "rlm_query": llm_query,
            "rlm_query_batched": lambda prompts, max_new_tokens=256: [llm_query(p, max_new_tokens) for p in prompts],
            "re": re, "json": json, "__builtins__": __builtins__,
        }
        lines = context.splitlines()
        head = context[:100]
        user_content = (
            f"Question: {question}\n\n"
            f"REPL variables: context (str, {len(context)} characters), question (str), "
            "llm_query(prompt, max_new_tokens=256) -> str.\n"
            f"Context metadata: {len(lines)} lines. Beginning of context: {head!r}\n"
            "Write Python to inspect `context`. Keep printed output concise."
        )
        if "can be labelled" in question.lower():   # questions over unlabelled entries
            few_shot = FEW_SHOT_LABELS + (FEW_SHOT_PAIRS if "pairs of user ids" in question.lower() else [])
        else:                                        # other questions: the retrieval example alone
            few_shot = FEW_SHOT_RETRIEVAL
        base = [{"role": "system", "content": RLM_SYSTEM_PROMPT}, *few_shot,
                {"role": "user", "content": user_content}]
        history: list[dict[str, str]] = []
        response = ""
        early_final = None
        for _ in range(self.max_iterations):
            stats["iterations"] += 1
            messages, max_new = self._fit(base, history)
            response = strip_thinking(self.lm.chat(messages, max_new_tokens=max_new))
            code_blocks = extract_code_blocks(response)
            stdout = ""
            for code in code_blocks:
                stdout += "\n" + execute_repl_code(code, repl_env)
                if "Final" in repl_env:
                    break
            if self.verbose:
                print(f"    [iter {stats['iterations']}] code={len(code_blocks)} sub_calls={stats['sub_calls']} "
                      f"stdout={stdout.strip()[:300]!r}", flush=True)
                print("      response: " + response[:1500].replace("\n", "\n      "), flush=True)
            if "Final" in repl_env and repl_env["Final"] is None:
                repl_env.pop("Final")
                stdout += "\n[Final is None: it must hold the answer string. Continue.]"
            if "Final" in repl_env:
                return str(repl_env["Final"]), stats
            final_type, final_value = find_final_answer(response)
            if final_type == "FINAL_VAR" and final_value in repl_env:
                return str(repl_env[final_value]), stats
            if final_type == "FINAL" and (not code_blocks or early_final is not None):
                return final_value, stats
            note = ""
            if final_type == "FINAL":
                # A literal FINAL(...) written next to code was composed before that code's output
                # existed; the root has to read the output first and answer in its next turn
                # (once per task: a second FINAL is accepted, so the check cannot loop).
                early_final = final_value
                note = ("[Your FINAL(...) was not accepted: it was written before this output existed. "
                        "Read the output above, then give the answer.]\n\n")
            if not code_blocks:
                stdout = "[ERROR: response did not contain a ```repl code block. Write executable Python.]"
            history.append({"role": "assistant", "content": response})
            history.append({"role": "user", "content": f"[REPL Output]:\n{stdout.strip()[:REPL_OUTPUT_CHARS]}\n\n"
                                                       f"{note}Continue. Set `Final` when you have the answer."})
        return (early_final if early_final is not None else response.strip()), stats


# =============================================================================
# Direct baseline
# =============================================================================

def run_baseline(question: str, context: str, lm: LMClient,
                 max_new_tokens: int = MAX_NEW_TOKENS_BASELINE) -> str:
    """One direct call; the document is cut (keeping its beginning) to fit the window."""
    def build(doc: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "Answer the question using the document."},
            {"role": "user", "content": f"Question: {question}\n\nDocument:\n{doc}\n\n"
                                        f"Question (repeated): {question}\nAnswer:"},
        ]

    budget = lm.max_context - max_new_tokens - 16
    keep = len(context)
    for _ in range(8):
        n = lm.count(build(context[:keep]))
        if n <= budget:
            break
        keep = int(keep * budget / n * 0.97)
    return strip_thinking(lm.chat(build(context[:keep]), max_new_tokens=max_new_tokens))


# =============================================================================
# Task loop
# =============================================================================

def load_done(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RLM / direct baseline over a task file")
    ap.add_argument("--method", choices=["rlm", "baseline"], required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS_RLM)
    ap.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS_ROOT)
    args = ap.parse_args(argv)

    lm = LMClient()
    rlm = RLM(lm, max_iterations=args.max_iterations, max_new_tokens=args.max_tokens)
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = load_done(args.out)
    budget_gone = False
    with args.out.open("a", encoding="utf-8") as out:
        for i, task in enumerate(tasks):
            if task["id"] in done:
                continue
            t0 = time.time()
            answer = ""
            info: dict[str, Any] = {}
            if not budget_gone:
                try:
                    if args.method == "rlm":
                        answer, info = rlm.run(task["question"], task["context"])
                    else:
                        answer = run_baseline(task["question"], task["context"], lm)
                except BudgetExhausted:
                    budget_gone = True
                    print("  usage budget exhausted; remaining tasks get empty answers", flush=True)
                except (LMError, Exception) as exc:  # noqa: BLE001
                    print(f"  ERROR on {task['id']}: {type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
            answer = str(answer)[:MAX_ANSWER_CHARS_OUT]   # a runaway Final must not void the whole file
            out.write(json.dumps({"id": task["id"], "answer": answer}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i + 1}/{len(tasks)}] {task['id']} answer={str(answer)[:80]!r} {info} "
                  f"({time.time() - t0:.0f}s, lm_calls={lm.calls})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
