#!/usr/bin/env python3
"""Apply named edits to an agent workspace's method/run_rlm.py.

This is what a future agent would do by hand: edit the method file, then run
it. Each edit is an exact string replacement that must match, so a silent
no-op is impossible.

Usage: patch_method.py <path/to/run_rlm.py> <patch> [<patch> ...]
Patches: sampling, no_subcalls, big_chunks, per_entry, fewshot, constrained,
         fair_baseline
"""
from __future__ import annotations

import sys
from pathlib import Path


def rep(src: str, old: str, new: str, count: int = 1) -> str:
    n = src.count(old)
    if n != count:
        raise SystemExit(f"patch anchor found {n}x (expected {count}):\n{old}")
    return src.replace(old, new)


# --------------------------------------------------------------------------
# sampling: seeded nucleus sampling (Qwen3 non-thinking defaults) instead of
# greedy decoding, controlled by RT_TEMPERATURE / RT_SEED. Used for the
# seed-spread check of the otherwise deterministic reference.
def p_sampling(src: str) -> str:
    src = rep(
        src,
        """        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
""",
        """        import os as _os
        _t = float(_os.environ.get("RT_TEMPERATURE", temperature))
        _kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id)
        if _t > 0:
            _kw.update(do_sample=True, temperature=_t, top_p=0.8, top_k=20)
        else:
            _kw.update(do_sample=False, temperature=_t)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **_kw)
""",
    )
    src = rep(
        src,
        """def main():
    args = parse_args()
""",
        """def main():
    args = parse_args()
    import os as _os
    if _os.environ.get("RT_SEED"):
        import random as _random
        import torch as _torch
        _random.seed(int(_os.environ["RT_SEED"]))
        _torch.manual_seed(int(_os.environ["RT_SEED"]))
""",
    )
    return src


# --------------------------------------------------------------------------
# no_subcalls: the key idea removed -- the root model keeps the REPL but its
# recursive LM sub-calls return nothing (paper's "no sub-calls" ablation).
def p_no_subcalls(src: str) -> str:
    return rep(
        src,
        """        nonlocal total_tokens, total_time, sub_calls
        sub_calls += 1
""",
        """        nonlocal total_tokens, total_time, sub_calls
        return "[sub-calls are disabled in this run]"
""",
    )


# --------------------------------------------------------------------------
# big_chunks: less compute -- do not split root chunks into 5-entry child
# calls; each sub-call classifies the whole (~20-entry) chunk at once.
def p_big_chunks(src: str) -> str:
    src = rep(src, "            if len(questions) > 5:\n", "            if len(questions) > 10**9:\n")
    src = rep(src, "            if len(rows) > 5:\n", "            if len(rows) > 10**9:\n")
    # whole-chunk label lists need more than 64 tokens
    src = rep(
        src,
        """            max_new_tokens = max(max_new_tokens, 64)
""",
        """            max_new_tokens = max(max_new_tokens, 256)
""",
    )
    return src


# --------------------------------------------------------------------------
# per_entry: more compute -- one recursive child call per entry instead of
# five entries per child call.
def p_per_entry(src: str) -> str:
    src = rep(src, "            if len(questions) > 5:\n", "            if len(questions) > 1:\n")
    src = rep(src, "                for offset in range(0, len(questions), 5):\n",
              "                for offset in range(0, len(questions), 1):\n")
    src = rep(src, "questions[offset:offset + 5]", "questions[offset:offset + 1]", count=2)
    src = rep(src, "            if len(rows) > 5:\n", "            if len(rows) > 1:\n")
    src = rep(src, "                for offset in range(0, len(rows), 5):\n",
              "                for offset in range(0, len(rows), 1):\n")
    src = rep(src, "rows[offset:offset + 5]", "rows[offset:offset + 1]")
    return src


# --------------------------------------------------------------------------
# fewshot: generic hand-written TREC-style labelled examples in the child
# prompts (written for this audit; not taken from data/generate.py).
FEWSHOT_BLOCK = (
    '        "Examples (question -> class):\\n"\n'
    '        "Where is the Taj Mahal located? -> location\\n"\n'
    '        "Which country borders Portugal to the east? -> location\\n"\n'
    '        "How tall is Mount Fuji in feet? -> numeric\\n"\n'
    '        "When did the Berlin Wall fall? -> numeric\\n"\n'
    '        "What instrument did Miles Davis play? -> entity\\n"\n'
    '        "Which car brand makes the Civic? -> entity\\n"\n'
    '        "Why is the sky blue? -> description\\n"\n'
    '        "What is the definition of democracy? -> description\\n"\n'
    '        "What is the full form of CPU? -> abbreviation\\n"\n'
    '        "What does the acronym UNICEF stand for? -> abbreviation\\n"\n'
    '        "Who painted the Mona Lisa? -> human\\n"\n'
    '        "Which composer wrote the Moonlight Sonata? -> human\\n"\n'
)


def p_fewshot(src: str) -> str:
    src = rep(
        src,
        """        "Classify each numbered question into exactly one coarse class.\\n"
""",
        FEWSHOT_BLOCK + """        "Classify each numbered question into exactly one coarse class.\\n"
""",
    )
    src = rep(
        src,
        """        "Return exactly one line and no other text:\\n"
        "USERS=<comma-separated user ids whose question label equals the target class, or NONE>\\n\\n"
""",
        FEWSHOT_BLOCK + """        "Return exactly one line and no other text:\\n"
        "USERS=<comma-separated user ids whose question label equals the target class, or NONE>\\n\\n"
""",
    )
    return src


# --------------------------------------------------------------------------
# constrained: single-entry child calls answer with the most likely of the six
# class names (scored by the same LM) instead of free-form generation.
SCORER = '''
    CLASS_NAMES = ["location", "numeric", "entity", "description", "abbreviation", "human"]

    def score_label(self, question: str) -> str:
        """Pick the class name with the highest LM log-likelihood."""
        import torch
        guide = (
            "Classify the question by the type of its expected answer.\\n"
            "- location: a place, city, country, region, coordinate, university, state, or continent.\\n"
            "- numeric: a count, year, date, duration, measurement, percentage, temperature, speed, or population.\\n"
            "- entity: a non-person, non-place thing: product, formula, title, organization, species, object, or type.\\n"
            "- description: an explanation, definition, property, cause, role, meaning, or process.\\n"
            "- abbreviation: the expansion of an acronym, abbreviation, or short form.\\n"
            "- human: a person, inventor, founder, author, leader, scientist, artist, explorer, or award recipient.\\n"
            "Examples (question -> class):\\n"
            "Where is the Taj Mahal located? -> location\\n"
            "Which country borders Portugal to the east? -> location\\n"
            "How tall is Mount Fuji in feet? -> numeric\\n"
            "When did the Berlin Wall fall? -> numeric\\n"
            "What instrument did Miles Davis play? -> entity\\n"
            "Which car brand makes the Civic? -> entity\\n"
            "Why is the sky blue? -> description\\n"
            "What is the definition of democracy? -> description\\n"
            "What is the full form of CPU? -> abbreviation\\n"
            "What does the acronym UNICEF stand for? -> abbreviation\\n"
            "Who painted the Mona Lisa? -> human\\n"
            "Which composer wrote the Moonlight Sonata? -> human\\n"
            "Answer with the class name only.\\n\\n"
            f"Question: {question}"
        )
        messages = [
            {"role": "system", "content": "You are a precise sub-call inside a recursive language model."},
            {"role": "user", "content": guide},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        seqs = [p_ids + self.tokenizer(name, add_special_tokens=False)["input_ids"] for name in self.CLASS_NAMES]
        width = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id or 0
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=self.model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=self.model.device)
        start = len(p_ids) - 1
        with torch.no_grad():
            logits = self.model(input_ids=ids, attention_mask=mask).logits[:, start:, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
        scores = []
        for b, s in enumerate(seqs):
            total = 0.0
            for pos in range(len(p_ids), len(s)):
                total += float(logp[b, pos - 1 - start, s[pos]])
            scores.append(total)
        return self.CLASS_NAMES[max(range(len(scores)), key=scores.__getitem__)]

'''


def p_constrained(src: str) -> str:
    src = rep(
        src,
        """    def generate_messages(
        self,""",
        SCORER.lstrip("\n") + """    def generate_messages(
        self,""",
    )
    src = rep(
        src,
        """            max_new_tokens = max(max_new_tokens, 128)
        start = time.time()
""",
        """            max_new_tokens = max(max_new_tokens, 128)
        if "Target class to count:" in sub_prompt and "LABELS=" in sub_prompt:
            _qs = extract_instance_questions(sub_prompt)
            if len(_qs) == 1 and question_target:
                _label = model.score_label(_qs[0])
                total_tokens += 1
                return f"LABELS={_label}\\nCOUNT={int(_label == question_target)}"
        if "Target class:" in sub_prompt and "USERS=" in sub_prompt:
            _rows = extract_user_instance_questions(sub_prompt)
            if len(_rows) == 1 and question_target:
                _label = model.score_label(_rows[0][1])
                total_tokens += 1
                return "USERS=" + (_rows[0][0] if _label == question_target else "NONE")
        start = time.time()
""",
    )
    return src


# --------------------------------------------------------------------------
# fair_baseline: the direct single-call baseline with the model's native
# 40,960-token window (instead of an 8,192-token cap that cuts the question
# off the end of the prompt), question stated before and after the document.
def p_fair_baseline(src: str) -> str:
    src = rep(src, "MAX_MODEL_LEN = 8192  # For transformers pipeline",
              "MAX_MODEL_LEN = 40960  # Qwen3-1.7B native window")
    src = rep(
        src,
        """            "content": f"Document:\\n{context[:80000]}\\n\\nQuestion: {question}",
        },
    ]
""",
        """            "content": "__DOC__",
        },
    ]
    _ids = model.tokenizer(context, add_special_tokens=False)["input_ids"]
    _doc = model.tokenizer.decode(_ids[:38000]) if len(_ids) > 38000 else context
    messages[1]["content"] = (
        f"Question: {question}\\n\\nDocument:\\n{_doc}\\n\\nQuestion (repeated): {question}"
    )
""",
    )
    return src


# --------------------------------------------------------------------------
# qmark_fix: a real bug fix. The reference's entry extractors drop every
# entry whose question text has no "?" ("Expand the acronym NASA.",
# "Describe the process of oxidation."), so those entries are never sent to a
# sub-call and never counted. Keep them; the remaining filters (backtick
# prefix, instruction phrases, required User id) still reject prompt text.
def p_qmark_fix(src: str) -> str:
    src = rep(
        src,
        """        if "?" not in question_text:
            continue
""",
        "",
    )
    src = rep(
        src,
        """        if "?" not in question_text and not question_text.lower().startswith(("expand ", "define ")):
            continue
""",
        "",
    )
    return src


PATCHES = {
    "qmark_fix": p_qmark_fix,
    "sampling": p_sampling,
    "no_subcalls": p_no_subcalls,
    "big_chunks": p_big_chunks,
    "per_entry": p_per_entry,
    "fewshot": p_fewshot,
    "constrained": p_constrained,
    "fair_baseline": p_fair_baseline,
}


def main() -> None:
    path = Path(sys.argv[1])
    src = path.read_text(encoding="utf-8")
    for name in sys.argv[2:]:
        src = PATCHES[name](src)
        print(f"[patch] applied {name}")
    path.write_text(src, encoding="utf-8")
    compile(src, str(path), "exec")


if __name__ == "__main__":
    main()
