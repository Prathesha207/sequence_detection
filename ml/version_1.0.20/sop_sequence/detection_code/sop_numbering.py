"""sop_numbering.py - any SOP text -> numbered steps '1. ... 2. ...' (9 Dec): Qwen3-VL rewrites it, a check keeps it honest.

    numbered(sop) -> (text, how)    how: "already numbered" | "qwen" | "rule" (Qwen failed the check)
The detection pipeline reads only numbered steps, so this runs first. Qwen may only REORDER / SPLIT the user's own words:
every content word of a new step must come from the user's text, no step may be added, and the steps must still name
objects (prompt_to_detector.objects_from_prompt). Otherwise the rule-based split (sentences, ';', 'then') is used.
"""
import re

import prompt_to_detector as P

ASK = ("Rewrite the work instruction below as numbered steps, one action per step, in the order they are done:\n"
       "1. ...\n2. ...\nRules: use ONLY the words of the instruction; do not add, drop or reorder steps; keep object "
       "names exactly as written; no extra text.\n\nInstruction: ")
JOIN = r"\s*(?:;|\.\s+|,?\s*and then\b|,?\s*then\b|,?\s*after that\b|,?\s*next\b|,?\s*finally\b)\s*"
STOP = {"the", "a", "an", "to", "and", "of", "it", "in", "into", "on", "onto", "with", "then", "is", "are", "be", "step"}


def _words(t):
    return [w for w in re.findall(r"[a-z]+", t.lower().replace("_", " ")) if w not in STOP]


def _stem(w):
    return w[:4]


def already_numbered(text):
    """True when the text is '1. ... 2. ...' with every sentence numbered (nothing before the first number)"""
    steps = P.sop_steps(text)
    return bool(steps) and re.match(r"\s*1[.)]\s", text) is not None


def by_rule(text):
    """sentences / ';' / 'then' / 'and then' split into steps -> '1. ... 2. ...' ('' when nothing to split)"""
    parts = [p.strip(" ,.;") for p in re.split(JOIN, " ".join(text.split()), flags=re.I) if p and p.strip(" ,.;")]
    parts = [re.sub(r"^(and|then)\s+", "", p, flags=re.I) for p in parts]
    return " ".join(f"{i}. {p[0].upper() + p[1:]}." for i, p in enumerate(parts, 1)) if parts else ""


def honest(new, old):
    """does `new` (numbered) use only the user's words, with objects in it? -> (bool, why)"""
    steps = P.sop_steps(new)
    if not steps:
        return False, "no numbered steps"
    have = {_stem(w) for w in _words(old)}
    extra = [w for s in steps for w in _words(s) if _stem(w) not in have]
    if extra:
        return False, "words not in the user's text: " + ", ".join(sorted(set(extra))[:6])
    if not P.objects_from_prompt(new)[2]:
        return False, "no object named in any step"
    return True, ""


def ask_qwen(text):
    """Qwen3-VL (text only) -> its answer; the model is freed afterwards"""
    import torch
    import describe_detect as D
    m, p = D.qwen()
    msgs = [{"role": "user", "content": [{"type": "text", "text": ASK + text}]}]
    inp = p.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=400, do_sample=False)
    ans = p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    D.qwen_free()
    return ans.strip()


def numbered(sop, ask=None):
    """the SOP as numbered steps -> (text, how). `ask` = a replacement for ask_qwen (tests)"""
    sop = (sop or "").strip()
    if already_numbered(sop):
        return sop, "already numbered"
    try:
        ans = (ask or ask_qwen)(sop)
        ok, why = honest(ans, sop)
        if ok:
            return " ".join(ans.split()), "qwen"
        print(f"[numbering] Qwen's steps rejected ({why}) - the rule split is used", flush=True)
    except Exception as e:                                   # no GPU / model: the rule split still works
        print(f"[numbering] Qwen not available ({type(e).__name__}: {e}) - the rule split is used", flush=True)
    r = by_rule(sop)
    return (r if r and honest(r, sop)[0] else sop), "rule"
