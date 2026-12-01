"""Text cleaning: shared helpers and the task-specific rules of CLAUDE.md 3.1.

Rules run on the raw text, BEFORE whitespace normalization and dedupe (some Enron-Spam rules
need the original line breaks). Each rule is a named function str -> str with its own config
switch, so Step 1b can count, per class, how many texts each rule changed and print examples.

Placeholders (URL, EMAIL, COMPANY, YEAR) are written in capitals. The Enron-Spam source is
already lowercased, so they stay distinguishable from ordinary words such as "company".

All patterns below were written from the Step 1a output, not from a full read of the data:
the per-rule counts and examples printed by Step 1b are the check that they do what we want.
"""
from __future__ import annotations

import re
from functools import partial
from typing import Callable, NamedTuple

import numpy as np


class Rule(NamedTuple):
    rule_id: str                  # short id used in reports, e.g. "R4" or "E1"
    description: str
    apply: Callable[[str], str]


def apply_rules(text: str, rules: list[Rule]) -> str:
    for rule in rules:
        text = rule.apply(text)
    return text


# --------------------------------------------------------------------------- generic helpers

def normalize_whitespace(text) -> str:
    """Collapse every whitespace run to one space and strip the ends."""
    return " ".join(str(text).split())


def word_count(text) -> int:
    return len(str(text).split())


def join_subject_message(subject, message) -> str:
    """Email text = subject + newline + message; a missing part becomes empty, not 'nan'."""
    subject = "" if subject is None or (isinstance(subject, float) and np.isnan(subject)) else str(subject)
    message = "" if message is None or (isinstance(message, float) and np.isnan(message)) else str(message)
    return f"{subject}\n{message}"


# URLs and addresses in their usual, unspaced form.
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


# --------------------------------------------------------------------------- AG News (R1-R5)

# R1. Broken HTML entities as seen in AG News ("Israel #39;s", "#36;46"), with or without "&".
NUMERIC_ENTITY_RE = re.compile(r"&?#(\d{2,4});")
NAMED_ENTITY_RE = re.compile(r"&?\b(quot|amp|lt|gt|apos|nbsp);")
NAMED_ENTITIES = {"quot": '"', "amp": "&", "lt": "<", "gt": ">", "apos": "'", "nbsp": " "}


def fix_broken_entities(text: str) -> str:
    """'#39;' -> "'", '#36;' -> '$', 'quot;' -> '"'. Codes outside printable ranges are left alone."""
    def numeric(match: re.Match) -> str:
        code = int(match.group(1))
        return chr(code) if 32 <= code < 0x110000 else match.group(0)

    text = NUMERIC_ENTITY_RE.sub(numeric, text)
    return NAMED_ENTITY_RE.sub(lambda m: NAMED_ENTITIES[m.group(1)], text)


# R2. Tags revealed by R1 ("&lt;p&gt;" -> "<p>"), including advertising <img> blocks.
HTML_TAG_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^<>]{0,500}>")
ADVERT_RE = re.compile(r"\bADVERTISEMENT\b")


def strip_html_and_urls(text: str) -> str:
    """Remove HTML tags (keeping the text between them), URLs and the word ADVERTISEMENT."""
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    return ADVERT_RE.sub(" ", text)


def backslash_to_space(text: str) -> str:
    """R3. AG News uses a backslash where the original had a line break ("Friday\\but")."""
    return text.replace("\\", " ")


# R4. Source prefixes where the title meets the description. Three forms:
#   (a) "(Reuters) Reuters - "         same source in parentheses and repeated before a dash;
#   (b) "SAN JOSE, Calif. (AP) - "     dateline city in capitals, optional state, (source), dash;
#   (c) "(Forbes.com)" / "PC World - " a configured publisher name, in parentheses or before a dash.
SOURCE_REPEAT_RE = re.compile(r"\(([^()]{1,40})\)\s+\1\s+-{1,2}(?=\s|$)")
DATELINE_RE = re.compile(
    r"(?<!\S)[A-Z][A-Z.'&-]+(?:\s+[A-Z][A-Z.'&-]+){0,3}"            # NEW YORK, SAN FRANCISCO
    r"(?:,\s+[A-Z][A-Za-z.]{1,12}(?:\s+[A-Z][A-Za-z.]{1,12})?)?"     # optional ", Calif."
    r"\s+\([^()]{1,40}\)\s+-{1,2}(?=\s|$)")                         # (Reuters) -


def publisher_re(names: list[str]) -> re.Pattern:
    """'(NAME)' or 'NAME -' for any configured publisher name (case-sensitive, exact spelling)."""
    if not names:
        raise ValueError("publisher_names must be a non-empty list")
    alt = "|".join(re.escape(str(n)) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"\((?:{alt})\)|(?<![\w.])(?:{alt})\s+-{{1,2}}(?=\s|$)")


def strip_source_prefix(text: str, patterns: list[re.Pattern], window: int) -> str:
    """Remove the earliest source-prefix match that starts in the first `window` characters.

    At most ONE match is removed, so a mention later in the body ("told Reuters") stays.
    When two forms start at the same place, the earlier pattern in `patterns` wins.
    """
    best = None
    for pattern in patterns:
        m = pattern.search(text)
        if m and m.start() < window and (best is None or m.start() < best.start()):
            best = m
    if best is None:
        return text
    return text[:best.start()] + " " + text[best.end():]


# R5. Stock-ticker and update tags: "(EAUG.PA: Quote, Profile, Research)", "(Quote, Chart)", "(Update1)".
TICKER_RE = re.compile(r"\(\s*(?:[A-Za-z0-9.^]{1,12}\s*:\s*)?Quote(?:\s*,\s*[A-Za-z]+){0,3}\s*\)")
UPDATE_TAG_RE = re.compile(r"\(\s*Update\s*\d{1,2}\s*\)", re.IGNORECASE)


def strip_ticker_tags(text: str) -> str:
    return UPDATE_TAG_RE.sub(" ", TICKER_RE.sub(" ", text))


def _flag(ccfg: dict, key: str) -> bool:
    value = ccfg.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"cleaning switch {key!r} must be true or false, got {value!r}")
    return value


def ag_rules(ccfg: dict) -> list[Rule]:
    rules = []
    if _flag(ccfg, "fix_broken_entities"):
        rules.append(Rule("R1", "decode broken HTML entities (#39; -> ', #36; -> $)", fix_broken_entities))
    if _flag(ccfg, "strip_html_and_urls"):
        rules.append(Rule("R2", "remove HTML tags, URLs and 'ADVERTISEMENT'", strip_html_and_urls))
    if _flag(ccfg, "backslash_to_space"):
        rules.append(Rule("R3", "backslash -> space", backslash_to_space))
    if _flag(ccfg, "strip_source_prefixes"):
        window = ccfg.get("prefix_window_chars")
        if not isinstance(window, int) or window <= 0:
            raise ValueError(f"prefix_window_chars must be a positive int, got {window!r}")
        patterns = [SOURCE_REPEAT_RE, DATELINE_RE, publisher_re(ccfg.get("publisher_names") or [])]
        rules.append(Rule("R4", f"remove the first source prefix in the first {window} chars",
                          partial(strip_source_prefix, patterns=patterns, window=window)))
    if _flag(ccfg, "strip_ticker_tags"):
        rules.append(Rule("R5", "remove ticker '(X: Quote, ...)' and '(UpdateN)' tags", strip_ticker_tags))
    return rules


# --------------------------------------------------------------------------- Enron-Spam (E0-E7)
# The source is lowercased and tokenized: punctuation is surrounded by spaces, so a URL reads
# "http : / / www . norman . com" and an address "ray . niles @ ssmb . com" (Step 1a output).
# The patterns below accept both the spaced and the usual form (every separator space is optional).

# E1. Forwarded-message header blocks. ASSUMED layout (only the first line was visible in Step 1a):
#   - - - - forwarded by vince j kaminski / hou / ect on 02 / 17 / 2000 08 : 04 am - - - -
#   shirley crenshaw
#   02 / 16 / 2000 03 : 23 pm
#   to : vince j kaminski / hou / ect @ ect
#   cc :
#   subject : power 2000
_TIME = r"\d{1,2}\s?:\s?\d{2}(?:\s?:\s?\d{2})?\s?(?:am|pm)\b"
FORWARDED_RE = re.compile(rf"\bforwarded\s+by\b(?:.{{0,200}}?\b{_TIME}|[^\n]{{0,200}})",
                          re.IGNORECASE | re.DOTALL)
ORIGINAL_MESSAGE_RE = re.compile(r"\boriginal\s+message\b", re.IGNORECASE)
# A whole line that starts with a header field (the recipients on it are removed with it).
# Field names are tokenized like the text ("return - path :"), so every '-' may have spaces.
# The list comes from the Step 1b examples ("return - path", "message - id", "x - mailer",
# "content - disposition", "mdomain") plus the usual RFC 822 / MIME header names.
_D = r"\s?-\s?"
_HEADER_NAMES = "|".join([
    "to", "cc", "bcc", "from", "sent", "date", "sender", "received", "references", "importance",
    "priority", "precedence", "mdomain",
    rf"return{_D}path", rf"return{_D}receipt{_D}to", rf"reply{_D}to", rf"in{_D}reply{_D}to",
    rf"delivered{_D}to", rf"errors{_D}to", rf"message{_D}id", rf"mime{_D}version",
    rf"content{_D}(?:type|disposition|transfer{_D}encoding|description|id|class|language)",
    rf"x{_D}[a-z]+(?:{_D}[a-z]+)*",            # any X- header: x - mailer, x - ms - embedded - report
])
HEADER_FIELD_LINE_RE = re.compile(rf"^[ \t]*(?:{_HEADER_NAMES})[ \t]?:[^\n]*",
                                  re.IGNORECASE | re.MULTILINE)
# Header labels anywhere: only the label goes; the text after "subject :" is content and stays.
HEADER_LABEL_RE = re.compile(r"\b(?:subject|cc|bcc)\s?:", re.IGNORECASE)
# Date + time, with or without am/pm ("02 / 16 / 2000 03 : 23 pm", "01 / 09 / 2000 17 : 19").
# A date without a time is body text and stays (its year is masked by E7).
TIMESTAMP_RE = re.compile(
    r"\b\d{1,2}\s?/\s?\d{1,2}\s?/\s?\d{2,4}\s+\d{1,2}\s?:\s?\d{2}(?:\s?:\s?\d{2})?(?:\s?(?:am|pm)\b)?",
    re.IGNORECASE)
DASH_RUN_RE = re.compile(r"-(?:[ \t]?-){2,}")


def notes_routing_re(domains: list[str]) -> re.Pattern:
    """Lotus Notes routing such as ' / hou / ect @ ect', ' / corp / enron' or ' @ ect'.

    The person's name before the routing stays (CLAUDE.md: names are a documented limitation).
    An internet address ('x @ enron . com') is left for the email rule (E5).
    """
    if not domains:
        raise ValueError("notes_domains must be a non-empty list")
    d = "|".join(re.escape(str(x)) for x in domains)
    not_internet = r"(?!\s?\.\s?(?:com|net|org)\b)"
    return re.compile(
        rf"(?:\s?/\s?[a-z_]{{2,20}}){{0,2}}\s?/\s?(?:{d})\b(?:\s?@\s?[a-z_]{{2,20}}\b)?{not_internet}"
        rf"|\s?@\s?(?:{d})\b{not_internet}", re.IGNORECASE)


def remove_header_blocks(text: str, notes_re: re.Pattern) -> str:
    text = FORWARDED_RE.sub(" ", text)
    text = ORIGINAL_MESSAGE_RE.sub(" ", text)
    text = HEADER_FIELD_LINE_RE.sub("", text)   # needs the original line breaks
    text = HEADER_LABEL_RE.sub(" ", text)
    text = TIMESTAMP_RE.sub(" ", text)
    text = notes_re.sub(" ", text)
    return DASH_RUN_RE.sub(" ", text)


# E2. Leftovers of email encoding: 'charset = koi 8 - r " >', '= ? utf - 8 ? b ? ... ? =',
# 'content - type : text / html'. The charset names are the common ones (an assumption).
_CHARSET = (r"(?:us\s?-\s?ascii|iso\s?-\s?\d{3,4}(?:\s?-\s?\d{1,2})?|koi\s?8\s?-\s?[ru]"
            r"|windows\s?-\s?\d{3,4}|utf\s?-\s?8|gb\s?2312|big\s?5)")
CHARSET_RE = re.compile(rf"\bcharset\s?=\s?\"?\s?(?:{_CHARSET}|[a-z0-9_-]+)(?:\s?\")?(?:\s?/?\s?>)?",
                        re.IGNORECASE)
MIME_WORD_RE = re.compile(rf"=\s?\?\s?{_CHARSET}\s?\?\s?[bq]\s?\?[^?\n]{{0,400}}\?\s?=", re.IGNORECASE)
MIME_OPEN_RE = re.compile(rf"=\s?\?\s?{_CHARSET}(?:\s?\?\s?[bq]\s?\?)?", re.IGNORECASE)
CONTENT_HEADER_RE = re.compile(
    r"\b(?:content\s?-\s?type\s?:\s?(?:text|multipart|image|application)\s?/\s?[a-z]+(?:\s?-\s?[a-z]+)?\s?;?"
    r"|content\s?-\s?transfer\s?-\s?encoding\s?:\s?(?:7\s?bit|8\s?bit|quoted\s?-\s?printable|base\s?64|binary)"
    r"|mime\s?-\s?version\s?:\s?1\s?\.\s?0)", re.IGNORECASE)


def remove_encoding_fragments(text: str) -> str:
    text = MIME_WORD_RE.sub(" ", text)
    text = MIME_OPEN_RE.sub(" ", text)
    text = CHARSET_RE.sub(" ", text)
    return CONTENT_HEADER_RE.sub(" ", text)


# E3. Mailing-list tag at the START of the subject (the first line), after optional "re :" /
# "fw :" prefixes: "[ ilug ] ...", "fw : [ safe ] ...". A tag must start with a letter, so
# subject ids like "[ 618 ]" stay. Brackets anywhere else ("[ i ]", "[ boilerplate ]") stay.
LIST_TAG_RE = re.compile(
    r"\A(\s*(?:(?:re|fw|fwd)\s?:\s*)*)\[\s?[a-z][a-z0-9_.]*(?:\s?-\s?[a-z0-9_.]+){0,2}\s?\]", re.IGNORECASE)


def remove_list_tags(text: str) -> str:
    return LIST_TAG_RE.sub(lambda m: m.group(1) + " ", text, count=1)


# E4. Runs of two or more '?' (possibly space-separated): characters lost in an encoding
# conversion ("??????? ??? ????"). A single '?' is ordinary punctuation and stays.
QUESTION_RUN_RE = re.compile(r"\?(?:[ \t]?\?)+")


def remove_question_runs(text: str) -> str:
    return QUESTION_RUN_RE.sub(" ", text)


# E5. URLs and addresses, spaced or not. A label has no '-' inside: hyphens are matched as
# joiners instead, which keeps the patterns unambiguous (no slow backtracking on long junk).
_LABEL = r"[a-z0-9](?:[a-z0-9_]*[a-z0-9])?"
# Country codes that are not also common English words ("in", "us", "it", "to", ... are left out,
# so "... at 5 . it was" is not read as a domain).
_CCTLD = "uk|de|ca|au|ru|cn|jp|fr|nl|ie|br|tw|kr|hk|cc|tv|ws|ch|se|dk|es|pl|nz|za|mx|ar|cz|il|sg|ro"
_TLD = rf"(?:com|net|org|edu|gov|mil|biz|info|{_CCTLD})"
_HOST = rf"{_LABEL}(?:\s?[.-]\s?{_LABEL})*\s?\.\s?(?:{_TLD}|\d{{1,3}})\b"
# Path: "/ seg . html ? id = 3". Known limitation: a sentence-final "." right after a path may
# take the next word with it.
_PATH = r"(?:\s?/(?:\s?[a-z0-9_~%+]+(?:\s?[.?=&#]\s?[a-z0-9_~%+]+)*)?)*"
SPACED_URL_RE = re.compile(
    rf"\bhttps?\s?:\s?/\s?/\s?(?:www\d?\s?\.\s?)?(?:{_HOST}|{_LABEL})?{_PATH}"
    rf"|\bwww\d?\s?\.\s?{_HOST}{_PATH}", re.IGNORECASE)
# Known limitation: a sentence-final word right before " . name @" is taken as part of the address.
SPACED_EMAIL_RE = re.compile(
    rf"\b{_LABEL}(?:\s?\.\s?{_LABEL}|-{_LABEL})*\s?@\s?{_LABEL}(?:\s?[.-]\s?{_LABEL})*\s?\.\s?{_TLD}\b",
    re.IGNORECASE)
# Bare domains without scheme or www ("eshopkey . net"), generic top-level domains only.
BARE_DOMAIN_RE = re.compile(
    rf"\b{_LABEL}(?:\s?\.\s?{_LABEL}|-{_LABEL})*\s?\.\s?(?:com|net|org|edu|gov|biz|info)\b"
    rf"(?:\s?\.\s?(?:{_CCTLD})\b)?{_PATH}", re.IGNORECASE)


def replace_urls_and_emails(text: str, url_placeholder: str, email_placeholder: str) -> str:
    """URLs with a scheme or www first, then addresses, then bare domains.

    Addresses go before bare domains so 'ray . niles @ ssmb . com' becomes EMAIL, not 'ray . niles @ URL'.
    """
    url, email = f" {url_placeholder} ", f" {email_placeholder} "
    text = URL_RE.sub(url, text)
    text = SPACED_URL_RE.sub(url, text)
    text = EMAIL_RE.sub(email, text)
    text = SPACED_EMAIL_RE.sub(email, text)
    return BARE_DOMAIN_RE.sub(url, text)


# E6. Company tokens, whole words only ('effect' stays). `patterns` ('enron\w*') are masked
# everywhere; `address_patterns` ('ect') only next to '/' or '@' (Notes or mail routing such as
# "ect @", "/ ect"), because a standalone "ect" is often a misspelling of "etc" in spam.
def company_re(patterns: list[str], address_patterns: list[str] = ()) -> re.Pattern:
    if not patterns:
        raise ValueError("company_patterns must be a non-empty list")
    parts = [r"\b(?:" + "|".join(f"(?:{p})" for p in patterns) + r")\b"]
    if address_patterns:
        a = "|".join(f"(?:{p})" for p in address_patterns)
        # Python lookbehinds must have a fixed width, hence one per spacing.
        parts.append(rf"(?:(?<=[/@])|(?<=[/@]\s))(?:{a})\b|\b(?:{a})(?=\s?[/@])")
    return re.compile("|".join(parts), re.IGNORECASE)


def mask_company(text: str, pattern: re.Pattern, placeholder: str) -> str:
    return pattern.sub(f" {placeholder} ", text)


# E7. Four-digit years in a range. Ham is from 1999-2002 and spam mostly later, so the year
# itself is a provenance signal.
FOUR_DIGITS_RE = re.compile(r"\b(\d{4})\b")


def mask_years(text: str, year_range: tuple[int, int], placeholder: str) -> str:
    lo, hi = year_range
    return FOUR_DIGITS_RE.sub(lambda m: placeholder if lo <= int(m.group(1)) <= hi else m.group(0), text)


def enron_rules(ccfg: dict) -> list[Rule]:
    rules = []
    if _flag(ccfg, "lowercase"):
        rules.append(Rule("E0", "lowercase", str.lower))
    if _flag(ccfg, "remove_header_blocks"):
        rules.append(Rule("E1", "remove forwarded-message headers, header fields, Notes routing, dash runs",
                          partial(remove_header_blocks, notes_re=notes_routing_re(ccfg.get("notes_domains") or []))))
    if _flag(ccfg, "remove_encoding_fragments"):
        rules.append(Rule("E2", "remove charset / MIME / content-type fragments", remove_encoding_fragments))
    if _flag(ccfg, "remove_list_tags"):
        rules.append(Rule("E3", "remove a mailing-list tag like '[ ilug ]' at the start of the subject",
                          remove_list_tags))
    if _flag(ccfg, "remove_question_runs"):
        rules.append(Rule("E4", "remove runs of '??'", remove_question_runs))
    if _flag(ccfg, "replace_urls_and_emails"):
        rules.append(Rule("E5", f"URLs -> {ccfg['url_placeholder']}, addresses -> {ccfg['email_placeholder']}",
                          partial(replace_urls_and_emails, url_placeholder=ccfg["url_placeholder"],
                                  email_placeholder=ccfg["email_placeholder"])))
    if _flag(ccfg, "mask_company"):
        rules.append(Rule("E6", f"company tokens -> {ccfg['company_placeholder']}",
                          partial(mask_company, pattern=company_re(ccfg.get("company_patterns") or [],
                                                                   ccfg.get("company_address_patterns") or []),
                                  placeholder=ccfg["company_placeholder"])))
    if _flag(ccfg, "mask_years"):
        year_range = ccfg.get("year_range")
        if not (isinstance(year_range, list) and len(year_range) == 2 and year_range[0] <= year_range[1]):
            raise ValueError(f"year_range must be [low, high], got {year_range!r}")
        rules.append(Rule("E7", f"years {year_range[0]}-{year_range[1]} -> {ccfg['year_placeholder']}",
                          partial(mask_years, year_range=tuple(year_range), placeholder=ccfg["year_placeholder"])))
    return rules


def clean_email_text(text: str, ccfg: dict) -> str:
    """All configured Enron-Spam rules, then whitespace normalization (min-word filter not included)."""
    return normalize_whitespace(apply_rules(text, enron_rules(ccfg)))


# --------------------------------------------------------------------------- per task

RULE_BUILDERS = {"ag_business_scitech": ag_rules, "enron_spam": enron_rules}


def task_rules(cfg: dict, task: str) -> list[Rule]:
    """The cleaning rules of a task, in order; [] for tasks without a cleaning block."""
    ccfg = cfg["datasets"][task].get("cleaning")
    if ccfg is None:
        return []
    if task not in RULE_BUILDERS:
        raise ValueError(f"datasets.{task}.cleaning is set, but no cleaning rules exist for {task!r}")
    return RULE_BUILDERS[task](ccfg)
