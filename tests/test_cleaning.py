"""Text-fix tests (CLAUDE.md Section 8): AG News rules R1-R5 and Enron-Spam rules E0-E7.

The examples are taken from (or modelled on) the Step 1a output.
"""
import time

import pytest
import yaml

from qnlp_c1.cleaning import (ag_rules, apply_rules, clean_email_text, company_re, enron_rules,
                              fix_broken_entities, join_subject_message, mask_company, mask_years,
                              normalize_whitespace, notes_routing_re, remove_encoding_fragments,
                              remove_header_blocks, remove_list_tags, remove_question_runs,
                              replace_urls_and_emails, strip_html_and_urls, strip_ticker_tags, task_rules)
from qnlp_c1.config import ConfigError, load_config

CFG = load_config()
AG = CFG["datasets"]["ag_business_scitech"]["cleaning"]
ENRON = CFG["datasets"]["enron_spam"]["cleaning"]
NOTES = notes_routing_re(ENRON["notes_domains"])


def ag_clean(text, **switches):
    return normalize_whitespace(apply_rules(text, ag_rules({**AG, **switches})))


def urls(text):
    return normalize_whitespace(replace_urls_and_emails(text, "URL", "EMAIL"))


# --------------------------------------------------------------------------- shared helpers

def test_join_subject_message_handles_missing():
    assert join_subject_message("Hi", "body") == "Hi\nbody"
    assert join_subject_message(None, "body") == "\nbody"
    assert join_subject_message(float("nan"), "body") == "\nbody"


def test_rules_per_task():
    assert task_rules(CFG, "sst2") == [] and task_rules(CFG, "liar") == []
    assert [r.rule_id for r in task_rules(CFG, "ag_business_scitech")] == ["R1", "R2", "R3", "R4", "R5"]
    assert [r.rule_id for r in task_rules(CFG, "enron_spam")] == ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]


def test_bad_cleaning_switch_rejected(tmp_path):
    cfg = load_config()
    cfg["datasets"]["ag_business_scitech"]["cleaning"]["strip_source_prefixes"] = "yes"
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match="strip_source_prefixes"):
        load_config(path)


# --------------------------------------------------------------------------- AG News

def test_fix_broken_entities():
    assert fix_broken_entities("Israel #39;s anthem") == "Israel 's anthem"
    assert fix_broken_entities("past #36;46 a barrel") == "past $46 a barrel"
    assert fix_broken_entities("he said &quot;no&quot; and quot;yes quot;") == 'he said "no" and "yes "'
    assert fix_broken_entities("AT&amp;T") == "AT&T"
    assert fix_broken_entities("no entities here") == "no entities here"


def test_ag_full_pipeline_on_step1a_example():
    text = ("Stocks End Up, But Near Year Lows (Reuters) Reuters - Stocks ended slightly higher on "
            "Friday\\but stayed near lows for the year as oil prices surged past #36;46\\a barrel.")
    assert ag_clean(text) == ("Stocks End Up, But Near Year Lows Stocks ended slightly higher on Friday "
                              "but stayed near lows for the year as oil prices surged past $46 a barrel.")


def test_ag_html_ads_and_urls():
    html = ('Text <p>ADVERTISEMENT</p><p><img src="http://ad.doubleclick.net/ad/x;sz=1x1;ord=2003?" '
            'width="1" height="1" border="0"/><a href="http://x.com">Read more</a></p> end')
    assert normalize_whitespace(strip_html_and_urls(html)) == "Text Read more end"
    assert ag_clean("Shares rose.&lt;p&gt;ADVERTISEMENT&lt;/p&gt; Read on.") == "Shares rose. Read on."
    assert normalize_whitespace(strip_html_and_urls("See http://www.x.com/a now")) == "See now"


@pytest.mark.parametrize("text, expected", [
    ("Wall St. Bears Claw Back Into the Black (Reuters) Reuters - Short-sellers are seeing green.",
     "Wall St. Bears Claw Back Into the Black Short-sellers are seeing green."),
    ("Cazenove Loses Independence with JPM Deal LONDON (Reuters) - UK brokerage Cazenove gave up.",
     "Cazenove Loses Independence with JPM Deal UK brokerage Cazenove gave up."),
    ("Apple Unveils iPod SAN JOSE, Calif. (AP) - Apple said on Tuesday.",
     "Apple Unveils iPod Apple said on Tuesday."),
    ("Hacker Cracks Apple's Streaming Technology (AP) AP - The Norwegian hacker struck again.",
     "Hacker Cracks Apple's Streaming Technology The Norwegian hacker struck again."),
    ("Safety Net (Forbes.com) Forbes.com - After earning a degree, Riley started work.",
     "Safety Net After earning a degree, Riley started work."),
    ("Safety Net (Forbes.com) After earning a degree, Riley started work.",
     "Safety Net After earning a degree, Riley started work."),
    ("Some Title Investor's Business Daily - Stocks rose.", "Some Title Stocks rose."),
])
def test_ag_source_prefixes(text, expected):
    assert ag_clean(text) == expected


def test_ag_prefix_only_first_match_and_body_mentions_stay():
    assert (ag_clean("Title (AP) AP - first part. Later (Reuters) Reuters - second part.")
            == "Title first part. Later (Reuters) Reuters - second part.")
    body = "Oil Rises Analysts told Reuters on Monday that prices would climb."
    assert ag_clean(body) == body
    late = "AAAAAAAAAA " + "word " * 40 + "(Reuters) Reuters - body"   # starts after 150 characters
    assert ag_clean(late) == normalize_whitespace(late)


def test_ag_switches_off():
    text = "Title (Reuters) Reuters - body"
    assert ag_clean(text, strip_source_prefixes=False) == text
    off = {k: False for k in ("fix_broken_entities", "strip_html_and_urls", "backslash_to_space",
                              "strip_source_prefixes", "strip_ticker_tags")}
    assert ag_rules({**AG, **off}) == []


def test_ag_ticker_and_update_tags():
    assert (normalize_whitespace(strip_ticker_tags("fined Vivendi Universal (EAUG.PA: Quote, Profile, Research) and its CEO"))
            == "fined Vivendi Universal and its CEO")
    assert normalize_whitespace(strip_ticker_tags("Oracle Profit Up (Update2) Oracle said")) == "Oracle Profit Up Oracle said"
    assert normalize_whitespace(strip_ticker_tags("Google (Quote, Chart) rose")) == "Google rose"


# --------------------------------------------------------------------------- Enron-Spam

@pytest.mark.parametrize("text, expected", [
    ("visit http : / / www . eshopkey . net / shop / index . html now", "visit URL now"),
    ("norman antivirus - www . norman . com", "norman antivirus - URL"),
    ("click http : / / 210 . 51 . 23 . 1 / x here", "click URL here"),
    ("go to eshopkey . net today", "go to URL today"),
    ("( 212 ) 816 - 2807 ray . niles @ ssmb . com sent", "( 212 ) 816 - 2807 EMAIL sent"),
    ("write to bob @ mail . yahoo . com . thanks", "write to EMAIL . thanks"),
    ("Visit http://spam.example.com/x?y=1 or www.foo.org now!\n\nMail bob.smith@corp.co.uk   today",
     "Visit URL or URL now! Mail EMAIL today"),
])
def test_urls_and_emails_spaced_and_usual(text, expected):
    assert urls(text) == expected


def test_url_patterns_are_fast_on_hyphenated_junk():
    junk = "x @ " + "-".join(["ab"] * 60) + " end " + "-".join(["cd"] * 60)
    start = time.perf_counter()
    urls(junk)
    assert time.perf_counter() - start < 5.0


def test_header_block_on_forwarded_ham():
    ham = ("power 2000\n"
           "to all whom it may concern : i would like to register my associate zimin lu as my guest at "
           "power 2000 conference in houston in may . thanks . vince kaminski\n"
           "- - - - - - - - - - - forwarded by vince j kaminski / hou / ect on 02 / 17 / 2000 08 : 04 am - - - - - - - - - - -\n"
           "shirley crenshaw\n"
           "02 / 16 / 2000 03 : 23 pm\n"
           "to : vince j kaminski / hou / ect @ ect , stinson gibner / hou / ect @ ect\n"
           "cc :\n"
           "subject : power 2000\n"
           "please register .")
    assert clean_email_text(ham, ENRON) == (
        "power YEAR to all whom it may concern : i would like to register my associate zimin lu as my guest at "
        "power YEAR conference in houston in may . thanks . vince kaminski shirley crenshaw power YEAR "
        "please register .")


def test_header_block_original_message():
    text = ("thanks\n- - - - - original message - - - - -\nfrom : smith , john\n"
            "sent : monday , april 30 , 2001 10 : 15 am\nto : kaminski , vince\n"
            "subject : re : model\nthe model is ready")
    assert normalize_whitespace(remove_header_blocks(text, NOTES)) == "thanks re : model the model is ready"


def test_header_block_24h_timestamp_and_header_lines():
    # Modelled on the Step 1b examples: a 24-hour timestamp and headers left over by the first version.
    text = ("regards\nmike\nfrom : ted murphy\n01 / 09 / 2000 17 : 19\n"
            "to : mike jordan / lon / ect @ ect\ncc :\nsubject : london risk reporting\nwell , today")
    assert normalize_whitespace(remove_header_blocks(text, NOTES)) == "regards mike london risk reporting well , today"
    headers = ("energy derivative courses\n"
               "return - receipt - to : daren . j . farmer @ enron . com\n"
               "mime - version : 1 . 0\n"
               "x - mailer : internet mail service ( 5 . 5 . 2653 . 19 )\n"
               "x - ms - embedded - report :\n"
               "content - type : text / plain ; charset = us - ascii\n"
               "content - disposition : inline\n"
               "message - id :\n"
               "mdomain : ect\n"
               "return - path :\n"
               "the course starts monday")
    assert normalize_whitespace(remove_header_blocks(headers, NOTES)) == "energy derivative courses the course starts monday"
    # A date without a time is body text and stays.
    assert remove_header_blocks("as of 4 / 1 / 2000 . thanks", NOTES) == "as of 4 / 1 / 2000 . thanks"


def test_notes_routing_and_internet_addresses():
    assert normalize_whitespace(remove_header_blocks("please call sally beck / hou / ect @ ect today", NOTES)) \
        == "please call sally beck today"
    assert normalize_whitespace(remove_header_blocks("sent to x / corp / enron yesterday", NOTES)) \
        == "sent to x yesterday"
    # An internet address is left to the email rule (E5), not cut by the Notes rule.
    assert remove_header_blocks("mail bob @ enron . com now", NOTES) == "mail bob @ enron . com now"
    assert clean_email_text("mail bob @ enron . com now", ENRON) == "mail EMAIL now"


def test_encoding_fragments():
    assert normalize_whitespace(remove_encoding_fragments('perfect logo charset = koi 8 - r " > thinking of')) \
        == "perfect logo thinking of"
    assert normalize_whitespace(remove_encoding_fragments('conference charset = iso - 8859 - 1 " >')) == "conference"
    assert normalize_whitespace(remove_encoding_fragments("hello = ? utf - 8 ? b ? 5 ywq 5 pa ? = world")) \
        == "hello world"
    assert normalize_whitespace(remove_encoding_fragments("news = ? iso - 8859 - 1 ? q ? caf")) == "news caf"
    assert normalize_whitespace(remove_encoding_fragments(
        "body content - type : text / html ; charset = us - ascii end")) == "body end"


def test_list_tags_and_question_runs():
    assert normalize_whitespace(remove_list_tags("[ ilug ] laptops for sale re : [ 618 ]")) \
        == "laptops for sale re : [ 618 ]"
    assert normalize_whitespace(remove_list_tags("[ ilug - social ] hi")) == "hi"
    assert normalize_whitespace(remove_list_tags("fw : [ safe ] 85 % - off")) == "fw : 85 % - off"
    # Only at the start of the subject: other brackets stay.
    body = "subject line\nbut [ i ] look forward\n[ boilerplate ]"
    assert remove_list_tags(body) == body
    assert remove_list_tags("re : [ 618 ] x") == "re : [ 618 ] x"
    assert normalize_whitespace(remove_question_runs("eshopkey + ??????????? ! ?? eshopkey ? ? ????????? ok ?")) \
        == "eshopkey + ! eshopkey ok ?"


def test_company_and_year_masks():
    pattern = company_re([r"enron\w*"], ["ect"])
    text = "enron north america corp . ect and enronxgate but not effect or select"
    # A standalone "ect" stays (often a typo for "etc" in spam); 'enron...' is masked everywhere.
    assert normalize_whitespace(mask_company(text, pattern, "COMPANY")) == \
        "COMPANY north america corp . ect and COMPANY but not effect or select"
    routed = "sally / ect and x @ect , ect @ hou , ondemand , ect . side effg ect ."
    assert normalize_whitespace(mask_company(routed, pattern, "COMPANY")) == \
        "sally / COMPANY and x @ COMPANY , COMPANY @ hou , ondemand , ect . side effg ect ."
    assert mask_years("in 1999 and 2001 , 3000 units , 12000 , 1949", (1950, 2029), "YEAR") == \
        "in YEAR and YEAR , 3000 units , 12000 , 1949"


def test_lowercase_switch_keeps_placeholders():
    assert clean_email_text("Hello http://A.com", {**ENRON, "lowercase": True}) == "hello URL"
    assert clean_email_text("Hello http://A.com", {**ENRON, "lowercase": False}) == "Hello URL"
    assert [r.rule_id for r in enron_rules({**ENRON, "lowercase": True})][0] == "E0"
