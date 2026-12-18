import json
import os
from pathlib import Path

os.environ["AGENT_CONFIG"] = str(Path(__file__).resolve().parents[2] / "config" / "agent.toml")

import agent  # noqa: E402

CFG = agent.load_config()


def test_longest_keyword_wins():
    # "home loan transfer" contains "home loan"; the transfer product must win.
    assert agent.detect_loan_type("mujhe home loan transfer karna hai", CFG) == "home_loan_transfer"


def test_whole_word_match_only():
    # "lap" must not fire inside "laptop".
    assert agent.detect_loan_type("laptop ke liye paisa chahiye", CFG) is None
    assert agent.detect_loan_type("ghar ke liye loan chahiye", CFG) == "home_loan"
    assert agent.detect_loan_type("मुझे बिज़नेस लोन चाहिए", CFG) == "business_loan"


def test_mobile_formats_asr_produces():
    assert agent.find_mobile("mera number 98765 43210 hai") == "9876543210"
    assert agent.find_mobile("+91 98765-43210") == "9876543210"
    assert agent.find_mobile("९८७६५४३२१०") == "9876543210"


def test_aadhaar_is_never_saved_as_a_mobile():
    # Aadhaar is 12 digits. Saving it as a lead would store a sensitive ID.
    assert agent.find_mobile("987654321098") is None
    assert agent.find_mobile("12345") is None


def test_prompt_pins_business_rules():
    p = agent.build_prompt(CFG, None)
    assert "minimum is 25 lakh" in p
    assert "start from 8 percent" in p
    assert "Never state any exact rate" in p
    assert "Never ask the caller to say Aadhaar or PAN" in p
    assert "Ask which loan" in p or "not chosen a loan" in p


def test_loan_script_only_after_choice():
    assert "Loan script" not in agent.build_prompt(CFG, None)
    assert "Loan script" in agent.build_prompt(CFG, "business_loan")
    assert "business-like" in agent.build_prompt(CFG, "business_loan")
    assert "business-like" not in agent.build_prompt(CFG, "home_loan")


def test_lead_saved_once_per_number(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "LEADS_PATH", tmp_path / "leads.jsonl")
    agent._saved.clear()
    hist = [{"role": "user", "content": "Ravi"}, {"role": "assistant", "content": "ok"}]
    agent.save_lead("s1", "9876543210", "home_loan", hist)
    agent.save_lead("s1", "9876543210", "home_loan", hist)
    rows = [json.loads(x) for x in (tmp_path / "leads.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["caller_said"] == ["Ravi"]


def test_broken_config_fails_loud():
    import pytest
    with pytest.raises(ValueError):
        agent.validate({"company": {}})


def test_sentence_cap_truncates_three_sentences_when_llm_ignores_rule():
    assert agent.limit_sentences("One. Two! Three?", 2) == "One. Two!"


def test_sentence_cap_preserves_decimal_percent():
    assert agent.limit_sentences("Rate starts from 8.5 percent. Ask us.") == "Rate starts from 8.5 percent. Ask us."


def test_sentence_cap_splits_devanagari_danda():
    assert agent.limit_sentences("पहला वाक्य। दूसरा वाक्य। तीसरा वाक्य।") == "पहला वाक्य। दूसरा वाक्य।"


def test_documents_require_employment_type_before_sharing_proofs():
    assert agent.documents_reply("mujhe documents batao", [], CFG) == CFG["documents"]["ask_type"]


def test_documents_answer_only_matching_employment_group():
    salaried = agent.documents_reply("documents batao, main salaried hoon", [], CFG)
    self_employed = agent.documents_reply("docs chahiye, main self employed hoon", [], CFG)
    assert "pay slip" in salaried.lower() and "gst" not in salaried.lower()
    assert "gst" in self_employed.lower() and "pay slip" not in self_employed.lower()


def test_employment_answer_after_type_question_returns_group_documents():
    history = [{"role": "assistant", "content": CFG["documents"]["ask_type"]}]
    reply = agent.documents_reply("main salaried hoon", history, CFG)
    assert "pay slip" in reply.lower() and "gst" not in reply.lower()


def test_aadhaar_necessity_question_remains_for_llm():
    assert agent.documents_reply("Aadhaar zaroori hai", [], CFG) is None


def test_below_minimum_amount_requests_name_and_mobile_for_company_follow_up():
    reply = agent.below_minimum_reply("Mujhe home loan ke liye 20 lakh chahiye", CFG)
    assert reply is not None
    assert "20 lakh" in reply and "25 lakh" in reply
    assert "contact" in reply.lower() and "naam" in reply.lower() and "mobile" in reply.lower()


def test_bis_laakh_is_below_minimum_and_requests_follow_up():
    reply = agent.below_minimum_reply("Mujhe bis laakh chahiye", CFG)
    assert reply is not None and "20 lakh" in reply and "mobile" in reply.lower()


def test_pachaas_laakh_is_not_misclassified_below_minimum():
    assert agent.below_minimum_reply("Mujhe pachaas laakh chahiye", CFG) is None


def test_digit_twenty_five_lakh_continues_instead_of_low_amount_follow_up():
    assert agent.below_minimum_reply("Mujhe 25 lakh chahiye", CFG) is None


def test_text_without_an_amount_does_not_trigger_minimum_reply():
    assert agent.below_minimum_reply("Mujhe home loan chahiye", CFG) is None
