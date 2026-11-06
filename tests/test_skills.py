import copy

from ratatosk import skills
from ratatosk.skills import Skill, inject, parse

HUMANIZER_LIKE = """---
name: humanizer
description: |
  Rewrite AI-sounding text so it reads like the writer.
  Use when editing prose.
license: MIT
metadata:
  version: "3.1.0"
---

# Humanizer

Keep what it says.
"""


def skill(name="s", text="BE BRIEF", position="end", trigger=()):
    return Skill(name, name, "", position, tuple(trigger), text)


def test_parse_reads_a_block_description_position_and_trigger_and_ignores_nested_metadata():
    s = parse(HUMANIZER_LIKE, "humanizer")
    assert s.title == "humanizer" and s.description == "Rewrite AI-sounding text so it reads like the writer. Use when editing prose."
    assert s.text.startswith("# Humanizer") and s.position == "end" and s.trigger == ()
    t = parse("---\nname: x\nposition: start\ntrigger: Sword, Dragon\n---\nbody", "x")
    assert (t.position, t.trigger, t.text) == ("start", ("sword", "dragon"), "body")


def test_a_file_without_front_matter_or_with_an_unclosed_one_is_all_text():
    assert parse("just text", "a").text == "just text"
    assert parse("---\nname: x\nno end", "a").text.startswith("---")


def test_load_selected_skips_missing_unsafe_and_oversized_skills(tmp_path):
    root = tmp_path / "skills"
    (root / "good").mkdir(parents=True)
    (root / "good" / "SKILL.md").write_text("---\nname: Good\n---\nhello", encoding="utf-8")
    (root / "big").mkdir()
    (root / "big" / "SKILL.md").write_text("x" * (skills.MAX_BYTES + 1), encoding="utf-8")
    got = skills.load_selected(root, ["good", "gone", "../etc", "big", 7])
    assert [s.name for s in got] == ["good"] and got[0].text == "hello"
    assert [s.name for s in skills.load_all(root)] == ["good"]


def test_chat_messages_get_start_skills_in_the_system_message_and_end_skills_after_the_last_user_message():
    body = {"messages": [{"role": "system", "content": "You are Cindy."}, {"role": "user", "content": "hi"},
                         {"role": "assistant", "content": "hello"}, {"role": "user", "content": "go on"}]}
    done = inject(body, [skill("a", "START TEXT", "start"), skill("b", "END TEXT")], "/v1/chat/completions", "hi go on")
    assert done["names"] == ["a", "b"] and done["notes"] == []
    assert body["messages"][0]["content"] == "START TEXT\n\nYou are Cindy."
    assert body["messages"][-1]["content"] == "go on\n\nEND TEXT" and body["messages"][1]["content"] == "hi"  # earlier turns untouched


def test_a_chat_without_a_system_message_gets_one_and_picture_parts_are_kept():
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x"}}]}]}
    inject(body, [skill("a", "S", "start"), skill("b", "E")], "/v1/chat/completions", "look")
    assert body["messages"][0] == {"role": "system", "content": "S"}
    assert body["messages"][1]["content"][-1] == {"type": "text", "text": "E"} and len(body["messages"][1]["content"]) == 3


def test_anthropic_and_responses_requests_use_their_own_system_fields():
    anthropic = {"system": "Be Cindy.", "messages": [{"role": "user", "content": "hi"}]}
    inject(anthropic, [skill("a", "S", "start"), skill("b", "E")], "/v1/messages", "hi")
    assert anthropic["system"] == "S\n\nBe Cindy." and anthropic["messages"][0]["content"] == "hi\n\nE"
    responses = {"instructions": "Be Cindy.", "input": "hi"}
    inject(responses, [skill("a", "S", "start"), skill("b", "E")], "/v1/responses", "hi")
    assert responses == {"instructions": "S\n\nBe Cindy.", "input": "hi\n\nE"}


def test_a_chatml_prompt_gets_system_blocks_at_the_start_and_before_the_assistants_turn():
    body = {"prompt": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"}
    inject(body, [skill("a", "S", "start"), skill("b", "E")], "/v1/completions", body["prompt"])
    assert body["prompt"] == ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                              "<|im_start|>system\nE<|im_end|>\n<|im_start|>assistant\n")


def test_a_prompt_that_cannot_take_skills_is_left_alone_and_says_why():
    body = {"prompt": "Once upon a time"}
    done = inject(body, [skill()], "/v1/completions", "Once upon a time")
    assert body == {"prompt": "Once upon a time"} and done["names"] == [] and "no chat markers" in done["notes"][0]
    nothing = {"messages": [{"role": "assistant", "content": "x"}]}
    assert inject(nothing, [skill()], "/v1/chat/completions", "x")["names"] == []  # no user message to follow


def test_a_skill_with_trigger_words_applies_only_when_the_request_mentions_one():
    body = {"messages": [{"role": "user", "content": "tell me about the dragon"}]}
    assert inject(copy.deepcopy(body), [skill(trigger=["sword"])], "/v1/chat/completions", "tell me about the dragon") is None
    assert inject(body, [skill(trigger=["DRAGON"])], "/v1/chat/completions", "tell me about the dragon")["names"] == ["s"]


def test_the_roleplay_humanizer_that_ships_with_ratatosk_fits_well_inside_the_default_budget():
    from pathlib import Path
    from ratatosk.settings import Settings
    shipped = {s.name: s for s in skills.load_all(Path(__file__).resolve().parents[1] / "skills")}
    rp = shipped["humanizer-rp"]
    assert rp.title == "Humanizer (roleplay)" and rp.position == "end" and rp.trigger == ()
    assert skills.estimate_tokens(rp.text) <= Settings().skills_budget  # the long humanizer is about 8,000; this one has to be a small fraction
