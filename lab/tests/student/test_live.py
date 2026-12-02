"""Test bonus B3 (live mode) bằng chat model giả: không gọi mạng, không cần SDK live."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


class FakeAIMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.type = "ai"
        self.usage_metadata = {"input_tokens": 42, "output_tokens": 7}


class FakeChatModel:
    """Giả lập `BaseChatModel.invoke(messages)`; ghi lại các message đã nhận."""

    def __init__(self, answer: str = "Bạn tên là Lan và đang sống ở Huế.", fail: bool = False) -> None:
        self.answer = answer
        self.fail = fail
        self.calls: list[list[tuple[str, str]]] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        if self.fail:
            raise ConnectionError("model server down")
        return FakeAIMessage(self.answer)


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state", compact_threshold_tokens=80, compact_keep_messages=2)


def test_b3_live_is_off_by_default_and_when_forced_offline(tmp_path):
    config = make_config(tmp_path)
    assert not config.live_mode  # conftest ép offline, không có LLM_PROVIDER
    assert BaselineAgent(config).langchain_agent is None
    assert AdvancedAgent(config).langchain_agent is None
    live_config = replace(config, live_mode=True)
    assert BaselineAgent(live_config, force_offline=True).langchain_agent is None
    assert AdvancedAgent(live_config, force_offline=True).langchain_agent is None


def test_b3_advanced_live_prompt_carries_profile_and_current_message_once(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    model = FakeChatModel()
    agent.langchain_agent = model

    agent.reply("lan", "learn", "Mình tên là Lan. Mình sống ở Huế.")
    assert agent.profile_store.facts("lan") == {"name": "Lan", "location": "Huế"}  # extractor vẫn ghi User.md

    question = "Mình tên gì và đang sống ở đâu?"
    result = agent.reply("lan", "fresh", question)
    system_role, system_text = model.calls[-1][0]
    assert system_role == "system" and "Huế" in system_text and "Lan" in system_text
    assert [content for role, content in model.calls[-1] if role == "human"] == [question]
    assert result["response"] == model.answer and result["mode"] == "live"
    assert agent.token_usage("fresh") == estimate_tokens(question) + estimate_tokens(model.answer)
    assert agent.prompt_token_usage("fresh") >= estimate_tokens(agent.profile_store.read_text("lan"))
    assert agent.live_stats["calls"] == 2 and agent.live_stats["provider_input_tokens"] == 84


def test_b3_baseline_live_only_sends_current_thread(tmp_path):
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    model = FakeChatModel(answer="Mình chưa biết.")
    agent.langchain_agent = model
    agent.reply("lan", "old", "Mình sống ở Huế.")
    agent.reply("lan", "new", "Mình đang sống ở đâu?")
    sent = " ".join(content for _, content in model.calls[-1])
    assert "Huế" not in sent  # thread mới không mang lịch sử cũ
    assert not list(agent.config.state_dir.rglob("User.md"))


def test_b3_live_failure_falls_back_to_offline_answer(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel(fail=True)
    agent.reply("lan", "learn", "Mình sống ở Huế.")
    result = agent.reply("lan", "fresh", "Mình đang sống ở đâu?")
    assert result["mode"] == "offline-fallback" and "Huế" in result["response"]
    assert agent.live_stats["errors"] == 2
