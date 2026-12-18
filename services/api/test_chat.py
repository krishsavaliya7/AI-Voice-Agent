import os
from pathlib import Path

os.environ["AGENT_CONFIG"] = str(Path(__file__).resolve().parents[2] / "config" / "agent.toml")

from fastapi.testclient import TestClient

import main


def test_chat_returns_greeting_and_loan_type_without_audio_pipeline(monkeypatch):
    session_id = "chat-endpoint-test"
    main.reset(session_id)

    def unexpected_audio_call(*args, **kwargs):
        raise AssertionError("/chat must not invoke ASR or TTS")

    monkeypatch.setattr(main, "transcribe", unexpected_audio_call)
    monkeypatch.setattr(main, "speak", unexpected_audio_call)

    response = TestClient(main.app).post(
        "/chat", json={"session_id": session_id, "text": "business loan chahiye"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "reply": main.agent.load_config()["company"]["greeting"],
        "loan_type": "business_loan",
    }
    main.reset(session_id)
