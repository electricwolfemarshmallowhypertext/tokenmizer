"""
POST /api/checkpoint accepts a transcript.

The route claimed the session (so it showed up in the dashboard's list)
and called CheckpointManager.create(messages=[]), so a checkpoint made
through the MCP tool or the CLI produced a listed session with zero
nodes — the most common way a user first met an empty graph page.
create() already extracts from whatever messages it is given; the route
just never passed any.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tokenmizer.api import app as app_module
from tokenmizer.api.app import app
from tokenmizer.graph_memory.graph import GraphMemory
from tokenmizer.security.ownership import OwnershipStore

TRANSCRIPT = [
    {"role": "user", "content": "We're building the checkout service."},
    {"role": "assistant", "content":
     "Decided: use PostgreSQL for order storage. Created internal/store/postgres.go."},
]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.settings, "api_key", "", raising=False)
    monkeypatch.setattr(app_module.settings.graph_checkpoint, "storage_dir", str(tmp_path))
    monkeypatch.setattr(app_module, "_ownership", OwnershipStore(storage_dir=str(tmp_path)))
    app_module._graph_cache.clear()
    with TestClient(app) as c:
        yield c


def test_transcript_in_the_body_is_extracted_into_the_graph(client):
    r = client.post("/api/checkpoint?session_id=ckpt-msgs", json={"messages": TRANSCRIPT})
    assert r.status_code == 200, r.text
    assert r.json()["node_count"] >= 1

    stats = client.get("/api/graph/ckpt-msgs").json()
    assert stats["node_count"] >= 1
    assert "decision" in stats["by_type"]


def test_checkpoint_preserves_tool_call_message_shape(client, monkeypatch, tmp_path):
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_write", "type": "function",
            "function": {"name": "write_file", "arguments": '{"path":"src/cache.py"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_write", "name": "write_file",
         "content": "Error: permission denied; token=secretvalue123456"},
    ]
    direct = GraphMemory("ckpt-direct-tool", storage_dir=str(tmp_path))
    direct.extract_from_messages(messages)
    expected_files = {n.label for n in direct._nodes.values() if n.type.value == "file"}
    assert expected_files == {"src/cache.py"}

    received = []
    create = app_module._checkpoint_mgr.create

    def capture_create(*args, **kwargs):
        received.extend(kwargs["messages"])
        return create(*args, **kwargs)

    monkeypatch.setattr(app_module._checkpoint_mgr, "create", capture_create)
    r = client.post("/api/checkpoint?session_id=ckpt-tool", json={"messages": messages})
    assert r.status_code == 200, r.text
    graph = app_module._graph_cache["ckpt-tool"]
    actual_files = {n.label for n in graph._nodes.values() if n.type.value == "file"}
    assert actual_files == expected_files
    assert received[0]["tool_calls"] == messages[0]["tool_calls"]
    assert received[1]["tool_call_id"] == "call_write"
    assert received[1]["name"] == "write_file"
    assert "secretvalue123456" not in received[1]["content"]
    assert "[REDACTED]" in received[1]["content"]


def test_transcript_is_redacted_before_it_reaches_the_graph(client):
    r = client.post("/api/checkpoint?session_id=ckpt-redact", json={"messages": [
        {"role": "user", "content": "We're building the checkout service."},
        {"role": "assistant", "content":
         "Decided: use PostgreSQL for orders, key sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"},
    ]})
    assert r.status_code == 200, r.text
    viz = client.get("/api/graph/ckpt-redact/viz").json()
    dumped = str(viz)
    assert "sk-ant-api03-abcdefghij" not in dumped


def _ant_run(call_id, command, receipt):
    import json

    return [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {
                "name": "execute_bash", "arguments": json.dumps({"command": command}),
            },
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": receipt},
    ]


def test_checkpoint_resume_keeps_blocked_ant_check_until_that_check_passes(client, monkeypatch, tmp_path):
    from tokenmizer.checkpoints.manager import CheckpointManager

    manager = CheckpointManager(str(tmp_path))
    monkeypatch.setattr(app_module, "_checkpoint_mgr", manager)
    session = "ckpt-ant-blocker"
    command = "ant test.ecj11"
    send = {"session_id": session}
    failure = (
        "<returncode>1</returncode><warning>Long output</warning>"
        "<output_head>Buildfile: /testbed/build.xml</output_head>"
        "<elided_chars>1000 characters elided</elided_chars>"
        "<output_tail>\n    [junit] class junit.framework.AssertionFailedError: "
        "Forked Java VM exited abnormally. More details follow.\nBUILD FAILED\n</output_tail>"
    )
    messages = _ant_run("failed", command, failure)
    r = client.post("/api/checkpoint", params=send, json={"messages": messages})
    assert r.status_code == 200, r.text
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    app_module._graph_cache.clear()

    text = client.get(f"/api/resume/{session}").json()["resume_context"]
    blocked = "Run ant test.ecj11 (blocked: Forked Java VM exited abnormally.)"
    assert blocked in text

    success = "<returncode>0</returncode><output>\nBUILD SUCCESSFUL\n</output>"
    messages += _ant_run("unrelated-pass", "ant test.javac", success)
    r = client.post("/api/checkpoint", params=send, json={"messages": messages})
    assert r.status_code == 200, r.text
    assert blocked in r.json()["resume_standard"]

    messages += _ant_run("same-check-pass", command, success)
    r = client.post("/api/checkpoint", params=send, json={"messages": messages})
    assert r.status_code == 200, r.text
    assert blocked not in r.json()["resume_standard"]
    assert "Run ant test.ecj11" in r.json()["resume_standard"]
    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    app_module._graph_cache.clear()
    resumed = client.get(f"/api/resume/{session}").json()["resume_context"]
    assert "Forked Java VM exited abnormally" not in resumed


def test_ant_retry_keeps_a_separate_report_of_the_same_failure(client, monkeypatch, tmp_path):
    from tokenmizer.checkpoints.manager import CheckpointManager

    monkeypatch.setattr(app_module, "_checkpoint_mgr", CheckpointManager(str(tmp_path)))
    send = {"session_id": "ckpt-ant-unrelated-error"}
    diagnostic = "[junit] class junit.framework.AssertionFailedError: Forked Java VM exited abnormally."
    failure = f"<returncode>1</returncode><output>\n{diagnostic}\nBUILD FAILED\n</output>"
    messages = _ant_run("failed", "ant test.ecj11", failure)
    # The same message from another command remains independent evidence.
    messages += _ant_run("other-failure", "java TestRunner", failure)
    r = client.post("/api/checkpoint", params=send, json={"messages": messages})
    assert r.status_code == 200, r.text

    success = "<returncode>0</returncode><output>\nBUILD SUCCESSFUL\n</output>"
    messages += _ant_run("same-check-pass", "ant test.ecj11", success)
    r = client.post("/api/checkpoint", params=send, json={"messages": messages})
    assert r.status_code == 200, r.text
    context = r.json()["resume_standard"]
    assert "Run ant test.ecj11 (blocked:" not in context
    assert "Open issues: AssertionFailedError: Forked Java VM exited abnormally" in context


def test_no_body_keeps_the_old_behaviour(client):
    r = client.post("/api/checkpoint?session_id=ckpt-empty")
    assert r.status_code == 200, r.text
    assert r.json()["node_count"] == 0


def test_malformed_messages_is_a_422(client):
    r = client.post("/api/checkpoint?session_id=ckpt-bad", json={"messages": "nope"})
    assert r.status_code == 422
