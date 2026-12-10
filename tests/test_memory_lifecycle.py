"""Tests for the memory ingestion hygiene Synthea owns on top of mem0.

A message is only ever extracted from once: only the newest user turn of a
reply chain goes to mem0 (earlier turns were ingested on previous
invocations), and a processed-message ledger stops a regenerated reply chain
from running its trigger message through extraction a second time.
"""

# pylint: disable=missing-function-docstring, redefined-outer-name, protected-access

import pytest
from langchain_core.messages import HumanMessage


class FakeMem0:
    """The pieces of mem0's AsyncMemory that the ingestion path touches."""

    def __init__(self):
        self.added: list[dict] = []

    async def add(self, messages, *, user_id=None, metadata=None, prompt=None):
        self.added.append(
            {"messages": messages, "user_id": user_id, "metadata": metadata},
        )
        # echo the raw text back as the "extracted" memories
        return {
            "results": [
                {"id": f"mem-{len(self.added)}-{i}", "memory": msg["content"]}
                for i, msg in enumerate(messages)
            ],
        }


@pytest.fixture()
def memory():
    """The synthea.memory module, imported lazily.

    ``synthea.memory`` builds a ``Config()`` at import time, so it can only be
    imported once the session fixture has changed into the repo root.
    """
    from synthea import memory as memory_module

    return memory_module


@pytest.fixture()
def store(memory, monkeypatch, tmp_path):
    """Wires a fake mem0 client and a temp ledger into synthea.memory."""
    fake = FakeMem0()
    monkeypatch.setattr(memory, "_get_memory", lambda model_name: fake)
    monkeypatch.setattr(
        memory, "LEDGER_DB_PATH", str(tmp_path / "ledger.db"),
    )
    return fake


def turn(text: str, message_id: str = "m1", user_id: str = "42") -> HumanMessage:
    return HumanMessage(content=text, name=user_id, id=message_id)


class TestIngestionScope:
    async def test_only_the_newest_turn_is_extracted(self, memory, store):
        """Earlier turns of the reply chain were ingested on earlier
        invocations; re-sending them is a leading duplicate source."""
        await memory.add_memories(
            [turn("first thing", "m1"), turn("second thing", "m2")],
            "test-model",
        )

        assert store.added == [{
            "messages": [{"role": "user", "content": "second thing"}],
            "user_id": "42",
            "metadata": {"source": "auto"},
        }]

    async def test_same_message_is_never_ingested_twice(self, memory, store):
        """A regenerated reply chain repeats the trigger message; the ledger
        must stop the second extraction."""
        first = await memory.add_memories([turn("hello", "m1")], "test-model")
        second = await memory.add_memories([turn("hello", "m1")], "test-model")

        assert len(store.added) == 1
        assert first["results"]
        assert second == {"results": [], "skipped": "already_processed"}

    async def test_edited_message_is_reprocessed(self, memory, store):
        """Same discord id but different content means the user edited the
        message, which is new information."""
        await memory.add_memories([turn("hello", "m1")], "test-model")
        await memory.add_memories([turn("hello, and hi", "m1")], "test-model")

        assert len(store.added) == 2

    async def test_distinct_messages_with_identical_text_both_ingest(
        self, memory, store,
    ):
        await memory.add_memories([turn("same words", "m1")], "test-model")
        await memory.add_memories([turn("same words", "m2")], "test-model")

        assert len(store.added) == 2

    async def test_empty_turn_is_ignored(self, memory, store):
        result = await memory.add_memories([turn("   ", "m1")], "test-model")

        assert store.added == []
        assert result == {"results": []}


# ---------------------------------------------------------------------------
# retrieval: dedupe and cap what gets injected into the prompt
# ---------------------------------------------------------------------------

class TestRetrievalDedupe:
    async def test_injection_collapses_token_duplicates(self, memory, monkeypatch):
        class FakeClient:
            async def search(self, *, query, filters, top_k):
                return {"results": [
                    {"id": "a", "memory": "the user has a cat called Biscuit"},
                    {"id": "b", "memory": "user's cat is called Biscuit"},
                ]}

        monkeypatch.setattr(memory, "_get_memory", lambda model_name: FakeClient())

        injected = await memory.retrieve_relevant_memories(
            [turn("tell me about my cat")], "test-model",
        )

        assert injected == "- the user has a cat called Biscuit"

    async def test_injection_caps_at_the_keep_limit(self, memory, monkeypatch):
        # deliberately unrelated sentences: the retrieval dedupe must not
        # collapse them, so the cap is what limits the listing
        facts = [
            "user works as a nurse",
            "user owns a cat called Biscuit",
            "user prefers dark mode",
            "user grew up in Poland",
            "user plays the guitar",
            "user drinks black coffee",
            "user runs marathons",
            "user speaks three languages",
            "user collects vintage maps",
        ]

        class FakeClient:
            async def search(self, *, query, filters, top_k):
                return {
                    "results": [
                        {"id": f"m{i}", "memory": fact}
                        for i, fact in enumerate(facts)
                    ],
                }

        monkeypatch.setattr(memory, "_get_memory", lambda model_name: FakeClient())

        injected = await memory.retrieve_relevant_memories(
            [turn("what should i cook")], "test-model",
        )

        assert len(injected.splitlines()) == memory.bot_config.memory_context_keep_k