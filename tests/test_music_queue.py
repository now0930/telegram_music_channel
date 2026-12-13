import asyncio
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


def _load_main_module():
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    fake_collection = Mock()
    fake_collection.count.return_value = 3
    fake_collection.get.return_value = {
        "metadatas": [
            {
                "path": "/music/melon_top100/song1.mp3",
                "mood": "신남",
                "genre_fixed": "댄스",
                "era": "2020년대",
                "is_instrumental": "False",
            },
            {
                "path": "/music/잡다한/sub/song2.mp3",
                "mood": "잔잔함",
                "genre_fixed": "발라드",
                "era": "1990년대",
                "is_instrumental": "True",
            },
            {
                "path": "/music/melon_top100/song3.mp3",
                "mood": "미상",
                "genre_fixed": "",
                "era": "2020년대",
                "is_instrumental": "False",
            },
        ]
    }

    fake_chroma_client = Mock()
    fake_chroma_client.get_or_create_collection.return_value = fake_collection

    fake_chromadb = types.ModuleType("chromadb")
    fake_chromadb.PersistentClient = Mock(return_value=fake_chroma_client)
    fake_chromadb_errors = types.ModuleType("chromadb.errors")
    fake_chromadb_errors.InternalError = type("InternalError", (Exception,), {})

    fake_ollama = types.ModuleType("ollama")
    fake_ollama.Client = Mock()
    fake_ollama.chat = Mock(side_effect=AssertionError("local LLM chat must not be called"))

    fake_aiosqlite = types.ModuleType("aiosqlite")

    fake_telegram = types.ModuleType("telegram")
    fake_telegram.Update = object
    fake_telegram_ext = types.ModuleType("telegram.ext")
    fake_telegram_ext.ApplicationBuilder = Mock()
    fake_telegram_ext.MessageHandler = Mock()
    fake_telegram_ext.filters = Mock()
    fake_telegram_ext.ContextTypes = SimpleNamespace(DEFAULT_TYPE=object)

    stubbed = {
        "aiosqlite": fake_aiosqlite,
        "ollama": fake_ollama,
        "chromadb": fake_chromadb,
        "chromadb.errors": fake_chromadb_errors,
        "telegram": fake_telegram,
        "telegram.ext": fake_telegram_ext,
    }

    with patch.dict(sys.modules, stubbed), patch.dict(
        os.environ,
        {
            "TELEGRAM_TOKEN": "test-token",
            "OWNER_CHAT_IDS": "8733543622",
            "MUSIC_QUEUE_TIMEOUT": "900",
        },
        clear=False,
    ):
        sys.modules.pop("main", None)
        module = importlib.import_module("main")
    return module, fake_collection


class MusicQueueTests(unittest.TestCase):
    def setUp(self):
        self.main, self.collection = _load_main_module()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.main.QUEUE_DIR = self.tmpdir.name
        for sub in ("inbox", "outbox", "done"):
            os.makedirs(os.path.join(self.tmpdir.name, sub), exist_ok=True)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_update(self, text: str, chat_id: int, chat_type: str):
        chat = SimpleNamespace(id=chat_id, type=chat_type)
        status_msg = SimpleNamespace(message_id=101)
        message = SimpleNamespace(
            text=text,
            chat=chat,
            reply_text=AsyncMock(return_value=status_msg),
        )
        return SimpleNamespace(message=message, effective_chat=chat)

    def test_non_private_group_and_channel_messages_are_ignored(self):
        for chat_type in ("group", "supergroup", "channel"):
            update = self._make_update("잔잔한 노래 틀어줘", 8733543622, chat_type)
            with patch.object(self.main, "update_user_access", new=AsyncMock()) as access_mock, \
                 patch.object(self.main, "extract_intent", new=AsyncMock()) as llm_mock:
                asyncio.run(self.main.handle_query(update, None))
            update.message.reply_text.assert_not_awaited()
            access_mock.assert_not_awaited()
            llm_mock.assert_not_awaited()
            self.assertEqual(os.listdir(os.path.join(self.tmpdir.name, "inbox")), [])

    def test_non_owner_private_dm_is_ignored(self):
        update = self._make_update("아이유 노래 3곡", 5960502198, "private")
        with patch.object(self.main, "update_user_access", new=AsyncMock()) as access_mock, \
             patch.object(self.main, "extract_intent", new=AsyncMock()) as llm_mock:
            asyncio.run(self.main.handle_query(update, None))
        update.message.reply_text.assert_not_awaited()
        access_mock.assert_not_awaited()
        llm_mock.assert_not_awaited()
        self.assertEqual(os.listdir(os.path.join(self.tmpdir.name, "inbox")), [])

    def test_owner_private_dm_enqueues_without_calling_local_llm(self):
        update = self._make_update("90년대 잔잔한 노래 3곡", 8733543622, "private")
        with patch.object(self.main, "update_user_access", new=AsyncMock()) as access_mock, \
             patch.object(self.main, "extract_intent", new=AsyncMock()) as llm_mock:
            asyncio.run(self.main.handle_query(update, None))
        access_mock.assert_awaited_once_with(8733543622)
        llm_mock.assert_not_awaited()
        inbox_files = os.listdir(os.path.join(self.tmpdir.name, "inbox"))
        self.assertEqual(len(inbox_files), 1)
        with open(os.path.join(self.tmpdir.name, "inbox", inbox_files[0]), encoding="utf-8") as f:
            req = json.load(f)
        self.assertEqual(req["chat_id"], 8733543622)
        self.assertEqual(req["query"], "90년대 잔잔한 노래 3곡")
        self.assertEqual(req["status_message_id"], 101)

    def test_timeout_does_not_fallback_to_local_llm(self):
        req_id = "req-timeout-1"
        req = {
            "id": req_id,
            "chat_id": 8733543622,
            "query": "비 오는 날 노래",
            "created_at": 1000.0,
            "status_message_id": 202,
        }
        inbox_path = os.path.join(self.tmpdir.name, "inbox", f"{req_id}.json")
        with open(inbox_path, "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)

        bot = SimpleNamespace(edit_message_text=AsyncMock(), send_message=AsyncMock())
        app = SimpleNamespace(bot=bot)

        with patch.object(self.main, "extract_intent", new=AsyncMock()) as llm_mock, \
             patch.object(self.main, "_process_queued", new=AsyncMock()) as proc_mock:
            asyncio.run(self.main.process_queue_once(app, now=2000.0))

        llm_mock.assert_not_awaited()
        proc_mock.assert_not_awaited()
        bot.edit_message_text.assert_awaited_once()
        self.assertFalse(os.path.exists(inbox_path))
        self.assertTrue(
            os.path.exists(os.path.join(self.tmpdir.name, "done", f"{req_id}.timeout.json"))
        )

    def test_outbox_response_processed_and_archived_separately(self):
        req_id = "req-ok-1"
        req = {
            "id": req_id,
            "chat_id": 8733543622,
            "query": "신나는 댄스곡 2곡",
            "created_at": 1000.0,
            "status_message_id": 303,
        }
        outbox = {"intent": {"mood": "신남", "genre_fixed": "댄스", "count": 2}}
        with open(os.path.join(self.tmpdir.name, "inbox", f"{req_id}.json"), "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)
        with open(os.path.join(self.tmpdir.name, "outbox", f"{req_id}.json"), "w", encoding="utf-8") as f:
            json.dump(outbox, f, ensure_ascii=False)

        app = SimpleNamespace(bot=SimpleNamespace())
        with patch.object(self.main, "_process_queued", new=AsyncMock()) as proc_mock, \
             patch.object(self.main, "extract_intent", new=AsyncMock()) as llm_mock:
            asyncio.run(self.main.process_queue_once(app, now=1010.0))

        llm_mock.assert_not_awaited()
        proc_mock.assert_awaited_once_with(app, req, outbox["intent"])
        self.assertTrue(
            os.path.exists(os.path.join(self.tmpdir.name, "done", f"{req_id}.inbox.json"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.tmpdir.name, "done", f"{req_id}.outbox.json"))
        )

    def test_partial_outbox_json_waits_before_timeout(self):
        req_id = "req-partial-1"
        req = {
            "id": req_id,
            "chat_id": 8733543622,
            "query": "멜론 인기곡",
            "created_at": 1000.0,
            "status_message_id": 404,
        }
        inbox_path = os.path.join(self.tmpdir.name, "inbox", f"{req_id}.json")
        outbox_path = os.path.join(self.tmpdir.name, "outbox", f"{req_id}.json")
        with open(inbox_path, "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)
        with open(outbox_path, "w", encoding="utf-8") as f:
            f.write('{"intent": ')

        app = SimpleNamespace(bot=SimpleNamespace(edit_message_text=AsyncMock()))
        with patch.object(self.main, "_process_queued", new=AsyncMock()) as proc_mock:
            asyncio.run(self.main.process_queue_once(app, now=1010.0))

        proc_mock.assert_not_awaited()
        self.assertTrue(os.path.exists(inbox_path))
        self.assertTrue(os.path.exists(outbox_path))

    def test_export_vocabulary_populates_directories_from_path(self):
        self.main.export_vocabulary()
        vocab_path = os.path.join(self.tmpdir.name, "vocabulary.json")
        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        self.assertEqual(vocab["directory"], ["melon_top100", "잡다한"])
        self.assertIn("신남", vocab["mood"])
        self.assertNotIn("미상", vocab["mood"])

    def test_normalize_intent_preserves_pure_metadata_intent_without_injecting_keyword(self):
        normalized = self.main.normalize_intent(
            {"mood": "잔잔함", "era": "1990년대", "count": 3},
            "90년대 잔잔한 노래 3곡",
        )
        self.assertEqual(
            normalized,
            {"mood": "잔잔함", "era": "1990년대", "count": 3},
        )
        self.assertNotIn("keyword", normalized)


if __name__ == "__main__":
    unittest.main()
