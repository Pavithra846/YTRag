from pathlib import Path

from src.chat_service import ChatService


def test_uploading_same_file_twice_indexes_it_once(tmp_path, monkeypatch):
    service = ChatService(storage_dir=str(tmp_path / "chat_data"))
    chat_id = service.create_chat()
    source_file = tmp_path / "notes.txt"
    source_file.write_text("same document content", encoding="utf-8")
    indexed_documents = []
    loaded_files = []

    def fake_load_documents(files):
        loaded_files.extend(files)
        return ["fake document"]

    def fake_add_documents(upload_chat_id, documents):
        indexed_documents.extend(documents)

    monkeypatch.setattr("src.chat_service.Load_all_documents", fake_load_documents)
    monkeypatch.setattr(service, "add_documents", fake_add_documents)

    first_count = service.upload_documents(chat_id, [(source_file, "notes.txt")])
    duplicate_count = service.upload_documents(
        chat_id, [(source_file, "renamed-copy.txt")]
    )

    assert first_count == 1
    assert duplicate_count == 0
    assert len(loaded_files) == 1
    assert indexed_documents == ["fake document"]