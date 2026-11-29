from pathlib import Path
from contextlib import ExitStack

def test_upload_docs_newChat(client, new_chat_id):
    """Test uploading an existing real PDF."""

    pdf_paths = [
     Path(r"D:\MCA\OS\New folder\GE3451-Environmental-Sciences-and-Sustainability-Apr-May-2023-Question-Paper-Download.pdf"),
     # Path(r"D:\MCA\OS\New folder\second_file.pdf"),
     ]   

    with ExitStack() as stack:
        files_payload = []

        for pdf_path in pdf_paths:
            # Opens each file and ensures it closes automatically when the 'with' block ends
            file_obj = stack.enter_context(pdf_path.open("rb"))
            files_payload.append(("files", (pdf_path.name, file_obj, "application/pdf")))

        response = client.post(
            f"/chats/{new_chat_id}/documents",
            files=files_payload
        )

    assert response.status_code == 200

    data = response.json()

    assert data["chat_id"] == new_chat_id
    assert data["message"]
    assert data["indexed_files"] >0
    


def test_upload_docs_existingChat(client, existing_chat_id):
    """Test uploading an existing real PDF."""

    pdf_paths = [
     Path(r"D:\MCA\OS\New folder\GE3451-Environmental-Sciences-and-Sustainability-Apr-May-2023-Question-Paper-Download.pdf"),
     # Path(r"D:\MCA\OS\New folder\second_file.pdf"),
     ]   

    with ExitStack() as stack:
        files_payload = []

        for pdf_path in pdf_paths:
            # Opens each file and ensures it closes automatically when the 'with' block ends
            file_obj = stack.enter_context(pdf_path.open("rb"))
            files_payload.append(("files", (pdf_path.name, file_obj, "application/pdf")))

        response = client.post(
            f"/chats/{existing_chat_id}/documents",
            files=files_payload
        )

    assert response.status_code == 200

    data = response.json()

    assert data["chat_id"] == existing_chat_id
    assert data["message"]
    assert data["indexed_files"] == 0


