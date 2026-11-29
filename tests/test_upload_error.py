def test_upload_unsupported_file(client, new_chat_id):

    response = client.post(
        f"/chats/{new_chat_id}/documents",
        files=[
            ("files", ("test.exe", b"invalid", "application/octet-stream"))
        ]
    )

    assert response.status_code == 200
    assert response.json.data["message"] == "No new files to upload."