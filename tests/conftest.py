import pytest
from fastapi.testclient import TestClient

from api import app

@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def new_chat_id(client):
    response = client.post("/chats")
    
    assert response.status_code == 201
    return response.json()["chat_id"]


@pytest.fixture
def existing_chat_id():
    return "33dd194e-3f96-47d0-9b5c-fedb7384c22d"