from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import os, json, requests
from dotenv import load_dotenv
from openai import OpenAI
from clients.chroma import book_collection, profile_collection
import re

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

router = APIRouter()
user_histories: dict[str, list[dict]] = {}


class ChatRequest(BaseModel):
    user_id: str
    user_name: str
    message: str


def _get_booksnap_api_base_url() -> str:
    return os.getenv("BOOKSNAP_API_BASE_URL", "http://localhost:8080").rstrip("/")


def _init_user_history(req: ChatRequest) -> None:
    if req.user_id not in user_histories:
        user_histories[req.user_id] = [{
            "role": "system",
            "content": f"너는 친절하고 유쾌한 성격의 챗봇 Bookie야. 사용자의 이름은 '{req.user_name}'이고, 책 추천이 필요한 경우에만 추천을 해줘. 그렇지 않으면 일상 대화처럼 응답해줘."
        }]


def _append_user_message(req: ChatRequest) -> None:
    user_histories[req.user_id].append({"role": "user", "content": req.message})


def _create_chat_completion(messages: list[dict]) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
    )
    return response.choices[0].message.content


def _build_error_result(message: str) -> dict:
    return {
        "message": message,
        "books": []
    }


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _prepare_chat_context(req: ChatRequest) -> tuple[list[dict], list[dict]]:
    profile = profile_collection.get(ids=[req.user_id], include=["embeddings"])

    intent_prompt = f"""
    다음 사용자의 입력이 책과 관련된 대화인지 판단해주세요.
    질문이 책을 직접 추천해달라는 명확한 요청이 아니어도,
    책, 독서, 작가, 장르 등에 대해 언급하거나 관심을 보이면 'yes'라고 답해주세요.

    반드시 'yes' 또는 'no'로만 응답해야 합니다.

    입력: "{req.message}"
    """

    intent_check = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "너는 입력이 책 관련인지 판단하는 판단기야. 반드시 yes 또는 no로만 대답해."},
            {"role": "user", "content": intent_prompt},
        ],
    )

    is_book_related = intent_check.choices[0].message.content.strip().lower() == "yes"
    print("📌 책 관련 여부 판단 응답:", is_book_related)

    if not is_book_related:
        return user_histories[req.user_id], []

    if not profile or len(profile["embeddings"]) == 0:
        print("📌 임베딩 없음:")
        spring_res = requests.get(
            f"{_get_booksnap_api_base_url()}/api/booksnap/reviews",
            params={"page": 0, "size": 2, "sort": "trend"}
        )
        if spring_res.status_code != 200:
            raise ValueError("리뷰가 부족하고 인기 도서를 불러오지 못했어요 😢")

        try:
            books_raw = spring_res.json().get("data", {}).get("booksnapPreview", [])[:2]
        except Exception as e:
            print("🔥 spring 응답 처리 중 에러:", e)
            raise ValueError("인기 도서를 불러오는 중 문제가 발생했어요 😢")

        book_cards = []
        for b in books_raw:
            info = b["bookInfo"]
            book_cards.append({
                "title": info.get("title"),
                "bookId": info.get("bookId"),
                "bookImageUrl": info.get("bookImageUrl")
            })

        book_titles = [book["title"] for book in book_cards]
        prompt = f"""사용자의 입력: "{req.message}"

현재 이 사용자에 대한 리뷰 데이터가 없어, 독서 성향을 파악할 수 없습니다.
입력이 책 추천이라면 아래 인기 도서 중에서 자연스럽게 추천해줘.
그렇지 않으면 따뜻하게 대답해줘.

도서 목록: {book_titles}
"""

        user_histories[req.user_id].append({"role": "user", "content": prompt})
        return user_histories[req.user_id], book_cards

    user_vector = profile["embeddings"][0]
    print("📌 임베딩 있음")
    embedding_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=req.message
    )
    question_vector = embedding_response.data[0].embedding
    combined_vector = [(u + q) / 2 for u, q in zip(user_vector, question_vector)]

    results = book_collection.query(
        query_embeddings=[combined_vector],
        n_results=10,
        include=["metadatas"]
    )

    candidates = results["metadatas"][0]

    simplified_candidates = [
        {"title": c.get("title", ""), "description": c.get("description", "")}
        for c in candidates
    ]

    rerank_prompt = f"""
다음은 추천 후보 도서 목록입니다:

{json.dumps(simplified_candidates, ensure_ascii=False, indent=2)}

사용자의 질문은 "{req.message}"입니다.
가장 적절한 책 2권의 **제목만** JSON 문자열 배열로 응답해주세요.
예시: ["책제목1", "책제목2"]
"""

    rerank_response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "너는 의미 기반으로 책을 다시 정렬해주는 reranker야. JSON 배열만 응답해."},
            {"role": "user", "content": rerank_prompt},
        ],
    )
    response_text = rerank_response.choices[0].message.content.strip()
    response_text = re.sub(r"```json|```", "", response_text).strip()
    print("📌 rerank 텍스트:", response_text)

    if not response_text:
        raise ValueError("GPT가 도서 재정렬 응답을 반환하지 않았습니다.")

    parsed = json.loads(response_text)

    if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
        top_titles = parsed
    elif isinstance(parsed, list) and all(isinstance(x, dict) and "title" in x for x in parsed):
        top_titles = [x["title"] for x in parsed]
    else:
        raise ValueError("GPT 응답 형식이 예상과 달라요 😢")

    top_books = [book for book in candidates if book.get("title") in top_titles]
    print(top_books)

    if not top_books:
        return [], []

    final_prompt = f"""
    사용자가 책 추천을 요청했고, 다음 두 권의 도서가 선택되었습니다.

    1. {top_books[0]["title"]}: {top_books[0]["description"]}
    2. {top_books[1]["title"]}: {top_books[1]["description"]}

    각 책을 따뜻하고 자연스럽게 소개해줘.
    책 제목과 설명만 담긴 길지 않은 추천 멘트로 마무리해줘.
    링크나 이미지도 포함하지 마.
    """

    user_histories[req.user_id].append({"role": "user", "content": final_prompt})

    book_cards = [
        {
            "title": book.get("title"),
            "bookId": book.get("bookId"),
            "bookImageUrl": book.get("bookImageUrl"),
        }
        for book in top_books
    ]
    return user_histories[req.user_id], book_cards


@router.post("/chat")
async def chat(req: ChatRequest):
    _init_user_history(req)
    _append_user_message(req)

    try:
        messages, book_cards = _prepare_chat_context(req)
    except ValueError as e:
        return _build_error_result(str(e))

    if not messages:
        return _build_error_result("추천할 책이 부족해요. 다른 질문을 해보실래요? 😊")

    reply = _create_chat_completion(messages)
    user_histories[req.user_id].append({"role": "assistant", "content": reply})
    return {
        "message": reply,
        "books": book_cards
    }


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    _init_user_history(req)
    _append_user_message(req)

    def event_generator():
        try:
            messages, book_cards = _prepare_chat_context(req)
        except ValueError as e:
            result = _build_error_result(str(e))
            yield _sse_event("error", result)
            yield _sse_event("done", result)
            return

        if not messages:
            result = _build_error_result("추천할 책이 부족해요. 다른 질문을 해보실래요? 😊")
            yield _sse_event("error", result)
            yield _sse_event("done", result)
            return

        reply = ""
        stream = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue
            reply += delta
            yield _sse_event("chunk", {"content": delta})

        user_histories[req.user_id].append({"role": "assistant", "content": reply})
        yield _sse_event("done", {"message": reply, "books": book_cards})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
