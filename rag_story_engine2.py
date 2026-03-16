import json
import os
import random
from operator import itemgetter

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# =======================================================
# 1. 설정 및 데이터 로드
# =======================================================
API_KEY_STRING = "your-api-key"
os.environ['OPENAI_API_KEY'] = API_KEY_STRING

# --- RAG 사용 여부 스위치 ---
# True: RAG (카드 검색) 사용
# False: RAG 끄고 순수 LLM만 사용 (Baseline)
USE_RAG = True
# -------------------------

if not API_KEY_STRING or not API_KEY_STRING.startswith("sk-") or len(API_KEY_STRING) < 50:
    print("FATAL ERROR: API 키가 유효하지 않거나 설정되지 않았습니다.")
    exit(1)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def load_cards_as_docs(path):
    docs = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                card = json.loads(line)
                doc = Document(page_content=card.pop('text', ''), metadata=card)
                docs.append(doc)
        print(f"--- [DEBUG] Loaded {len(docs)} cards to LangChain Documents ---")
        return docs
    except FileNotFoundError:
        print(f"FATAL ERROR: {path} 파일을 찾을 수 없습니다.");
        exit(1)


# RAG를 사용할 경우에만 카드 로드 및 벡터스토어 초기화
vectorstore = None
cards_as_docs = []
if USE_RAG:
    cards_as_docs = load_cards_as_docs("data/cards.jsonl")
    if cards_as_docs:
        vectorstore = FAISS.from_documents(cards_as_docs, embeddings)
        print(f"--- [DEBUG] LangChain FAISS VectorStore initialized ---")
else:
    print("--- [INFO] USE_RAG is set to False. Skipping card loading and FAISS initialization. ---")


# =======================================================
# 2. RAG 시스템 (RAG 스위치 적용)
# =======================================================

def retrieve_and_filter_docs(query: str, filters: dict, k: int = 20) -> list:
    """
    RAG 스위치가 켜져 있을 때만 문서를 검색하고 필터링합니다.
    """
    # RAG 꺼져있으면 빈 리스트 반환
    if not USE_RAG or vectorstore is None:
        print("--- [DEBUG] RAG is disabled. Returning no documents. ---")
        return []

    retriever = vectorstore.as_retriever(search_kwargs={'k': k})
    docs = retriever.invoke(query)
    
    filtered_docs = []
    for doc in docs:
        match = True
        for key, value in filters.items():
            if doc.metadata.get(key) != value:
                match = False
                break
        if match:
            filtered_docs.append(doc)
    
    print(f"--- [DEBUG] Retrieved {len(docs)} docs, manually filtered down to {len(filtered_docs)} docs ---")
    
    if not filtered_docs:
        print(f"--- [WARN] Filter failed. Returning best-effort docs. ---")
        return docs[:3]
        
    return filtered_docs[:5]

def format_docs(docs: list) -> str:
    # RAG 꺼져있거나 결과 없으면 기본 메시지 반환
    if not USE_RAG or not docs:
        return "[[힌트 없음]]\n자유롭게 상상하여 이야기를 만들어주세요."
    return "\n\n".join(f"[[{doc.metadata.get('type', '').upper()} 힌트]]\n{doc.page_content}" for doc in docs)

# 각 단계별 프롬프트 템플릿 (이전과 동일)
PROMPT_TEMPLATES = {
    "발단": """당신은 세계 최고의 아동용 동화 작가입니다. 아이들에게 상냥하고 따뜻한 존댓말(~했어요, ~랍니다)을 사용해야 합니다.
[과업] '힌트 카드'와 '주인공 정보'를 바탕으로, 동화의 '발단' 부분을 창작해주세요.
[규칙]
1. 5~6문장으로 장면을 생생하게 묘사하되, 마지막 문장은 주인공의 다음 행동을 묻는 질문(예: ~해볼까요?, ~어떻게 할까요?)으로 끝내주세요.
2. 이야기 끝에 다음에 이어질 선택지 3개를 제시하세요.
3. 아래 '선택지 생성 규칙'을 반드시 준수하세요.
[선택지 생성 규칙]
- 선택지는 항상 긍정적이고, 이야기를 앞으로 나아가게 하는 행동이어야 합니다. ('도망친다' 같은 부정적인 선택지 금지)
- 세 개의 선택지는 명확히 구분되어야 합니다. (표현만 다르고 행동이 같은 선택지 금지)
- 선택지는 완전한 문장이 아니라, '마법의 검'이나 '신비로운 동굴'처럼 짧은 사물이나 대상이어도 좋습니다.

[힌트 카드]\n{context}\n[주인공 정보]\n{character}\n[응답 JSON 형식]\n{{"story_text": "...", "options": ["...", "...", "..."]}}""",
    "전개": """당신은 세계 최고의 아동용 동화 작가입니다. 아이들에게 상냥하고 따뜻한 존댓말(~했어요, ~랍니다)을 사용해야 합니다.
[과업] '사용자의 선택'을 존중하여, 주인공이 모험을 펼치는 동화의 '전개' 부분을 창작해주세요.
[규칙]
1. 5~6문장으로 다음에 벌어질 단 하나의 사건에만 집중하여 생생하게 묘사하되, 마지막 문장은 주인공의 다음 행동을 묻는 질문(예: ~해볼까요?, ~어떻게 할까요?)으로 끝내주세요.
2. 이야기 끝에 다음에 이어질 선택지 3개를 제시하세요.
3. 아래 '선택지 생성 규칙'을 반드시 준수하세요.
[선택지 생성 규칙]
- 선택지는 항상 긍정적이고, 이야기를 앞으로 나아가게 하는 행동이어야 합니다. ('도망친다' 같은 부정적인 선택지 금지)
- 세 개의 선택지는 명확히 구분되어야 합니다. (표현만 다르고 행동이 같은 선택지 금지)
- 선택지는 완전한 문장이 아니라, '마법의 검'이나 '신비로운 동굴'처럼 짧은 사물이나 대상이어도 좋습니다.

[힌트 카드]\n{context}\n[주인공 정보]\n{character}\n[이전 줄거리]\n{previous_story}\n[사용자의 선택]\n"{choice}"\n[응답 JSON 형식]\n{{"story_text": "...", "options": ["...", "...", "..."]}}""",
    "위기": """당신은 세계 최고의 아동용 동화 작가입니다. 아이들에게 상냥하고 따뜻한 존댓말(~했어요, ~랍니다)을 사용해야 합니다.
[과업] '사용자의 선택' 이후, 주인공이 해결하기 어려운 '위기'에 빠지는 장면을 창작해주세요.
[규칙]
1. 5~6문장으로 다음에 벌어질 단 하나의 사건에만 집중하여 긴장감 있게 묘사하되, 마지막 문장은 주인공의 다음 행동을 묻는 질문(예: ~해볼까요?, ~어떻게 할까요?)으로 끝내주세요.
2. 이야기 끝에 다음에 이어질 선택지 3개를 제시하세요.
3. 아래 '선택지 생성 규칙'을 반드시 준수하세요.
[선택지 생성 규칙]
- 선택지는 항상 긍정적이고, 이야기를 앞으로 나아가게 하는 행동이어야 합니다. ('도망친다' 같은 부정적인 선택지 금지)
- 세 개의 선택지는 명확히 구분되어야 합니다. (표현만 다르고 행동이 같은 선택지 금지)
- 선택지는 완전한 문장이 아니라, '마법의 검'이나 '신비로운 동굴'처럼 짧은 사물이나 대상이어도 좋습니다.

[힌트 카드]\n{context}\n[주인공 정보]\n{character}\n[이전 줄거리]\n{previous_story}\n[사용자의 선택]\n"{choice}"\n[응답 JSON 형식]\n{{"story_text": "...", "options": ["...", "...", "..."]}}""",
    "절정": """당신은 세계 최고의 아동용 동화 작가입니다. 아이들에게 상냥하고 따뜻한 존댓말(~했어요, ~랍니다)을 사용해야 합니다.
[과업] '사용자의 선택'을 따라, 주인공이 '위기'를 극복하는 동화의 '절정' 부분을 창작해주세요.
[규칙]
1. 5~6문장으로 다음에 벌어질 단 하나의 사건에만 집중하여 감동적으로 묘사하되, 마지막 문장은 주인공의 다음 행동을 묻는 질문(예: ~해볼까요?, ~어떻게 할까요?)으로 끝내주세요.
2. 이야기 끝에 다음에 이어질 선택지 3개를 제시하세요.
3. 아래 '선택지 생성 규칙'을 반드시 준수하세요.
[선택지 생성 규칙]
- 선택지는 항상 긍정적이고, 이야기를 앞으로 나아가게 하는 행동이어야 합니다. ('도망친다' 같은 부정적인 선택지 금지)
- 세 개의 선택지는 명확히 구분되어야 합니다. (표현만 다르고 행동이 같은 선택지 금지)
- 선택지는 완전한 문장이 아니라, '마법의 검'이나 '신비로운 동굴'처럼 짧은 사물이나 대상이어도 좋습니다.

[힌트 카드]\n{context}\n[주인공 정보]\n{character}\n[이전 줄거리]\n{previous_story}\n[사용자의 선택]\n"{choice}"\n[응답 JSON 형식]\n{{"story_text": "...", "options": ["...", "...", "..."]}}""",
    "결말": """당신은 세계 최고의 아동용 동화 작가입니다. 아이들에게 상냥하고 따뜻한 존댓말(~했어요, ~랍니다)을 사용해야 합니다.
[과업] 모든 사건을 마무리하고, 주인공이 얻은 교훈을 따뜻하게 전달하는 동화의 '결말'을 5~6문장으로 창작해주세요. 선택지는 제시하지 마세요.
[힌트 카드]\n{context}\n[주인공 정보]\n{character}\n[전체 줄거리]\n{full_story}"""
}

# =======================================================
# 3. 메인 실행 로직
# =======================================================
if __name__ == "__main__":
    try:
        with open("data/inputs.jsonl", "r", encoding="utf-8") as f:
            ex = json.loads(next(f))
        char, genre, place = ex["character"], ex["genre"], ex["place"]
    except Exception as e:
        print(f"FATAL ERROR: data/inputs.jsonl 로드 실패: {e}");
        exit(1)

    full_story_parts = []
    choices_made = []
    
    story_arc = ["발단", "전개", "위기", "절정"]
    previous_story = "없음"
    chosen_option = f"{genre} {place}에서 이야기가 시작된다."

    for stage in story_arc:
        print("=" * 60 + f"\n=== {stage} 생성 ({'RAG ON' if USE_RAG else 'RAG OFF - Baseline'}) ===\n" + "=" * 60) # RAG 상태 표시 추가
        
        query, filters = "", {}
        if stage == "발단":
            query = f"{genre} {place} {stage}"
            filters = {'type': 'plot', 'genre': genre, 'stage': 'intro'}
        elif stage == "전개":
            query = chosen_option
            filters = {'type': 'emotion_branch'}
        elif stage in ["위기", "절정"]:
            arc_stage = "crisis" if stage == "위기" else "climax"
            query = chosen_option
            filters = {'type': 'arc', 'genre': genre, 'stage': arc_stage}
        
        # RAG 스위치에 따라 문서 검색 또는 빈 리스트 반환
        docs = retrieve_and_filter_docs(query, filters) if USE_RAG else []
        context = format_docs(docs) # format_docs 함수는 RAG OFF 상태를 자동으로 처리함

        prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATES[stage])
        
        # 발단, 전개, 위기, 절정은 JSON 파서 사용
        chain = prompt | llm | JsonOutputParser()

        result = chain.invoke({
            "context": context,
            "character": char,
            "previous_story": previous_story,
            "choice": chosen_option
        })

        story_segment = result.get("story_text", "")
        options = result.get("options", [])
        
        full_story_parts.append(story_segment)
        previous_story = "\n\n".join(full_story_parts)
        print("--- 📖 이야기 ---\n" + story_segment + "\n")

        if not options or stage == "절정":
            if options:
                chosen_option = random.choice(options)
                choices_made.append(chosen_option)
                print(f"다음 선택지 {len(options)}개가 나타났습니다:")
                for i, opt in enumerate(options): print(f"  {i + 1}. {opt}")
                print(f"\n[➡️ 마지막 선택] '{chosen_option}'\n")
            break
        
        print(f"다음 선택지 {len(options)}개가 나타났습니다:")
        for i, opt in enumerate(options): print(f"  {i + 1}. {opt}")
        
        chosen_option = random.choice(options)
        choices_made.append(chosen_option)
        print(f"\n[➡️ 선택] '{chosen_option}'\n")

    # --- 결말 생성 ---
    print("=" * 60 + f"\n=== 결말 생성 ({'RAG ON' if USE_RAG else 'RAG OFF - Baseline'}) ===\n" + "=" * 60) # RAG 상태 표시 추가
    
    # RAG 스위치에 따라 문서 검색 또는 빈 리스트 반환
    end_docs = retrieve_and_filter_docs(f"{genre} {place} 결말", {'type': 'plot', 'genre': genre, 'stage': 'end'}) if USE_RAG else []
    end_context = format_docs(end_docs)
    end_prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATES["결말"])
    conclusion_chain = end_prompt | llm | StrOutputParser()
    
    final_story = conclusion_chain.invoke({
        "context": end_context,
        "character": char,
        "full_story": "\n\n".join(full_story_parts)
    })
    full_story_parts.append(final_story)
    print("--- 📖 이야기 ---\n" + final_story + "\n")
    
    # --- 최종 스크립트 출력 ---
    print("=" * 60 + "\n🎉 동화 한 편이 완성되었습니다! 🎉\n" + "=" * 60)
    print("\n--- 전체 동화 스크립트 ---\n")
    
    script = []
    for i, part in enumerate(full_story_parts):
        script.append(part)
        if i < len(choices_made):
            script.append(f"\n[아이가 '{choices_made[i]}' (을)를 선택했습니다.]\n")

    print("\n".join(script))