# graph.py
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END

from state import MessagesState
from tools import tools, tools_by_name

# 환경변수 로드
# 키는 .env 파일에 작성 ( GEMINI_API_KEY = XXX )
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# AI 모델 정의 
model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    api_key=api_key 
)

# 모델과 tool을 결합
model_with_tools = model.bind_tools(tools)

def llm_call(state: MessagesState):
    sys_msg = [SystemMessage(content='당신은 사칙연산을 하는 유능한 Agent입니다.')]
    response = model_with_tools.invoke(sys_msg + state["messages"])
    return {
        'messages': [response],
        'llm_calls': state.get('llm_calls', 0) + 1
    }


def tool_node(state: MessagesState):
    result = []
    # 가장 마지막 메시지(LLM의 응답)에서 도구 호출 정보 추출
    for tool_call in state['messages'][-1].tool_calls:
        tool = tools_by_name[tool_call['name']]
        tool_result = tool.invoke(tool_call['args'])
        result.append(ToolMessage(content=tool_result, tool_call_id=tool_call['id']))
    return {'messages': result}

def should_continue(state: MessagesState):
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return 'tool_node'
    else:
        return END

def create_agent():
    """그래프를 연결, 컴파일된 에이전트 반환."""
    agent_builder = StateGraph(MessagesState)

    agent_builder.add_node('llm_call', llm_call)
    agent_builder.add_node('tool_node', tool_node)

    agent_builder.add_edge(START, 'llm_call')
    agent_builder.add_edge('tool_node', 'llm_call')

    agent_builder.add_conditional_edges(
        'llm_call',
        should_continue,
        [END, 'tool_node']
    )

    return agent_builder.compile()