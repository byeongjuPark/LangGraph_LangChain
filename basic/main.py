# main.py
import os
from langchain.messages import HumanMessage
from graph import create_agent

def main():
    # 에이전트 생성
    agent = create_agent()
    
    # 사용자 메시지 생성
    messages = [HumanMessage(content="3과 4를 더해줘")]
    
    # 에이전트 실행
    response = agent.invoke({"messages": messages})
    
    # 결과 출력
    final_message = response['messages'][-1]
    
    # 텍스트 추출 (LangChain 버전 및 모델 응답 형태에 따라 안전하게 처리)
    if isinstance(final_message.content, list):
        print(final_message.content[-1].get('text', ''))
    else:
        print(final_message.content)

if __name__ == "__main__":
    main()