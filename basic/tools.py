# tools.py
from langchain.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`."""
    return a + b

@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`."""
    return a / b

# 도구 목록 및 이름으로 도구를 찾는 딕셔너리
tools = [multiply, add, divide]
tools_by_name = {tool.name: tool for tool in tools}