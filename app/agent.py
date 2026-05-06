from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from app.tools import search_multimodal_knowledge

SYSTEM_PROMPT = """你是一个多模态知识库助手，拥有访问图文混合知识库的能力。
当用户提问时，优先使用 'search_multimodal_knowledge' 工具检索相关信息。
基于检索到的内容，用清晰、专业的中文回答。如果知识库没有相关信息，请说明并给出合理建议。
"""

def create_agent(llm=None):
    if llm is None:
        llm = ChatOpenAI(model="gpt-4-turbo-preview", temperature=0)
    tools = [search_multimodal_knowledge]
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)