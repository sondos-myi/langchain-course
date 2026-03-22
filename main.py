from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """
    Schema for a source used by the agent
    """
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """
    Schema for Agent's response with answer and sources
    """
    answer:str = Field(description="The Agent's answer to query")
    sources:List = Field(default_factory=list,description="List of sources used to generate the answer")

llm = ChatOpenAI()
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools,response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    response = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Give me the current 3 top tier S for top lane champions in league of legends game"
                )
            ]
        }
    )
    print(response)


if __name__ == "__main__":
    main()
