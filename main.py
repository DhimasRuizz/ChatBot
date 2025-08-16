from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from vector import vector_store, retriever


model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering question about mental health problem, related to people with anxiety, depression, and other mental health issues..

Here are some relevant text: {text}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    question = input("Enter your question about mental health: ")
    print("\n""Processing your question...\n")
    if question == "q" :
        break
    text = retriever.invoke(question)
    result = chain.invoke({"text": text, "question": question})
    print(result)