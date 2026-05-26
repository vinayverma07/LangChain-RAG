from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template='Write a summary for the following topic - \n {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

loader = PyPDFLoader('dl-curriculum.pdf')

docs = loader.load()

print(docs)
print(type(docs))

docs = loader.load()

print(type(docs))

print(len(docs))

print(docs[1].page_content)

print(docs[1].metadata)

chain = prompt | model | parser

result = chain.invoke({'topic':docs[0].page_content})

print(result)