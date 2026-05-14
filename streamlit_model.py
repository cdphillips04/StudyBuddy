from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
import random
import streamlit as st

# before running: Ollama MUST be running on your computer!

# cache so this doesn't need to be run more than once
@st.cache_resource
def load():
    embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
    # loads the local copy made from read_pdf.py
    db = FAISS.load_local('vectorstore', embeddings, allow_dangerous_deserialization=True)
    docs = list(db.docstore._dict.values())
    
    model = OllamaLLM(
        model = "llama3:8b"
    )

    return db, docs, model
    
db, docs, model = load()

# makes a random question, and uses random.choice to ensure question is actually random 
def randomize(docs, prompt, model):
    random_section = random.choice(docs)
    formatted = prompt.format(context = random_section.page_content)
    questions = model.invoke(formatted)
    return questions

# will generate a question related to the given topic
def specific_topics(topics, db, prompt, model):
    retriever = db.as_retriever(search_kwargs = {'k':6})
    docs = retriever.invoke(topics)
    # makes a string out of the document list
    context = "\n\n".join(doc.page_content for doc in docs)
    formatted = prompt.format(context = context)
    questions = model.invoke(formatted)
    return questions
    
# model's prompt
prompt = PromptTemplate.from_template(
    """
    You are a quiz generator for a computer network systems textbook. 
    Read the provided passage and create one multiple choice practice question that would be good to put on a college-level exam. Ask conceptual questions to test the user's understanding, not memorization.

    Rules for question wording:
    - Do not ask questions about specific scenarios, people, or examples in the text
    - Ask about general concepts
    
    Rules for answer choices:
    - Never accidentally swap the definitions of concepts in the answer options
    - Confirm that correct definitions are placed under the correct answer labels
    - Make sure incorrect choices are plausibly but clearly wrong
    - Do not include mathematical expressions or symbols in answer options

    Rules for explanations:
    - Do not reference the passage, citations, authors, academic papers, or the text. 
    - Explanations should not be direct quotes of the text, but instead should teach the concept.
    - Never use phrases like "According to the passage" or "The passage states"

    Respond in this format, do not output any additional text, and always leave a blank line in between each answer option:
    Question: ...
    
    A) ...
    
    B) ...
    
    C) ...
    
    D) ...
    
    Answer: [correct letter only]
    
    Explanation: ...

    Passage: {context}
    """
)

# title of tab and the tab icon, wide makes content display across the whole page instead of a fraction of it
st.set_page_config(page_title = 'Study Buddy', page_icon = '🧠', layout = 'wide')
# title of page displayed at top
st.title('Network Systems Study Buddy 📚🌐')
# random and topic-specific buttons
mode = st.radio("Select mode:", ["Random", "Topic-specific"])

# for the answer expander - used to close the expander after each question
if 'expander_open' not in st.session_state:
    st.session_state['expander_open'] = 0

# controls the answer expander - want it closed each time a new question/answer is generated
def close_expander():
    st.session_state['expander_open'] += 1

# if user wants a specific topic, they enter it into the text box
if mode == "Topic-specific":
    topic = st.text_input("Enter a topic:")
else:
    topic = None

# will close the expander when button is clicked to hide answer
# calls correct function for question type
if st.button("Generate New Question", on_click = close_expander):
    with st.spinner("Generating question..."):
        if mode == "Topic-specific" and topic:
            response = specific_topics(topic, db, prompt, model)
        else:
            response = randomize(docs, prompt, model)
    
    st.session_state.question = response

# the model generates a whole paragrapgh, but the answer section needs to be hidden in the dropdown
# split the paragraph on the Answer section. The question part is written first, with answer part written under the expander
if "question" in st.session_state:
    splits = st.session_state.question.split('Answer:')
    q = splits[0]
    a = splits[1] 
    st.write(q)
    with st.expander('Answer:', expanded = False, key = f"expander_{st.session_state['expander_open']}", icon = '💡'):
        st.write(a)
