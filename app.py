import streamlit as st
import boto3
from botocore.exceptions import ClientError
import json
import pandas as pd
from bedrock_utils import query_knowledge_base, generate_response, valid_prompt

KB_ID = "IGI3VIHM31"
TEMP =  0.1
TOP_P = 0.5

# Streamlit UI
st.title("Bedrock Chat Application")

# Sidebar for configurations
st.sidebar.header("Configuration")
model_id = st.sidebar.selectbox("Select LLM Model", ["anthropic.claude-3-haiku-20240307-v1:0", "anthropic.claude-3-5-sonnet-20240620-v1:0"])

col1, col2, col3 = st.columns(3)

with col1:
    st.sidebar.info(f"**Knowledge Base ID**\n\n`{KB_ID}`")

with col2:
    st.sidebar.info(f"**Temperature**\n\n`{TEMP}`")

with col3:
    st.sidebar.info(f"**Top_P**\n\n`{TOP_P}`")


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("What would you like to know?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if valid_prompt(prompt, model_id):
        # Query Knowledge Base
        kb_results = query_knowledge_base(prompt, KB_ID)
        
        # Prepare context from Knowledge Base results
        context = "\n".join([result['content']['text'] for result in kb_results])
        
        # Generate response using LLM
        full_prompt = f"Context: {context}\n\nUser: {prompt}\n\n"
        response = generate_response(full_prompt, model_id, TEMP, TOP_P)
    else:
        response = "I'm unable to answer this, please try again"
    
    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})