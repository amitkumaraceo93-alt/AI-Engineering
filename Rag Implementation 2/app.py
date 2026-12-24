import streamlit as st
from chat import get_rag_response

# Page configuration
st.set_page_config(
    page_title="Healthcare AI Assistant",
    page_icon="🏥"
)

st.title("🏥 Healthcare AI Assistant")

st.write("Ask questions about Diabetes and High Blood Pressure")

st.info("For educational purposes only. Not medical advice.")


# Step 1: Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Step 2: Display previous conversations
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Step 3: Take user input
user_input = st.chat_input("Ask your healthcare question...")


if user_input:

    # Step 4: Store user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Display user question
    with st.chat_message("user"):
        st.write(user_input)


    # Step 5: Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Generating response..."):
            try:
                response = get_rag_response(user_input)
            except Exception:
                response = None
                st.error("Unable to generate an answer. Check the terminal for details.")
                raise

        st.write(response)


    # Step 6: Store AI response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })


# Step 7: Clear conversation button
if st.sidebar.button("Clear Chat History"):
    st.session_state.messages = []
    st.rerun()