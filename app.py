
import streamlit as st
import uuid
from rag_pipeline import docu_chat

st.set_page_config(
    page_title="HR Assistant",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Zyro Dynamics HR Assistant")
st.caption("Ask questions about HR policies and employee information.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get user input
question = st.chat_input("Ask your HR question...")

if question:

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Searching HR documents..."):

            try:
                result = docu_chat(
                    question,
                    thread_id=st.session_state.thread_id
                )

                answer = result["answer"]

                st.markdown(answer)

                # Display source documents
                if result["source_docs"]:

                    with st.expander("📚 View source documents"):

                        for i, doc in enumerate(result["source_docs"]):

                            st.markdown(f"**Source {i+1}**")
                            st.write(doc.page_content)
                            st.caption(str(doc.metadata))
                            st.divider()

            except Exception as e:
                answer = "Something went wrong while processing your question."
                st.error(answer)
                st.exception(e)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

# Clear chat button
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())
    st.rerun()
