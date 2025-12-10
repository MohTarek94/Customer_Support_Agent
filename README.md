# Customer Support AI Agent

A RAG-based (Retrieval-Augmented Generation) customer support agent designed to answer questions about products and policies using a knowledge base. It leverages **ChromaDB** for vector storage and **OpenAI's GPT-3.5** for response generation.

## Features

-   **Intelligent Question Answering**: Uses RAG to provide accurate answers based on a defined knowledge base.
-   **Vector Search**: Efficiently retrieves relevant information using ChromaDB.
-   **Context-Aware**: Generates natural language responses using OpenAI's GPT-3.5 Turbo.
-   **Interactive CLI**: Simple command-line interface for testing and interaction.

## Prerequisites

-   Python 3.8 or higher
-   An OpenAI API Key

## Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Install dependencies**:
    ```bash
    pip install openai chromadb python-dotenv
    ```

## Configuration

1.  Create a `.env` file in the root directory of the project.
2.  Add your OpenAI API key to the `.env` file:

    ```env
    OPENAI_API_KEY=your_sk_key_here
    ```

## Usage

1.  **Run the agent**:
    ```bash
    python agent.py
    ```

2.  **Interact**:
    The agent will initialize (this may take a moment to generate embeddings) and then prompt you for input.
    ```text
    Customer Support Agent: How can I help you today?

    Customer: What is the price of the UltraPhone X?
    Agent: The UltraPhone X is priced at $799.
    ```

3.  **Exit**:
    Type `exit` or `quit` to stop the application.

## Project Structure

-   `agent.py`: Main application logic, including knowledge base initialization, vector DB setup, and the interactive loop.
-   `.env`: Configuration file for environment variables (API keys).
-   `README.md`: Project documentation.
