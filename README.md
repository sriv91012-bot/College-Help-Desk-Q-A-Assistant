# College Help Desk Q&A Assistant

## Project Overview

College Help Desk Q&A Assistant is a Python-based application that allows users to upload documents and ask questions related to their content.

The application processes the uploaded documents and provides answers based on the information available in them. It helps users find specific information without manually going through the entire document.

## Features

- Upload documents.
- Ask questions based on uploaded content.
- Retrieve relevant information from documents.
- Display answers through a simple interface.
- Reduce the time required to search lengthy documents.

## Technologies Used

- Python
- Streamlit
- Large Language Models (LLMs)
- Document Processing

## Project Structure

```text
College-Help-Desk-Q-A-Assistant/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sriv91012-bot/College-Help-Desk-Q-A-Assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd College-Help-Desk-Q-A-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```powershell
venv\Scripts\activate
```

### 5. Install Required Packages

```bash
pip install -r requirements.txt
```

### 6. Configure API Credentials

Add the required API credentials to the Streamlit secrets configuration before running the application.

Do not upload API keys or credentials to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

## Working

1. Upload a document through the application.
2. Enter a question related to the uploaded document.
3. The application processes the document content.
4. Relevant information is retrieved.
5. The answer is displayed to the user.

## Author

**Srivalli**

GitHub: [sriv91012-bot](https://github.com/sriv91012-bot)