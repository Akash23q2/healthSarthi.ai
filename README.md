# Healthcare LLM Agent

A healthcare assistant built with LangGraph that analyzes symptoms and provides health information using a combination of machine learning models and web search.

## Overview

This project implements an AI agent that can:
- Predict potential diseases from reported symptoms using a trained ML model
- Search for current medical information when needed
- Provide health guidance with appropriate medical disclaimers
- Present results through a Streamlit web interface

The agent uses LangGraph for workflow orchestration and Google's Gemini 2.5 Flash for natural language processing.

## Architecture

```
User Input → LLM Agent → Tool Selection → Response Generation
                ↓
    [Disease Predictor | Web Search | News Search]
```

The system follows a simple flow:
1. User submits a health-related query
2. LLM determines which tools to use based on the query
3. Tools execute (ML prediction, web search, or both)
4. LLM synthesizes results into a coherent response
5. Response includes medical disclaimers and next steps

## Key Components

### Tools
- `diseasePredictorTool`: Uses a pre-trained ML model for symptom analysis
- `searchWebTool`: General web search for health information
- `searchNewsTool`: Medical news and current information
- `getAvailableSymptoms`: Returns symptoms recognized by the ML model

### Agent State
The agent maintains conversation state including the user query, message history, and search results.

### ML Model
The disease predictor uses a pickled scikit-learn model trained on symptom-disease mappings. It falls back to web search if the ML model can't handle the input.

## Setup

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install streamlit langchain langchain-google-genai langgraph duckduckgo-search python-dotenv
   ```
3. Set up environment variables in `.env`:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```
4. Run the app:
   ```bash
   streamlit run Doctor_Agent.py
   ```

## Usage

The app accepts natural language queries about symptoms or health questions. Examples:
- "I have a fever and headache"
- "What are the symptoms of diabetes?"
- "Latest news about flu outbreak"

## Screenshots

![Main Interface](screenshots/main_interface.png)
*Healthcare agent main interface*

![Symptom Analysis](screenshots/symptom_analysis.png)
*Disease prediction results*

## Demo Video

[![Demo Video](https://img.youtube.com/vi/VIDEO_ID/0.jpg)](https://youtu.be/VIDEO_ID)
*Click to watch the demo*

## Technical Details

- **Framework**: LangGraph for agent orchestration
- **LLM**: Google Gemini 2.5 Flash
- **ML Model**: Scikit-learn (pickled model)
- **Search**: DuckDuckGo Search API
- **Frontend**: Streamlit
- **State Management**: TypedDict with message history

## Limitations

- The ML model has a limited vocabulary of recognized symptoms
- Web search results quality depends on external sources
- Not a replacement for professional medical advice
- No data persistence between sessions

## Safety Considerations

All responses include medical disclaimers and recommend consulting healthcare providers. The system is designed to provide information, not diagnoses.

## File Structure

```
├── Doctor_Agent.py          # Main application
├── ml_model/
│   ├── desease_predictor.py # ML model wrapper
│   ├── disease_model.pkl    # Trained model
│   └── symptom_list.pkl     # Symptom vocabulary
└── .env                     # Environment variables
```

---

*Made with ❤️ for healthcare AI*