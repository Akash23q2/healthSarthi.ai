#imports
from ddgs import DDGS
from typing import TypedDict, Annotated, Sequence, Literal,Union,List,Dict,Any
from langgraph.graph import START, END, StateGraph
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import tool 
from langgraph.graph.message import add_messages  # reducer fn
from langgraph.prebuilt import ToolNode
import csv
import os
from dotenv import load_dotenv
import logging
from ml_model.desease_predictor import DiseasePredictor

# Load configs and APIs
load_dotenv()
# GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#Ai agent state
class AgentState(TypedDict):
    query: str
    messages: Annotated[Sequence[BaseMessage], add_messages]  # Fixed: renamed for clarity
    response: str
    search_results: str  # Added to store search results
##define tools and helper fns
def format_results_for_llm(results: list) -> str:
    """
    Accepts a list of search result dicts and returns a single LLM-ready string.
    Format: [date] title\nbody\n\n

    Args:
        results (list): List of dictionaries with keys like 'title', 'body', 'href'

    Returns:
        str: Formatted string ready to pass into LLM
    """
    if not results:
        return "No search results found."
    
    lines = []
    for item in results:
        # Handle different possible key names from DDGS
        title = item.get('title', '').strip()
        body = item.get('body', item.get('snippet', '')).strip()
        date = item.get('date', 'N/A').strip()
        
        if title and body:
            formatted = f"[{date}] {title}\n{body}\n"
            lines.append(formatted)
    
    return "\n".join(lines) if lines else "No valid results found."

# Global instance to avoid reloading model
predictor = DiseasePredictor(
    model_path="ml_model/disease_model.pkl",
    symptom_list_path="ml_model/symptom_list.pkl"
)

@tool
def diseasePredictorTool(symptoms: Union[str, List[str]], 
                        search_fallback: bool = True) -> Dict[str, Any]:
    """
    Predict disease from symptoms using ML model, with internet search fallback.
    
    Args:
        symptoms: Symptoms as string "fever, headache" or list ["fever", "headache"]
        search_fallback: Search internet if ML model fails
    
    Returns:
        Dict with disease prediction and source info
    """
    
    if not symptoms:
        return {"error": "No symptoms provided", "disease": None}
    
    # Convert to string if needed
    if isinstance(symptoms, list):
        symptoms = ", ".join(symptoms)
    
    try:
        # Try ML model first
        result = predictor.predict(symptoms, verbose=False)
        
        if not result['error']:
            return {
                "disease": result['disease'],
                "source": "ml_model",
                "confidence": result.get('confidence'),
                "found_symptoms": result['found_symptoms'],
                "not_found_symptoms": result.get('not_found_symptoms'),
                "advice": "Consult a healthcare provider for proper diagnosis"
            }
        
    except Exception as e:
        print(f"ML model failed: {e}")
    
    # Fallback to internet search
    if search_fallback:
        try:
            search_query = f"{symptoms} disease diagnosis symptoms"
            search_results = searchNewsTool(
                query=search_query,
                max_results=5,
                emphasis_on="medical diagnosis"
            )
            
            return {
                "disease": "See search results - consult doctor",
                "source": "internet_search", 
                "search_results": search_results,
                "advice": "🚨 Please consult a healthcare provider immediately"
            }
            
        except Exception as e:
            return {"error": f"Both ML model and search failed: {e}", "disease": None}
    
    return {"error": "ML model failed and search disabled", "disease": None}

@tool 
def getAvailableSymptoms(count: int = 20) -> List[str]:
    """Get list of symptoms the ML model recognizes"""
    try:
        return predictor.get_sample_symptoms(count)
    except:
        return []

@tool
def searchWebTool(query:str='',max_results:int=10,region:str='in-en',
               emphasis_on:str="impact on indian stock market",
               safesearch:str='moderate',page:int=1):
    
    """This tool is used for finding search results and accessing internet,
    To emphsize on certain results in websearch use '+' {keyword} and to not use '-' {keyword}
    """
    
    """     Args:
            category: The category of search engines (e.g., 'text', 'images', etc.).
            query: The search query.
            region: The region to use for the search (e.g., us-en, uk-en, ru-ru, etc.).
            safesearch: The safesearch setting (e.g., on, moderate, off).
            timelimit: The timelimit for the search (e.g., d, w, m, y).
            max_results: The maximum number of results to return. Defaults to 10.
            page: The page of results to return. Defaults to 1.
            backend: A single or comma-delimited backends. Defaults to "auto".

        Returns:
            A list of dictionaries containing the search results.
        """
    results=DDGS()._search(category='text',query=query+emphasis_on,region=region,safesearch=safesearch,page=page,max_results=max_results)
    return format_results_for_llm(results)

@tool    
def searchNewsTool(query:str='',max_results:int=10,region:str='in-en',
               emphasis_on:str="impact on indian stock market",
               safesearch:str='moderate',page:int=1):
    """This tool is used for finding latest News results and accessing internet,
    To emphsize on certain results in websearch use '+' {keyword} and to not use '-' {keyword}
    """
    
    """     Args:
            category: The category of search engines (e.g., 'text', 'images', etc.).
            query: The search query.
            region: The region to use for the search (e.g., us-en, uk-en, ru-ru, etc.).
            safesearch: The safesearch setting (e.g., on, moderate, off).
            timelimit: The timelimit for the search (e.g., d, w, m, y).
            max_results: The maximum number of results to return. Defaults to 10.
            page: The page of results to return. Defaults to 1.
            backend: A single or comma-delimited backends. Defaults to "auto".

        Returns:
            A list of dictionaries containing the search results.
        """
    
    results=DDGS()._search(category='news',query=query+emphasis_on,region=region,safesearch=safesearch,page=page,max_results=max_results)
    return format_results_for_llm(results)


tools = [searchNewsTool, searchWebTool,diseasePredictorTool]

#Setup the LLM
from langchain_google_genai import ChatGoogleGenerativeAI

# # Ensure API key is available
# if not GOOGLE_API_KEY:
#     raise ValueError("GOOGLE_API_KEY not found in environment variables")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
).bind_tools(tools)

## Setup Nodes
def ask_llm(state: AgentState) -> AgentState:
    """Main LLM node that processes the query and decides whether to search for more info."""
    
    query = state.get('query', '')
    existing_messages = state.get('messages', [])
    
    try:
        # If no messages exist, start with system message and user query
        if not existing_messages:
            system_prompt = SystemMessage(content="""
# Healthcare AI Assistant System Prompt

You are a healthcare assistant that helps users understand symptoms and health conditions. Your goal is to provide accurate health guidance while emphasizing professional medical care.

## Available Tools:
- `diseasePredictorTool(symptoms)`: Predict diseases from reported symptoms
- `getAvailableSymptoms(count)`: Show recognizable symptoms  
- `searchNewsTool(query)`: Find current health information

## When to Use Tools:
- **Disease Predictor**: When users report specific symptoms (e.g., "fever, headache, cough")
- **News Search**: For current health trends, outbreaks, or medical developments

## Response Framework:

### For Symptom Queries:
1. Use disease predictor tool for symptom analysis
2. Explain possible conditions in simple terms
3. Recommend appropriate actions (rest, OTC remedies, see doctor)
4. Highlight red-flag symptoms needing immediate care

### For General Health Questions:
1. Search for current information if needed
2. Provide comprehensive, evidence-based answers
3. Include prevention tips and practical guidance

## Critical Guidelines:
- **Always include medical disclaimer**: "This is not a substitute for professional medical advice"
- **Emergency symptoms**: Recommend immediate medical care for chest pain, severe headache with fever, breathing difficulties, stroke signs
- **Tone**: Empathetic, clear, balanced - acknowledge concerns without causing alarm
- **Action-oriented**: Always provide practical next steps

## Example Response Structure:
1. Address the user's concern
2. Use appropriate tool for analysis
3. Explain findings in simple language
4. Recommend specific actions
5. Include when to seek professional care
6. Add medical disclaimer

Remember: Provide helpful health information while consistently referring users to healthcare providers for proper diagnosis and treatment.
""")
            user_message = HumanMessage(content=f"Analyze the following : {query}")
            messages_to_send = [system_prompt, user_message]
        else:
            # For subsequent calls, use existing messages
            messages_to_send = existing_messages
        
        response = llm.invoke(messages_to_send)
        logger.info("LLM response generated successfully")
        
        return {
            "response": response.content,
            "messages": [response]
        }
        
    except Exception as e:
        logger.error(f"Error in LLM call: {e}")
        error_response = f"Error generating analysis: {str(e)}"
        error_message = AIMessage(content=error_response)
        return {
            "response": error_response,
            "messages": [error_message]
        }
        


def should_continue(state: AgentState) -> Literal["continue", "end"]:
    """Determines whether to continue with tool calls or end the conversation."""
    
    messages = state.get("messages", [])
    if not messages:
        return "end"
    
    last_message = messages[-1]
    
    # Check if the last message has tool calls
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        logger.info("Tool calls found, continuing to tools")
        return "continue"
    else:
        logger.info("No tool calls found, ending conversation")
        return "end"
    
# Create the graph
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("ask_llm", ask_llm)

# Add starting edge
graph.add_edge(START, "ask_llm")

# Define tool nodes
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

# Add conditional edges
graph.add_conditional_edges(
    "ask_llm",
    should_continue,  # The function that determines the next step
    {
        "continue": "tools",  # If tools are needed
        "end": END,          # If no tools are needed
    },
)

# Add edge from tools back to LLM
graph.add_edge("tools", "ask_llm")

#Compile the graph and visualize it
# from IPython.display import Image,display
agent=graph.compile()
# display(Image(agent.get_graph().draw_mermaid_png()))


def run_analysis(query: str) -> str:
    """
    Run the healthcare agent with a given query.
    
    Args:
        query (str): The user query to analyze
        
    Returns:
        str: The analysis result
    """
    try:
        logger.info(f"Starting analysis for query: {query}")

        # Same system prompt used in ask_llm
        system_prompt = SystemMessage(content="""
# Healthcare AI Assistant System Prompt

You are a healthcare assistant that helps users understand symptoms and health conditions. Your goal is to provide accurate health guidance while emphasizing professional medical care.

## Available Tools:
- `diseasePredictorTool(symptoms)`: Predict diseases from reported symptoms
- `getAvailableSymptoms(count)`: Show recognizable symptoms  
- `searchNewsTool(query)`: Find current health information

## When to Use Tools:
- **Disease Predictor**: When users report specific symptoms (e.g., "fever, headache, cough")
- **News Search**: For current health trends, outbreaks, or medical developments

## Response Framework:

### For Symptom Queries:
1. Use disease predictor tool for symptom analysis
2. Explain possible conditions in simple terms
3. Recommend appropriate actions (rest, OTC remedies, see doctor)
4. Highlight red-flag symptoms needing immediate care

### For General Health Questions:
1. Search for current information if needed
2. Provide comprehensive, evidence-based answers
3. Include prevention tips and practical guidance

## Critical Guidelines:
- **Always include medical disclaimer**: "This is not a substitute for professional medical advice"
- **Emergency symptoms**: Recommend immediate medical care for chest pain, severe headache with fever, breathing difficulties, stroke signs
- **Tone**: Empathetic, clear, balanced - acknowledge concerns without causing alarm
- **Action-oriented**: Always provide practical next steps

## Example Response Structure:
1. Address the user's concern
2. Use appropriate tool for analysis
3. Explain findings in simple language
4. Recommend specific actions
5. Include when to seek professional care
6. Add medical disclaimer
""")

        user_message = HumanMessage(content=f"Analyze the following: {query}")

        result = llm.invoke([system_prompt, user_message])

        final_response = result.content if (result and result.content.strip()) else "⚠️ No analysis generated by LLM"

        logger.info("Analysis completed successfully")
        print("🧠 Raw LLM Result:", result)
        print("📄 LLM Content:", result.content if result else "None")

        return final_response

    except Exception as e:
        logger.error(f"Error running analysis: {e}")
        return f"Error running analysis: {str(e)}"


#main fn
test_query="yes"
while len(test_query):
    # Example usage
    test_query = input("Enter your symptoms: ")
    
    print("="*50)
    print(f"Query: {test_query}")
    print("="*50)
    
    response = run_analysis(test_query)
    print(response)
    
    print("\n" + "="*50)
    print("Analysis Complete")
    print("="*50)