# streamlit_app.py
"""
Streamlit frontend for demonstrating Aerospike checkpoint saving
with the customer support graph.
"""
import os
import json
from datetime import datetime
from typing import Dict, Any, List

# Page config must be the first Streamlit command
import streamlit as st

st.set_page_config(
    page_title="Aerospike Checkpointer Demo",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Now import other modules
try:
    import aerospike
    from langgraph.checkpoint.aerospike import AerospikeSaver
    from langchain_core.messages import HumanMessage, AIMessage
except ImportError as e:
    st.error(f"Import error: {e}")
    st.stop()

# Import from the demo file
import sys
import importlib.util

# Get the path to the demo file
_demo_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aerospike_checkpointer_demo.py")

# Load the module dynamically
try:
    spec = importlib.util.spec_from_file_location("aerospike_checkpointer_demo", _demo_file_path)
    aerospike_demo = importlib.util.module_from_spec(spec)
    
    # Make sure typing imports are available in the module's namespace before execution
    # This is needed for type evaluation when the module is loaded dynamically
    # The issue is that with 'from __future__ import annotations', type hints are stored
    # as strings and evaluated later, so we need to ensure typing symbols are available
    import typing
    from typing import List, Dict, Any, Optional, TypedDict
    from langchain_core.messages import BaseMessage
    
    # Pre-populate the module's namespace with necessary imports BEFORE execution
    # This ensures type hints can be evaluated correctly when LangGraph processes them
    aerospike_demo.__dict__.update({
        'typing': typing,
        'List': List,
        'Dict': Dict,
        'Any': Any,
        'Optional': Optional,
        'TypedDict': TypedDict,
        'BaseMessage': BaseMessage,
    })
    
    # Add module to sys.modules so Python can resolve it correctly during type evaluation
    sys.modules['aerospike_checkpointer_demo'] = aerospike_demo
    
    # Execute the module
    spec.loader.exec_module(aerospike_demo)
    
    # After execution, ensure typing symbols are still available in the module's globals
    # This is critical for type hint evaluation that happens later when LangGraph processes the StateGraph
    typing_symbols = {
        'List': List,
        'Dict': Dict,
        'Any': Any,
        'Optional': Optional,
        'TypedDict': TypedDict,
        'BaseMessage': BaseMessage,
        'typing': typing,
    }
    
    # Update module dict to ensure typing symbols are available for type hint evaluation
    aerospike_demo.__dict__.update(typing_symbols)
    
    # Ensure the module is still in sys.modules
    sys.modules['aerospike_checkpointer_demo'] = aerospike_demo
    
    # Import the functions we need
    _build_support_graph = aerospike_demo._build_support_graph
    SupportState = aerospike_demo.SupportState
    dump_latest_checkpoint = aerospike_demo.dump_latest_checkpoint
except Exception as e:
    # Store error to display later
    _import_error = str(e)
    _build_support_graph = None
    SupportState = None
    dump_latest_checkpoint = None
else:
    _import_error = None

# Page config already set above

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .checkpoint-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .message-user {
        background-color: #e3f2fd;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .message-assistant {
        background-color: #f1f8e9;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_aerospike_client():
    """Get cached Aerospike client connection."""
    host = os.getenv("AEROSPIKE_HOST", "localhost")
    port = int(os.getenv("AEROSPIKE_PORT", "3000"))
    namespace = os.getenv("AEROSPIKE_NAMESPACE", "test")
    
    try:
        client = aerospike.client({"hosts": [(host, port)]}).connect()
        saver = AerospikeSaver(client=client, namespace=namespace)
        return client, saver, True, None
    except Exception as e:
        return None, None, False, str(e)


@st.cache_resource
def get_graph_app(_saver):
    """Build and cache the graph app."""
    if _saver is None:
        return None
    return _build_support_graph(_saver)


def format_checkpoint_data(checkpoint: Dict[str, Any]) -> str:
    """Format checkpoint data as JSON string."""
    try:
        # Handle messages specially
        if "messages" in checkpoint:
            formatted_messages = []
            for msg in checkpoint["messages"]:
                if hasattr(msg, "content"):
                    formatted_messages.append({
                        "type": type(msg).__name__,
                        "content": str(msg.content)[:200] + "..." if len(str(msg.content)) > 200 else str(msg.content)
                    })
                else:
                    formatted_messages.append(str(msg))
            checkpoint_copy = checkpoint.copy()
            checkpoint_copy["messages"] = formatted_messages
            return json.dumps(checkpoint_copy, indent=2, default=str)
        return json.dumps(checkpoint, indent=2, default=str)
    except Exception as e:
        return str(checkpoint)


def get_checkpoint_timeline(saver: AerospikeSaver, thread_id: str, checkpoint_ns: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Get checkpoint timeline."""
    try:
        cfg = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
            }
        }
        timeline = list(saver.list(cfg, limit=limit))
        return [
            {
                "checkpoint_id": cp.checkpoint.get("id", "unknown"),
                "checkpoint": cp.checkpoint,
                "metadata": cp.metadata,
            }
            for cp in timeline
        ]
    except Exception as e:
        st.error(f"Error fetching timeline: {e}")
        return []


def main():
    # Check if import was successful
    if _import_error:
        st.error(f"Failed to import demo module: {_import_error}")
        st.info("Please check that aerospike_checkpointer_demo.py exists in the same directory.")
        st.stop()
    
    st.markdown('<h1 class="main-header">✈️ Aerospike Checkpointer Demo</h1>', unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Connection status
        client, saver, connected, error_msg = get_aerospike_client()
        
        if connected:
            st.success("✓ Connected to Aerospike")
        else:
            st.error("✗ Failed to connect to Aerospike")
            if error_msg:
                st.error(f"Error: {error_msg}")
            st.info("Make sure Aerospike is running (docker compose up -d)")
            st.stop()
        
        # Thread configuration
        thread_id = st.text_input(
            "Thread ID",
            value=os.getenv("THREAD_ID", "demo-thread"),
            help="Unique identifier for this conversation thread"
        )
        
        checkpoint_ns = st.text_input(
            "Checkpoint Namespace",
            value=os.getenv("CHECKPOINT_NS", "customer-support"),
            help="Namespace for organizing checkpoints"
        )
        
        st.divider()
        
        # Quick actions
        st.header("🔧 Quick Actions")
        if st.button("🔄 Refresh Checkpoints"):
            st.cache_resource.clear()
            st.rerun()
        
        if st.button("🗑️ Clear Session State"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Checkpoints", "📈 Timeline"])
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "state" not in st.session_state:
        st.session_state.state: SupportState = {
            "messages": [],
            "issue_type": "",
            "itinerary": {},
            "lodging": {},
            "car_rental": {},
            "excursions": {},
        }
    if "checkpoints" not in st.session_state:
        st.session_state.checkpoints = []
    
    # Tab 1: Chat Interface
    with tab1:
        st.header("Customer Support Chat")
        st.markdown("Interact with the customer support assistant. Each message creates a checkpoint in Aerospike.")
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    st.markdown(f'<div class="message-user"><strong>You:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="message-assistant"><strong>Assistant:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
        
        # Chat input
        user_input = st.chat_input("Type your message here...")
        
        if user_input:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.session_state.state["messages"].append(HumanMessage(content=user_input))
            
            # Get graph app
            app = get_graph_app(saver)
            if app is None:
                st.error("Failed to build graph. Check your configuration.")
                st.stop()
            
            # Run graph
            cfg = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                }
            }
            
            with st.spinner("Processing your request..."):
                try:
                    st.session_state.state = app.invoke(st.session_state.state, cfg)
                    
                    # Get AI response
                    ai_messages = [m for m in st.session_state.state["messages"] if isinstance(m, AIMessage)]
                    if ai_messages:
                        last_ai = ai_messages[-1]
                        response = last_ai.content
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # Get latest checkpoint
                    latest_cp = saver.get_tuple(cfg)
                    if latest_cp:
                        st.session_state.checkpoints.append({
                            "timestamp": datetime.now().isoformat(),
                            "checkpoint": latest_cp.checkpoint,
                            "metadata": latest_cp.metadata,
                        })
                    
                    st.rerun()
                    
                except Exception as e:
                    error_msg = str(e).lower()
                    if "connection refused" in error_msg or "ollama" in error_msg:
                        st.warning("⚠️ Ollama is not running. Make sure Ollama is running (ollama serve)")
                        st.info("The graph will still create checkpoints, but AI responses require Ollama.")
                    else:
                        st.error(f"Error: {e}")
    
    # Tab 2: Checkpoints View
    with tab2:
        st.header("Latest Checkpoints")
        st.markdown("View the latest checkpoint data saved in Aerospike.")
        
        cfg = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
            }
        }
        
        latest_cp = saver.get_tuple(cfg)
        
        if latest_cp:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📦 Checkpoint Data")
                checkpoint_data = format_checkpoint_data(latest_cp.checkpoint)
                st.code(checkpoint_data, language="json")
            
            with col2:
                st.subheader("🏷️ Metadata")
                metadata_str = json.dumps(latest_cp.metadata, indent=2, default=str)
                st.code(metadata_str, language="json")
            
            # State details
            st.subheader("📋 State Details")
            state_cols = st.columns(5)
            
            with state_cols[0]:
                st.metric("Issue Type", latest_cp.checkpoint.get("issue_type", "N/A"))
            
            itinerary = latest_cp.checkpoint.get("itinerary", {})
            with state_cols[1]:
                st.metric("Itinerary Items", len(itinerary.get("options", [])) if isinstance(itinerary, dict) else 0)
            
            lodging = latest_cp.checkpoint.get("lodging", {})
            with state_cols[2]:
                st.metric("Hotel Options", len(lodging.get("options", [])) if isinstance(lodging, dict) else 0)
            
            car_rental = latest_cp.checkpoint.get("car_rental", {})
            with state_cols[3]:
                st.metric("Car Options", len(car_rental.get("options", [])) if isinstance(car_rental, dict) else 0)
            
            excursions = latest_cp.checkpoint.get("excursions", {})
            with state_cols[4]:
                st.metric("Excursion Options", len(excursions.get("options", [])) if isinstance(excursions, dict) else 0)
            
            # Messages count
            messages = latest_cp.checkpoint.get("messages", [])
            st.info(f"💬 Total messages in checkpoint: {len(messages)}")
            
        else:
            st.info("No checkpoint found. Start a conversation in the Chat tab to create checkpoints.")
        
        # Show checkpoint history from session
        if st.session_state.checkpoints:
            st.divider()
            st.subheader("📜 Checkpoint History (This Session)")
            
            for i, cp_data in enumerate(reversed(st.session_state.checkpoints[-10:]), 1):
                with st.expander(f"Checkpoint {i} - {cp_data['timestamp']}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Checkpoint Data:**")
                        st.json(cp_data["checkpoint"])
                    with col2:
                        st.write("**Metadata:**")
                        st.json(cp_data["metadata"])
    
    # Tab 3: Timeline View
    with tab3:
        st.header("Checkpoint Timeline")
        st.markdown("View all checkpoints for this thread in chronological order.")
        
        limit = st.slider("Number of checkpoints to show", 5, 50, 20)
        
        timeline = get_checkpoint_timeline(saver, thread_id, checkpoint_ns, limit)
        
        if timeline:
            st.success(f"Found {len(timeline)} checkpoints")
            
            for i, cp_data in enumerate(timeline, 1):
                with st.expander(f"Checkpoint {i} - ID: {cp_data['checkpoint_id']}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Checkpoint Data:**")
                        checkpoint_str = format_checkpoint_data(cp_data["checkpoint"])
                        st.code(checkpoint_str, language="json")
                    
                    with col2:
                        st.write("**Metadata:**")
                        metadata_str = json.dumps(cp_data["metadata"], indent=2, default=str)
                        st.code(metadata_str, language="json")
                    
                    # Quick stats
                    checkpoint = cp_data["checkpoint"]
                    stats_cols = st.columns(4)
                    with stats_cols[0]:
                        st.metric("Messages", len(checkpoint.get("messages", [])))
                    with stats_cols[1]:
                        st.metric("Issue Type", checkpoint.get("issue_type", "N/A"))
                    with stats_cols[2]:
                        itinerary = checkpoint.get("itinerary", {})
                        st.metric("Itinerary", "Yes" if itinerary else "No")
                    with stats_cols[3]:
                        lodging = checkpoint.get("lodging", {})
                        st.metric("Lodging", "Yes" if lodging else "No")
        else:
            st.info("No checkpoints found in timeline. Start a conversation to create checkpoints.")
    
    # Footer
    st.divider()
    st.markdown(
        """
        <div style='text-align: center; color: #666; padding: 1rem;'>
            <p>Aerospike Checkpointer Demo | Powered by LangGraph & Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# Run main function - Streamlit executes the entire script
try:
    main()
except Exception as e:
    st.error(f"An error occurred: {str(e)}")
    st.exception(e)
    st.stop()