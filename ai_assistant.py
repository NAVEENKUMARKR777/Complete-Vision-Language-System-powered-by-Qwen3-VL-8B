#!/usr/bin/env python3
"""
Unified AI Assistant - Complete Vision-Language System
All-in-one Qwen3-VL application with Streamlit interface

Features:
- Document Analysis (OCR, tables, entities, summarization)
- Vision Q&A (image question answering)
- Real-time Vision (camera analysis)
- Chat Assistant (conversational AI)
- Analytics Dashboard

Run with: streamlit run ai_assistant.py
Or use launcher: python ai_assistant.py --launch
"""

import streamlit as st
import base64
import json
import requests
import io
import time
import threading
import queue
from PIL import Image
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import tempfile
import os

# Configure Streamlit page
st.set_page_config(
    page_title="Unified AI Assistant - Qwen3-VL",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
def load_css():
    st.markdown("""
    <style>
        .main-header {
            font-size: 3rem;
            font-weight: 700;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 1rem;
        }
        
        .subtitle {
            text-align: center;
            color: #666;
            font-size: 1.2rem;
            margin-bottom: 2rem;
        }
        
        .feature-card {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 1.5rem;
            border-radius: 15px;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }
        
        .feature-card:hover {
            transform: translateY(-5px);
        }
        
        .success-message {
            background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
            padding: 1rem;
            border-radius: 10px;
            color: #0a4f3f;
            font-weight: 500;
        }
        
        .error-message {
            background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
            padding: 1rem;
            border-radius: 10px;
            color: #721c24;
            font-weight: 500;
        }
        
        .sidebar-header {
            font-size: 1.3rem;
            font-weight: 600;
            color: #667eea;
            margin-bottom: 1rem;
        }
        
        .metric-card {
            background: white;
            padding: 1.5rem;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            text-align: center;
            border: 2px solid #e8ecff;
        }
        
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 20px;
            padding: 2rem;
            text-align: center;
            background: linear-gradient(135deg, #f8f9ff 0%, #e8ecff 100%);
            transition: all 0.3s ease;
        }
        
        .upload-area:hover {
            border-color: #764ba2;
            background: linear-gradient(135deg, #e8ecff 0%, #f8f9ff 100%);
        }
        
        .result-container {
            background: white;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 6px 30px rgba(0,0,0,0.1);
            margin-top: 1rem;
            border: 1px solid #e8ecff;
        }
        
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.75rem 2rem;
            border-radius: 25px;
            font-weight: 600;
            transition: all 0.3s ease;
            font-size: 1rem;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        }
        
        .tab-nav {
            background: linear-gradient(135deg, #f8f9ff 0%, #e8ecff 100%);
            padding: 1rem;
            border-radius: 15px;
            margin-bottom: 1rem;
        }
        
        .camera-feed {
            border: 3px solid #667eea;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        }
        
        .chat-message {
            padding: 1rem;
            border-radius: 15px;
            margin: 0.5rem 0;
            max-width: 80%;
        }
        
        .user-message {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            margin-left: auto;
        }
        
        .ai-message {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            color: #333;
        }
        
        .status-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
        }
        
        .status-online {
            background: #84fab0;
            box-shadow: 0 0 10px #84fab0;
        }
        
        .status-offline {
            background: #ff9a9e;
            box-shadow: 0 0 10px #ff9a9e;
        }
    </style>
    """, unsafe_allow_html=True)

class UnifiedAIAssistant:
    def __init__(self):
        self.api_base = "http://localhost:1234/v1"
        self.model_name = "qwen3-vl-8b"
        
        # Initialize session state
        self.init_session_state()
        
    def init_session_state(self):
        """Initialize all session state variables"""
        defaults = {
            'current_image': None,
            'analysis_results': {},
            'processing': False,
            'camera_active': False,
            'camera_frame': None,
            'chat_history': [],
            'realtime_results': [],
            'last_analysis_time': 0,
            'analysis_interval': 5.0,
            'current_prompt': "Describe what you see in this image in detail."
        }
        
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
    
    def encode_image_to_base64(self, image: Image.Image) -> str:
        """Encode PIL Image to base64 string"""
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    def query_model(self, prompt: str, image: Image.Image = None, 
                   max_tokens: int = 2000, temperature: float = 0.1) -> str:
        """Send query to Qwen3-VL model"""
        try:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            
            if image:
                base64_image = self.encode_image_to_base64(image)
                messages[0]["content"].append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                })
            
            payload = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature
            }
            
            response = requests.post(
                f"{self.api_base}/chat/completions",
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=120
            )
            
            if response.status_code == 200:
                return response.json()['choices'][0]['message']['content']
            else:
                raise Exception(f"API Error: {response.status_code} - {response.text}")
                
        except Exception as e:
            raise Exception(f"Query failed: {str(e)}")
    
    def check_api_connection(self) -> bool:
        """Check if LM Studio API is available"""
        try:
            response = requests.get(f"{self.api_base}/models", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    # Document Analysis Methods
    def extract_text(self, image: Image.Image) -> str:
        prompt = """Extract all text from this document image. Preserve the structure and formatting as much as possible.
        Include:
        - All paragraphs and sentences
        - Headings and subheadings
        - Lists and bullet points
        - Table contents
        - Any other visible text
        
        Return the extracted text in a clean, readable format."""
        return self.query_model(prompt, image)
    
    def analyze_structure(self, image: Image.Image) -> Dict[str, Any]:
        prompt = """Analyze the structure of this document and provide a detailed breakdown in JSON format:
        {
            "document_type": "type of document (invoice, report, form, etc.)",
            "sections": [{"type": "header/body/footer/table/list", "content": "brief description", "position": "location"}],
            "key_elements": ["tables", "signatures", "logos", "charts"],
            "language": "detected language",
            "quality_assessment": "overall quality"
        }"""
        response = self.query_model(prompt, image)
        try:
            return json.loads(response)
        except:
            return {"raw_analysis": response}
    
    def extract_tables(self, image: Image.Image) -> List[Dict]:
        prompt = """Extract all tables from this document. Format as JSON array:
        [{"table_id": 1, "headers": ["Col1", "Col2"], "rows": [["Row1Col1", "Row1Col2"]]}]
        If no tables, return empty array."""
        response = self.query_model(prompt, image)
        try:
            return json.loads(response)
        except:
            return [{"error": "Failed to parse tables", "raw_response": response}]
    
    def summarize_document(self, image: Image.Image) -> str:
        prompt = """Provide a comprehensive summary including:
        1. Main purpose and topic
        2. Key points and findings
        3. Important data or figures
        4. Conclusions or recommendations
        5. Action items or deadlines"""
        return self.query_model(prompt, image)
    
    def extract_entities(self, image: Image.Image) -> Dict[str, List[str]]:
        prompt = """Extract named entities and categorize them in JSON format:
        {
            "persons": ["names"], "organizations": ["companies"], "locations": ["places"],
            "dates": ["dates"], "monetary_amounts": ["amounts"], "contacts": ["emails, phones"],
            "technical_terms": ["terms"], "products": ["products"]
        }"""
        response = self.query_model(prompt, image)
        try:
            return json.loads(response)
        except:
            return {"error": "Failed to parse entities", "raw_response": response}
    
    # Vision Q&A Methods
    def answer_vision_question(self, image: Image.Image, question: str) -> str:
        prompt = f"""Analyze this image and answer the following question: {question}
        Provide a detailed and accurate response based on what you see in the image."""
        return self.query_model(prompt, image, temperature=0.3)
    
    # Real-time Vision Methods
    def analyze_frame(self, frame: np.ndarray, prompt: str) -> str:
        """Analyze a single video frame"""
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return self.query_model(prompt, image, max_tokens=300, temperature=0.2)
    
    def capture_camera_frame(self) -> Optional[np.ndarray]:
        """Capture frame from camera"""
        if st.session_state.camera_active:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret:
                    return frame
        return None
    
    # UI Rendering Methods
    def render_header(self):
        """Render modern header"""
        st.markdown('<h1 class="main-header">🤖 Unified AI Assistant</h1>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle">Complete Vision-Language System • Powered by Qwen3-VL • 100% Local Processing</p>', unsafe_allow_html=True)
        
        # Feature cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h4>📄 Document Analysis</h4>
                <p>Extract text, tables, entities</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="feature-card">
                <h4>👁️ Vision Q&A</h4>
                <p>Ask questions about images</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="feature-card">
                <h4>📹 Real-time Vision</h4>
                <p>Live camera analysis</p>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown("""
            <div class="feature-card">
                <h4>💬 Chat Interface</h4>
                <p>Conversational AI assistant</p>
            </div>
            """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render comprehensive sidebar"""
        with st.sidebar:
            st.markdown('<h3 class="sidebar-header">⚙️ Control Panel</h3>', unsafe_allow_html=True)
            
            # API Configuration
            st.markdown("#### 🔌 API Settings")
            api_base = st.text_input("API URL", value=self.api_base)
            model_name = st.text_input("Model", value=self.model_name)
            
            if api_base != self.api_base or model_name != self.model_name:
                self.api_base = api_base
                self.model_name = model_name
            
            # Connection Status
            st.markdown("#### 📡 Connection Status")
            if self.check_api_connection():
                st.markdown('<span class="status-indicator status-online"></span>✅ Online', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-indicator status-offline"></span>❌ Offline', unsafe_allow_html=True)
                st.warning("LM Studio not connected")
            
            # Model Parameters
            st.markdown("#### 🎛️ Model Parameters")
            temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.1)
            max_tokens = st.slider("Max Tokens", 100, 4000, 2000, 100)
            
            # Quick Stats
            st.markdown("#### 📊 Session Stats")
            if st.session_state.analysis_results:
                st.metric("Analyses", len(st.session_state.analysis_results))
            if st.session_state.chat_history:
                st.metric("Chat Messages", len(st.session_state.chat_history))
            
            # Actions
            st.markdown("#### 🚀 Quick Actions")
            if st.button("🗑️ Clear Session"):
                st.session_state.current_image = None
                st.session_state.analysis_results = {}
                st.session_state.chat_history = []
                st.session_state.realtime_results = []
                st.rerun()
            
            if st.button("💾 Export Session"):
                self.export_session()
    
    def render_main_tabs(self):
        """Render main application tabs"""
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📄 Document Analyzer", "👁️ Vision Q&A", 
            "📹 Real-time Vision", "💬 Chat Assistant", "📊 Dashboard"
        ])
        
        with tab1:
            self.render_document_analyzer()
        
        with tab2:
            self.render_vision_qa()
        
        with tab3:
            self.render_realtime_vision()
        
        with tab4:
            self.render_chat_assistant()
        
        with tab5:
            self.render_dashboard()
    
    def render_document_analyzer(self):
        """Render document analysis interface"""
        st.markdown('<div class="tab-nav">', unsafe_allow_html=True)
        st.markdown("### 📄 Document Analysis Suite")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Upload section
        st.markdown('<div class="upload-area">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "📤 Upload Document Image",
            type=['png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff']
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.session_state.current_image = image
            st.image(image, caption="Uploaded Document", width=400)
        st.markdown('</div>', unsafe_allow_html=True)
        
        if not st.session_state.current_image:
            st.info("👆 Upload a document to begin analysis")
            return
        
        # Analysis tools
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📝 Extract Text", key="doc_text"):
                self.run_analysis("text_extraction", self.extract_text)
        
        with col2:
            if st.button("🏗️ Analyze Structure", key="doc_structure"):
                self.run_analysis("structure_analysis", self.analyze_structure)
        
        with col3:
            if st.button("📋 Summarize", key="doc_summary"):
                self.run_analysis("summary", self.summarize_document)
        
        col4, col5, col6 = st.columns(3)
        
        with col4:
            if st.button("📊 Extract Tables", key="doc_tables"):
                self.run_analysis("tables", self.extract_tables)
        
        with col5:
            if st.button("🏷️ Extract Entities", key="doc_entities"):
                self.run_analysis("entities", self.extract_entities)
        
        with col6:
            if st.button("🔄 Analyze All", key="doc_all"):
                self.analyze_all_document()
        
        # Display results
        self.display_document_results()
    
    def render_vision_qa(self):
        """Render vision Q&A interface"""
        st.markdown('<div class="tab-nav">', unsafe_allow_html=True)
        st.markdown("### 👁️ Vision Question & Answer")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Upload section
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown('<div class="upload-area">', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "📤 Upload Image",
                type=['png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'],
                key="vision_upload"
            )
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.session_state.current_image = image
                st.image(image, caption="Uploaded Image", width=300)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### Ask Questions About the Image")
            
            # Preset questions
            preset_questions = [
                "What objects do you see in this image?",
                "Describe the scene in detail",
                "What text is visible in this image?",
                "What colors are prominent?",
                "Is there anything unusual about this image?",
                "What is the mood or atmosphere of this image?"
            ]
            
            selected_preset = st.selectbox("Or choose a preset question:", 
                                         ["Custom question..."] + preset_questions)
            
            if selected_preset != "Custom question...":
                question = selected_preset
            else:
                question = st.text_area("Your Question:", 
                                       placeholder="Ask anything about the image...",
                                       height=100)
            
            if st.button("🔍 Analyze Image", key="vision_analyze"):
                if st.session_state.current_image and question:
                    self.run_vision_qa(question)
                else:
                    st.warning("Please upload an image and enter a question")
        
        # Display Q&A results
        if 'vision_qa_results' in st.session_state.analysis_results:
            st.markdown('<div class="result-container">', unsafe_allow_html=True)
            st.markdown("### 🤖 AI Response")
            
            for result in st.session_state.analysis_results['vision_qa_results']:
                st.markdown(f"**Q:** {result['question']}")
                st.markdown(f"**A:** {result['answer']}")
                st.markdown("---")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    def render_realtime_vision(self):
        """Render real-time vision interface"""
        st.markdown('<div class="tab-nav">', unsafe_allow_html=True)
        st.markdown("### 📹 Real-time Vision Analysis")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Camera controls
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Camera Controls")
            
            if not st.session_state.camera_active:
                if st.button("📹 Start Camera", key="start_camera"):
                    st.session_state.camera_active = True
                    st.rerun()
            else:
                if st.button("⏹️ Stop Camera", key="stop_camera"):
                    st.session_state.camera_active = False
                    st.rerun()
                
                if st.button("📸 Capture Frame", key="capture_frame"):
                    frame = self.capture_camera_frame()
                    if frame is not None:
                        st.session_state.camera_frame = frame
                        st.session_state.current_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        st.rerun()
        
        with col2:
            st.markdown("#### Analysis Settings")
            
            analysis_prompts = [
                "Describe what you see in this image in detail.",
                "Identify any objects and their positions.",
                "Are there any people in the image? Describe them.",
                "Read any text visible in the image.",
                "What safety hazards or risks do you notice?",
                "Describe the environment and setting."
            ]
            
            st.session_state.current_prompt = st.selectbox(
                "Analysis Prompt:", 
                analysis_prompts
            )
            
            st.session_state.analysis_interval = st.slider(
                "Analysis Interval (seconds):", 
                1.0, 30.0, 5.0, 1.0
            )
        
        # Camera feed display
        if st.session_state.camera_active:
            st.markdown("#### 📹 Live Camera Feed")
            st.info("Camera is active. Click 'Capture Frame' to analyze current view.")
        
        if st.session_state.camera_frame is not None:
            st.markdown("#### 📸 Captured Frame")
            st.image(st.session_state.camera_frame, channels="BGR", caption="Captured Frame")
            
            if st.button("🔍 Analyze Captured Frame", key="analyze_frame"):
                self.analyze_captured_frame()
        
        # Real-time results
        if st.session_state.realtime_results:
            st.markdown("#### 📊 Analysis History")
            for i, result in enumerate(reversed(st.session_state.realtime_results[-5:])):
                with st.expander(f"Analysis {len(st.session_state.realtime_results)-i} - {result['timestamp']}"):
                    st.write(result['prompt'])
                    st.write(result['result'])
    
    def render_chat_assistant(self):
        """Render chat interface"""
        st.markdown('<div class="tab-nav">', unsafe_allow_html=True)
        st.markdown("### 💬 Conversational AI Assistant")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Chat history
        chat_container = st.container()
        
        with chat_container:
            for message in st.session_state.chat_history:
                if message['role'] == 'user':
                    st.markdown(f'<div class="chat-message user-message">{message["content"]}</div>', 
                              unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="chat-message ai-message">{message["content"]}</div>', 
                              unsafe_allow_html=True)
        
        # Input section
        st.markdown("#### 💭 Type your message:")
        
        col1, col2 = st.columns([4, 1])
        
        with col1:
            user_input = st.text_area("Message:", 
                                     placeholder="Ask me anything or upload an image...",
                                     height=100,
                                     key="chat_input")
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)  # Spacing
            image_upload = st.file_uploader("📷 Image", 
                                          type=['png', 'jpg', 'jpeg'],
                                          key="chat_image")
            
            if st.button("📤 Send", key="send_chat"):
                if user_input.strip():
                    self.send_chat_message(user_input, image_upload)
    
    def render_dashboard(self):
        """Render analytics dashboard"""
        st.markdown('<div class="tab-nav">', unsafe_allow_html=True)
        st.markdown("### 📊 Analytics Dashboard")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Session overview
        st.markdown("#### 📈 Session Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Document Analyses", len([k for k in st.session_state.analysis_results.keys() 
                                              if not k.startswith('vision_qa')]))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Vision Q&As", len(st.session_state.analysis_results.get('vision_qa_results', [])))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Chat Messages", len(st.session_state.chat_history))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Real-time Analyses", len(st.session_state.realtime_results))
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Activity timeline
        if st.session_state.analysis_results or st.session_state.chat_history:
            st.markdown("#### ⏰ Recent Activity")
            
            activity_data = []
            
            # Add analysis activities
            for key in st.session_state.analysis_results.keys():
                activity_data.append({
                    'type': 'Document Analysis',
                    'activity': key.replace('_', ' ').title(),
                    'time': datetime.now().strftime("%H:%M:%S")
                })
            
            # Add chat activities
            for i, msg in enumerate(st.session_state.chat_history[-5:]):
                activity_data.append({
                    'type': 'Chat',
                    'activity': f"{msg['role'].title()}: {msg['content'][:50]}...",
                    'time': datetime.now().strftime("%H:%M:%S")
                })
            
            if activity_data:
                df_activity = pd.DataFrame(activity_data)
                st.dataframe(df_activity, width='stretch')
        
        # Model performance
        st.markdown("#### 🤖 Model Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Response time simulation
            response_times = [0.5, 1.2, 0.8, 2.1, 1.5, 0.9, 1.8]
            fig = px.line(y=response_times, title="Response Times (seconds)")
            st.plotly_chart(fig, width='stretch')
        
        with col2:
            # Analysis types distribution
            analysis_types = ['Text', 'Structure', 'Tables', 'Summary', 'Entities']
            analysis_counts = [5, 3, 2, 4, 3]
            
            fig = px.pie(values=analysis_counts, names=analysis_types, 
                        title="Analysis Types Distribution")
            st.plotly_chart(fig, width='stretch')
    
    # Helper Methods
    def run_analysis(self, analysis_type: str, analysis_func):
        """Run document analysis with loading indicator"""
        if not st.session_state.current_image:
            st.warning("Please upload an image first")
            return
        
        with st.spinner(f"Running {analysis_type.replace('_', ' ').title()}..."):
            try:
                result = analysis_func(st.session_state.current_image)
                st.session_state.analysis_results[analysis_type] = result
                st.success(f"✅ {analysis_type.replace('_', ' ').title()} completed!")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    def run_vision_qa(self, question: str):
        """Run vision Q&A analysis"""
        with st.spinner("Analyzing image..."):
            try:
                answer = self.answer_vision_question(st.session_state.current_image, question)
                
                if 'vision_qa_results' not in st.session_state.analysis_results:
                    st.session_state.analysis_results['vision_qa_results'] = []
                
                st.session_state.analysis_results['vision_qa_results'].append({
                    'question': question,
                    'answer': answer,
                    'timestamp': datetime.now().strftime("%H:%M:%S")
                })
                
                st.success("✅ Analysis completed!")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    def analyze_captured_frame(self):
        """Analyze captured camera frame"""
        if st.session_state.camera_frame is None:
            return
        
        with st.spinner("Analyzing frame..."):
            try:
                result = self.analyze_frame(st.session_state.camera_frame, 
                                          st.session_state.current_prompt)
                
                st.session_state.realtime_results.append({
                    'prompt': st.session_state.current_prompt,
                    'result': result,
                    'timestamp': datetime.now().strftime("%H:%M:%S")
                })
                
                st.success("✅ Frame analyzed!")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    def send_chat_message(self, message: str, image_file=None):
        """Send message to chat assistant"""
        # Add user message
        st.session_state.chat_history.append({
            'role': 'user',
            'content': message,
            'timestamp': datetime.now().strftime("%H:%M:%S")
        })
        
        # Process with AI
        with st.spinner("AI is thinking..."):
            try:
                image = None
                if image_file:
                    image = Image.open(image_file)
                
                response = self.query_model(message, image, temperature=0.7)
                
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': response,
                    'timestamp': datetime.now().strftime("%H:%M:%S")
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    def analyze_all_document(self):
        """Run all document analyses"""
        analyses = [
            ('text_extraction', self.extract_text),
            ('structure_analysis', self.analyze_structure),
            ('tables', self.extract_tables),
            ('summary', self.summarize_document),
            ('entities', self.extract_entities)
        ]
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, (analysis_type, func) in enumerate(analyses):
            status_text.text(f"Running {analysis_type.replace('_', ' ').title()}...")
            
            try:
                result = func(st.session_state.current_image)
                st.session_state.analysis_results[analysis_type] = result
            except Exception as e:
                st.error(f"❌ Error in {analysis_type}: {str(e)}")
            
            progress_bar.progress((i + 1) / len(analyses))
        
        status_text.text("✅ All analyses completed!")
        st.success("Complete document analysis finished!")
    
    def display_document_results(self):
        """Display document analysis results"""
        if not st.session_state.analysis_results:
            return
        
        st.markdown('<div class="result-container">', unsafe_allow_html=True)
        st.markdown("### 📊 Analysis Results")
        
        # Text extraction
        if 'text_extraction' in st.session_state.analysis_results:
            with st.expander("📝 Extracted Text"):
                text = st.session_state.analysis_results['text_extraction']
                st.code(text, language="text")
                st.metric("Words", len(text.split()))
        
        # Structure analysis
        if 'structure_analysis' in st.session_state.analysis_results:
            with st.expander("🏗️ Document Structure"):
                structure = st.session_state.analysis_results['structure_analysis']
                if 'document_type' in structure:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Type:** {structure.get('document_type')}")
                        st.write(f"**Language:** {structure.get('language')}")
                    with col2:
                        st.write(f"**Quality:** {structure.get('quality_assessment')}")
                else:
                    st.json(structure)
        
        # Tables
        if 'tables' in st.session_state.analysis_results:
            with st.expander("📊 Extracted Tables"):
                tables = st.session_state.analysis_results['tables']
                if isinstance(tables, list) and tables:
                    st.metric("Tables Found", len(tables))
                    for i, table in enumerate(tables[:3]):  # Show first 3 tables
                        if 'headers' in table and 'rows' in table:
                            st.write(f"**Table {i+1}:**")
                            df = pd.DataFrame(table['rows'], columns=table['headers'])
                            st.dataframe(df, width='stretch')
        
        # Summary
        if 'summary' in st.session_state.analysis_results:
            with st.expander("📋 Document Summary"):
                st.markdown(st.session_state.analysis_results['summary'])
        
        # Entities
        if 'entities' in st.session_state.analysis_results:
            with st.expander("🏷️ Named Entities"):
                entities = st.session_state.analysis_results['entities']
                if 'error' not in entities:
                    for entity_type, entity_list in entities.items():
                        if isinstance(entity_list, list) and entity_list:
                            st.write(f"**{entity_type.replace('_', ' ').title()}:** {', '.join(entity_list[:5])}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    def export_session(self):
        """Export session data"""
        session_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'analysis_results': st.session_state.analysis_results,
            'chat_history': st.session_state.chat_history,
            'realtime_results': st.session_state.realtime_results
        }
        
        json_data = json.dumps(session_data, indent=2, default=str)
        
        st.download_button(
            label="📥 Download Session Data",
            data=json_data,
            file_name=f"ai_assistant_session_{int(time.time())}.json",
            mime="application/json"
        )
    
    def run(self):
        """Main application runner"""
        load_css()
        
        # Render components
        self.render_header()
        self.render_sidebar()
        
        st.markdown("---")
        
        # Main application tabs
        self.render_main_tabs()
        
        # Footer
        st.markdown("---")
        st.markdown(
            '<p style="text-align: center; color: #999; font-size: 0.9rem;">'
            '🤖 Unified AI Assistant • Built with ❤️ using Streamlit • Powered by Qwen3-VL • 100% Local Processing'
            '</p>', 
            unsafe_allow_html=True
        )

def launch_streamlit():
    """Launch this file with Streamlit"""
    import subprocess
    import sys
    import webbrowser
    
    print("🤖 Unified AI Assistant - Complete Vision-Language System")
    print("=" * 60)
    print("📄 Document Analysis • 👁️ Vision Q&A • 📹 Real-time Vision • 💬 Chat")
    print("=" * 60)
    
    # Check LM Studio
    print("\n🔌 Checking LM Studio connection...")
    try:
        response = requests.get("http://localhost:1234/v1/models", timeout=5)
        if response.status_code == 200:
            print("✅ LM Studio API is accessible")
        else:
            print("⚠️  LM Studio API may not be running properly")
    except:
        print("❌ Cannot connect to LM Studio API")
        print("   Please ensure LM Studio is running with Local Server enabled")
    
    print("\n🚀 Starting Unified AI Assistant...")
    print("🌐 Opening browser at http://localhost:8501")
    print("=" * 60)
    
    # Open browser after delay
    def open_browser():
        time.sleep(3)
        webbrowser.open("http://localhost:8501")
    
    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            __file__,
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false",
            "--theme.primaryColor", "#667eea",
            "--theme.backgroundColor", "#ffffff",
            "--theme.secondaryBackgroundColor", "#f8f9ff",
            "--theme.textColor", "#333333"
        ])
    except KeyboardInterrupt:
        print("\n👋 Shutting down...")
    except Exception as e:
        print(f"\n❌ Error: {e}")

def main():
    """Main entry point"""
    import sys
    
    # Check if launched with --launch flag
    if len(sys.argv) > 1 and sys.argv[1] == "--launch":
        launch_streamlit()
    else:
        # Normal Streamlit execution
        app = UnifiedAIAssistant()
        app.run()

if __name__ == "__main__":
    main()
