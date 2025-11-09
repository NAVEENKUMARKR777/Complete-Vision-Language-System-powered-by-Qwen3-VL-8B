# 🤖 Unified AI Assistant

**Complete Vision-Language System powered by Qwen3-VL-8B**

A stunning, all-in-one Streamlit application that combines document analysis, vision Q&A, real-time camera processing, and conversational AI - all running 100% locally on your machine with complete privacy.

## 🚀 Quick Start

### 1. Setup LM Studio
1. Download and install [LM Studio](https://lmstudio.ai/)
2. Launch LM Studio
3. Search for "Qwen3-VL-8B" and download the model
4. Load the model and enable the **Local Server**:
   - Go to Settings ⚙️ (bottom-right)
   - Under "Developer / Local LLM Service", check "Enable Local LLM Service"
   - Default API endpoint: `http://localhost:1234/v1`

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Application

**Option 1: Quick Launch (Recommended)**
```bash
python ai_assistant.py --launch
```

**Option 2: Direct Streamlit**
```bash
streamlit run ai_assistant.py
```

The web interface will open at: **http://localhost:8501**

## ✨ Features

### 📄 Document Analysis
- **Text Extraction** - OCR with structure preservation
- **Structure Analysis** - Document type detection and layout mapping
- **Table Extraction** - Automatic table detection with CSV export
- **Summarization** - Comprehensive document summaries
- **Entity Extraction** - Named entity recognition (people, places, dates, amounts)
- **Batch Processing** - Process multiple documents efficiently

### 👁️ Vision Q&A
- **Interactive Q&A** - Ask questions about any image
- **Preset Questions** - Quick access to common queries
- **Detailed Analysis** - Scene description, object identification
- **Text Recognition** - Read text from images
- **Visual Understanding** - Colors, mood, composition analysis

### 📹 Real-time Vision
- **Camera Integration** - Live camera feed processing
- **Frame Capture** - Capture and analyze specific moments
- **Customizable Prompts** - Tailor analysis to your needs
- **Analysis History** - Track real-time results
- **Safety Monitoring** - Detect hazards and risks

### 💬 Chat Assistant
- **Conversational AI** - Natural language interactions
- **Image Support** - Upload images during chat
- **Context Awareness** - Maintains conversation history
- **Multi-modal** - Combines text and vision understanding

### 📊 Analytics Dashboard
- **Session Statistics** - Track all activities
- **Performance Metrics** - Response times and usage
- **Activity Timeline** - Recent operations log
- **Visual Analytics** - Interactive charts and graphs
- **Data Export** - Save session data as JSON

## 🔧 Advanced Usage

### Custom API Configuration
All applications support custom LM Studio endpoints:

```python
# Example: Custom configuration
analyzer = DocumentAnalyzer(
    api_base="http://localhost:1234/v1",
    model_name="qwen3-vl-8b"
)
```

### Batch Processing
Process multiple documents efficiently:

```python
from document_analyzer import DocumentAnalyzer

analyzer = DocumentAnalyzer()
image_paths = ["doc1.jpg", "doc2.jpg", "doc3.jpg"]
results = analyzer.process_document_batch(image_paths)

# Save results
import json
with open("analysis_results.json", "w") as f:
    json.dump(results, f, indent=2)
```

### Custom Prompts
Create specialized analysis prompts:

```python
# Medical document analysis
medical_prompt = """Analyze this medical document and extract:
1. Patient information
2. Diagnosis information  
3. Treatment recommendations
4. Medication details
5. Follow-up instructions
Maintain HIPAA compliance and privacy."""

result = analyzer.query_model(medical_prompt, "medical_report.jpg")
```

## 🏗️ Building Your Own Applications

### Basic API Usage

```python
import requests
import base64

def query_qwen3_vl(prompt, image_path):
    # Encode image
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()
    
    # Prepare request
    payload = {
        "model": "qwen3-vl-8b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}
                    }
                ]
            }
        ],
        "max_tokens": 1000,
        "temperature": 0.7
    }
    
    # Send request
    response = requests.post(
        "http://localhost:1234/v1/chat/completions",
        json=payload
    )
    
    return response.json()['choices'][0]['message']['content']
```

### Application Ideas

1. **Accessibility Assistant**
   - Real-time scene description for visually impaired users
   - Text-to-speech for printed materials
   - Navigation assistance

2. **Quality Control System**
   - Manufacturing defect detection
   - Product inspection
   - Compliance checking

3. **Educational Tools**
   - Homework helper
   - Math problem solving from images
   - Diagram analysis

4. **Security & Safety**
   - Intrusion detection
   - Hazard identification
   - Emergency response assistance

5. **Creative Applications**
   - Art analysis and description
   - Design feedback
   - Style transfer suggestions

## 🛠️ Troubleshooting

### Common Issues

1. **Connection Refused**
   - Ensure LM Studio is running
   - Check if Local Server is enabled
   - Verify port (default: 1234)

2. **Model Not Found**
   - Make sure Qwen3-VL-8B is downloaded in LM Studio
   - Check model name matches exactly

3. **Memory Issues**
   - Reduce image resolution before processing
   - Lower `max_tokens` parameter
   - Close other applications

4. **Slow Response**
   - Check GPU usage in LM Studio
   - Adjust temperature and other parameters
   - Consider using smaller images

### Performance Optimization

```python
# Optimize for speed
payload = {
    "model": "qwen3-vl-8b",
    "messages": [...],
    "max_tokens": 200,  # Reduce for faster responses
    "temperature": 0.1,  # Lower for more deterministic output
    "stream": False  # Disable streaming for batch processing
}
```

## 📋 Requirements

- **LM Studio** with Qwen3-VL-8B model
- **Python 3.8+**
- **8GB+ RAM** recommended
- **GPU support** optional but recommended

### Hardware Recommendations

- **Minimum**: 8GB RAM, CPU-only inference
- **Recommended**: 16GB RAM, GPU with 6GB+ VRAM
- **Optimal**: 32GB RAM, GPU with 12GB+ VRAM

## 🔒 Privacy & Security

- **100% Local Processing**: No data leaves your machine
- **No API Keys**: Everything runs locally
- **No Internet Required**: Works completely offline
- **Private Data**: Sensitive documents never transmitted

## 📚 Additional Resources

- [LM Studio Documentation](https://lmstudio.ai/docs/)
- [Qwen3-VL Model Page](https://huggingface.co/Qwen/Qwen3-VL-8B)
- [OpenAI API Compatibility](https://platform.openai.com/docs/api-reference)

## 🤝 Contributing

Feel free to modify and extend these applications for your specific needs. The modular design makes it easy to add new features and capabilities.

---

**Note**: These applications are designed for educational and personal use. Always verify critical information and use AI outputs as assistance rather than definitive answers.
