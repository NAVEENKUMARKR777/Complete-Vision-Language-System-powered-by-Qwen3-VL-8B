# 🚀 Quick Start Guide

## Installation (One-Time Setup)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup LM Studio
1. Download [LM Studio](https://lmstudio.ai/)
2. Install and launch LM Studio
3. Download Qwen3-VL-8B model (search in app)
4. Load the model
5. Enable Local Server:
   - Click Settings ⚙️ (bottom-right)
   - Enable "Local LLM Service"
   - Default port: 1234

## Running the App

### Quick Launch (Recommended)
```bash
python ai_assistant.py --launch
```

### Manual Launch
```bash
streamlit run ai_assistant.py
```

Then open: **http://localhost:8501**

## Features Overview

### 📄 Document Analysis Tab
1. Upload document image
2. Click analysis buttons:
   - **Extract Text** - Get all text from document
   - **Analyze Structure** - Understand document layout
   - **Extract Tables** - Get tables as CSV
   - **Summarize** - Get document summary
   - **Extract Entities** - Find names, dates, amounts
   - **Analyze All** - Run everything at once

### 👁️ Vision Q&A Tab
1. Upload any image
2. Ask questions or choose preset
3. Click "Analyze Image"
4. Get detailed AI responses

### 📹 Real-time Vision Tab
1. Click "Start Camera"
2. Select analysis prompt
3. Click "Capture Frame"
4. Click "Analyze Captured Frame"
5. View results in history

### 💬 Chat Assistant Tab
1. Type your message
2. Optionally upload an image
3. Click "Send"
4. Have a conversation with AI

### 📊 Dashboard Tab
- View session statistics
- See activity timeline
- Download session data

## Troubleshooting

**Can't connect to LM Studio?**
- Check LM Studio is running
- Verify Local Server is enabled
- Port should be 1234

**Slow responses?**
- Reduce image resolution
- Lower max_tokens in settings
- Check GPU usage

**Import errors?**
- Run: `pip install -r requirements.txt`
- Check Python version (3.8+)

## Tips

- **Better Results**: Use clear, high-quality images
- **Faster Processing**: Resize large images before upload
- **Privacy**: Everything runs locally, no internet needed
- **Export Data**: Use dashboard to export session results

## Support

For issues, check README.md for detailed documentation.
