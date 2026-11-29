# AI Comment Analyzer - Desktop Application

A modern PyQt/PySide6 desktop application for analyzing user comments with NLP-powered sentiment analysis.

## Features

- **Modern Dark UI** - Professional dark theme with primary blue accent (#0196da)
- **Comment Input** - Large multiline text area with placeholder text
- **Model Selection** - Dropdown to choose between BERT or Custom NLP models
- **Analysis Dashboard** - Beautiful result cards displaying:
  - Sentiment Result (Positive 😊 / Negative 😠)
  - Prediction Score (e.g., 92% Positive)
  - Confidence/Accuracy (e.g., 95.4%)
  - NLP Reasoning (explanation of the prediction)
  - Keywords Detected (highlighted sentiment keywords)
- **Responsive Design** - Scalable and adaptive UI
- **Professional Styling** - Custom QSS stylesheet with gradients and hover effects

## Project Structure

```
├── app.py              # Main application with UI
├── styles.qss          # QSS stylesheet (dark theme)
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Clone/Navigate to project directory**:
   ```bash
   cd "DL-Arabic-Sentiment-Polarity"
   ```

2. **Create virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

```bash
python -X utf8 app.py
```

The application window will open with the dark theme and all UI components ready for use.

## UI Components Reference

### Main Components

| Component | Class | Purpose |
|-----------|-------|---------|
| Comment Input | `QTextEdit` | Large text area for user input |
| Model Selector | `QComboBox` | Dropdown for model selection |
| Analyze Button | `QPushButton` | Trigger analysis |
| Result Cards | `ResultCard` | Display metrics |
| Keyword Tags | `KeywordTag` | Display detected keywords |

### Styling Guide

Colors used in the application:
- **Primary Blue**: `#0196da` (buttons, highlights)
- **Dark Background**: `#1a1a1c` (main background)
- **Card Background**: `#242427` (input fields, cards)
- **Border Color**: `#333335` (element borders)
- **Text Color**: `#ffffff` (primary text)
- **Secondary Text**: `#888888` (labels, hints)

### Customizing the Theme

Edit `styles.qss` to modify:
- Colors: Change hex values like `#0196da`
- Fonts: Modify `font-family` and `font-size`
- Borders: Adjust `border-radius` and `border-width`
- Spacing: Change `padding` and `margin` values

## Architecture

### File Organization

```
app.py (1200+ lines)
├── AICommentAnalyzer (QMainWindow)
│   ├── __init__()
│   ├── load_stylesheet()
│   ├── create_header()
│   ├── create_input_section()
│   ├── create_results_section()
│   ├── on_analyze_clicked()  ← WHERE TO INTEGRATE NLP
│   ├── get_fake_analysis()   ← REPLACE WITH REAL MODEL
│   └── update_results()
├── ResultCard (QFrame)
└── KeywordTag (QFrame)
```


## Troubleshooting

### Application won't start
- Ensure PySide6 is installed: `pip install -r requirements.txt`
- Check Python version: `python --version` (must be 3.8+)

### Styling not applied
- Verify `styles.qss` is in the same directory as `app.py`
- Check file permissions and encoding (UTF-8)

### Model integration issues
- Ensure your model function returns the correct dictionary format
- Test model separately before integrating
- Add print statements for debugging

## Performance Tips

- Cache model predictions for duplicate comments
- Use threading for long-running model analysis (prevent UI freezing)
- Consider loading models on startup instead of per-request

```python
from PySide6.QtCore import QThread, Signal

class AnalysisWorker(QThread):
    finished = Signal(dict)
    
    def __init__(self, comment, model):
        super().__init__()
        self.comment = comment
        self.model = model
    
    def run(self):
        result = self.analyze(self.comment, self.model)
        self.finished.emit(result)
```

## Future Enhancements

- [ ] Add model training interface
- [ ] Implement result export (PDF/CSV)
- [ ] Add comment history/logging
- [ ] Real-time analysis statistics
- [ ] Multi-language support
- [ ] Batch analysis feature
- [ ] Custom model upload

## License

This project is open source and available for educational and commercial use.

## Support

For questions about the UI implementation, refer to the inline comments in `app.py`.

For NLP integration help, consult the specific library documentation:
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- spaCy: https://spacy.io/
- NLTK: https://www.nltk.org/
