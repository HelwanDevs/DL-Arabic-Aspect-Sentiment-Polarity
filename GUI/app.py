"""
NLP Review Analyzer - Desktop Application
Built with PySide6

This is the main application file containing the UI for analyzing user reviews
using NLP models.
"""

import sys
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QTextEdit, QPushButton, QComboBox, QFrame,QProgressBar, QLineEdit
)
from PySide6.QtCore import Qt, QSize, QTimer
from PySide6.QtGui import QIcon, QFont, QColor, QPixmap
from datetime import datetime
import baseline ,advanced, hotel_models

POLARITY_STYLES = {
    "Positive": ("😊", "#2ecc71"),
    "Negative": ("😠", "#e74c3c"),
    "Neutral": ("😐", "#f39c12"),
}

class ResultCard(QFrame):
    """Custom card widget for displaying results"""
    def __init__(self, title, value, parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)

        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(16, 12, 16, 12)

        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 10))
        title_label.setStyleSheet("color: #888888; font-weight: 500;")

        self.value_label = QLabel(value)
        self.value_label.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.value_label.setStyleSheet("color: #0196da;")
        self.value_label.setWordWrap(True)

        layout.addWidget(title_label)
        layout.addWidget(self.value_label)
        layout.addStretch()

        self.setLayout(layout)

    def set_value(self, value, color="#0196da"):
        self.value_label.setText(str(value))
        self.value_label.setStyleSheet(f"color: {color};")


class ProbabilityRow(QWidget):
    """Horizontal bar showing Softmax probability for a polarity class."""
    def __init__(self, label_text, color, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(12)

        self.name_label = QLabel(label_text)
        self.name_label.setFixedWidth(90)
        self.name_label.setFont(QFont("Segoe UI", 10, QFont.Bold))

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(True)
        self.bar.setFormat("%p%")
        self.bar.setStyleSheet(f"""
            QProgressBar {{
                border: 1px solid #3a3a3d;
                border-radius: 6px;
                background-color: #252528;
                text-align: center;
                color: #ffffff;
                height: 22px;
            }}
            QProgressBar::chunk {{
                background-color: {color};
                border-radius: 5px;
            }}
        """)

        layout.addWidget(self.name_label)
        layout.addWidget(self.bar)
        self.setLayout(layout)

    def set_probability(self, prob_percent):
        self.bar.setValue(int(round(prob_percent)))


class NLPReviewAnalyzer(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.models = {}
        self.setWindowTitle("Arabic Aspect Semantic Analyzer")
        self.setWindowIcon(QIcon())
        self.setGeometry(100, 100, 1000, 900)
        
        # Load stylesheet
        self.load_stylesheet()
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(20)
        
        # Header
        header = self.create_header()
        main_layout.addLayout(header)
        
        # Input section
        input_section = self.create_input_section()
        main_layout.addLayout(input_section)
        
        # Results section
        self.results_section = self.create_results_section()
        main_layout.addLayout(self.results_section)
        
        # Add stretch to push everything to the top
        main_layout.addStretch()
        
        central_widget.setLayout(main_layout)
    
    def load_stylesheet(self):
        """Load QSS stylesheet"""
        try:
            with open('styles.qss', 'r') as f:
                self.setStyleSheet(f.read())
        except FileNotFoundError:
            print("Warning: styles.qss not found. Using default styling.")
            self.setStyleSheet(self.get_default_stylesheet())
    
    def get_default_stylesheet(self):
        """Fallback default stylesheet"""
        return """
        QMainWindow {
            background-color: #1a1a1c;
        }
        QLabel {
            color: #ffffff;
        }
        """
    
    def create_header(self):
        """Create application header"""
        layout = QVBoxLayout()
        
        title = QLabel("Arabic Aspect Semantic Analyzer")
        title.setFont(QFont("Segoe UI", 28, QFont.Bold))
        title.setStyleSheet("color: #0196da; margin-bottom: 8px;")
    
        layout.addWidget(title)
        return layout
    
    def create_input_section(self):
        """Create input section with review field and model selector"""
        layout = QVBoxLayout()
        layout.setSpacing(12)
        
        # Input label
        input_label = QLabel("Arabic sentence Input")
        input_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        layout.addWidget(input_label)
        
        # Review text area
        self.review_input = QTextEdit()
        self.review_input.setPlaceholderText("Enter sentence here...")
        self.review_input.setMinimumHeight(120)
        self.review_input.setMaximumHeight(180)
        layout.addWidget(self.review_input)
        
        aspect_label = QLabel("Target Aspect Term")
        aspect_label.setFont(QFont("Segoe UI", 11, QFont.Bold))
        layout.addWidget(aspect_label)

        self.aspect_input = QLineEdit()
        self.aspect_input.setLayoutDirection(Qt.RightToLeft)
        self.aspect_input.setPlaceholderText("Enter Aspect here...")
        layout.addWidget(self.aspect_input)
        
        # Model selector section
        selector_layout = QHBoxLayout()
        selector_layout.setSpacing(12)
        
        model_label = QLabel("Select Model:")
        model_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        selector_layout.addWidget(model_label)
        
        self.model_selector = QComboBox()
        self.model_selector.addItems(["LSTM", "BERT", "BERT (OG)", "BERT (R-Drop)"])
        self.model_selector.setMinimumWidth(200)
        selector_layout.addWidget(self.model_selector)
        
        selector_layout.addStretch()
        layout.addLayout(selector_layout)
        
        # Analyze button
        button_layout = QHBoxLayout()
        self.analyze_button = QPushButton("🔍 Predict sentiment")
        self.analyze_button.setMinimumHeight(45)
        self.analyze_button.setMaximumWidth(300)
        self.analyze_button.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.analyze_button.setCursor(Qt.PointingHandCursor)
        
        # REPLACE THIS: Add real NLP model analysis function
        self.analyze_button.clicked.connect(self.on_analyze_clicked)
        
        button_layout.addWidget(self.analyze_button)
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        return layout
    
    def create_results_section(self):
        """Create results dashboard section"""
        layout = QVBoxLayout()
        layout.setSpacing(16)
        
        # Results title
        results_label = QLabel("Analysis Results")
        results_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        results_label.setStyleSheet("margin-top: 20px;")
        layout.addWidget(results_label)
        
        # Results grid - Top row (Sentiment, Score, Confidence)
        top_grid = QHBoxLayout()
        top_grid.setSpacing(12)
        
        self.aspect_card = ResultCard("Target Aspect", "-")
        top_grid.addWidget(self.aspect_card)        
        # Sentiment Result
        self.sentiment_card = ResultCard("Predicted Polarity", "Waiting for input...")
        top_grid.addWidget(self.sentiment_card)
        
        
        # Confidence
        self.confidence_card = ResultCard("Confidence", "-")
        top_grid.addWidget(self.confidence_card)
        
        layout.addLayout(top_grid)
        
        probs_label = QLabel("Class Probabilities (Linear Layer + Softmax)")
        probs_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        probs_label.setStyleSheet("color: #888888; margin-top: 10px;")
        layout.addWidget(probs_label)

        probs_frame = QFrame()
        probs_layout = QVBoxLayout()
        probs_layout.setContentsMargins(16, 12, 16, 12)
        probs_layout.setSpacing(10)

        self.prob_rows = {
            "Positive": ProbabilityRow("Positive", "#2ecc71"),
            "Negative": ProbabilityRow("Negative", "#e74c3c"),
            "Neutral": ProbabilityRow("Neutral", "#f39c12"),
        }
        for row in self.prob_rows.values():
            probs_layout.addWidget(row)

        probs_frame.setLayout(probs_layout)
        layout.addWidget(probs_frame)
        
        return layout
    
    def get_model(self, model_name):
        if model_name not in self.models:
            if model_name == "LSTM":
                self.models[model_name] = baseline.BaselineModel()
            elif model_name == "BERT":
                self.models[model_name] = advanced.AdvancedModel()
            elif model_name == "BERT (OG)":
                self.models[model_name] = hotel_models.HotelOGModel()
            elif model_name == "BERT (R-Drop)":
                self.models[model_name] = hotel_models.HotelRDropModel()
        return self.models[model_name]

    def on_analyze_clicked(self):
        """Handle analyze button click"""
        review = self.review_input.toPlainText().strip()
        aspect = self.aspect_input.text().strip()
        model_name = self.model_selector.currentText()

        if not review:
            self.sentiment_card.set_value("Please enter a sentence", "#e74c3c")
            return
        if not aspect:
            self.sentiment_card.set_value("Please enter an aspect", "#e74c3c")
            return

        model = self.get_model(model_name)
        result = model.predict(review, aspect)
        self.update_results(result, aspect)
    
    def get_fake_analysis(self, review):
        """
        REPLACE THIS FUNCTION with your real NLP model analysis
        
        This function should:
        1. Tokenize the review
        2. Run it through your NLP model (BERT or Custom)
        3. Extract sentiment classification
        4. Calculate confidence scores
        5. Extract keywords
        6. Generate explanation
        
        Return format should match the structure below
        """
        
        # Fake analysis logic - REPLACE with real model
        sentiment = "Positive" if any(word in review.lower() for word in ["good", "great", "love", "amazing", "excellent", "best"]) else "Negative"
        score = 92 if sentiment == "Positive" else 35
        confidence = 94.2 if sentiment == "Positive" else 87.5
        
        # Fake keywords extraction - REPLACE with real NLP extraction
        keywords = ["excellent", "amazing", "love", "recommend"]
        
        # Fake NLP reasoning - REPLACE with real explanation generation
        reasoning = f"The NLP detected a {sentiment.lower()} sentiment based on the presence of positive keywords and neutral language patterns. The review expresses satisfaction with the product/service."
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'reasoning': reasoning
        }
    
    def update_results(self, result, aspect_text):
        polarity = result["polarity"]
        confidence = result["confidence"]
        probs = result.get("probabilities", {})

        emoji, color = POLARITY_STYLES.get(polarity, ("❓", "#0196da"))

        self.aspect_card.set_value(aspect_text, "#ffffff")
        self.sentiment_card.set_value(f"{emoji} {polarity}", color)
        self.confidence_card.set_value(f"{confidence:.2f}%", "#0196da")

        for cls_name, row in self.prob_rows.items():
            row.set_probability(probs.get(cls_name, 0.0))


def main():
    app = QApplication(sys.argv)
    window = NLPReviewAnalyzer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
