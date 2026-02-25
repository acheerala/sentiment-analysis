"""
Unit tests for the preprocessing and model components.

Run with:
    pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from src.data.preprocessing import TextPreprocessor, SequenceProcessor


class TestTextPreprocessor:
    def setup_method(self):
        self.preprocessor = TextPreprocessor()

    def test_lowercase(self):
        result = self.preprocessor.clean("This IS Uppercase")
        assert result == result.lower()

    def test_removes_html(self):
        result = self.preprocessor.clean("<b>Bold text</b>")
        assert "<b>" not in result and "</b>" not in result

    def test_removes_urls(self):
        result = self.preprocessor.clean("Visit https://example.com for more")
        assert "https" not in result

    def test_preserves_negation(self):
        result = self.preprocessor.clean("not bad at all")
        assert "not" in result

    def test_empty_string(self):
        assert self.preprocessor.clean("") == ""

    def test_non_string(self):
        assert self.preprocessor.clean(None) == ""

    def test_batch_clean(self):
        texts = ["Great movie!", "Terrible film."]
        results = self.preprocessor.clean_batch(texts)
        assert len(results) == 2
        assert all(isinstance(r, str) for r in results)


class TestSequenceProcessor:
    def setup_method(self):
        self.processor = SequenceProcessor()
        self.sample_texts = [
            "great movie loved it",
            "terrible film hated it",
            "average okay nothing special",
        ]
        self.processor.fit(self.sample_texts)

    def test_fit_creates_tokenizer(self):
        assert self.processor.tokenizer is not None

    def test_transform_returns_numpy(self):
        result = self.processor.transform(["great movie"])
        assert isinstance(result, np.ndarray)

    def test_transform_pads_correctly(self):
        from configs.config import data_config
        result = self.processor.transform(["short text"])
        assert result.shape[1] == data_config.max_sequence_length

    def test_vocab_size_positive(self):
        assert self.processor.vocab_size > 0

    def test_transform_before_fit_raises(self):
        fresh = SequenceProcessor()
        with pytest.raises(RuntimeError):
            fresh.transform(["test"])


class TestModelBuild:
    def test_model_compiles(self):
        from src.models.sentiment_model import build_sentiment_model, compile_model
        model = build_sentiment_model(vocab_size=5000)
        model = compile_model(model, learning_rate=1e-3)
        assert model is not None
        assert model.count_params() > 0

    def test_model_output_shape(self):
        from src.models.sentiment_model import build_sentiment_model
        import numpy as np
        from configs.config import data_config
        model = build_sentiment_model(vocab_size=5000)
        dummy_input = np.zeros((2, data_config.max_sequence_length))
        output = model.predict(dummy_input, verbose=0)
        assert output.shape == (2, 1)
        assert all(0 <= p <= 1 for p in output.flatten())
