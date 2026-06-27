from transformers import AutoTokenizer, AutoModel
import torch
import spacy
import textstat
import numpy as np
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import nltk

nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

nlp = spacy.load("en_core_web_sm")
STOPWORDS = set(stopwords.words("english"))

class FeatureExtractor:
    def __init__(self, model_name="emilyalsentzer/Bio_ClinicalBERT"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def get_ssl_features(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length"
        )
        with torch.no_grad():
            output = self.model(**tokens)
        embedding = output.last_hidden_state.mean(dim=1).squeeze(0)
        return embedding

    def get_linguistic_features(self, text: str) -> torch.Tensor:
        doc = nlp(text)
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        content_words = [w for w in words if w.isalpha() and w not in STOPWORDS]

        features = []

        ttr = len(set(words)) / (len(words) + 1e-6)
        features.append(ttr)

        sent_lengths = [len(word_tokenize(s)) for s in sentences]
        features.append(np.mean(sent_lengths) if sent_lengths else 0)
        features.append(np.std(sent_lengths) if sent_lengths else 0)

        features.append(len(content_words) / (len(words) + 1e-6))

        features.append(textstat.flesch_reading_ease(text))
        features.append(textstat.gunning_fog(text))

        coherence_scores = self._sentence_coherence(doc, sentences)
        features.append(np.mean(coherence_scores) if coherence_scores else 0)
        features.append(np.min(coherence_scores) if coherence_scores else 0)

        depths = [self._tree_depth(sent.root) for sent in doc.sents]
        features.append(np.mean(depths) if depths else 0)

        pronouns = [t for t in doc if t.pos_ == "PRON"]
        features.append(len(pronouns) / (len(list(doc)) + 1e-6))

        negations = [t for t in doc if t.dep_ == "neg"]
        features.append(len(negations) / (len(sentences) + 1e-6))

        bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
        repetition = 1 - (len(set(bigrams)) / (len(bigrams) + 1e-6))
        features.append(repetition)

        features.append(min(len(words) / 500.0, 1.0))

        return torch.tensor(features, dtype=torch.float32)

    def _sentence_coherence(self, doc, sentences):
        scores = []
        sent_list = list(doc.sents)
        for i in range(len(sent_list) - 1):
            v1 = sent_list[i].vector
            v2 = sent_list[i+1].vector
            norm = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
            scores.append(np.dot(v1, v2) / norm)
        return scores

    def _tree_depth(self, token):
        if not list(token.children):
            return 0
        return 1 + max(self._tree_depth(child) for child in token.children)