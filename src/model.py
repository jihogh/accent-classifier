from transformers import Wav2Vec2Model
import torch.nn as nn

class AccentClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        
        # keep CNN feature extractor frozen (we don't want to update those params)
        for param in self.wav2vec2.feature_extractor.parameters():
            param.requires_grad = False
        
        self.classification_head = nn.Linear(768, num_classes)
        
    
    def forward(self, x):
        outputs = self.wav2vec2(x)
        hidden_states = outputs.last_hidden_state
        means = hidden_states.mean(dim=1)
        
        classification = self.classification_head(means)
        
        return classification