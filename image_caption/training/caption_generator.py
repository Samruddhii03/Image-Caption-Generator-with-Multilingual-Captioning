import torch
import torch.nn as nn


class CaptionGenerator(nn.Module):
    """An LSTM that sees the image first and then writes the caption word by word."""

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, feature_size=2048):
        super().__init__()
        self.image = nn.Linear(feature_size, embed_size)  # The image has to look like a word to the LSTM
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        """Scores for the word that follows each word in `captions`."""
        inputs = torch.cat((self.image(features).unsqueeze(1), self.embed(captions)), 1)
        outputs, _ = self.lstm(inputs)
        return self.fc(outputs[:, 1:])  # The first output belongs to the image, not to a word

    @torch.inference_mode()
    def generate(self, features, start, end, max_length=20):
        """The most likely next word each time. Returns a list of word numbers for each image."""
        _, state = self.lstm(self.image(features).unsqueeze(1))
        word = torch.full((len(features), 1), start, device=features.device)
        steps = []
        for _ in range(max_length):
            output, state = self.lstm(self.embed(word), state)
            word = self.fc(output).argmax(-1)
            steps.append(word)
        rows = torch.cat(steps, 1).tolist()
        return [row[:row.index(end)] if end in row else row for row in rows]
