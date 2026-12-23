
import torch
import torch.nn as nn


class LSTMDecoder(nn.Module):

    def __init__(
        self,
        feature_size,
        embedding_size,
        hidden_size,
        vocab_size,
        num_layers=1,
        dropout=0.3
    ):
        super().__init__()

        
        self.feature_to_hidden = nn.Linear(
            feature_size, hidden_size
        )

        
        self.feature_to_cell = nn.Linear(
            feature_size, hidden_size
        )

       
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_size,
            padding_idx=0
        )

        
        self.lstm = nn.LSTM(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

       
        self.fc = nn.Linear(
            hidden_size,
            vocab_size
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, features, captions):

        
        hidden = torch.tanh(
            self.feature_to_hidden(features)
        )

        cell = torch.tanh(
            self.feature_to_cell(features)
        )

        
        hidden = hidden.unsqueeze(0)
        cell = cell.unsqueeze(0)

        
        captions = captions[:, :-1]

        
        embeddings = self.dropout(
            self.embedding(captions)
        )

        
        outputs, _ = self.lstm(
            embeddings,
            (hidden, cell)
        )

        
        outputs = self.fc(outputs)

        return outputs
