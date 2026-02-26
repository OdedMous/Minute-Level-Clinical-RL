import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)  # Changed to (1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]  # Changed indexing

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, query, key, value):
        attn_output, attn_weights = self.mha(query, key, value, need_weights=True, average_attn_weights=False)
        return attn_output, attn_weights

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = nn.ReLU()

    def forward(self, src):
        src2, self.attn_weights = self.self_attn(src, src, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class EncoderBasedNetwork(nn.Module):
    def __init__(self, state_dim, embed_dim, action_dim, sequence_length, num_layers, nhead, encoder_linear_dim,
                 dropout=0.1, pos_embedding_type="learnable", pooling_strategy="last"):
        super().__init__()

        self.nhead = nhead


        # Input projection layer (embed_dim should be some number that is devisble by 2 and also devisble by the nhead)
        self.input_projection = nn.Linear(state_dim, embed_dim)
        self.input_bn = nn.BatchNorm1d(embed_dim)  # Batch normalization after input projection
        self.input_relu = nn.ReLU()  # ReLU activation after input projection

        self.pos_embedding_type = pos_embedding_type
        self.pooling_strategy = pooling_strategy

        # Conditional initialization based on embedding type
        if self.pos_embedding_type == "sine":
            self.pos_encoder = PositionalEncoding(d_model=embed_dim, max_len=sequence_length)
        elif self.pos_embedding_type == "learnable":
            self.pos_embedding = nn.Embedding(sequence_length, embed_dim)
            position_indices = torch.arange(sequence_length).unsqueeze(0)  # Shape: [1, sequence_length]
            self.register_buffer("position_indices", position_indices)
        else:
            raise ValueError("embedding_type must be either 'sine' or 'learnable'")

        # Encoder layers
        self.layers = nn.ModuleList([CustomTransformerEncoderLayer(embed_dim, nhead, dim_feedforward=encoder_linear_dim, dropout=dropout) for _ in range(num_layers)])

        # Batch normalization after transformer layers
        self.transformer_bn = nn.BatchNorm1d(embed_dim)
        self.transformer_relu = nn.ReLU()  # ReLU after transformer batch norm

        # Output layer
        self.fc_out_relu = nn.ReLU()
        self.fc_out = nn.Linear(embed_dim, action_dim)
        self.fc_out_bn = nn.BatchNorm1d(action_dim)


    def forward(self, state):
        batch_size, seq_len, _ = state.size()

        # Project the input state to the target dimension (embed_dim)
        state = self.input_projection(state)
        state = self.input_bn(state.transpose(1, 2)).transpose(1, 2)
        state = self.input_relu(state)

        # Apply positional encoding
        if self.pos_embedding_type == "sine":
            transformer_input = self.pos_encoder(state)
        elif self.pos_embedding_type == "learnable":
            # Use the registered buffer for position indices
            pos_embeddings = self.pos_embedding(self.position_indices.expand(batch_size, seq_len))
            transformer_input = state + pos_embeddings

        # Pass through encoder layers
        for layer in self.layers:
            transformer_input = layer(transformer_input)

        # Batch normalization after transformer layers
        transformer_input = self.transformer_bn(transformer_input.transpose(1, 2)).transpose(1, 2)
        transformer_input = self.transformer_relu(transformer_input)

        # Apply pooling strategy
        if self.pooling_strategy == "last":
            # Use the output of the last timestep for the Q-value
            pooled_output = transformer_input[:, -1, :]  # Shape: [batch_size, state_dim]
        elif self.pooling_strategy == "mean":
            # Use the mean of all timesteps for the Q-value
            pooled_output = transformer_input.mean(dim=1)  # Shape: [batch_size, state_dim]
        else:
            raise ValueError("pooling_strategy must be either 'last' or 'mean'")

        # Final fully connected layer to get Q-value
        pooled_output = self.fc_out_relu(pooled_output)
        logits = self.fc_out(pooled_output)
        logits = self.fc_out_bn(logits)

        return {"logits": logits, "pooled_output": pooled_output}

    def get_attention_weights(self, state):
        batch_size, seq_len, _ = state.size()

        state = self.input_projection(state)

        # Apply positional encoding
        if self.pos_embedding_type == "sine":
            transformer_input = self.pos_encoder(state)
        elif self.pos_embedding_type == "learnable":
            pos_embeddings = self.pos_embedding(self.position_indices.expand(batch_size, seq_len))
            transformer_input = state + pos_embeddings

        # Collect attention weights from each layer
        attention_weights = []
        for layer in self.layers:
            layer_output = layer(transformer_input)
            attention_weights.append(layer.attn_weights)
            transformer_input = layer_output
        return torch.stack(attention_weights)


class FCBasedNetwork(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim, dropout_prob=0.2):
        super(FCBasedNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)  # BatchNorm for the hidden layer
        self.dropout = nn.Dropout(p=dropout_prob)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.fc1(state)
        x = self.bn1(x)  # Apply BatchNorm after the first fully connected layer
        x = torch.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)

        return {"logits": logits, "pooled_output": x}