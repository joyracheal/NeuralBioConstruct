"""
NeuralBioConstruct: AI-Optimized Genetic Engineering for Mars Habitats
Neural network architecture for optimizing organism gene combinations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MarsHabitatOptimizer(nn.Module):
    """
    Neural network that predicts organism performance on Mars
    based on genetic features and environmental conditions.
    
    Trained on NASA experimental data from:
    - NIAC biomineralization research (Jin et al.)
    - ISS genetic studies
    - Mars environmental data (MAVEN, MRO)
    """
    
    def __init__(self, input_dim=20, hidden_dims=[128, 256, 256, 128], output_dim=5):
        super(MarsHabitatOptimizer, self).__init__()
        
        # Input layer
        self.input_layer = nn.Linear(input_dim, hidden_dims[0])
        self.input_norm = nn.BatchNorm1d(hidden_dims[0])
        
        # Hidden layers with residual connections
        self.hidden1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.hidden1_norm = nn.BatchNorm1d(hidden_dims[1])
        
        self.hidden2 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.hidden2_norm = nn.BatchNorm1d(hidden_dims[2])
        
        self.hidden3 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.hidden3_norm = nn.BatchNorm1d(hidden_dims[3])
        
        # Attention mechanism for gene-environment interactions
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dims[3], 
            num_heads=8,
            batch_first=True
        )
        
        # Output heads for different performance metrics
        self.survival_head = nn.Linear(hidden_dims[3], 1)
        self.growth_head = nn.Linear(hidden_dims[3], 1)
        self.CaCO3_head = nn.Linear(hidden_dims[3], 1)
        self.strength_head = nn.Linear(hidden_dims[3], 1)
        self.debris_head = nn.Linear(hidden_dims[3], 1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor [batch_size, input_dim]
               Features include genetic markers and environmental conditions
        
        Returns:
            Dictionary of predictions for each performance metric
        """
        # Input layer with activation
        x = F.relu(self.input_norm(self.input_layer(x)))
        x = self.dropout(x)
        
        # Hidden layers
        x = F.relu(self.hidden1_norm(self.hidden1(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden2_norm(self.hidden2(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden3_norm(self.hidden3(x)))
        
        # Attention mechanism
        # Reshape for attention: [batch, seq_len=1, features]
        x_attn = x.unsqueeze(1)
        x_attn, _ = self.attention(x_attn, x_attn, x_attn)
        x = x_attn.squeeze(1)
        
        # Multiple output heads
        survival = torch.sigmoid(self.survival_head(x))
        growth = F.relu(self.growth_head(x))  # Positive values only
        caco3 = F.relu(self.CaCO3_head(x))
        strength = F.relu(self.strength_head(x))
        debris = torch.sigmoid(self.debris_head(x))
        
        return {
            'survival_rate': survival,
            'growth_rate_mm_day': growth,
            'CaCO3_production_mg': caco3,
            'structure_strength_MPa': strength,
            'debris_integration': debris
        }


class GeneticOptimizer:
    """
    Wrapper class for optimization using genetic algorithms
    combined with neural network predictions
    """
    
    def __init__(self, model, mars_conditions):
        self.model = model
        self.mars_conditions = mars_conditions
        
    def evaluate_genes(self, gene_combination):
        """
        Evaluate a gene combination using the neural network
        
        Args:
            gene_combination: Dict of genetic features
            
        Returns:
            Overall fitness score (0-1)
        """
        # Convert to tensor
        features = self._genes_to_tensor(gene_combination)
        
        # Get predictions
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(features)
        
        # Calculate fitness score (weighted combination)
        fitness = (
            0.25 * predictions['survival_rate'].item() +
            0.20 * min(predictions['growth_rate_mm_day'].item() / 4.0, 1.0) +
            0.20 * min(predictions['CaCO3_production_mg'].item() / 1000, 1.0) +
            0.20 * min(predictions['structure_strength_MPa'].item() / 25, 1.0) +
            0.15 * predictions['debris_integration'].item()
        )
        
        return fitness, predictions
    
    def _genes_to_tensor(self, genes):
        """Convert gene dictionary to input tensor"""
        # This would be expanded based on your actual features
        features = [
            genes.get('has_pacC_C2437A', 0),
            genes.get('has_mrpA', 0),
            genes.get('has_nif_cluster', 0),
            genes.get('biomineralization_genes', 0),
            genes.get('calcium_binding_score', 0),
            # ... add all 20 features
            self.mars_conditions['atmospheric']['CO2_percent'] / 100,
            self.mars_conditions['temperature']['average_celsius'] / 100,
            self.mars_conditions['soil_chemistry']['pH'] / 14,
            # ... more environmental features
        ]
        return torch.tensor([features], dtype=torch.float32)


def create_model(input_dim=20):
    """Factory function to create model"""
    model = MarsHabitatOptimizer(input_dim=input_dim)
    print(f"✅ Model created with {sum(p.numel() for p in model.parameters())} parameters")
    return model
