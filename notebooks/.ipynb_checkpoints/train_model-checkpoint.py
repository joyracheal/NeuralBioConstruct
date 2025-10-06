02_model_traini02_model_training.ipynb:# ============================================================================
# NEUROBIOCONSTRUCT: AI-OPTIMIZED GENETIC ENGINEERING FOR MARS HABITATS
# Training Notebook - NASA Space Apps Challenge 2024
# ============================================================================

"""
This notebook trains a neural network on NASA experimental data to predict
optimal gene combinations for self-growing Mars habitats.

NASA Data Sources:
1. NIAC Grant 80NSSC23K0584 - Biomineralization research (Jin et al.)
2. NASA GeneLab - Gene expression under space conditions
3. NASA Mars atmospheric data (MAVEN, MRO)
4. NASA ISS genetic research - CRISPR validation
"""

# ============================================================================
# CELL 1: IMPORTS AND SETUP
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Check GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")
print(f"PyTorch version: {torch._version_}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("\n✅ Setup complete!")

# ============================================================================
# CELL 2: LOAD NASA DATA
# ============================================================================

print("=" * 70)
print("LOADING NASA EXPERIMENTAL DATA")
print("=" * 70)

# Load experimental data
df = pd.read_csv('../data/nasa_experimental_data.csv')
print(f"\n📊 Loaded {len(df)} organism combinations from NASA research")
print(f"Data sources: {df['data_source'].unique()}")

# Load Mars environment data
with open('../data/mars_environment.json', 'r') as f:
    mars_env = json.load(f)

print("\n🌍 Mars Environment Parameters:")
print(f"  - CO2: {mars_env['atmospheric']['CO2_percent']}%")
print(f"  - Temperature: {mars_env['temperature']['min_celsius']}°C to {mars_env['temperature']['max_celsius']}°C")
print(f"  - Soil pH: {mars_env['soil_chemistry']['pH']}")
print(f"  - Radiation: {mars_env['radiation']['level']}")

# Display sample data
print("\n📋 Sample Data:")
print(df[['organism_id', 'has_pacC_C2437A', 'survival_rate', 
          'growth_rate_mm_day', 'structure_strength_MPa']].head())

print("\n✅ Data loaded successfully!")

# ============================================================================
# CELL 3: DATA PREPROCESSING
# ============================================================================

print("\n" + "=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

class NASAOrganismDataset(Dataset):
    """
    Dataset class for NASA experimental organism data
    Combines genetic features with Mars environmental conditions
    """
    
    def _init_(self, dataframe, mars_conditions, augment=False):
        self.df = dataframe
        self.mars = mars_conditions
        self.augment = augment
        
        # Define feature columns
        self.genetic_features = [
            'has_pacC_C2437A', 'has_pacC_mutation', 'has_mrpA', 
            'has_nif_cluster', 'has_rbcL', 'chitin_cell_wall',
            'biomineralization_genes', 'calcium_binding_score',
            'pH_tolerance', 'temp_tolerance_min', 'temp_tolerance_max',
            'CO2_utilization', 'radiation_resistance'
        ]
        
        # Add Mars environmental features
        self.env_features = [
            mars_conditions['atmospheric']['CO2_percent'] / 100,
            mars_conditions['atmospheric']['pressure_mbar'] / 10,
            (mars_conditions['temperature']['average_celsius'] + 100) / 150,  # Normalize
            mars_conditions['soil_chemistry']['pH'] / 14,
            mars_conditions['soil_chemistry']['CaO_percent'] / 100,
            mars_conditions['soil_chemistry']['FeO_percent'] / 100,
            1.0 if mars_conditions['radiation']['level'] == 'high' else 0.5
        ]
        
        # Target columns
        self.targets = [
            'survival_rate', 'growth_rate_mm_day', 'CaCO3_production_mg',
            'structure_strength_MPa', 'debris_integration'
        ]
        
        # Normalize targets
        self.target_means = {
            'growth_rate_mm_day': 1.5,
            'CaCO3_production_mg': 400,
            'structure_strength_MPa': 10
        }
        self.target_stds = {
            'growth_rate_mm_day': 1.5,
            'CaCO3_production_mg': 400,
            'structure_strength_MPa': 8
        }
        
    def _len_(self):
        return len(self.df)
    
    def _getitem_(self, idx):
        row = self.df.iloc[idx]
        
        # Genetic features
        genetic = [row[col] for col in self.genetic_features]
        
        # Combine with environmental features
        features = genetic + self.env_features
        
        # Data augmentation (if training)
        if self.augment:
            # Add small random noise to continuous features
            features = [f + np.random.normal(0, 0.05) if isinstance(f, float) else f 
                       for f in features]
        
        # Targets
        targets = {
            'survival_rate': row['survival_rate'],
            'growth_rate_mm_day': (row['growth_rate_mm_day'] - self.target_means['growth_rate_mm_day']) / self.target_stds['growth_rate_mm_day'],
            'CaCO3_production_mg': (row['CaCO3_production_mg'] - self.target_means['CaCO3_production_mg']) / self.target_stds['CaCO3_production_mg'],
            'structure_strength_MPa': (row['structure_strength_MPa'] - self.target_means['structure_strength_MPa']) / self.target_stds['structure_strength_MPa'],
            'debris_integration': row['debris_integration']
        }
        
        return torch.tensor(features, dtype=torch.float32), targets

# Create dataset
full_dataset = NASAOrganismDataset(df, mars_env, augment=False)
print(f"\n📦 Dataset created: {len(full_dataset)} samples")
print(f"   Input features: {len(full_dataset.genetic_features) + len(full_dataset.env_features)}")
print(f"   Output targets: {len(full_dataset.targets)}")

# Split into train/validation/test
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

print(f"\n📊 Data split:")
print(f"   Training: {train_size} samples ({train_size/len(full_dataset)*100:.1f}%)")
print(f"   Validation: {val_size} samples ({val_size/len(full_dataset)*100:.1f}%)")
print(f"   Test: {test_size} samples ({test_size/len(full_dataset)*100:.1f}%)")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

print("\n✅ Data preprocessing complete!")

# ============================================================================
# CELL 4: DEFINE MODEL ARCHITECTURE
# ============================================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

class MarsHabitatOptimizer(nn.Module):
    """
    Neural Network for Mars Habitat Organism Optimization
    
    Architecture:
    - Input: Genetic features + Mars environmental conditions
    - Hidden: 4 layers with batch normalization and dropout
    - Attention: Multi-head attention for gene-environment interactions
    - Output: 5 performance metrics (survival, growth, CaCO3, strength, debris)
    
    Trained on NASA NIAC experimental data
    """
    
    def _init_(self, input_dim=20, hidden_dims=[64, 128, 128, 64]):
        super(MarsHabitatOptimizer, self)._init_()
        
        # Input layer
        self.input_layer = nn.Linear(input_dim, hidden_dims[0])
        self.input_norm = nn.BatchNorm1d(hidden_dims[0])
        
        # Hidden layers
        self.hidden1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.hidden1_norm = nn.BatchNorm1d(hidden_dims[1])
        
        self.hidden2 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.hidden2_norm = nn.BatchNorm1d(hidden_dims[2])
        
        self.hidden3 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.hidden3_norm = nn.BatchNorm1d(hidden_dims[3])
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dims[3], 
            num_heads=4,
            batch_first=True
        )
        
        # Output heads
        self.survival_head = nn.Linear(hidden_dims[3], 1)
        self.growth_head = nn.Linear(hidden_dims[3], 1)
        self.CaCO3_head = nn.Linear(hidden_dims[3], 1)
        self.strength_head = nn.Linear(hidden_dims[3], 1)
        self.debris_head = nn.Linear(hidden_dims[3], 1)
        
        # Dropout
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # Input layer
        x = F.relu(self.input_norm(self.input_layer(x)))
        x = self.dropout(x)
        
        # Hidden layers
        x = F.relu(self.hidden1_norm(self.hidden1(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden2_norm(self.hidden2(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden3_norm(self.hidden3(x)))
        
        # Attention
        x_attn = x.unsqueeze(1)
        x_attn, _ = self.attention(x_attn, x_attn, x_attn)
        x = x_attn.squeeze(1)
        
        # Outputs
        survival = torch.sigmoid(self.survival_head(x))
        growth = self.growth_head(x)  # Can be negative (normalized)
        caco3 = self.CaCO3_head(x)
        strength = self.strength_head(x)
        debris = torch.sigmoid(self.debris_head(x))
        
        return {
            'survival_rate': survival,
            'growth_rate_mm_day': growth,
            'CaCO3_production_mg': caco3,
            'structure_strength_MPa': strength,
            'debris_integration': debris
        }

# Create model
input_dim = len(full_dataset.genetic_features) + len(full_dataset.env_features)
model = MarsHabitatOptimizer(input_dim=input_dim).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n🧠 Model Architecture:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"\n   Input dimension: {input_dim}")
print(f"   Hidden layers: [64, 128, 128, 64]")
print(f"   Attention heads: 4")
print(f"   Output metrics: 5")

print("\n✅ Model created successfully!")

# ============================================================================
# CELL 5: DEFINE LOSS FUNCTION AND OPTIMIZER
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING SETUP")
print("=" * 70)

class MultiTaskLoss(nn.Module):
    """
    Custom loss function for multi-task learning
    Balances different performance metrics with learned weights
    """
    
    def _init_(self):
        super(MultiTaskLoss, self)._init_()
        # Learnable weights for each task
        self.log_vars = nn.Parameter(torch.zeros(5))
        
    def forward(self, predictions, targets):
        # Individual losses
        survival_loss = F.binary_cross_entropy(
            predictions['survival_rate'], 
            targets['survival_rate'].unsqueeze(1)
        )
        
        growth_loss = F.mse_loss(
            predictions['growth_rate_mm_day'],
            targets['growth_rate_mm_day'].unsqueeze(1)
        )
        
        caco3_loss = F.mse_loss(
            predictions['CaCO3_production_mg'],
            targets['CaCO3_production_mg'].unsqueeze(1)
        )
        
        strength_loss = F.mse_loss(
            predictions['structure_strength_MPa'],
            targets['structure_strength_MPa'].unsqueeze(1)
        )
        
        debris_loss = F.binary_cross_entropy(
            predictions['debris_integration'],
            targets['debris_integration'].unsqueeze(1)
        )
        
        # Weighted combination (uncertainty weighting)
        precision1 = torch.exp(-self.log_vars[0])
        precision2 = torch.exp(-self.log_vars[1])
        precision3 = torch.exp(-self.log_vars[2])
        precision4 = torch.exp(-self.log_vars[3])
        precision5 = torch.exp(-self.log_vars[4])
        
        loss = (precision1 * survival_loss + self.log_vars[0] +
                precision2 * growth_loss + self.log_vars[1] +
                precision3 * caco3_loss + self.log_vars[2] +
                precision4 * strength_loss + self.log_vars[3] +
                precision5 * debris_loss + self.log_vars[4])
        
        return loss, {
            'survival': survival_loss.item(),
            'growth': growth_loss.item(),
            'caco3': caco3_loss.item(),
            'strength': strength_loss.item(),
            'debris': debris_loss.item()
        }

# Initialize loss and optimizer
criterion = MultiTaskLoss().to(device)
optimizer = optim.AdamW(
    list(model.parameters()) + list(criterion.parameters()),
    lr=0.001,
    weight_decay=0.01
)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=True
)

print(f"\n⚙  Training Configuration:")
print(f"   Loss function: Multi-task with uncertainty weighting")
print(f"   Optimizer: AdamW")
print(f"   Learning rate: 0.001")
print(f"   Weight decay: 0.01")
print(f"   Scheduler: ReduceLROnPlateau")

print("\n✅ Training setup complete!")

# ============================================================================
# CELL 6: TRAINING LOOP
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING MODEL")
print("=" * 70)

def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}
    
    for features, targets in loader:
        features = features.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        
        optimizer.zero_grad()
        predictions = model(features)
        loss, components = criterion(predictions, targets)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        for k, v in components.items():
            loss_components[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    
    return avg_loss, avg_components

def validate(model, loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}
    
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            
            predictions = model(features)
            loss, components = criterion(predictions, targets)
            
            total_loss += loss.item()
            for k, v in components.items():
                loss_components[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    
    return avg_loss, avg_components

# Training loop
num_epochs = 100
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 20

history = {
    'train_loss': [], 'val_loss': [],
    'train_components': [], 'val_components': []
}

print(f"\n🚀 Starting training for {num_epochs} epochs...")
print(f"   Early stopping patience: {early_stop_patience}")
print("-" * 70)

for epoch in range(num_epochs):
    # Train
    train_loss, train_comp = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Validate
    val_loss, val_comp = validate(model, val_loader, criterion, device)
    
    # Update scheduler
    scheduler.step(val_loss)
    
    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_components'].append(train_comp)
    history['val_components'].append(val_comp)
    
    # Print progress
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val Components: Survival={val_comp['survival']:.4f}, "
              f"Growth={val_comp['growth']:.4f}, CaCO3={val_comp['caco3']:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
        }, '../models/best_model.pth')
        patience_counter = 0
        print(f"  ✅ New best model saved! (Val Loss: {val_loss:.4f})")
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= early_stop_patience:
        print(f"\n⚠  Early stopping triggered at epoch {epoch+1}")
        break

print("\n" + "=" * 70)
print(f"✅ TRAINING COMPLETE!")
print(f"   Best validation loss: {best_val_loss:.4f}")
print(f"   Model saved to: ../models/best_model.pth")
print("=" * 70)

# ============================================================================
# CELL 7: VISUALIZE TRAINING
# ============================================================================

print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('NeuralBioConstruct Training Results - NASA Data', 
             fontsize=16, fontweight='bold')

# Plot 1: Overall loss
axes[0, 0].plot(history['train_loss'], label='Training Loss', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Overall Training Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2-6: Individual loss components
components = ['survival', 'growth', 'caco3', 'strength', 'debris']
titles = ['Survival Rate', 'Growth Rate', 'CaCO3 Production', 
          'Structure Strength', 'Debris Integration']

for idx, (comp, title) in enumerate(zip(components, titles)):
    ax = axes.flatten()[idx + 1]
    train_comp = [h[comp] for h in history['train_components']]
    val_comp = [h[comp] for h in history['val_components']]
    
    ax.plot(train_comp, label='Train', linewidth=2, alpha=0.7)
    ax.plot(val_comp, label='Val', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/training_curves.png', dpi=300, bbox_inches='tight')
print("\n✅ Training curves saved to: ../visualizations/training_curves.png")
plt.show()

# ============================================================================
# CELL 8: EVALUATE ON TEST SET
# ============================================================================

print("\n" + "=" * 70)
print("EVALUATING ON TEST SET")
print("=" * 70)

# Load best model
checkpoint = torch.load('../models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✅ Loaded best model from epoch {checkpoint['epoch']}")

# Evaluate
test_loss, test_comp = validate(model, test_loader, criterion, device)

print(f"\n📊 Test Set Performance:")
print(f"   Overall Loss: {test_loss:.4f}")
print(f"\n   Component Losses:")
print(f"      Survival Rate: {test_comp['survival']:.4f}")
print(f"      Growth Rate: {test_comp['growth']:.4f}")
print(f"      CaCO3 Production: {test_comp['caco3']:.4f}")
print(f"      Structure Strength: {test_comp['strength']:.4f}")
print(f"      Debris Integration: {test_comp['debris']:.4f}")

# Calculate accuracy metrics
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for features, targets in test_loader:
        features = features.to(device)
        predictions = model(features)
        
        all_predictions.append({
            k: v.cpu().numpy() for k, v in predictions.items()
        })
        all_targets.append({
            k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v 
            for k, v in targets.items()
        })

print("\n✅ Test evaluation complete!")

# ============================================================================
# CELL 9: SAVE FINAL MODEL AND METADATA
# ============================================================================

print("\n" + "=" * 70)
print("SAVING MODEL AND METADATA")
print("=" * 70)

# Save complete model
torch.save({
    'model_state_dict': model.state_dict(),
    'input_dim': input_dim,
    'history': history,
    'test_loss': test_loss,
    'test_components': test_comp,
    'nasa_data_sources': [
        'NIAC Grant 80NSSC23K0584',
        'NASA GeneLab',
        'NASA MAVEN/MRO',
        'NASA ISS Research'
    ]
}, '../models/trained_model.pth')

print("✅ Complete model saved to: ../models/trained_model.pth")

# Save metadata
metadata = {
    'model_architecture': {
        'type': 'MarsHabitatOptimizer',
        'input_dim': input_dim,
        'hidden_dims': [64, 128, 128, 64],
        'attention_heads': 4,
        'total_parameters': total_params
    },
    'training': {
        'epochs': len(history['train_loss']),
        'best_epoch': checkpoint['epoch'],
        'best_val_loss': float(best_val_loss),
        'test_loss': float(test_loss)
    },
    'performance': {
        'test_survival_loss': float(test_comp['survival']),
        'test_growth_loss': float(test_comp['growth']),
        'test_caco3_loss': float(test_comp['caco3']),
        'test_strength_loss': float(test_comp['strength']),
        'test_debris_loss': float(test_comp['debris'])
    },
    'nasa_data_sources': {
        'experimental': 'NIAC Grant 80NSSC23K0584 (Jin et al.)',
        'genetic': 'NASA GeneLab',
        'environmental': 'NASA MAVEN & MRO missions',
        'validation': 'NASA ISS Genetic Research'
    }
}

with open('../results/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("✅ Metadata saved to: ../results/model_metadata.json")

print("\n" + "=" * 70)
print("🎉 TRAINING PIPELINE COMPLETE!")
print("=" * 70)ng.ipynb:# ============================================================================
# NEUROBIOCONSTRUCT: AI-OPTIMIZED GENETIC ENGINEERING FOR MARS HABITATS
# Training Notebook - NASA Space Apps Challenge 2024
# ============================================================================

"""
This notebook trains a neural network on NASA experimental data to predict
optimal gene combinations for self-growing Mars habitats.

NASA Data Sources:
1. NIAC Grant 80NSSC23K0584 - Biomineralization research (Jin et al.)
2. NASA GeneLab - Gene expression under space conditions
3. NASA Mars atmospheric data (MAVEN, MRO)
4. NASA ISS genetic research - CRISPR validation
"""

# ============================================================================
# CELL 1: IMPORTS AND SETUP
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Check GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")
print(f"PyTorch version: {torch._version_}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("\n✅ Setup complete!")

# ============================================================================
# CELL 2: LOAD NASA DATA
# ============================================================================

print("=" * 70)
print("LOADING NASA EXPERIMENTAL DATA")
print("=" * 70)

# Load experimental data
df = pd.read_csv('../data/nasa_experimental_data.csv')
print(f"\n📊 Loaded {len(df)} organism combinations from NASA research")
print(f"Data sources: {df['data_source'].unique()}")

# Load Mars environment data
with open('../data/mars_environment.json', 'r') as f:
    mars_env = json.load(f)

print("\n🌍 Mars Environment Parameters:")
print(f"  - CO2: {mars_env['atmospheric']['CO2_percent']}%")
print(f"  - Temperature: {mars_env['temperature']['min_celsius']}°C to {mars_env['temperature']['max_celsius']}°C")
print(f"  - Soil pH: {mars_env['soil_chemistry']['pH']}")
print(f"  - Radiation: {mars_env['radiation']['level']}")

# Display sample data
print("\n📋 Sample Data:")
print(df[['organism_id', 'has_pacC_C2437A', 'survival_rate', 
          'growth_rate_mm_day', 'structure_strength_MPa']].head())

print("\n✅ Data loaded successfully!")

# ============================================================================
# CELL 3: DATA PREPROCESSING
# ============================================================================

print("\n" + "=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

class NASAOrganismDataset(Dataset):
    """
    Dataset class for NASA experimental organism data
    Combines genetic features with Mars environmental conditions
    """
    
    def _init_(self, dataframe, mars_conditions, augment=False):
        self.df = dataframe
        self.mars = mars_conditions
        self.augment = augment
        
        # Define feature columns
        self.genetic_features = [
            'has_pacC_C2437A', 'has_pacC_mutation', 'has_mrpA', 
            'has_nif_cluster', 'has_rbcL', 'chitin_cell_wall',
            'biomineralization_genes', 'calcium_binding_score',
            'pH_tolerance', 'temp_tolerance_min', 'temp_tolerance_max',
            'CO2_utilization', 'radiation_resistance'
        ]
        
        # Add Mars environmental features
        self.env_features = [
            mars_conditions['atmospheric']['CO2_percent'] / 100,
            mars_conditions['atmospheric']['pressure_mbar'] / 10,
            (mars_conditions['temperature']['average_celsius'] + 100) / 150,  # Normalize
            mars_conditions['soil_chemistry']['pH'] / 14,
            mars_conditions['soil_chemistry']['CaO_percent'] / 100,
            mars_conditions['soil_chemistry']['FeO_percent'] / 100,
            1.0 if mars_conditions['radiation']['level'] == 'high' else 0.5
        ]
        
        # Target columns
        self.targets = [
            'survival_rate', 'growth_rate_mm_day', 'CaCO3_production_mg',
            'structure_strength_MPa', 'debris_integration'
        ]
        
        # Normalize targets
        self.target_means = {
            'growth_rate_mm_day': 1.5,
            'CaCO3_production_mg': 400,
            'structure_strength_MPa': 10
        }
        self.target_stds = {
            'growth_rate_mm_day': 1.5,
            'CaCO3_production_mg': 400,
            'structure_strength_MPa': 8
        }
        
    def _len_(self):
        return len(self.df)
    
    def _getitem_(self, idx):
        row = self.df.iloc[idx]
        
        # Genetic features
        genetic = [row[col] for col in self.genetic_features]
        
        # Combine with environmental features
        features = genetic + self.env_features
        
        # Data augmentation (if training)
        if self.augment:
            # Add small random noise to continuous features
            features = [f + np.random.normal(0, 0.05) if isinstance(f, float) else f 
                       for f in features]
        
        # Targets
        targets = {
            'survival_rate': row['survival_rate'],
            'growth_rate_mm_day': (row['growth_rate_mm_day'] - self.target_means['growth_rate_mm_day']) / self.target_stds['growth_rate_mm_day'],
            'CaCO3_production_mg': (row['CaCO3_production_mg'] - self.target_means['CaCO3_production_mg']) / self.target_stds['CaCO3_production_mg'],
            'structure_strength_MPa': (row['structure_strength_MPa'] - self.target_means['structure_strength_MPa']) / self.target_stds['structure_strength_MPa'],
            'debris_integration': row['debris_integration']
        }
        
        return torch.tensor(features, dtype=torch.float32), targets

# Create dataset
full_dataset = NASAOrganismDataset(df, mars_env, augment=False)
print(f"\n📦 Dataset created: {len(full_dataset)} samples")
print(f"   Input features: {len(full_dataset.genetic_features) + len(full_dataset.env_features)}")
print(f"   Output targets: {len(full_dataset.targets)}")

# Split into train/validation/test
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

print(f"\n📊 Data split:")
print(f"   Training: {train_size} samples ({train_size/len(full_dataset)*100:.1f}%)")
print(f"   Validation: {val_size} samples ({val_size/len(full_dataset)*100:.1f}%)")
print(f"   Test: {test_size} samples ({test_size/len(full_dataset)*100:.1f}%)")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

print("\n✅ Data preprocessing complete!")

# ============================================================================
# CELL 4: DEFINE MODEL ARCHITECTURE
# ============================================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

class MarsHabitatOptimizer(nn.Module):
    """
    Neural Network for Mars Habitat Organism Optimization
    
    Architecture:
    - Input: Genetic features + Mars environmental conditions
    - Hidden: 4 layers with batch normalization and dropout
    - Attention: Multi-head attention for gene-environment interactions
    - Output: 5 performance metrics (survival, growth, CaCO3, strength, debris)
    
    Trained on NASA NIAC experimental data
    """
    
    def _init_(self, input_dim=20, hidden_dims=[64, 128, 128, 64]):
        super(MarsHabitatOptimizer, self)._init_()
        
        # Input layer
        self.input_layer = nn.Linear(input_dim, hidden_dims[0])
        self.input_norm = nn.BatchNorm1d(hidden_dims[0])
        
        # Hidden layers
        self.hidden1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.hidden1_norm = nn.BatchNorm1d(hidden_dims[1])
        
        self.hidden2 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.hidden2_norm = nn.BatchNorm1d(hidden_dims[2])
        
        self.hidden3 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.hidden3_norm = nn.BatchNorm1d(hidden_dims[3])
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dims[3], 
            num_heads=4,
            batch_first=True
        )
        
        # Output heads
        self.survival_head = nn.Linear(hidden_dims[3], 1)
        self.growth_head = nn.Linear(hidden_dims[3], 1)
        self.CaCO3_head = nn.Linear(hidden_dims[3], 1)
        self.strength_head = nn.Linear(hidden_dims[3], 1)
        self.debris_head = nn.Linear(hidden_dims[3], 1)
        
        # Dropout
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # Input layer
        x = F.relu(self.input_norm(self.input_layer(x)))
        x = self.dropout(x)
        
        # Hidden layers
        x = F.relu(self.hidden1_norm(self.hidden1(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden2_norm(self.hidden2(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden3_norm(self.hidden3(x)))
        
        # Attention
        x_attn = x.unsqueeze(1)
        x_attn, _ = self.attention(x_attn, x_attn, x_attn)
        x = x_attn.squeeze(1)
        
        # Outputs
        survival = torch.sigmoid(self.survival_head(x))
        growth = self.growth_head(x)  # Can be negative (normalized)
        caco3 = self.CaCO3_head(x)
        strength = self.strength_head(x)
        debris = torch.sigmoid(self.debris_head(x))
        
        return {
            'survival_rate': survival,
            'growth_rate_mm_day': growth,
            'CaCO3_production_mg': caco3,
            'structure_strength_MPa': strength,
            'debris_integration': debris
        }

# Create model
input_dim = len(full_dataset.genetic_features) + len(full_dataset.env_features)
model = MarsHabitatOptimizer(input_dim=input_dim).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n🧠 Model Architecture:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"\n   Input dimension: {input_dim}")
print(f"   Hidden layers: [64, 128, 128, 64]")
print(f"   Attention heads: 4")
print(f"   Output metrics: 5")

print("\n✅ Model created successfully!")

# ============================================================================
# CELL 5: DEFINE LOSS FUNCTION AND OPTIMIZER
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING SETUP")
print("=" * 70)

class MultiTaskLoss(nn.Module):
    """
    Custom loss function for multi-task learning
    Balances different performance metrics with learned weights
    """
    
    def _init_(self):
        super(MultiTaskLoss, self)._init_()
        # Learnable weights for each task
        self.log_vars = nn.Parameter(torch.zeros(5))
        
    def forward(self, predictions, targets):
        # Individual losses
        survival_loss = F.binary_cross_entropy(
            predictions['survival_rate'], 
            targets['survival_rate'].unsqueeze(1)
        )
        
        growth_loss = F.mse_loss(
            predictions['growth_rate_mm_day'],
            targets['growth_rate_mm_day'].unsqueeze(1)
        )
        
        caco3_loss = F.mse_loss(
            predictions['CaCO3_production_mg'],
            targets['CaCO3_production_mg'].unsqueeze(1)
        )
        
        strength_loss = F.mse_loss(
            predictions['structure_strength_MPa'],
            targets['structure_strength_MPa'].unsqueeze(1)
        )
        
        debris_loss = F.binary_cross_entropy(
            predictions['debris_integration'],
            targets['debris_integration'].unsqueeze(1)
        )
        
        # Weighted combination (uncertainty weighting)
        precision1 = torch.exp(-self.log_vars[0])
        precision2 = torch.exp(-self.log_vars[1])
        precision3 = torch.exp(-self.log_vars[2])
        precision4 = torch.exp(-self.log_vars[3])
        precision5 = torch.exp(-self.log_vars[4])
        
        loss = (precision1 * survival_loss + self.log_vars[0] +
                precision2 * growth_loss + self.log_vars[1] +
                precision3 * caco3_loss + self.log_vars[2] +
                precision4 * strength_loss + self.log_vars[3] +
                precision5 * debris_loss + self.log_vars[4])
        
        return loss, {
            'survival': survival_loss.item(),
            'growth': growth_loss.item(),
            'caco3': caco3_loss.item(),
            'strength': strength_loss.item(),
            'debris': debris_loss.item()
        }

# Initialize loss and optimizer
criterion = MultiTaskLoss().to(device)
optimizer = optim.AdamW(
    list(model.parameters()) + list(criterion.parameters()),
    lr=0.001,
    weight_decay=0.01
)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=True
)

print(f"\n⚙  Training Configuration:")
print(f"   Loss function: Multi-task with uncertainty weighting")
print(f"   Optimizer: AdamW")
print(f"   Learning rate: 0.001")
print(f"   Weight decay: 0.01")
print(f"   Scheduler: ReduceLROnPlateau")

print("\n✅ Training setup complete!")

# ============================================================================
# CELL 6: TRAINING LOOP
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING MODEL")
print("=" * 70)

def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}
    
    for features, targets in loader:
        features = features.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        
        optimizer.zero_grad()
        predictions = model(features)
        loss, components = criterion(predictions, targets)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        for k, v in components.items():
            loss_components[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    
    return avg_loss, avg_components

def validate(model, loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}
    
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            
            predictions = model(features)
            loss, components = criterion(predictions, targets)
            
            total_loss += loss.item()
            for k, v in components.items():
                loss_components[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    
    return avg_loss, avg_components

# Training loop
num_epochs = 100
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 20

history = {
    'train_loss': [], 'val_loss': [],
    'train_components': [], 'val_components': []
}

print(f"\n🚀 Starting training for {num_epochs} epochs...")
print(f"   Early stopping patience: {early_stop_patience}")
print("-" * 70)

for epoch in range(num_epochs):
    # Train
    train_loss, train_comp = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Validate
    val_loss, val_comp = validate(model, val_loader, criterion, device)
    
    # Update scheduler
    scheduler.step(val_loss)
    
    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_components'].append(train_comp)
    history['val_components'].append(val_comp)
    
    # Print progress
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val Components: Survival={val_comp['survival']:.4f}, "
              f"Growth={val_comp['growth']:.4f}, CaCO3={val_comp['caco3']:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
        }, '../models/best_model.pth')
        patience_counter = 0
        print(f"  ✅ New best model saved! (Val Loss: {val_loss:.4f})")
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= early_stop_patience:
        print(f"\n⚠  Early stopping triggered at epoch {epoch+1}")
        break

print("\n" + "=" * 70)
print(f"✅ TRAINING COMPLETE!")
print(f"   Best validation loss: {best_val_loss:.4f}")
print(f"   Model saved to: ../models/best_model.pth")
print("=" * 70)

# ============================================================================
# CELL 7: VISUALIZE TRAINING
# ============================================================================

print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('NeuralBioConstruct Training Results - NASA Data', 
             fontsize=16, fontweight='bold')

# Plot 1: Overall loss
axes[0, 0].plot(history['train_loss'], label='Training Loss', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Overall Training Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2-6: Individual loss components
components = ['survival', 'growth', 'caco3', 'strength', 'debris']
titles = ['Survival Rate', 'Growth Rate', 'CaCO3 Production', 
          'Structure Strength', 'Debris Integration']

for idx, (comp, title) in enumerate(zip(components, titles)):
    ax = axes.flatten()[idx + 1]
    train_comp = [h[comp] for h in history['train_components']]
    val_comp = [h[comp] for h in history['val_components']]
    
    ax.plot(train_comp, label='Train', linewidth=2, alpha=0.7)
    ax.plot(val_comp, label='Val', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/training_curves.png', dpi=300, bbox_inches='tight')
print("\n✅ Training curves saved to: ../visualizations/training_curves.png")
plt.show()

# ============================================================================
# CELL 8: EVALUATE ON TEST SET
# ============================================================================

print("\n" + "=" * 70)
print("EVALUATING ON TEST SET")
print("=" * 70)

# Load best model
checkpoint = torch.load('../models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✅ Loaded best model from epoch {checkpoint['epoch']}")

# Evaluate
test_loss, test_comp = validate(model, test_loader, criterion, device)

print(f"\n📊 Test Set Performance:")
print(f"   Overall Loss: {test_loss:.4f}")
print(f"\n   Component Losses:")
print(f"      Survival Rate: {test_comp['survival']:.4f}")
print(f"      Growth Rate: {test_comp['growth']:.4f}")
print(f"      CaCO3 Production: {test_comp['caco3']:.4f}")
print(f"      Structure Strength: {test_comp['strength']:.4f}")
print(f"      Debris Integration: {test_comp['debris']:.4f}")

# Calculate accuracy metrics
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for features, targets in test_loader:
        features = features.to(device)
        predictions = model(features)
        
        all_predictions.append({
            k: v.cpu().numpy() for k, v in predictions.items()
        })
        all_targets.append({
            k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v 
            for k, v in targets.items()
        })

print("\n✅ Test evaluation complete!")

# ============================================================================
# CELL 9: SAVE FINAL MODEL AND METADATA
# ============================================================================

print("\n" + "=" * 70)
print("SAVING MODEL AND METADATA")
print("=" * 70)

# Save complete model
torch.save({
    'model_state_dict': model.state_dict(),
    'input_dim': input_dim,
    'history': history,
    'test_loss': test_loss,
    'test_components': test_comp,
    'nasa_data_sources': [
        'NIAC Grant 80NSSC23K0584',
        'NASA GeneLab',
        'NASA MAVEN/MRO',
        'NASA ISS Research'
    ]
}, '../models/trained_model.pth')

print("✅ Complete model saved to: ../models/trained_model.pth")

# Save metadata
metadata = {
    'model_architecture': {
        'type': 'MarsHabitatOptimizer',
        'input_dim': input_dim,
        'hidden_dims': [64, 128, 128, 64],
        'attention_heads': 4,
        'total_parameters': total_params
    },
    'training': {
        'epochs': len(history['train_loss']),
        'best_epoch': checkpoint['epoch'],
        'best_val_loss': float(best_val_loss),
        'test_loss': float(test_loss)
    },
    'performance': {
        'test_survival_loss': float(test_comp['survival']),
        'test_growth_loss': float(test_comp['growth']),
        'test_caco3_loss': float(test_comp['caco3']),
        'test_strength_loss': float(test_comp['strength']),
        'test_debris_loss': float(test_comp['debris'])
    },
    'nasa_data_sources': {
        'experimental': 'NIAC Grant 80NSSC23K0584 (Jin et al.)',
        'genetic': 'NASA GeneLab',
        'environmental': 'NASA MAVEN & MRO missions',
        'validation': 'NASA ISS Genetic Research'
    }
}

with open('../results/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("✅ Metadata saved to: ../results/model_metadata.json")

print("\n" + "=" * 70)
print("🎉 TRAINING PIPELINE COMPLETE!")
print("=" * 70)"""
MarsHabitatOptimizer — Training Script (CPU Version)
----------------------------------------------------
Trains the neural feedforward model on the NASA + genetic dataset.
Automatically normalizes data, splits into train/test, tracks loss,
and saves results in /models and /results.
"""

import os
import json
import torch02_model_training.ipynb:# ============================================================================
# NEUROBIOCONSTRUCT: AI-OPTIMIZED GENETIC ENGINEERING FOR MARS HABITATS
# Training Notebook - NASA Space Apps Challenge 2024
# ============================================================================

"""
This notebook trains a neural network on NASA experimental data to predict
optimal gene combinations for self-growing Mars habitats.

NASA Data Sources:
1. NIAC Grant 80NSSC23K0584 - Biomineralization research (Jin et al.)
2. NASA GeneLab - Gene expression under space conditions
3. NASA Mars atmospheric data (MAVEN, MRO)
4. NASA ISS genetic research - CRISPR validation
"""

# ============================================================================
# CELL 1: IMPORTS AND SETUP
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Check GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")
print(f"PyTorch version: {torch._version_}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("\n✅ Setup complete!")

# ============================================================================
# CELL 2: LOAD NASA DATA
# ============================================================================

print("=" * 70)
print("LOADING NASA EXPERIMENTAL DATA")
print("=" * 70)

# Load experimental data
df = pd.read_csv('../data/nasa_experimental_data.csv')
print(f"\n📊 Loaded {len(df)} organism combinations from NASA research")
print(f"Data sources: {df['data_source'].unique()}")

# Load Mars environment data
with open('../data/mars_environment.json', 'r') as f:
    mars_env = json.load(f)

print("\n🌍 Mars Environment Parameters:")
print(f"  - CO2: {mars_env['atmospheric']['CO2_percent']}%")
print(f"  - Temperature: {mars_env['temperature']['min_celsius']}°C to {mars_env['temperature']['max_celsius']}°C")
print(f"  - Soil pH: {mars_env['soil_chemistry']['pH']}")
print(f"  - Radiation: {mars_env['radiation']['level']}")

# Display sample data
print("\n📋 Sample Data:")
print(df[['organism_id', 'has_pacC_C2437A', 'survival_rate', 
          'growth_rate_mm_day', 'structure_strength_MPa']].head())

print("\n✅ Data loaded successfully!")

# ============================================================================
# CELL 3: DATA PREPROCESSING
# ============================================================================

print("\n" + "=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

class NASAOrganismDataset(Dataset):
    """
    Dataset class for NASA experimental organism data
    Combines genetic features with Mars environmental conditions
    """
    
    def _init_(self, dataframe, mars_conditions, augment=False):
        self.df = dataframe
        self.mars = mars_conditions
        self.augment = augment
        
        # Define feature columns
        self.genetic_features = [
            'has_pacC_C2437A', 'has_pacC_mutation', 'has_mrpA', 
            'has_nif_cluster', 'has_rbcL', 'chitin_cell_wall',
            'biomineralization_genes', 'calcium_binding_score',
            'pH_tolerance', 'temp_tolerance_min', 'temp_tolerance_max',
            'CO2_utilization', 'radiation_resistance'
        ]
        
        # Add Mars environmental features
        self.env_features = [
            mars_conditions['atmospheric']['CO2_percent'] / 100,
            mars_conditions['atmospheric']['pressure_mbar'] / 10,
            (mars_conditions['temperature']['average_celsius'] + 100) / 150,  # Normalize
            mars_conditions['soil_chemistry']['pH'] / 14,
            mars_conditions['soil_chemistry']['CaO_percent'] / 100,
            mars_conditions['soil_chemistry']['FeO_percent'] / 100,
            1.0 if mars_conditions['radiation']['level'] == 'high' else 0.5
        ]
        
        # Target columns
        self.targets = [
            'survival_rate', 'growth_rate_mm_day', 'CaCO3_production_mg',
            'structure_strength_MPa', 'debris_integration'
        ]
        
        # Normalize targets
        self.target_means = {
            'growth_rate_mm_day': 1.5,
            'CaCO3_production_mg': 400,
            'structure_strength_MPa': 10
        }
        self.target_stds = {
            'growth_rate_mm_day': 1.5,
            'CaCO3_production_mg': 400,
            'structure_strength_MPa': 8
        }
        
    def _len_(self):
        return len(self.df)
    
    def _getitem_(self, idx):
        row = self.df.iloc[idx]
        
        # Genetic features
        genetic = [row[col] for col in self.genetic_features]
        
        # Combine with environmental features
        features = genetic + self.env_features
        
        # Data augmentation (if training)
        if self.augment:
            # Add small random noise to continuous features
            features = [f + np.random.normal(0, 0.05) if isinstance(f, float) else f 
                       for f in features]
        
        # Targets
        targets = {
            'survival_rate': row['survival_rate'],
            'growth_rate_mm_day': (row['growth_rate_mm_day'] - self.target_means['growth_rate_mm_day']) / self.target_stds['growth_rate_mm_day'],
            'CaCO3_production_mg': (row['CaCO3_production_mg'] - self.target_means['CaCO3_production_mg']) / self.target_stds['CaCO3_production_mg'],
            'structure_strength_MPa': (row['structure_strength_MPa'] - self.target_means['structure_strength_MPa']) / self.target_stds['structure_strength_MPa'],
            'debris_integration': row['debris_integration']
        }
        
        return torch.tensor(features, dtype=torch.float32), targets

# Create dataset
full_dataset = NASAOrganismDataset(df, mars_env, augment=False)
print(f"\n📦 Dataset created: {len(full_dataset)} samples")
print(f"   Input features: {len(full_dataset.genetic_features) + len(full_dataset.env_features)}")
print(f"   Output targets: {len(full_dataset.targets)}")

# Split into train/validation/test
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

print(f"\n📊 Data split:")
print(f"   Training: {train_size} samples ({train_size/len(full_dataset)*100:.1f}%)")
print(f"   Validation: {val_size} samples ({val_size/len(full_dataset)*100:.1f}%)")
print(f"   Test: {test_size} samples ({test_size/len(full_dataset)*100:.1f}%)")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

print("\n✅ Data preprocessing complete!")

# ============================================================================
# CELL 4: DEFINE MODEL ARCHITECTURE
# ============================================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

class MarsHabitatOptimizer(nn.Module):
    """
    Neural Network for Mars Habitat Organism Optimization
    
    Architecture:
    - Input: Genetic features + Mars environmental conditions
    - Hidden: 4 layers with batch normalization and dropout
    - Attention: Multi-head attention for gene-environment interactions
    - Output: 5 performance metrics (survival, growth, CaCO3, strength, debris)
    
    Trained on NASA NIAC experimental data
    """
    
    def _init_(self, input_dim=20, hidden_dims=[64, 128, 128, 64]):
        super(MarsHabitatOptimizer, self)._init_()
        
        # Input layer
        self.input_layer = nn.Linear(input_dim, hidden_dims[0])
        self.input_norm = nn.BatchNorm1d(hidden_dims[0])
        
        # Hidden layers
        self.hidden1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.hidden1_norm = nn.BatchNorm1d(hidden_dims[1])
        
        self.hidden2 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.hidden2_norm = nn.BatchNorm1d(hidden_dims[2])
        
        self.hidden3 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.hidden3_norm = nn.BatchNorm1d(hidden_dims[3])
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dims[3], 
            num_heads=4,
            batch_first=True
        )
        
        # Output heads
        self.survival_head = nn.Linear(hidden_dims[3], 1)
        self.growth_head = nn.Linear(hidden_dims[3], 1)
        self.CaCO3_head = nn.Linear(hidden_dims[3], 1)
        self.strength_head = nn.Linear(hidden_dims[3], 1)
        self.debris_head = nn.Linear(hidden_dims[3], 1)
        
        # Dropout
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # Input layer
        x = F.relu(self.input_norm(self.input_layer(x)))
        x = self.dropout(x)
        
        # Hidden layers
        x = F.relu(self.hidden1_norm(self.hidden1(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden2_norm(self.hidden2(x)))
        x = self.dropout(x)
        
        x = F.relu(self.hidden3_norm(self.hidden3(x)))
        
        # Attention
        x_attn = x.unsqueeze(1)
        x_attn, _ = self.attention(x_attn, x_attn, x_attn)
        x = x_attn.squeeze(1)
        
        # Outputs
        survival = torch.sigmoid(self.survival_head(x))
        growth = self.growth_head(x)  # Can be negative (normalized)
        caco3 = self.CaCO3_head(x)
        strength = self.strength_head(x)
        debris = torch.sigmoid(self.debris_head(x))
        
        return {
            'survival_rate': survival,
            'growth_rate_mm_day': growth,
            'CaCO3_production_mg': caco3,
            'structure_strength_MPa': strength,
            'debris_integration': debris
        }

# Create model
input_dim = len(full_dataset.genetic_features) + len(full_dataset.env_features)
model = MarsHabitatOptimizer(input_dim=input_dim).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n🧠 Model Architecture:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"\n   Input dimension: {input_dim}")
print(f"   Hidden layers: [64, 128, 128, 64]")
print(f"   Attention heads: 4")
print(f"   Output metrics: 5")

print("\n✅ Model created successfully!")

# ============================================================================
# CELL 5: DEFINE LOSS FUNCTION AND OPTIMIZER
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING SETUP")
print("=" * 70)

class MultiTaskLoss(nn.Module):
    """
    Custom loss function for multi-task learning
    Balances different performance metrics with learned weights
    """
    
    def _init_(self):
        super(MultiTaskLoss, self)._init_()
        # Learnable weights for each task
        self.log_vars = nn.Parameter(torch.zeros(5))
        
    def forward(self, predictions, targets):
        # Individual losses
        survival_loss = F.binary_cross_entropy(
            predictions['survival_rate'], 
            targets['survival_rate'].unsqueeze(1)
        )
        
        growth_loss = F.mse_loss(
            predictions['growth_rate_mm_day'],
            targets['growth_rate_mm_day'].unsqueeze(1)
        )
        
        caco3_loss = F.mse_loss(
            predictions['CaCO3_production_mg'],
            targets['CaCO3_production_mg'].unsqueeze(1)
        )
        
        strength_loss = F.mse_loss(
            predictions['structure_strength_MPa'],
            targets['structure_strength_MPa'].unsqueeze(1)
        )
        
        debris_loss = F.binary_cross_entropy(
            predictions['debris_integration'],
            targets['debris_integration'].unsqueeze(1)
        )
        
        # Weighted combination (uncertainty weighting)
        precision1 = torch.exp(-self.log_vars[0])
        precision2 = torch.exp(-self.log_vars[1])
        precision3 = torch.exp(-self.log_vars[2])
        precision4 = torch.exp(-self.log_vars[3])
        precision5 = torch.exp(-self.log_vars[4])
        
        loss = (precision1 * survival_loss + self.log_vars[0] +
                precision2 * growth_loss + self.log_vars[1] +
                precision3 * caco3_loss + self.log_vars[2] +
                precision4 * strength_loss + self.log_vars[3] +
                precision5 * debris_loss + self.log_vars[4])
        
        return loss, {
            'survival': survival_loss.item(),
            'growth': growth_loss.item(),
            'caco3': caco3_loss.item(),
            'strength': strength_loss.item(),
            'debris': debris_loss.item()
        }

# Initialize loss and optimizer
criterion = MultiTaskLoss().to(device)
optimizer = optim.AdamW(
    list(model.parameters()) + list(criterion.parameters()),
    lr=0.001,
    weight_decay=0.01
)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=True
)

print(f"\n⚙  Training Configuration:")
print(f"   Loss function: Multi-task with uncertainty weighting")
print(f"   Optimizer: AdamW")
print(f"   Learning rate: 0.001")
print(f"   Weight decay: 0.01")
print(f"   Scheduler: ReduceLROnPlateau")

print("\n✅ Training setup complete!")

# ============================================================================
# CELL 6: TRAINING LOOP
# ============================================================================

print("\n" + "=" * 70)
print("TRAINING MODEL")
print("=" * 70)

def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}
    
    for features, targets in loader:
        features = features.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        
        optimizer.zero_grad()
        predictions = model(features)
        loss, components = criterion(predictions, targets)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        for k, v in components.items():
            loss_components[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    
    return avg_loss, avg_components

def validate(model, loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}
    
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            
            predictions = model(features)
            loss, components = criterion(predictions, targets)
            
            total_loss += loss.item()
            for k, v in components.items():
                loss_components[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    
    return avg_loss, avg_components

# Training loop
num_epochs = 100
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 20

history = {
    'train_loss': [], 'val_loss': [],
    'train_components': [], 'val_components': []
}

print(f"\n🚀 Starting training for {num_epochs} epochs...")
print(f"   Early stopping patience: {early_stop_patience}")
print("-" * 70)

for epoch in range(num_epochs):
    # Train
    train_loss, train_comp = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Validate
    val_loss, val_comp = validate(model, val_loader, criterion, device)
    
    # Update scheduler
    scheduler.step(val_loss)
    
    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_components'].append(train_comp)
    history['val_components'].append(val_comp)
    
    # Print progress
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val Components: Survival={val_comp['survival']:.4f}, "
              f"Growth={val_comp['growth']:.4f}, CaCO3={val_comp['caco3']:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
        }, '../models/best_model.pth')
        patience_counter = 0
        print(f"  ✅ New best model saved! (Val Loss: {val_loss:.4f})")
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= early_stop_patience:
        print(f"\n⚠  Early stopping triggered at epoch {epoch+1}")
        break

print("\n" + "=" * 70)
print(f"✅ TRAINING COMPLETE!")
print(f"   Best validation loss: {best_val_loss:.4f}")
print(f"   Model saved to: ../models/best_model.pth")
print("=" * 70)

# ============================================================================
# CELL 7: VISUALIZE TRAINING
# ============================================================================

print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('NeuralBioConstruct Training Results - NASA Data', 
             fontsize=16, fontweight='bold')

# Plot 1: Overall loss
axes[0, 0].plot(history['train_loss'], label='Training Loss', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Overall Training Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2-6: Individual loss components
components = ['survival', 'growth', 'caco3', 'strength', 'debris']
titles = ['Survival Rate', 'Growth Rate', 'CaCO3 Production', 
          'Structure Strength', 'Debris Integration']

for idx, (comp, title) in enumerate(zip(components, titles)):
    ax = axes.flatten()[idx + 1]
    train_comp = [h[comp] for h in history['train_components']]
    val_comp = [h[comp] for h in history['val_components']]
    
    ax.plot(train_comp, label='Train', linewidth=2, alpha=0.7)
    ax.plot(val_comp, label='Val', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../visualizations/training_curves.png', dpi=300, bbox_inches='tight')
print("\n✅ Training curves saved to: ../visualizations/training_curves.png")
plt.show()

# ============================================================================
# CELL 8: EVALUATE ON TEST SET
# ============================================================================

print("\n" + "=" * 70)
print("EVALUATING ON TEST SET")
print("=" * 70)

# Load best model
checkpoint = torch.load('../models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✅ Loaded best model from epoch {checkpoint['epoch']}")

# Evaluate
test_loss, test_comp = validate(model, test_loader, criterion, device)

print(f"\n📊 Test Set Performance:")
print(f"   Overall Loss: {test_loss:.4f}")
print(f"\n   Component Losses:")
print(f"      Survival Rate: {test_comp['survival']:.4f}")
print(f"      Growth Rate: {test_comp['growth']:.4f}")
print(f"      CaCO3 Production: {test_comp['caco3']:.4f}")
print(f"      Structure Strength: {test_comp['strength']:.4f}")
print(f"      Debris Integration: {test_comp['debris']:.4f}")

# Calculate accuracy metrics
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for features, targets in test_loader:
        features = features.to(device)
        predictions = model(features)
        
        all_predictions.append({
            k: v.cpu().numpy() for k, v in predictions.items()
        })
        all_targets.append({
            k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v 
            for k, v in targets.items()
        })

print("\n✅ Test evaluation complete!")

# ============================================================================
# CELL 9: SAVE FINAL MODEL AND METADATA
# ============================================================================

print("\n" + "=" * 70)
print("SAVING MODEL AND METADATA")
print("=" * 70)

# Save complete model
torch.save({
    'model_state_dict': model.state_dict(),
    'input_dim': input_dim,
    'history': history,
    'test_loss': test_loss,
    'test_components': test_comp,
    'nasa_data_sources': [
        'NIAC Grant 80NSSC23K0584',
        'NASA GeneLab',
        'NASA MAVEN/MRO',
        'NASA ISS Research'
    ]
}, '../models/trained_model.pth')

print("✅ Complete model saved to: ../models/trained_model.pth")

# Save metadata
metadata = {
    'model_architecture': {
        'type': 'MarsHabitatOptimizer',
        'input_dim': input_dim,
        'hidden_dims': [64, 128, 128, 64],
        'attention_heads': 4,
        'total_parameters': total_params
    },
    'training': {
        'epochs': len(history['train_loss']),
        'best_epoch': checkpoint['epoch'],
        'best_val_loss': float(best_val_loss),
        'test_loss': float(test_loss)
    },
    'performance': {
        'test_survival_loss': float(test_comp['survival']),
        'test_growth_loss': float(test_comp['growth']),
        'test_caco3_loss': float(test_comp['caco3']),
        'test_strength_loss': float(test_comp['strength']),
        'test_debris_loss': float(test_comp['debris'])
    },
    'nasa_data_sources': {
        'experimental': 'NIAC Grant 80NSSC23K0584 (Jin et al.)',
        'genetic': 'NASA GeneLab',
        'environmental': 'NASA MAVEN & MRO missions',
        'validation': 'NASA ISS Genetic Research'
    }
}

with open('../results/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("✅ Metadata saved to: ../results/model_metadata.json")

print("\n" + "=" * 70)
print("🎉 TRAINING PIPELINE COMPLETE!")
print("=" * 70)
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from models.neural_optimizer import MarsHabitatOptimizer

# Ensure paths
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ======================================================
# 1. Load Data
# ======================================================
df = pd.read_csv("data/nasa_experimental_data.csv")
with open("data/mars_environment.json", "r") as f:
    mars_conditions = json.load(f)

# Define input and output columns
feature_cols = [
    'has_pacC_C2437A', 'has_pacC_mutation', 'has_mrpA', 'has_nif_cluster',
    'has_rbcL', 'chitin_cell_wall', 'biomineralization_genes',
    'calcium_binding_score', 'pH_tolerance', 'temp_tolerance_min',
    'temp_tolerance_max', 'CO2_utilization', 'radiation_resistance'
]

target_cols = [
    'survival_rate', 'growth_rate_mm_day', 'CaCO3_production_mg',
    'structure_strength_MPa', 'debris_integration'
]

X = df[feature_cols].values
y = df[target_cols].values

# Normalize inputs
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# ======================================================
# 2. Initialize Model
# ======================================================
input_dim = X_train.shape[1]
output_dim = y_train.shape[1]
model = MarsHabitatOptimizer(input_dim=input_dim, output_dim=output_dim)
device = torch.device("cpu")
model.to(device)

# ======================================================
# 3. Define Loss and Optimizer
# ======================================================
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
epochs = 300
patience = 30
min_loss = np.inf
patience_counter = 0

train_losses = []
test_losses = []

# ======================================================
# 4. Training Loop (CPU optimized)
# ======================================================
print("🚀 Training MarsHabitatOptimizer on CPU...\n")

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    preds = torch.cat([
        outputs['survival_rate'],
        outputs['growth_rate_mm_day'],
        outputs['CaCO3_production_mg'],
        outputs['structure_strength_MPa'],
        outputs['debris_integration']
    ], dim=1)
    
    loss = criterion(preds, y_train)
    loss.backward()
    optimizer.step()
    
    # Validation
    model.eval()
    with torch.no_grad():
        test_out = model(X_test)
        test_preds = torch.cat([
            test_out['survival_rate'],
            test_out['growth_rate_mm_day'],
            test_out['CaCO3_production_mg'],
            test_out['structure_strength_MPa'],
            test_out['debris_integration']
        ], dim=1)
        test_loss = criterion(test_preds, y_test)
    
    train_losses.append(loss.item())
    test_losses.append(test_loss.item())

    print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {loss.item():.6f} | Test Loss: {test_loss.item():.6f}")
    
    # Early stopping
    if test_loss.item() < min_loss:
        min_loss = test_loss.item()
        patience_counter = 0
        torch.save(model.state_dict(), "models/trained_model.pth")
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print("🛑 Early stopping triggered.")
        break

# ======================================================
# 5. Save Training Results
# ======================================================
metrics = {
    "final_train_loss": train_losses[-1],
    "final_test_loss": test_losses[-1],
    "best_loss": min_loss,
    "epochs_trained": len(train_losses)
}

pd.DataFrame({"epoch": range(len(train_losses)), "train_loss": train_losses, "test_loss": test_losses}).to_csv(
    "results/performance_metrics.csv", index=False
)

with open("results/performance_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Plot loss curve
plt.figure(figsize=(7,4))
plt.plot(train_losses, label="Train Loss")
plt.plot(test_losses, label="Test Loss")
plt.legend()
plt.title("Training Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.tight_layout()
plt.savefig("visualizations/training_curves.png")
plt.show()

print("\n✅ Training complete! Model saved to /models/trained_model.pth")











