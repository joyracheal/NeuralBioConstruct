


# %% [markdown]
# ============================================================================
# NEUROBIOCONSTRUCT: AI-OPTIMIZED GENETIC ENGINEERING FOR MARS HABITATS
# Training Notebook - NASA Space Apps Challenge 2025
# ============================================================================

# %%
"""
This notebook trains a neural network on NASA experimental data to predict
optimal gene combinations for self-growing Mars habitats.

NASA Data Sources:
1. NIAC Grant 80NSSC23K0584 - Biomineralization research (Jin et al.)
2. NASA GeneLab - Gene expression under space conditions
3. NASA Mars atmospheric data (MAVEN, MRO)
4. NASA ISS genetic research - CRISPR validation
"""

# %% [markdown]
# ============================================================================
# CELL 1: IMPORTS AND SETUP
# ============================================================================

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# %%
# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# %%
# Check GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")

# %%
# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# %%
print("\n✅ Setup complete!")

# %% [markdown]
# ============================================================================
# CELL 2: LOAD NASA DATA
# ============================================================================

# %%
print("=" * 70)
print("LOADING NASA EXPERIMENTAL DATA")
print("=" * 70)

# %%
# Load experimental data
df = pd.read_csv('./data/nasa_experimental_data.csv')
print(f"\n📊 Loaded {len(df)} organism combinations from NASA research")
print(f"Data sources: {df['data_source'].unique()}")

# %%
# Load Mars environment data
with open('./data/mars_environment.json', 'r') as f:
    mars_env = json.load(f)

# %%
print("\n🌍 Mars Environment Parameters:")
print(f"  - CO2: {mars_env['atmospheric']['CO2_percent']}%")
print(f"  - Temperature: {mars_env['temperature']['min_celsius']}°C to {mars_env['temperature']['max_celsius']}°C")
print(f"  - Soil pH: {mars_env['soil_chemistry']['pH']}")
print(f"  - Radiation: {mars_env['radiation']['level']}")

# %%
# Display sample data
print("\n📋 Sample Data:")
print(df[['organism_id', 'has_pacC_C2437A', 'survival_rate', 
          'growth_rate_mm_day', 'structure_strength_MPa']].head())

# %%
print("\n✅ Data loaded successfully!")

# %% [markdown]
# ============================================================================
# CELL 3: DATA PREPROCESSING
# ============================================================================

# %%
print("\n" + "=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

# %%
def __getitem__(self, idx):
    row = self.df.iloc[idx]
    
    # Genetic features
    genetic = [row[col] for col in self.genetic_features]
    
    # Combine with environmental features
    features = genetic + self.env_features
    
    # Data augmentation (if training)
    if self.augment:
        features = [f + np.random.normal(0, 0.05) if isinstance(f, float) else f 
                   for f in features]
    
    # Convert features to float32 tensor
    features = torch.tensor(features, dtype=torch.float32)
    
    # Targets
    targets = {
        'survival_rate': torch.tensor(row['survival_rate'], dtype=torch.float32),
        'growth_rate_mm_day': torch.tensor(
            (row['growth_rate_mm_day'] - self.target_means['growth_rate_mm_day']) /
            self.target_stds['growth_rate_mm_day'], dtype=torch.float32),
        'CaCO3_production_mg': torch.tensor(
            (row['CaCO3_production_mg'] - self.target_means['CaCO3_production_mg']) /
            self.target_stds['CaCO3_production_mg'], dtype=torch.float32),
        'structure_strength_MPa': torch.tensor(
            (row['structure_strength_MPa'] - self.target_means['structure_strength_MPa']) /
            self.target_stds['structure_strength_MPa'], dtype=torch.float32),
        'debris_integration': torch.tensor(row['debris_integration'], dtype=torch.float32)
    }
    
    return features, targets



# %%
# Create dataset
full_dataset = NASAOrganismDataset(df, mars_env, augment=False)

# Print dataset information
print(f"\n📦 Dataset created: {len(full_dataset)} samples")
print(f"   Input features: {len(full_dataset.genetic_features) + len(full_dataset.env_features)}")
print(f"   Output targets: {len(full_dataset.targets)}")

# %%
# Split into train/validation/test
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

# %%
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

# %%
print(f"\n📊 Data split:")
print(f"   Training: {train_size} samples ({train_size/len(full_dataset)*100:.1f}%)")
print(f"   Validation: {val_size} samples ({val_size/len(full_dataset)*100:.1f}%)")
print(f"   Test: {test_size} samples ({test_size/len(full_dataset)*100:.1f}%)")

# %%
# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

# %%
print("\n✅ Data preprocessing complete!")

# %% [markdown]
# ============================================================================
# CELL 4: DEFINE MODEL ARCHITECTURE
# ============================================================================

# %%
print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

# %%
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
    
    def __init__(self, input_dim=20, hidden_dims=[64, 128, 128, 64]):
        super(MarsHabitatOptimizer, self).__init__()
        
        # Input layer
        self.input_layer = nn.Linear(input_dim, hidden_dims[0])
        self.input_norm = nn.LayerNorm(hidden_dims[0])
        
        # Hidden layers
        self.hidden1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.hidden1_norm = nn.LayerNorm(hidden_dims[1])
        
        self.hidden2 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.hidden2_norm = nn.LayerNorm(hidden_dims[2])
        
        self.hidden3 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.hidden3_norm = nn.LayerNorm(hidden_dims[3])
        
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

# %%
# Create model
input_dim = len(full_dataset.genetic_features) + len(full_dataset.env_features)
model = MarsHabitatOptimizer(input_dim=input_dim).to(device)

# %%
# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# %%
print(f"\n🧠 Model Architecture:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"\n   Input dimension: {input_dim}")
print(f"   Hidden layers: [64, 128, 128, 64]")
print(f"   Attention heads: 4")
print(f"   Output metrics: 5")

# %%
print("\n✅ Model created successfully!")

# %% [markdown]
# ============================================================================
# CELL 5: DEFINE LOSS FUNCTION AND OPTIMIZER
# ============================================================================

# %%
print("\n" + "=" * 70)
print("TRAINING SETUP")
print("=" * 70)

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ==============================
# 1️⃣ Define MultiTaskLoss
# ==============================
class MultiTaskLoss(nn.Module):
    def __init__(self):
        super(MultiTaskLoss, self).__init__()
        # uncertainty weighting for 3 main regression losses
        self.log_vars = nn.Parameter(torch.zeros(3))  

    def forward(self, predictions, targets):
        # Survival rate loss (BCE)
        survival_loss = F.binary_cross_entropy(
            predictions['survival_rate'],
            targets['survival_rate'].unsqueeze(1)
        )
        # Growth rate loss (MSE)
        growth_loss = F.mse_loss(
            predictions['growth_rate_mm_day'],
            targets['growth_rate_mm_day'].unsqueeze(1)
        )
        # CaCO3 production loss (MSE)
        caco3_loss = F.mse_loss(
            predictions['CaCO3_production_mg'],
            targets['CaCO3_production_mg'].unsqueeze(1)
        )
        # Structure strength loss (MSE)
        strength_loss = F.mse_loss(
            predictions['structure_strength_MPa'],
            targets['structure_strength_MPa'].unsqueeze(1)
        )
        # Debris integration loss (BCE)
        debris_loss = F.binary_cross_entropy(
            predictions['debris_integration'],
            targets['debris_integration'].unsqueeze(1)
        )

        # Uncertainty weighting for 3 regression losses
        precision1 = torch.exp(-self.log_vars[0])
        precision2 = torch.exp(-self.log_vars[1])
        precision3 = torch.exp(-self.log_vars[2])

        reg_loss = (
            precision1 * growth_loss + self.log_vars[0] +
            precision2 * caco3_loss + self.log_vars[1] +
            precision3 * strength_loss + self.log_vars[2]
        )

        # Total loss: regression + classification
        total_loss = survival_loss + debris_loss + reg_loss

        components = {
            'survival': survival_loss.item(),
            'growth': growth_loss.item(),
            'caco3': caco3_loss.item(),
            'strength': strength_loss.item(),
            'debris': debris_loss.item()
        }

        return total_loss, components


# %%
# Initialize loss and optimizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
criterion = MultiTaskLoss().to(device)
optimizer = optim.AdamW(
    list(model.parameters()) + list(criterion.parameters()),
    lr=0.001,
    weight_decay=0.01
)

# Optional: ReduceLROnPlateau scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)


# %%
# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=True
)

# %%
print(f"\n⚙  Training Configuration:")
print(f"   Loss function: Multi-task with uncertainty weighting")
print(f"   Optimizer: AdamW")
print(f"   Learning rate: 0.001")
print(f"   Weight decay: 0.01")
print(f"   Scheduler: ReduceLROnPlateau")

# %%
print("\n✅ Training setup complete!")

# %% [markdown]
# ============================================================================
# CELL 6: TRAINING LOOP
# ============================================================================

# %%
print("\n" + "=" * 70)
print("TRAINING MODEL")
print("=" * 70)
import torch.nn.functional as F

# %%
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}

    for features, targets in loader:
        features = features.float().to(device)
        targets = {k: v.float().to(device) for k, v in targets.items()}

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
    model.eval()
    total_loss = 0
    loss_components = {'survival': 0, 'growth': 0, 'caco3': 0, 'strength': 0, 'debris': 0}

    with torch.no_grad():
        for features, targets in loader:
            features = features.float().to(device)
            targets = {k: v.float().to(device) for k, v in targets.items()}

            predictions = model(features)
            loss, components = criterion(predictions, targets)

            total_loss += loss.item()
            for k, v in components.items():
                loss_components[k] += v

    avg_loss = total_loss / len(loader)
    avg_components = {k: v / len(loader) for k, v in loss_components.items()}
    return avg_loss, avg_components

# %%
num_epochs = 100
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 20

history = {
    'train_loss': [], 'val_loss': [],
    'train_components': [], 'val_components': []
}

# %%
# Calculate total parameters
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# %%
print(f"\n🚀 Starting training for {num_epochs} epochs...")
print(f"   Early stopping patience: {early_stop_patience}")
print("-" * 70)

# %%
for epoch in range(num_epochs):
    train_loss, train_comp = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_comp = validate(model, val_loader, criterion, device)

    scheduler.step(val_loss)

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_components'].append(train_comp)
    history['val_components'].append(val_comp)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val Components: Survival={val_comp['survival']:.4f}, Growth={val_comp['growth']:.4f}, CaCO3={val_comp['caco3']:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
        }, '../models/best_model.pth')
        print(f"  ✅ New best model saved! (Val Loss: {val_loss:.4f})")
    else:
        patience_counter += 1

    if patience_counter >= early_stop_patience:
        print(f"\n⚠  Early stopping triggered at epoch {epoch+1}")
        break

print(f"\n✅ TRAINING COMPLETE! Best Val Loss: {best_val_loss:.4f}")

# %%

# %% [markdown]
# ============================================================================
# CELL 7: VISUALIZE TRAINING
# ============================================================================

# %%
print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('NeuralBioConstruct Training Results - NASA Data', 
             fontsize=16, fontweight='bold')


# %%
# Plot 1: Overall loss
axes[0, 0].plot(history['train_loss'], label='Training Loss', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Overall Training Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# %%
# Plot 2-6: Individual loss components
components = ['survival', 'growth', 'caco3', 'strength', 'debris']
titles = ['Survival Rate', 'Growth Rate', 'CaCO3 Production', 
          'Structure Strength', 'Debris Integration']

# %%
for idx, (comp, title) in enumerate(zip(components, titles)):
    ax = axes.flatten()[idx + 1]  # ✅ properly indented
    train_comp = [h[comp] for h in history['train_components']]
    val_comp = [h[comp] for h in history['val_components']]

    ax.plot(train_comp, label='Train', linewidth=2, alpha=0.7)
    ax.plot(val_comp, label='Val', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

# %%
plt.tight_layout()
plt.savefig('../visualizations/training_curves.png', dpi=300, bbox_inches='tight')
print("\n✅ Training curves saved to: ../visualizations/training_curves.png")
plt.show()

# %% [markdown]
# ============================================================================
# CELL 8: EVALUATE ON TEST SET
# ============================================================================

# %%
print("\n" + "=" * 70)
print("EVALUATING ON TEST SET")
print("=" * 70)

# %%

# Load best model
checkpoint = torch.load('../models/best_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✅ Loaded best model from epoch {checkpoint['epoch']}")

# %%
# Evaluate on test set
test_loss, test_comp = validate(model, test_loader, criterion, device)

# %%
print(f"\n📊 Test Set Performance:")
print(f"   Overall Loss: {test_loss:.4f}")
print(f"\n   Component Losses:")
print(f"      Survival Rate: {test_comp['survival']:.4f}")
print(f"      Growth Rate: {test_comp['growth']:.4f}")
print(f"      CaCO3 Production: {test_comp['caco3']:.4f}")
print(f"      Structure Strength: {test_comp['strength']:.4f}")
print(f"      Debris Integration: {test_comp['debris']:.4f}")

# %%
# Calculate accuracy metrics
model.eval()
all_predictions = []
all_targets = []

# %%
with torch.no_grad():
    for features, targets in test_loader:
        features = features.to(device)
        predictions = model(features)
        
        all_predictions.append({
            k: v.cpu().numpy() for k, v in predictions.items()
        })
        all_targets.append(targets)

# %%
print("\n✅ Test evaluation complete!")

# %% [markdown]
# ============================================================================
# CELL 9: SAVE FINAL MODEL AND METADATA
# ============================================================================

# %%
print("\n" + "=" * 70)
print("SAVING MODEL AND METADATA")
print("=" * 70)

# %%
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

# %%
print("✅ Complete model saved to: ../models/trained_model.pth")

# %%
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

# Write to JSON
with open('../results/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)


# %%
print("✅ Metadata saved to: ../results/model_metadata.json")

# %%
print("\n" + "=" * 70)
print("🎉 TRAINING PIPELINE COMPLETE!")
print("=" * 70)

# %%

# %%

# %%

# %%

# %%
        'environmental': 'NASA MAVEN & MRO missions',
        'validation': 'NASA ISS Genetic Research'
    }
}

# Write to JSON
with open('../results/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)


# %%
print("✅ Metadata saved to: ../results/model_metadata.json")

# %%
print("\n" + "=" * 70)
print("🎉 TRAINING PIPELINE COMPLETE!")
print("=" * 70)


# %%

# %%

# %%

# %%

# %%
